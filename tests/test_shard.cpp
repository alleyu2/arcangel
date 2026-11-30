// Tensor-parallel weight slicing (docs/tensor_parallel.md), on the CPU: no GPU is touched.
//   test-shard model.gguf [count]
// For every tensor a shard slices:
//   - the shards' slices put back together are the original bytes (row slices: in shard order per matrix, the
//     expert gate-up's gate and up halves each in shard order; column slices: in shard order inside every row);
//   - for column slices (wo, the expert downs) a matrix-vector product summed over the shards equals the unsliced
//     one, decoded with the engine's own block decoders, on sample rows of every matrix.
#include "gguf_file.h"
#include "model.h"
#include "quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ink;

namespace {

Hparams read_hp(const GgufFile & f) {
    const std::string a = f.get("general.architecture").s + ".";
    auto gi = [&](const std::string & k) { return (int) f.get(a + k).as_int(); };
    auto first = [&](const std::string & k) {
        const GgufValue & v = f.get(a + k);
        return (int) (v.kind == GgufValue::ARRAY ? v.arr.at(0).as_int() : v.as_int());
    };
    Hparams h;
    h.n_embd = gi("embedding_length");
    h.n_head = first("attention.head_count");
    h.n_head_kv = first("attention.head_count_kv");
    h.head_dim = gi("attention.key_length");
    h.n_ff = gi("expert_feed_forward_length");
    h.n_conv = gi("shortconv.l_cache");
    h.n_rel = gi("attention.relative_length");
    return h;
}

// one row of n values, decoded on the host
std::vector<float> decode_row(uint32_t type, const uint8_t * row, int64_t n) {
    std::vector<float> y((size_t) n);
    const q::BlockShape bs = q::shape(type);
    if (bs.elems == 1) {
        for (int64_t i = 0; i < n; ++i) {
            const uint8_t * p = row + (size_t) i * bs.bytes;
            y[i] = type == q::F32 ? sycl::bit_cast<float>(q::rd32(p)) : type == q::F16 ? q::f16(p) : q::bf16(p);
        }
        return y;
    }
    for (int64_t e0 = 0; e0 < n; e0 += 32) q::decode32(type, row + (size_t) (e0 / bs.elems) * bs.bytes, (int) ((e0 % bs.elems) / 32), y.data() + e0);
    return y;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test-shard model.gguf [count]\n");
        return 2;
    }
    const GgufFile f(argv[1]);
    const int count = argc > 2 ? std::atoi(argv[2]) : 2;
    const Hparams h = read_hp(f);
    int sliced = 0, failed = 0, dots = 0;
    double worst = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd;
    for (const GgufTensor & t : f.tensors()) {
        std::vector<std::vector<uint8_t>> bufs(count);
        std::vector<GgufTensor> parts;
        for (int s = 0; s < count; ++s) parts.push_back(shard_tensor(t, h, Shard{s, count}, bufs[s]));
        if (bufs[0].empty()) continue;  // replicated
        ++sliced;
        const TypeInfo * ti = type_info(t.type);
        const size_t rb = (size_t) (t.ne[0] / ti->block_elems) * ti->block_bytes;
        const int64_t nmat = t.ne[2] * t.ne[3];
        const bool cols = parts[0].ne[0] != t.ne[0];
        // reassemble
        std::vector<uint8_t> back(t.n_bytes);
        if (cols) {
            const size_t ob = rb / count;
            for (int64_t r = 0; r < t.ne[1] * nmat; ++r)
                for (int s = 0; s < count; ++s) std::memcpy(back.data() + r * rb + s * ob, bufs[s].data() + r * ob, ob);
        } else {
            const bool gate_up = t.name.find("ffn_gate_up_exps") != std::string::npos;
            const int64_t pr = parts[0].ne[1];  // rows per shard per matrix
            for (int64_t m = 0; m < nmat; ++m)
                for (int s = 0; s < count; ++s) {
                    const uint8_t * src = bufs[s].data() + (size_t) (m * pr) * rb;
                    if (gate_up) {  // [gate part, up part] -> gate rows s * pr/2.., up rows n_ff + s * pr/2..
                        const int64_t half = pr / 2;
                        std::memcpy(back.data() + (size_t) (m * t.ne[1] + s * half) * rb, src, (size_t) half * rb);
                        std::memcpy(back.data() + (size_t) (m * t.ne[1] + h.n_ff + s * half) * rb, src + (size_t) half * rb, (size_t) half * rb);
                    } else {
                        std::memcpy(back.data() + (size_t) (m * t.ne[1] + s * pr) * rb, src, (size_t) pr * rb);
                    }
                }
        }
        const bool same = std::memcmp(back.data(), t.data, t.n_bytes) == 0;
        // summed matrix-vector product over column slices, sample rows of every matrix
        double err = 0;
        if (cols && same) {
            std::vector<float> x((size_t) t.ne[0]);
            for (float & v : x) v = nd(rng);
            const size_t ob = rb / count;
            const int64_t nc = parts[0].ne[0];
            for (int64_t m = 0; m < nmat; m += std::max<int64_t>(1, nmat / 8))
                for (int64_t r = 0; r < t.ne[1]; r += 97) {
                    const int64_t row = m * t.ne[1] + r;
                    const std::vector<float> w = decode_row(t.type, t.data + row * rb, t.ne[0]);
                    double full = 0, sum = 0, mag = 0;
                    for (int64_t i = 0; i < t.ne[0]; ++i) {
                        full += (double) w[i] * x[i];
                        mag += std::fabs((double) w[i] * x[i]);
                    }
                    for (int s = 0; s < count; ++s) {
                        const std::vector<float> ws = decode_row(t.type, bufs[s].data() + row * ob, nc);
                        for (int64_t i = 0; i < nc; ++i) sum += (double) ws[i] * x[s * nc + i];
                    }
                    err = std::max(err, std::fabs(full - sum) / (mag + 1e-30));
                    ++dots;
                }
            worst = std::max(worst, err);
        }
        const bool ok = same && err < 1e-9;
        if (!ok) ++failed;
        if (!ok || std::getenv("VERBOSE"))
            std::printf("%-5s %-34s %-7s [%lld, %lld, %lld] -> [%lld, %lld] per shard, %s%s\n", ok ? "ok" : "FAIL", t.name.c_str(), ti->name,
                        (long long) t.ne[0], (long long) t.ne[1], (long long) t.ne[2], (long long) parts[0].ne[0], (long long) parts[0].ne[1],
                        cols ? "columns" : "rows", same ? "" : ", bytes differ");
    }
    std::printf("%d tensors sliced %d ways, %d sample rows summed (worst relative error %.2e): %s\n", sliced, count, dots, worst,
                failed ? "FAILED" : "ok");
    return failed ? 1 : 0;
}
