// test-qwen4 MODEL-00001-of-00002.gguf REF_DIR [N_STEPS] : run the reference prompt (REF_DIR/tokens.txt) and the
// greedy steps through the Qwen4 engine one token at a time, compare every emitted tensor with llama.cpp's dump
// (tools/ref_dump: s<step>_<name>.bin) and the logits.
#include "device.h"
#include "qwen4.h"
#include "qwen4_tp.h"

#include <memory>

#include <cmath>
#include <functional>
#include <cstdio>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct Ref {
    int64_t ne[4] = {};
    std::vector<float> v;
};

static bool load(const std::string & p, Ref & r) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.read((char *) r.ne, sizeof(r.ne));
    const int64_t n = r.ne[0] * r.ne[1] * r.ne[2] * r.ne[3];
    r.v.resize(n);
    f.read((char *) r.v.data(), n * sizeof(float));
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL-00001-of-00002.gguf REF_DIR [N_STEPS]\n", argv[0]);
        return 2;
    }
    const std::string dir = argv[2];
    const int n_steps = argc > 3 ? std::atoi(argv[3]) : 3;
    std::vector<int32_t> toks;
    {
        std::ifstream f(dir + "/tokens.txt");
        int t;
        while (f >> t) toks.push_back(t);
    }
    sycl::queue q = ink::make_queue();
    const int n_ctx = std::max(512, (int) toks.size() + n_steps + 16);
    // Q4_TP=a,b: tensor parallel over Level Zero GPUs a and b (0,0: both shards on one card); logits only
    std::unique_ptr<ink::qwen4::Model> mp;
    std::unique_ptr<ink::qwen4::Runner> ep;
    if (const char * tp = getenv("Q4_TP")) {
        int a = 0, b = 0;
        if (std::sscanf(tp, "%d,%d", &a, &b) != 2) return 2;
        ep = std::make_unique<ink::qwen4::TpPair>(argv[1], n_ctx, 0, 16, std::vector<int>{a, b});
    } else {
        mp = std::make_unique<ink::qwen4::Model>(q, argv[1]);
        std::printf("loaded: %.2f GiB in VRAM, %.2f GiB of experts in host memory\n", mp->device_bytes / 1073741824.0,
                    mp->host_bytes / 1073741824.0);
        ep = std::make_unique<ink::qwen4::Engine>(q, *mp, n_ctx);
    }
    ink::qwen4::Runner & eng = *ep;

    int step = 0, tok_i = 0, n_tok = 1;
    std::map<std::string, double> worst;  // name -> worst relative error over the prompt
    std::string first_bad;
    std::vector<float> host;
    std::function<void(const std::string &, const float *, int64_t)> hk = [&](const std::string & name, const float * p, int64_t n) {
        Ref r;
        std::string file = dir + "/s" + std::to_string(step) + "_" + name + ".bin";
        if (!load(file, r)) return;
        const int64_t per = (int64_t) r.v.size() / n_tok;
        if (per != n) {
            std::fprintf(stderr, "%s: size %lld, reference %lld per token\n", name.c_str(), (long long) n, (long long) per);
            return;
        }
        host.resize(n);
        q.memcpy(host.data(), p, n * sizeof(float)).wait();
        const float * ref = r.v.data() + (size_t) tok_i * per;
        double ms = 0, md = 0;
        for (int64_t i = 0; i < n; ++i) {
            ms += (double) ref[i] * ref[i];
            md = std::max(md, (double) std::fabs(host[i] - ref[i]));
        }
        const double rel = md / (std::sqrt(ms / n) + 1e-9);
        if (step == 0) {
            double & w = worst[name];
            w = std::max(w, rel);
            if (getenv("Q4_LAYERS") && name.find(getenv("Q4_LAYERS")) != std::string::npos && (tok_i == 0 || tok_i == 1 || tok_i == 29))
                std::printf("  tok %2d %-10s rel %.4f\n", tok_i, name.c_str(), rel);
        }
        if (getenv("Q4_DIFF") && name == getenv("Q4_DIFF") && tok_i == 0 && step == 0) {
            int shown = 0;
            for (int64_t i = 0; i < n && shown < 12; ++i)
                if (std::fabs(host[i] - ref[i]) > 0.02 * (std::sqrt(ms / n) + 1e-9)) {
                    std::printf("  [%lld] got %g ref %g\n", (long long) i, host[i], ref[i]);
                    ++shown;
                }
        }
        if (rel > 0.05 && first_bad.empty()) {
            first_bad = name + " (token " + std::to_string(tok_i) + ", step " + std::to_string(step) + ")";
            std::printf("first divergence: %s: max diff %.4g, rms %.4g, rel %.3f; got %g %g %g, ref %g %g %g\n", first_bad.c_str(),
                        md, std::sqrt(ms / n), rel, host[0], host[1], host[2], ref[0], ref[1], ref[2]);
        }
    };
    // the fused path (default) is checked on the logits only; Q4_FAST=0: the per-op path, every tensor
    if (getenv("Q4_FAST") && atoi(getenv("Q4_FAST")) == 0) {
        auto * e1 = dynamic_cast<ink::qwen4::Engine *>(ep.get());
        if (!e1) throw std::runtime_error("Q4_FAST=0 needs one engine (not Q4_TP)");
        e1->hook = hk;
    }
    auto check_logits = [&](const std::vector<float> & lg, int s) {
        Ref r;
        if (!load(dir + "/s" + std::to_string(s) + "_logits.bin", r)) return -1;
        auto softmax = [](const float * x, size_t n) {
            std::vector<double> p(n);
            double mx = -1e30, sum = 0;
            for (size_t i = 0; i < n; ++i) mx = std::max(mx, (double) x[i]);
            for (size_t i = 0; i < n; ++i) sum += p[i] = std::exp(x[i] - mx);
            for (auto & v : p) v /= sum;
            return p;
        };
        const size_t n = std::min(lg.size(), r.v.size());
        auto pr = softmax(r.v.data(), n), pe = softmax(lg.data(), n);
        double kl = 0;
        size_t br = 0, be = 0;
        for (size_t i = 0; i < n; ++i) {
            if (pr[i] > 0) kl += pr[i] * std::log(pr[i] / std::max(pe[i], 1e-30));
            if (pr[i] > pr[br]) br = i;
            if (pe[i] > pe[be]) be = i;
        }
        std::printf("step %d logits: llama.cpp top %zu (p=%.3f), engine top %zu (p=%.3f), KL %.5f -> %s\n", s, br, pr[br], be, pe[be], kl,
                    br == be && kl < 0.02 ? "MATCH" : "MISMATCH");
        // Q4_LG_SAVE=dir: keep this run's logits; Q4_LG_CMP=dir: compare with a kept run (KL of this run from it, the
        // largest logit difference): a change's own numerical effect, without the reference's noise
        const std::string ef = "/e" + std::to_string(s) + ".bin";
        if (const char * d = getenv("Q4_LG_SAVE")) {
            if (FILE * f = std::fopen((d + ef).c_str(), "wb")) {
                std::fwrite(lg.data(), sizeof(float), lg.size(), f);
                std::fclose(f);
            }
        }
        if (const char * d = getenv("Q4_LG_CMP")) {
            std::vector<float> o(lg.size());
            FILE * f = std::fopen((d + ef).c_str(), "rb");
            if (f && std::fread(o.data(), sizeof(float), o.size(), f) == o.size()) {
                auto po = softmax(o.data(), o.size()), pn = softmax(lg.data(), lg.size());
                double k2 = 0, md = 0;
                for (size_t i = 0; i < o.size(); ++i) {
                    if (po[i] > 0) k2 += po[i] * std::log(po[i] / std::max(pn[i], 1e-30));
                    md = std::max(md, (double) std::fabs(o[i] - lg[i]));
                }
                std::printf("step %d vs kept run: KL %.3g, max logit diff %.3g\n", s, k2, md);
            }
            if (f) std::fclose(f);
        }
        return (int) br;
    };

    int pos = 0;
    n_tok = (int) toks.size();
    std::vector<float> lg;
    if (getenv("Q4_BATCH")) {  // the prompt through the batched path (logits only)
        lg = eng.prefill(toks, 0);
        pos = n_tok;
    } else {
        for (tok_i = 0; tok_i < n_tok; ++tok_i) lg = eng.step(toks[tok_i], pos++);
    }
    int next = check_logits(lg, 0);
    n_tok = 1;
    tok_i = 0;
    for (step = 1; step <= n_steps && next >= 0; ++step) {
        lg = eng.step(next, pos++);
        next = check_logits(lg, step);
    }
    // the worst error per tensor kind, over the layers
    std::map<std::string, std::pair<double, std::string>> kinds;
    for (auto & [name, w] : worst) {
        const std::string k = name.substr(0, name.rfind('-') == std::string::npos ? name.size() : name.rfind('-'));
        auto & e = kinds[k];
        if (w > e.first) e = {w, name};
    }
    for (auto & [k, e] : kinds) std::printf("  %-22s worst rel %.4f (%s)\n", k.c_str(), e.first, e.second.c_str());
    return 0;
}
