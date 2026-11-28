// bench-cpu-experts MODEL.gguf ROUTE_LOG   (run with the offload recipe's INK_OFFLOAD)
//
// Prototype measurement for speculative checks in the offload setup: the CPU experts of n consecutive tokens, as n
// one-token calls (what decoding does) against one batched call (CpuExperts::run_batch: each distinct expert read once).
// ROUTE_LOG: INK_ROUTE_LOG output of a real decode ("layer id id ..." per token and CPU-expert layer), so the overlap
// of experts between consecutive tokens is the real one. Activations are random; outputs of the two paths compared.
#include "cpu_experts.h"
#include "device.h"
#include "gguf_file.h"
#include "model.h"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <vector>

using clk = std::chrono::steady_clock;

int main(int argc, char ** argv) {
    try {
        if (argc < 3) {
            std::fprintf(stderr, "usage: INK_OFFLOAD=... %s MODEL.gguf ROUTE_LOG\n", argv[0]);
            return 2;
        }
        ink::GgufFile f(argv[1]);
        sycl::queue q = ink::make_queue(false);
        ink::Model m(q, f, true);
        const ink::Hparams & h = m.hp;
        std::map<int, std::vector<std::vector<int32_t>>> routes;  // layer -> per-token ids
        std::ifstream rl(argv[2]);
        for (std::string line; std::getline(rl, line);) {
            std::istringstream is(line);
            int ip;
            is >> ip;
            std::vector<int32_t> ids(h.n_used);
            for (auto & v : ids) is >> v;
            routes[ip].push_back(ids);
        }
        ink::CpuExperts cpu;
        std::printf("%d CPU threads, %zu offloaded layers in the log, n_used %d, n_ff %d\n", cpu.threads(), routes.size(), h.n_used, h.n_ff);
        const int D = h.n_embd;
        std::mt19937 rng(1);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int n : {1, 2, 4, 8}) {
            double t_seq = 0, t_bat = 0, worst = 0, distinct = 0;
            int windows = 0;
            for (auto & [ip, toks] : routes) {
                const ink::LayerW & L = m.layers[ip];
                if (!ink::CpuExperts::supports(L.gate_up.ktype)) continue;
                for (size_t w0 = 0; w0 + n <= toks.size() && w0 < 160; w0 += n) {
                    std::vector<float> x((size_t) n * D), wts((size_t) n * h.n_used, 1.0f / h.n_used), ys((size_t) n * D), yb((size_t) n * D);
                    std::vector<int32_t> ids((size_t) n * h.n_used);
                    for (auto & v : x) v = nd(rng);
                    std::vector<int32_t> seen;
                    for (int t = 0; t < n; ++t)
                        for (int k = 0; k < h.n_used; ++k) {
                            ids[(size_t) t * h.n_used + k] = toks[w0 + t][k];
                            if (std::find(seen.begin(), seen.end(), toks[w0 + t][k]) == seen.end()) seen.push_back(toks[w0 + t][k]);
                        }
                    distinct += (double) seen.size() / (n * h.n_used);
                    auto t0 = clk::now();
                    for (int t = 0; t < n; ++t)
                        cpu.run(L.gate_up, nullptr, L.down, nullptr, x.data() + (size_t) t * D, ids.data() + (size_t) t * h.n_used,
                                wts.data() + (size_t) t * h.n_used, h.n_used, h.n_ff, D, h.situ_beta, h.situ_lb, ys.data() + (size_t) t * D);
                    auto t1 = clk::now();
                    cpu.run_batch(L.gate_up, nullptr, L.down, nullptr, x.data(), ids.data(), wts.data(), n, h.n_used, h.n_ff, D,
                                  h.situ_beta, h.situ_lb, yb.data());
                    auto t2 = clk::now();
                    t_seq += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    t_bat += std::chrono::duration<double, std::milli>(t2 - t1).count();
                    double num = 0, den = 0;
                    for (size_t i = 0; i < ys.size(); ++i) {
                        num += (ys[i] - yb[i]) * (ys[i] - yb[i]);
                        den += ys[i] * ys[i];
                    }
                    worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
                    ++windows;
                }
            }
            std::printf("n=%d: %d windows, distinct experts %.0f%% of n x %d | per layer: %d one-token calls %.2f ms, one batched call %.2f ms "
                        "(%.2fx a single token's %.2f ms) | outputs: worst relative difference %.1e\n",
                        n, windows, 100.0 * distinct / windows, h.n_used, n, t_seq / windows, t_bat / windows,
                        t_bat / (t_seq / windows / n) / windows, t_seq / windows / n, worst);
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
