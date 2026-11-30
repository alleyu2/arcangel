// Tensor parallel across two cards (experimental, docs/tensor_parallel.md): the link between the shards' engines.
//
// Every layer visit has two exchanges, after wo and after the expert downs: each shard holds a partial sum of n
// floats (per token), and afterwards both hold p0 + p1, added in shard order so the replicated state stays
// bit-identical on both cards (both must then pick the same experts).
//
// An exchange: each shard copies its partial to where the other reads it (the other card's memory with
// peer-to-peer access, else pinned host memory), then adds the other's. Two ways to wait for the other:
//   EVENT (the normal mode, also with both shards on one card): the add is submitted depending on the other
//     shard's copy (a Level Zero event across the two queues; the shards' host threads hand each other the events
//     through the mailbox below). Nothing waits on the host, so the decode command graph still works: it is
//     recorded in segments that end at the exchanges, and each segment is launched after the other card's
//     previous one. Measured on a B580: ~5 us per hop between graph segments.
//   HOST (debugging): each shard waits for its queue and the two meet at a barrier. Direct submission only.
// (A kernel spinning on a flag in host memory was tried first: on this driver its loads of host memory never
// saw the other side's writes reliably. tests/test_link.cpp has the measurements.)
#pragma once

#include <sycl/sycl.hpp>

#include <atomic>
#include <barrier>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace ink {

struct TpLink {
    enum Mode { HOST, EVENT } mode = EVENT;
    static constexpr int N = 2;  // shards
    size_t max_floats = 0;       // the biggest exchange (a prompt chunk: prompt_chunk x D)

    // per shard s and ping-pong half: where s copies its partial, and where it reads the other's
    bool p2p = false;
    float * wr[N][2] = {};
    const float * rd[N][2] = {};

    // HOST mode
    std::unique_ptr<std::barrier<>> bar;

    // EVENT mode: shard s publishes the event of its n-th exchange copy; the other shard takes it to make its add
    // depend on it. A shard runs at most one exchange ahead of the other (its next add waits for the other's
    // copy), so a small ring suffices.
    static constexpr int RING = 8;
    sycl::event ev[N][RING];
    std::atomic<uint64_t> published[N] = {0, 0};
    std::atomic<bool> abort{false};  // a shard failed: stop waiting

    void put(int s, uint64_t n, const sycl::event & e) {
        ev[s][n % RING] = e;
        published[s].store(n + 1, std::memory_order_release);
        published[s].notify_all();
    }
    sycl::event take(int s, uint64_t n) {
        for (uint64_t k = 0; published[s].load(std::memory_order_acquire) <= n; ++k) {
            if (abort.load(std::memory_order_relaxed)) throw std::runtime_error("tensor parallel: the other shard failed");
            if (k > 4096) published[s].wait(published[s].load(std::memory_order_acquire), std::memory_order_acquire);
            else __builtin_ia32_pause();
        }
        if (abort.load(std::memory_order_relaxed)) throw std::runtime_error("tensor parallel: the other shard failed");
        return ev[s][n % RING];
    }
    void fail() {
        abort.store(true);
        for (auto & p : published) {
            p.fetch_add(1ull << 62);  // wake a waiter, which then sees abort
            p.notify_all();
        }
    }
};

}  // namespace ink
