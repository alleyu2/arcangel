// test-link [DEV]: the pieces of tensor parallel's device exchange (tp.h), on one card.
//   1. a GPU kernel spinning on a pinned host flag sees the CPU set it (host -> GPU visibility)
//   2. data and a flag written by a GPU kernel are seen by the CPU in that order (GPU -> host)
//   3. ping-pong GPU <-> CPU through pinned memory: the latency one exchange pays per hop
//   4. two queues on one card, one spinning and one setting the flag: do they run at the same time? (if not,
//      device exchanges cannot be tested with both shards on one card)
#include "device.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

using clk = std::chrono::steady_clock;
using sys_ref = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system, sycl::access::address_space::global_space>;

int main(int argc, char ** argv) {
    try {
        const auto gpus = ink::level_zero_gpus();
        const int d = argc > 1 ? std::atoi(argv[1]) : 0;
        sycl::context ctx(gpus[d]);
        sycl::queue q = ink::make_queue_in(ctx, gpus[d]);
        // ARG 2: 0 = SYCL malloc_host (cached by the GPU), 2 = uncached, 4 = write-combined (Level Zero bias flags)
        const unsigned mflags = argc > 2 ? (unsigned) std::atoi(argv[2]) : 2;
        uint32_t * flag = mflags ? (uint32_t *) ink::host_alloc_uncached(ctx, 64 * 4, mflags) : sycl::malloc_host<uint32_t>(64, ctx);
        std::printf("flags in %s host memory\n", mflags == 0 ? "SYCL (cached)" : mflags == 2 ? "uncached" : "write-combined");
        float * data = sycl::malloc_host<float>(2304, ctx);
        const uint64_t lim = 1ull << 22;
        setvbuf(stdout, nullptr, _IONBF, 0);
        int fails = 0;

        if (!std::getenv("LINK_EVENTS_ONLY"))
        // 1: the kernel says it is running (GPU -> host works, see 2), the host answers, the kernel counts polls
        for (int variant = 0; variant < 2; ++variant) {
            flag[0] = flag[1] = flag[2] = 0;
            uint64_t * polls = sycl::malloc_host<uint64_t>(1, ctx);
            *polls = 0;
            auto e = q.single_task([=] {
                sys_ref f(flag[0]), r(flag[1]), go(flag[2]);
                go.store(1u, sycl::memory_order::release);
                uint64_t k = 0;
                const uint64_t L = 1ull << 24;
                if (variant == 0)
                    while (f.load(sycl::memory_order::acquire) == 0 && ++k < L) {}
                else
                    while (f.fetch_or(0u, sycl::memory_order::acquire) == 0 && ++k < L) {}
                *polls = k;
                r.store(k < L ? 1u : 2u, sycl::memory_order::release);
            });
            const auto t0 = clk::now();
            while (__atomic_load_n(&flag[2], __ATOMIC_ACQUIRE) == 0 && clk::now() - t0 < std::chrono::seconds(10)) {}
            std::printf("   kernel running: %s after %.1f ms\n", __atomic_load_n(&flag[2], __ATOMIC_ACQUIRE) ? "yes" : "NO",
                        std::chrono::duration<double, std::milli>(clk::now() - t0).count());
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            __atomic_store_n(&flag[0], 1u, __ATOMIC_RELEASE);
            const auto t1 = clk::now();
            e.wait();
            std::printf("   kernel done %.1f ms after the host write\n", std::chrono::duration<double, std::milli>(clk::now() - t1).count());
            const bool ok = flag[1] == 1;
            if (variant == 1) fails += !ok;
            std::printf("1%c. GPU sees a host write (%s): %s after %llu polls\n", variant ? 'b' : 'a', variant ? "fetch_or" : "load",
                        ok ? "ok" : "FAIL", (unsigned long long) *polls);
            sycl::free(polls, ctx);
        }
        // 2
        {
            flag[0] = 0;
            q.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
                const int t = (int) it.get_local_id(0);
                for (int i = t; i < 2304; i += 256) data[i] = (float) i + 0.5f;
                sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system);
                sycl::group_barrier(it.get_group());
                if (t == 0) sys_ref(flag[0]).store(7u, sycl::memory_order::release);
            });
            while (__atomic_load_n(&flag[0], __ATOMIC_ACQUIRE) != 7u) {}
            int bad = 0;
            for (int i = 0; i < 2304; ++i) bad += data[i] != (float) i + 0.5f;
            q.wait();
            fails += bad != 0;
            std::printf("2. host sees GPU data before flag:   %s\n", bad ? "FAIL" : "ok");
        }
        // 3: N round trips, the GPU raises flag[0] = i, the host answers flag[1] = i
        if (!std::getenv("LINK_EVENTS_ONLY")) {
            const int N = 2000;
            flag[0] = flag[1] = 0;
            std::atomic<bool> run{true};
            std::thread echo([&] {
                uint32_t last = 0;
                while (run.load(std::memory_order_relaxed)) {
                    const uint32_t v = __atomic_load_n(&flag[0], __ATOMIC_ACQUIRE);
                    if (v != last) {
                        last = v;
                        __atomic_store_n(&flag[1], v, __ATOMIC_RELEASE);
                    }
                }
            });
            const auto t0 = clk::now();
            q.single_task([=] {
                sys_ref f(flag[0]), r(flag[1]);
                for (uint32_t i = 1; i <= (uint32_t) N; ++i) {
                    f.exchange(i, sycl::memory_order::acq_rel);
                    uint64_t k = 0;
                    while (r.fetch_or(0u, sycl::memory_order::acquire) != i && ++k < lim) {}
                }
            }).wait();
            const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / N;
            run = false;
            echo.join();
            const bool ok = flag[1] == (uint32_t) N;
            fails += !ok;
            std::printf("3. GPU -> host -> GPU round trip:    %.2f us%s\n", us, ok ? "" : " (FAIL: lost)");
        }
        // 4
        {
            sycl::queue q2 = ink::make_queue_in(ctx, gpus[d]);
            flag[0] = 0;
            flag[1] = 0;
            auto e1 = q.single_task([=] {
                sys_ref f(flag[0]), r(flag[1]);
                uint64_t k = 0;
                while (f.fetch_or(0u, sycl::memory_order::acquire) == 0 && ++k < (1ull << 22)) {}
                r.store(k < (1ull << 22) ? 1u : 2u, sycl::memory_order::release);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            q2.single_task([=] { sys_ref(flag[0]).exchange(1u, sycl::memory_order::acq_rel); }).wait();
            e1.wait();
            std::printf("4. two queues on one card concurrent: %s\n",
                        flag[1] == 1 ? "yes (device exchanges can be tested on one card)" : "no (the spinning kernel ran out first)");
        }
        // 5: cross-queue event dependencies (what an event-based exchange pays per hop): N tiny kernels alternating
        // between two queues, each depending on the other queue's previous kernel
        {
            sycl::queue q2 = ink::make_queue_in(ctx, gpus[d]);
            int * cnt = sycl::malloc_device<int>(1, q);
            q.memset(cnt, 0, sizeof(int)).wait();
            const int N = 2000;
            for (int rep = 0; rep < 2; ++rep) {
                sycl::event last;
                const auto t0 = clk::now();
                for (int i = 0; i < N; ++i) {
                    sycl::queue & qq = (i & 1) ? q2 : q;
                    last = qq.submit([&](sycl::handler & h) {
                        if (i) h.depends_on(last);
                        h.single_task([=] { *cnt += 1; });
                    });
                }
                last.wait();
                q.wait();
                q2.wait();
                const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / N;
                if (rep) std::printf("5. kernel -> other queue's kernel:   %.2f us per hop (direct submission)\n", us);
            }
            // the same with each hop a one-kernel command graph
            namespace ex = sycl::ext::oneapi::experimental;
            ex::command_graph<ex::graph_state::modifiable> g1(ctx, gpus[d]), g2(ctx, gpus[d]);
            g1.begin_recording(q);
            q.single_task([=] { *cnt += 1; });
            g1.end_recording(q);
            g2.begin_recording(q2);
            q2.single_task([=] { *cnt += 1; });
            g2.end_recording(q2);
            auto e1 = g1.finalize(), e2 = g2.finalize();
            for (int rep = 0; rep < 2; ++rep) {
                sycl::event last;
                const auto t0 = clk::now();
                for (int i = 0; i < N; ++i) {
                    sycl::queue & qq = (i & 1) ? q2 : q;
                    auto & eg = (i & 1) ? e2 : e1;
                    last = qq.submit([&](sycl::handler & h) {
                        if (i) h.depends_on(last);
                        h.ext_oneapi_graph(eg);
                    });
                }
                last.wait();
                q.wait();
                q2.wait();
                const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count() / N;
                if (rep) std::printf("6. graph -> other queue's graph:     %.2f us per hop\n", us);
            }
            sycl::free(cnt, q);
        }
        if (mflags) ink::host_free_raw(ctx, flag);
        else sycl::free(flag, ctx);
        sycl::free(data, ctx);
        return fails ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
