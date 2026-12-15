# M1 handover — `b580-host-offload-opt`

## What's in the branch

Base: `alleyu2/arcangel` `main` @ `9bf12407`. Branch: `b580-host-offload-opt`.

| commit | what |
|---|---|
| `95149f4` | C1 host: persistent PLE worker thread instead of per-token `std::async` |
| `0826b51` | C2 cpu moe: Dekker-guarded sleep + `Q4_CPU_CHUNK` schedule knob |
| — | C3: **N/A** — verified: no `memset(cy_host` anywhere; the `cpu_host` add is gated by `if (nc > 0)` (qwen4.cpp:7726–7733). No code change. |
| `e53e585` | C4 host: contiguous per-expert `[gate\|up\|down]` slab + `Q4_NO_DROP_GGUF` escape hatch |
| `1c4b7ea`, `3dd532e`, +1 | docs: PROGRESS.md, AUDIT.md |

Fork patches preserved: the 5 custom commits ahead of upstream (Q8_0 stride fix, SSE timing, BF16→Q8_0R repack + PLE `quant_x` fix, Q5_1 BlkW hi16x4 packing + `cards-qwen4.tsv`) are untouched.

New env knobs (all default = new behavior; set to restore old):

| knob | effect |
|---|---|
| `Q4_NO_DROP_GGUF=1` | keep GGUF shards in page cache (C4-A; disables madvise/fadvise eviction) |
| `Q4_NO_HOST_INTERLEAVE=1` | old per-tensor 3-buffer expert layout (C4-B) |
| `Q4_CPU_CHUNK=N` | CPU MoE job-partition size (C2; default 4) |

A/B baseline (pre-M1 host behavior): `Q4_NO_DROP_GGUF=1 Q4_NO_HOST_INTERLEAVE=1`.

## Build (your B580 host)

```zsh
git checkout b580-host-offload-opt
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
      -DINK_AOT_TARGETS=bmg_g21 -DINK_SPV_DOT=ON -DINK_MKL=ON
cmake --build build
```

(or your usual `install.sh` flow — it configures with the same `INK_AOT_TARGETS=bmg_g21`.)

## Test checklist

0. **Backup/rollback:** `cp` your installed `libinkling.so` aside first. Rollback = `git checkout main` + rebuild (or restore the backup). Each commit reverts independently: `git revert <sha>`.
1. **Smoke:** `Q4_FTEST=1` run (fused-kernel throughput test; `Q4_FTEST_T`, `Q4_FTEST_SLOTS` tune it; `Q4_FTEST_EXIT` stops after).
2. **Greedy parity (bit-exactness gate):** same greedy prompt with `Q4_DEFER=1` and `Q4_DEFER=0` — outputs must be byte-identical. Also spot-check `Q4_NO_HOST_INTERLEAVE=1` vs default.
3. **vmstat:** during decode, watch `si`/`so` (swap) and cache pressure, slab vs baseline.
4. **`Q4_CPU_CHUNK` sweep 1/2/4:** before each run: `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches; echo 1 | sudo tee /proc/sys/vm/compact_memory`. Output must be identical across sizes (disjoint writes; reasoned, unverified — step 2 is the gate).
5. **C4 A/B:** default vs `Q4_NO_DROP_GGUF=1 Q4_NO_HOST_INTERLEAVE=1` — compare tps and swap activity.

## Notes

- `per_layer_token_embd.weight` (shard 2) is deliberately **not** released after load — random in-place row reads during decode; evicting it would add NVMe re-fault latency per token.
- `nt ≤ 4` invariant: `run()` token lists are `tl[64][4]` (qwen4_cpu.cpp:323); `row_dot` no-ops for `nt>4`. Pre-existing; `Q4_CPU_CHUNK` does not change `nt`.
- Audit: `row_q45`/`row_q6` are already end-to-end AVX2, no scalar fallback; `rows2_q6ke` does not exist in this fork — M2 Q6_KE work would be a new kernel. Full report: `AUDIT.md`.
- Nothing compiled on the authoring host (no toolchain) — first `cmake --build` on your machine is the compile gate; any error should be a one-line fix, report back.