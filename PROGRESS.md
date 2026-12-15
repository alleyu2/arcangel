# Milestone 1 progress — SAVE POINT (2026-12-15)

Branch: `b580-host-offload-opt` off fork `main` @ `9bf12407` (alleyu2/arcangel).
Working tree: CLEAN. Done: Commit 1 (`95149f4`), Commit 2 (`0826b51`), Commit 4 (`e53e585`).
Commit 3: N/A (verified — no `memset(cy_host` anywhere; `cpu_host` add is inside `if (nc > 0)`, qwen4.cpp:7726-7733). Verdict goes in handover only, no code change.
Commit 4: DONE — `Q4_NO_DROP_GGUF` guard in `GgufFile::release()` (eviction itself pre-existed in the fork, Linux-only; PLE table deliberately NOT released — random in-place decode reads) + per-expert `[gate|up|down]` host slab built in `Model::Model`, `Engine::slab_`, 11 consumer sites made slab-aware (single-memcpy staging paths, `es.total` strides for pointer paths, `CpuMoe::Layer` strides). `Q4_NO_HOST_INTERLEAVE=1` = exact old layout. A/B baseline: `Q4_NO_DROP_GGUF=1 Q4_NO_HOST_INTERLEAVE=1`.
Build: BLOCKED on this host (no compiler/cmake, sudo needs pw) — hand to user.
Audit (M2, read-only): `rows2_q6ke` does NOT exist on fork main; targets are `row_q45` @qwen4_cpu.cpp:101, `row_q6` @:144, dispatch `row_dot` @:213-216. Not yet read in full.

## Commit 4 findings (verified this session)

### Part A — page-cache eviction
- `GgufFile::release(p, n)` ALREADY EXISTS (gguf_file.cpp:158-166): madvise MADV_DONTNEED + posix_fadvise DONTNEED on whole pages. Per-file fd_ + map_ (each shard is its own GgufFile).
- Call sites (all use `f = *f0_`, shard 1): qwen4.cpp:1643, 1660, 1705, 1738, 1764 + model.cpp sites.
- Shard 2 (`f1_`, qwen4.cpp:1567) is used ONLY for `per_layer_token_embd.weight` (qwen4.cpp:1832). CHECK whether that tensor is ever released; if not, add `f1_.release(pt.data, pt.n_bytes)` after its load (shard-aware release gap).
- `Q4_NO_DROP_GGUF` NOT implemented anywhere. Cleanest: guard inside `GgufFile::release()` with a static-once getenv check (covers all call sites incl. model.cpp). Needs `<cstdlib>`.

### Part B — contiguous host expert slab (Q4_NO_HOST_INTERLEAVE escape hatch)
- Host experts allocated per-tensor in `Model::Model` load() lambda (qwen4.cpp:1746 `sycl::malloc_host<uint8_t>(t.n_bytes)`), repacked via `repack_experts_k` (rpk, :1756-1758) or raw memcpy (:1760). Three tensors/layer loaded at :1815-1817.
- `es.g/es.u/es.d` = ne[1]*row_bytes per expert (:2008-2010); `es.total = (g+u+d+255)/256*256` (:2011). NOTE: for Q6_K/Q8_0/Q4_K/Q5_K/IQ4_XS at these dims g+u+d is divisible by 256 (pad=0), but copy `es.g+es.u+es.d` bytes to stay pad-agnostic.
- `hptr_dev_` stores PER-EXPERT SECTION POINTERS (:2156-2158) → GPU host-read kernels (k_fgu4 hr, k_fgu5, k_fdown5 via f_ptr_) are TRANSPARENT to interleaving if hptr table is rebuilt from slab bases. `Wt.row_bytes` = per-row stride, unchanged → mm_experts/xmm/k_mvq consumers unaffected (verify k_mvq at :3420-3432 takes ptr array, not Wt-internal stride — looks ptr-based via pg/pu/pd args).
- Consumer inventory to update (3 memcpy sites -> 1 from `slab + e*es.total`):
  - :2074-2076 (ctor L0 warmup), :2254-2256 (load_slot), :2311-2316 (check_cache — `v` is already the full es.g+es.u+es.d slot image, single memcmp OK), :2916-2918 (prompt streaming), :3393-3401 (ptr arrays pg_h/pu_h/pd_h), :4573-4582 (g/u/d ptrs), :7728 (CpuMoe::Layer CL: strides es.total x3, bases slab+0/es.g/es.g+es.u), :7751-7753 (deferred fill -> single fq_->memcpy), :8614 (hsrc = L0.gate_exps.p — CHECK context).
  - :2126 Q4_DQTEST uses cache_[0] slots, unaffected.
- Design decision made: build slab POST-load (one extra host memcpy per layer at load time, ~2 s) instead of surgery on load()/repack_experts_k (fork-patched code, riskier). Allocate slab in Engine ctor (esz_ known), track lifetime carefully — old buffers live in Model::allocs_; decide Model-owned slab vs Engine-owned (Engine ctor runs after Model load; ~Engine frees allocs_ after q_.wait()).
- Enable when: all three tensors host-resident (they are, by construction) && !getenv("Q4_NO_HOST_INTERLEAVE"). Baseline A/B in spec uses Q4_NO_DROP_GGUF=1 Q4_NO_HOST_INTERLEAVE=1.

## Remaining work
1. ~~Audit~~ DONE → AUDIT.md (committed): row_q45/row_q6 already end-to-end AVX2, no scalar fallback; `rows2_q6ke` absent; M2 Q6_KE work would be a new kernel. Observation: `nt<=4` invariant (`tl[64][4]`, run():323) — `Q4_CPU_CHUNK` does not touch it.
2. Handover: base+hashes, preserved patches (5 fork commits), git log/diff --stat per commit, Zsh checklist (backup/rollback, Q4_FTEST + greedy parity Q4_DEFER=1/0, vmstat, Q4_CPU_CHUNK 1/2/4 sweeps w/ drop_caches+compact_memory), build instructions (bmg_g21 AOT) for user.

## Handover checklist (from spec)
Base: main @ 9bf12407. Preserved fork patches: Q8_0 stride fix, SSE timing, BF16->Q8_0R repack + PLE quant_x fix, Q5_1 BlkW hi16x4 packing (+ cards-qwen4.tsv).
Build (user runs): icpx -fsycl, INK_AOT=ON, INK_AOT_TARGETS=bmg_g21, INK_SPV_DOT=ON, INK_MKL=ON.