# arcangel M1 audit — CPU expert-dot kernels (`row_q45` / `row_q6`)

Audited on `b580-host-offload-opt` @ `e53e585` (after M1 commit 4). `git diff 9bf12407..HEAD -- src/qwen4_cpu.cpp` shows only the C2 hunks at lines 267–317 (CpuMoe sleep/scheduling); the kernel region (lines 1–229) is byte-identical to fork `main`.

**Target note:** `rows2_q6ke` does not exist in this fork. The Q6_KE CPU path is `row_q6` (src/qwen4_cpu.cpp:144); Q4/Q5 is `row_q45` (:101). Dispatch: `row_dot_t` (:212) → `row_dot` (:221).

## Dispatch

| fmt | kernel | site | template |
|---|---|---|---|
| Q4_KE | `row_q45<false, nt>` | qwen4_cpu.cpp:213 | Q5=false, nt=1..4 |
| Q5_KE | `row_q45<true, nt>`  | :214 | Q5=true, nt=1..4 |
| Q8_0E | `row_q8<nt>`         | :215 | nt=1..4 |
| Q6_KE | `row_q6<nt>`         | :216 (else) | nt=1..4 |

`row_dot` (:221–229) switches on `nt` 1–4; `nt>4` hits `default: break` → `out[]` never written (see Observations).

## `row_q45` — Q4_KE / Q5_KE (verbatim, qwen4_cpu.cpp:101–135)

```cpp
__attribute__((target("avx2,fma,f16c"))) void row_q45(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * qh = Q5 ? mat + (size_t) R * nb * 16 + (size_t) r * nb * 4 : nullptr;
    const uint8_t * hd = mat + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r * nsb * 16;
    __m256 acc[nt], minv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = minv[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * h = hd + sb * 16;
        const float d = h2f(h), dm = h2f(h + 2);
        alignas(16) uint8_t sc[8], mn[8];
        unpack_k4(h + 4, sc, mn);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            __m256i w = nib32(nib + ib * 16);
            if constexpr (Q5) {
                uint32_t hb;
                std::memcpy(&hb, qh + ib * 4, 4);
                w = _mm256_or_si256(w, hibits32(hb));
            }
            const __m256i scv = _mm256_set1_epi16((int16_t) sc[j]);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
            }
        }
        const __m256 dv = _mm256_set1_ps(d);
        const __m256 mv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mn))), _mm256_set1_ps(dm));
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            minv[t] = _mm256_fmadd_ps(mv, _mm256_loadu_ps(x[t].fs + sb * 8), minv[t]);
        }
    }
```

Pipeline: per 256-value superblock → `unpack_k4` header (:85, scalar 12-byte unpack of 8 scales + 8 mins) → per 32-value block: `nib32` nibble unpack (:49) [+ `hibits32` high-bit OR for Q5 (:56)] → `maddubs_epi16` (u8 weight × i8 activation) → `madd_epi16` with the per-16 int8 scale → int32 → `cvtepi32_ps` + FMA with the per-32 activation scale. Min-correction term `mv = min·dm` against `x.fs` accumulates separately; final `res = hsum(acc) − hsum(minv)` (:137).

**Scalar-vs-AVX2:** dot product is 100% AVX2 (`maddubs`/`madd`/FMA); no scalar fallback path exists. Scalar residue: `unpack_k4` (~10 scalar ops per 256 values), 2× `h2f` per superblock, final `hsum`. The `nt` loop sits inside the block loop, so weight unpack amortizes over up to 4 activations.

## `row_q6` — Q6_KE (verbatim, qwen4_cpu.cpp:144–148 + 152–184)

```cpp
__attribute__((target("avx2,fma,f16c"))) void row_q6(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nsb = cols / 256;
    const uint8_t * ql = mat + (size_t) r * nsb * 128;
    const uint8_t * qh = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64;
    const uint8_t * ms = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18;
```

```cpp
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * l0 = ql + sb * 128, * h0 = qh + sb * 64, * s = ms + sb * 18;
        const float d = h2f(s + 16);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int n = 0; n < 2; ++n) {
            const __m256i la = _mm256_loadu_si256((const __m256i *) (l0 + n * 64));
            const __m256i lb = _mm256_loadu_si256((const __m256i *) (l0 + n * 64 + 32));
            const __m256i hw = _mm256_loadu_si256((const __m256i *) (h0 + n * 32));
            const __m256i lo[4] = {_mm256_and_si256(la, m4), _mm256_and_si256(lb, m4), _mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                                   _mm256_and_si256(_mm256_srli_epi16(lb, 4), m4)};
            for (int qq = 0; qq < 4; ++qq) {
                const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hw, 2 * qq), m2), 4);
                const __m256i w = _mm256_or_si256(lo[qq], hi);
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2 + 1]),
                                                     _mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2]));
                const size_t ib = sb * 8 + n * 4 + qq;
                for (int t = 0; t < nt; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                    asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
                }
            }
        }
        // the -32 offset: 32 d sum over the 16-value groups of scale x (activation scale x int sum)
        const __m128i s8 = _mm_loadu_si128((const __m128i *) s);
        const __m256 sl = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)), sh = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
        const __m256 dv = _mm256_set1_ps(d), d32 = _mm256_set1_ps(32.0f * d);
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            const __m256 o = _mm256_fmadd_ps(sl, _mm256_loadu_ps(x[t].ds16 + sb * 16), _mm256_mul_ps(sh, _mm256_loadu_ps(x[t].ds16 + sb * 16 + 8)));
            offv[t] = _mm256_fmadd_ps(o, d32, offv[t]);
        }
    }
```

Pipeline: per 256-value superblock — 128 B low (`ql`), 64 B high-word (`qh`), 18 B header (`ms`: 16 int8 scales + f16 `d`). Per 32-value block: `lo[4]` = four 32×4-bit nibble groups from two 64-B loads; `hi` = 2-bit fields from `hw`; `w = lo|hi` = 6-bit values (0..63) as unsigned bytes → `maddubs_epi16` with int8 activations → `madd_epi16` with the per-16 int8 scale pair (`m128i` even/odd broadcast) → int32 → cvt+FMA with the per-32 activation scale. The −32 offset is applied out-of-loop, fully vectorized: `offv += (sl·ds16_lo + sh·ds16_hi)·(32·d)`; final `res = hsum(acc) − hsum(offv)` (:186).

**Scalar-vs-AVX2:** same verdict — dot product is 100% AVX2; no scalar fallback. Scalar residue: `h2f` per superblock, int8 scale byte → `set1` broadcasts (16/superblock), final `hsum`.

## Verdict for M2 (Q6_KE vectorization)

- The Q6_KE expert dot in this fork is **already end-to-end AVX2** (`row_q6`, `target("avx2,fma,f16c")`). There is no scalar Q6_KE dot path to vectorize; `rows2_q6ke` does not exist here.
- Remaining scalar work is header/scale unpack (≤18 B per 256 values) + final `hsum` — amortized over the whole row, not vectorization targets.
- If M2 wants a Q6_KE-specific fast path (e.g. pre-unpacked weights), it is a **new** kernel, not a conversion of an existing one.

## Observations (pre-existing, no M1 action)

- `nt` is bounded by `int tl[64][4]` (run(), qwen4_cpu.cpp:323): an expert serving >4 tokens in one call would overflow the token list, and `row_dot` silently no-ops for `nt>4` (:227 `default: break`). Pre-existing fork invariant; the C2 `Q4_CPU_CHUNK` knob changes job partitioning only, never `nt`.
- `XK` (qwen4_cpu.cpp:65–72): `fs` carries the min terms "exactly as the GPU's"; `ds16` the Q6 offset terms — CPU correction terms mirror the GPU quantization scheme.