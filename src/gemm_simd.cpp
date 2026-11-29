// gemm_simd.cpp: the fast FP32 GEMM (rungs 3 and 4 of the ladder).
//
// Structure follows the BLIS/GotoBLAS design:
//   * B is packed into column panels NR wide, grouped by KC-deep blocks, so the
//     micro-kernel streams it with unit stride. Weights are packed once at load.
//   * A is packed per (MC x KC) block into MR-tall row panels, into a
//     thread-local buffer that stays in L2.
//   * The micro-kernel keeps an MR x NR tile of C in registers:
//       AVX-512: 12 x 32 -> 24 zmm accumulators + 2 B vectors + 1 A broadcast
//       AVX2:     6 x 16 -> 12 ymm accumulators + 2 B vectors + 1 A broadcast
//       NEON:     8 x 8  -> 16 q accumulators + 2 B + 2 A (fmla by lane)
//   * Multithreading splits the (M blocks x N panel-chunks) task grid across
//     OpenMP threads. Each task owns a disjoint tile of C, so no locks or
//     reductions are needed, and K blocking stays inside the task.
#include <algorithm>
#include <cstring>

#include "internal.h"
#include "tinyinfer/gemm.h"

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define TI_HAVE_AVX2 1
#if defined(__AVX512F__) && !defined(TI_NO_AVX512)
#define TI_GEMM_AVX512 1
#else
#define TI_GEMM_AVX2 1
#endif
#else
#include "neon_compat.h"
#if defined(TI_HAS_NEON)
#define TI_GEMM_NEON 1
#endif
#endif

namespace ti {

namespace {

#if defined(TI_GEMM_AVX512)
constexpr int MR = 12, NR = 32;
constexpr int KC = 192;  // B micro-panel KC*NR*4 = 24 KiB fits in L1
#elif defined(TI_GEMM_AVX2)
constexpr int MR = 6, NR = 16;
constexpr int KC = 256;  // B micro-panel KC*NR*4 = 16 KiB fits in L1
#elif defined(TI_GEMM_NEON)
constexpr int MR = 8, NR = 8;
constexpr int KC = 256;
#else
constexpr int MR = 4, NR = 8;
constexpr int KC = 256;
#endif
constexpr int MC = 96;   // A block MC*KC*4 <= 96 KiB fits in L2
static_assert(MC % MR == 0, "MC must be a multiple of MR");

using detail::ceil_div;
using detail::round_up;

// ---------------------------------------------------------------------------
// micro-kernels: C[mr, nr] += Ap[kc, MR]^T * Bp[kc, NR]
// ---------------------------------------------------------------------------
#if defined(TI_GEMM_AVX512)
TI_ALWAYS_INLINE void ukernel(int kc, const float* TI_RESTRICT Ap, const float* TI_RESTRICT Bp,
                              float* TI_RESTRICT C, int ldc, int mr, int nr) {
    __m512 c0[MR], c1[MR];
#pragma GCC unroll 12
    for (int r = 0; r < MR; ++r) {
        c0[r] = _mm512_setzero_ps();
        c1[r] = _mm512_setzero_ps();
    }
    for (int k = 0; k < kc; ++k) {
        const __m512 b0 = _mm512_load_ps(Bp), b1 = _mm512_load_ps(Bp + 16);
#pragma GCC unroll 12
        for (int r = 0; r < MR; ++r) {
            const __m512 a = _mm512_set1_ps(Ap[r]);
            c0[r] = _mm512_fmadd_ps(a, b0, c0[r]);
            c1[r] = _mm512_fmadd_ps(a, b1, c1[r]);
        }
        Ap += MR;
        Bp += NR;
    }
    const __mmask16 m0 = nr >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << nr) - 1u);
    const __mmask16 m1 = nr >= 32 ? static_cast<__mmask16>(0xFFFF)
                                  : (nr > 16 ? static_cast<__mmask16>((1u << (nr - 16)) - 1u) : static_cast<__mmask16>(0));
    if (mr == MR && nr == NR) {
#pragma GCC unroll 12
        for (int r = 0; r < MR; ++r) {
            float* c = C + static_cast<size_t>(r) * ldc;
            _mm512_storeu_ps(c, _mm512_add_ps(_mm512_loadu_ps(c), c0[r]));
            _mm512_storeu_ps(c + 16, _mm512_add_ps(_mm512_loadu_ps(c + 16), c1[r]));
        }
    } else {
        for (int r = 0; r < mr; ++r) {
            float* c = C + static_cast<size_t>(r) * ldc;
            _mm512_mask_storeu_ps(c, m0, _mm512_add_ps(_mm512_maskz_loadu_ps(m0, c), c0[r]));
            _mm512_mask_storeu_ps(c + 16, m1, _mm512_add_ps(_mm512_maskz_loadu_ps(m1, c + 16), c1[r]));
        }
    }
}

// M == 1 (see the AVX2 version below for the rationale).
TI_ALWAYS_INLINE void ukernel_m1(int kc, const float* TI_RESTRICT Ap, const float* TI_RESTRICT Bp,
                                 float* TI_RESTRICT C, int nr) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps();
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 4 <= kc; k += 4) {
        __m512 x;
        x = _mm512_set1_ps(Ap[(k + 0) * MR]);
        a0 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 0) * NR), a0);
        a1 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 0) * NR + 16), a1);
        x = _mm512_set1_ps(Ap[(k + 1) * MR]);
        b0 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 1) * NR), b0);
        b1 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 1) * NR + 16), b1);
        x = _mm512_set1_ps(Ap[(k + 2) * MR]);
        c0 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 2) * NR), c0);
        c1 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 2) * NR + 16), c1);
        x = _mm512_set1_ps(Ap[(k + 3) * MR]);
        d0 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 3) * NR), d0);
        d1 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + (k + 3) * NR + 16), d1);
    }
    for (; k < kc; ++k) {
        const __m512 x = _mm512_set1_ps(Ap[k * MR]);
        a0 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + k * NR), a0);
        a1 = _mm512_fmadd_ps(x, _mm512_load_ps(Bp + k * NR + 16), a1);
    }
    const __m512 s0 = _mm512_add_ps(_mm512_add_ps(a0, b0), _mm512_add_ps(c0, d0));
    const __m512 s1 = _mm512_add_ps(_mm512_add_ps(a1, b1), _mm512_add_ps(c1, d1));
    const __mmask16 m0 = nr >= 16 ? static_cast<__mmask16>(0xFFFF) : static_cast<__mmask16>((1u << nr) - 1u);
    const __mmask16 m1 = nr >= 32 ? static_cast<__mmask16>(0xFFFF)
                                  : (nr > 16 ? static_cast<__mmask16>((1u << (nr - 16)) - 1u) : static_cast<__mmask16>(0));
    _mm512_mask_storeu_ps(C, m0, _mm512_add_ps(_mm512_maskz_loadu_ps(m0, C), s0));
    _mm512_mask_storeu_ps(C + 16, m1, _mm512_add_ps(_mm512_maskz_loadu_ps(m1, C + 16), s1));
}
#define TI_HAVE_M1_KERNEL 1

#elif defined(TI_GEMM_AVX2)
TI_ALWAYS_INLINE void ukernel(int kc, const float* TI_RESTRICT Ap, const float* TI_RESTRICT Bp,
                              float* TI_RESTRICT C, int ldc, int mr, int nr) {
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
    for (int k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_load_ps(Bp);
        const __m256 b1 = _mm256_load_ps(Bp + 8);
        __m256 a;
        a = _mm256_broadcast_ss(Ap + 0); c00 = _mm256_fmadd_ps(a, b0, c00); c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(Ap + 1); c10 = _mm256_fmadd_ps(a, b0, c10); c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(Ap + 2); c20 = _mm256_fmadd_ps(a, b0, c20); c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(Ap + 3); c30 = _mm256_fmadd_ps(a, b0, c30); c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(Ap + 4); c40 = _mm256_fmadd_ps(a, b0, c40); c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(Ap + 5); c50 = _mm256_fmadd_ps(a, b0, c50); c51 = _mm256_fmadd_ps(a, b1, c51);
        Ap += MR;
        Bp += NR;
    }
    if (mr == MR && nr == NR) {
#define TI_ST(r, x0, x1)                                                              \
    {                                                                                 \
        float* c = C + static_cast<size_t>(r) * ldc;                                  \
        _mm256_storeu_ps(c, _mm256_add_ps(_mm256_loadu_ps(c), x0));                   \
        _mm256_storeu_ps(c + 8, _mm256_add_ps(_mm256_loadu_ps(c + 8), x1));           \
    }
        TI_ST(0, c00, c01) TI_ST(1, c10, c11) TI_ST(2, c20, c21)
        TI_ST(3, c30, c31) TI_ST(4, c40, c41) TI_ST(5, c50, c51)
#undef TI_ST
    } else {
        alignas(64) float t[MR * NR];
        _mm256_store_ps(t + 0, c00);  _mm256_store_ps(t + 8, c01);
        _mm256_store_ps(t + 16, c10); _mm256_store_ps(t + 24, c11);
        _mm256_store_ps(t + 32, c20); _mm256_store_ps(t + 40, c21);
        _mm256_store_ps(t + 48, c30); _mm256_store_ps(t + 56, c31);
        _mm256_store_ps(t + 64, c40); _mm256_store_ps(t + 72, c41);
        _mm256_store_ps(t + 80, c50); _mm256_store_ps(t + 88, c51);
        for (int r = 0; r < mr; ++r)
            for (int q = 0; q < nr; ++q) C[static_cast<size_t>(r) * ldc + q] += t[r * NR + q];
    }
}

// Single-row variant for M == 1 (batch-1 linear layers, token-by-token
// decoding). The 6-row kernel would spend 5/6 of its FMAs on zero padding;
// this one uses 8 independent accumulators (k unrolled by 4) to hide FMA latency.
TI_ALWAYS_INLINE void ukernel_m1(int kc, const float* TI_RESTRICT Ap, const float* TI_RESTRICT Bp,
                                 float* TI_RESTRICT C, int nr) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 4 <= kc; k += 4) {
        __m256 x;
        x = _mm256_broadcast_ss(Ap + (k + 0) * MR);
        a0 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 0) * NR), a0);
        a1 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 0) * NR + 8), a1);
        x = _mm256_broadcast_ss(Ap + (k + 1) * MR);
        b0 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 1) * NR), b0);
        b1 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 1) * NR + 8), b1);
        x = _mm256_broadcast_ss(Ap + (k + 2) * MR);
        c0 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 2) * NR), c0);
        c1 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 2) * NR + 8), c1);
        x = _mm256_broadcast_ss(Ap + (k + 3) * MR);
        d0 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 3) * NR), d0);
        d1 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + (k + 3) * NR + 8), d1);
    }
    for (; k < kc; ++k) {
        const __m256 x = _mm256_broadcast_ss(Ap + k * MR);
        a0 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + k * NR), a0);
        a1 = _mm256_fmadd_ps(x, _mm256_load_ps(Bp + k * NR + 8), a1);
    }
    const __m256 s0 = _mm256_add_ps(_mm256_add_ps(a0, b0), _mm256_add_ps(c0, d0));
    const __m256 s1 = _mm256_add_ps(_mm256_add_ps(a1, b1), _mm256_add_ps(c1, d1));
    if (nr == NR) {
        _mm256_storeu_ps(C, _mm256_add_ps(_mm256_loadu_ps(C), s0));
        _mm256_storeu_ps(C + 8, _mm256_add_ps(_mm256_loadu_ps(C + 8), s1));
    } else {
        alignas(32) float t[NR];
        _mm256_store_ps(t, s0);
        _mm256_store_ps(t + 8, s1);
        for (int q = 0; q < nr; ++q) C[q] += t[q];
    }
}
#define TI_HAVE_M1_KERNEL 1

#elif defined(TI_GEMM_NEON)
TI_ALWAYS_INLINE void ukernel(int kc, const float* TI_RESTRICT Ap, const float* TI_RESTRICT Bp,
                              float* TI_RESTRICT C, int ldc, int mr, int nr) {
    float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0), c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0);
    float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0), c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0);
    float32x4_t c40 = vdupq_n_f32(0), c41 = vdupq_n_f32(0), c50 = vdupq_n_f32(0), c51 = vdupq_n_f32(0);
    float32x4_t c60 = vdupq_n_f32(0), c61 = vdupq_n_f32(0), c70 = vdupq_n_f32(0), c71 = vdupq_n_f32(0);
    for (int k = 0; k < kc; ++k) {
        const float32x4_t b0 = vld1q_f32(Bp), b1 = vld1q_f32(Bp + 4);
        const float32x4_t a0 = vld1q_f32(Ap), a1 = vld1q_f32(Ap + 4);
        c00 = vfmaq_laneq_f32(c00, b0, a0, 0); c01 = vfmaq_laneq_f32(c01, b1, a0, 0);
        c10 = vfmaq_laneq_f32(c10, b0, a0, 1); c11 = vfmaq_laneq_f32(c11, b1, a0, 1);
        c20 = vfmaq_laneq_f32(c20, b0, a0, 2); c21 = vfmaq_laneq_f32(c21, b1, a0, 2);
        c30 = vfmaq_laneq_f32(c30, b0, a0, 3); c31 = vfmaq_laneq_f32(c31, b1, a0, 3);
        c40 = vfmaq_laneq_f32(c40, b0, a1, 0); c41 = vfmaq_laneq_f32(c41, b1, a1, 0);
        c50 = vfmaq_laneq_f32(c50, b0, a1, 1); c51 = vfmaq_laneq_f32(c51, b1, a1, 1);
        c60 = vfmaq_laneq_f32(c60, b0, a1, 2); c61 = vfmaq_laneq_f32(c61, b1, a1, 2);
        c70 = vfmaq_laneq_f32(c70, b0, a1, 3); c71 = vfmaq_laneq_f32(c71, b1, a1, 3);
        Ap += MR;
        Bp += NR;
    }
    alignas(64) float t[MR * NR];
    vst1q_f32(t + 0, c00);  vst1q_f32(t + 4, c01);  vst1q_f32(t + 8, c10);  vst1q_f32(t + 12, c11);
    vst1q_f32(t + 16, c20); vst1q_f32(t + 20, c21); vst1q_f32(t + 24, c30); vst1q_f32(t + 28, c31);
    vst1q_f32(t + 32, c40); vst1q_f32(t + 36, c41); vst1q_f32(t + 40, c50); vst1q_f32(t + 44, c51);
    vst1q_f32(t + 48, c60); vst1q_f32(t + 52, c61); vst1q_f32(t + 56, c70); vst1q_f32(t + 60, c71);
    if (mr == MR && nr == NR) {
        for (int r = 0; r < MR; ++r) {
            float* c = C + static_cast<size_t>(r) * ldc;
            vst1q_f32(c, vaddq_f32(vld1q_f32(c), vld1q_f32(t + r * NR)));
            vst1q_f32(c + 4, vaddq_f32(vld1q_f32(c + 4), vld1q_f32(t + r * NR + 4)));
        }
    } else {
        for (int r = 0; r < mr; ++r)
            for (int q = 0; q < nr; ++q) C[static_cast<size_t>(r) * ldc + q] += t[r * NR + q];
    }
}

inline float dot(const float* a, const float* b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    int k = 0;
    for (; k + 8 <= n; k += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k), vld1q_f32(b + k));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    }
    float s = vaddvq_f32(vaddq_f32(s0, s1));
    for (; k < n; ++k) s += a[k] * b[k];
    return s;
}

inline void axpy(float alpha, const float* x, float* y, int n) {
    int k = 0;
    for (; k + 4 <= n; k += 4) vst1q_f32(y + k, vfmaq_n_f32(vld1q_f32(y + k), vld1q_f32(x + k), alpha));
    for (; k < n; ++k) y[k] += alpha * x[k];
}

#else  // portable fallback: plain C++ that compilers can still vectorise
inline void ukernel(int kc, const float* Ap, const float* Bp, float* C, int ldc, int mr, int nr) {
    float t[MR][NR] = {};
    for (int k = 0; k < kc; ++k) {
        for (int r = 0; r < MR; ++r)
            for (int q = 0; q < NR; ++q) t[r][q] += Ap[r] * Bp[q];
        Ap += MR;
        Bp += NR;
    }
    for (int r = 0; r < mr; ++r)
        for (int q = 0; q < nr; ++q) C[static_cast<size_t>(r) * ldc + q] += t[r][q];
}
inline float dot(const float* a, const float* b, int n) {
    float s = 0;
    for (int k = 0; k < n; ++k) s += a[k] * b[k];
    return s;
}
inline void axpy(float alpha, const float* x, float* y, int n) {
    for (int k = 0; k < n; ++k) y[k] += alpha * x[k];
}
#endif

#if defined(TI_HAVE_AVX2)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

inline float dot(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 16 <= n; k += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k + 8), _mm256_loadu_ps(b + k + 8), s1);
    }
    for (; k + 8 <= n; k += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), s0);
    float s = hsum256(_mm256_add_ps(s0, s1));
    for (; k < n; ++k) s += a[k] * b[k];
    return s;
}

inline void axpy(float alpha, const float* x, float* y, int n) {  // y += alpha * x
    const __m256 va = _mm256_set1_ps(alpha);
    int k = 0;
    for (; k + 8 <= n; k += 8) _mm256_storeu_ps(y + k, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + k), _mm256_loadu_ps(y + k)));
    for (; k < n; ++k) y[k] += alpha * x[k];
}
#endif

// Pack an (mc x kc) block of A into MR-tall panels: out[p][k][r], zero padded.
void pack_a(const float* A, int lda, int mc, int kc, float* out) {
    for (int ir = 0; ir < mc; ir += MR) {
        const int mr = std::min(MR, mc - ir);
        for (int r = 0; r < MR; ++r) {
            float* o = out + r;
            if (r < mr) {
                const float* a = A + static_cast<size_t>(ir + r) * lda;
                for (int k = 0; k < kc; ++k) o[static_cast<size_t>(k) * MR] = a[k];
            } else {
                for (int k = 0; k < kc; ++k) o[static_cast<size_t>(k) * MR] = 0.0f;
            }
        }
        out += static_cast<size_t>(kc) * MR;
    }
}

template <typename Get>
PackedB pack_b_impl(int K, int N, Get get) {
    PackedB p;
    p.K = K;
    p.N = N;
    p.Npad = round_up(std::max(N, 1), NR);
    p.data.assign(static_cast<size_t>(K) * p.Npad, 0.0f);
    float* out = p.data.data();
    for (int pc = 0; pc < K; pc += KC) {
        const int kc = std::min(KC, K - pc);
        for (int j0 = 0; j0 < p.Npad; j0 += NR) {
            for (int k = 0; k < kc; ++k) {
                for (int q = 0; q < NR; ++q) {
                    const int j = j0 + q;
                    *out++ = (j < N) ? get(pc + k, j) : 0.0f;
                }
            }
        }
    }
    return p;
}

}  // namespace

int gemm_mr() { return MR; }
int gemm_nr() { return NR; }
int gemm_kc() { return KC; }
int gemm_mc() { return MC; }

PackedB pack_b_kn(const float* B, int K, int N, int ldb) {
    return pack_b_impl(K, N, [=](int k, int j) { return B[static_cast<size_t>(k) * ldb + j]; });
}

PackedB pack_b_nk(const float* W, int K, int N, int ldw) {
    return pack_b_impl(K, N, [=](int k, int j) { return W[static_cast<size_t>(j) * ldw + k]; });
}

void gemm_packed(int M, const float* A, int lda, const PackedB& B, float* C, int ldc, const float* bias,
                 bool accumulate, bool relu) {
    const int K = B.K, N = B.N;
    if (M <= 0 || N <= 0) return;
    const int n_panels = B.Npad / NR;
    const int m_blocks = ceil_div(M, MC);
    const int nt = detail::use_threads() ? num_threads() : 1;

    // Panels per task: enough tasks (~4 per thread) for load balance even when
    // M is tiny (batch-1 linear layers, decoding) by splitting along N.
    int ppt = n_panels;
    if (nt > 1) {
        const int want_chunks = std::max(1, ceil_div(4 * nt, m_blocks));
        ppt = std::max(1, ceil_div(n_panels, want_chunks));
    }
    const int j_chunks = ceil_div(n_panels, ppt);
    const int tasks = m_blocks * j_chunks;

    auto run_task = [&](int t) {
        thread_local avec<float> abuf;
        if (abuf.size() < static_cast<size_t>(MC) * KC) abuf.resize(static_cast<size_t>(MC) * KC);
        const int ib = t / j_chunks, jb = t % j_chunks;
        const int i0 = ib * MC, mc = std::min(MC, M - i0);
        const int p0 = jb * ppt, p1 = std::min(n_panels, p0 + ppt);
        const int jbeg = p0 * NR, jend = std::min(N, p1 * NR);
        if (jbeg >= jend) return;

        for (int i = i0; i < i0 + mc; ++i) {
            float* c = C + static_cast<size_t>(i) * ldc;
            if (!accumulate) {
                if (bias) std::memcpy(c + jbeg, bias + jbeg, sizeof(float) * (jend - jbeg));
                else std::memset(c + jbeg, 0, sizeof(float) * (jend - jbeg));
            } else if (bias) {
                for (int j = jbeg; j < jend; ++j) c[j] += bias[j];
            }
        }
        for (int pc = 0; pc < K; pc += KC) {
            const int kc = std::min(KC, K - pc);
            pack_a(A + static_cast<size_t>(i0) * lda + pc, lda, mc, kc, abuf.data());
            const float* Bblock = B.data.data() + static_cast<size_t>(pc) * B.Npad;
            for (int p = p0; p < p1; ++p) {
                const int j = p * NR;
                const int nr = std::min(NR, N - j);
                const float* Bp = Bblock + static_cast<size_t>(p) * kc * NR;
                for (int ir = 0; ir < mc; ir += MR) {
                    const int mr = std::min(MR, mc - ir);
#if defined(TI_HAVE_M1_KERNEL)
                    if (mr == 1) {
                        ukernel_m1(kc, abuf.data() + static_cast<size_t>(ir) * kc, Bp,
                                   C + static_cast<size_t>(i0 + ir) * ldc + j, nr);
                        continue;
                    }
#endif
                    ukernel(kc, abuf.data() + static_cast<size_t>(ir) * kc, Bp,
                            C + static_cast<size_t>(i0 + ir) * ldc + j, ldc, mr, nr);
                }
            }
        }
        if (relu) {  // fused epilogue: the tile was just written, so it is still in L1/L2
            for (int i = i0; i < i0 + mc; ++i) {
                float* c = C + static_cast<size_t>(i) * ldc;
                for (int j = jbeg; j < jend; ++j) c[j] = c[j] > 0.0f ? c[j] : 0.0f;
            }
        }
    };

    if (nt > 1 && tasks > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
#endif
        for (int t = 0; t < tasks; ++t) run_task(t);
    } else {
        for (int t = 0; t < tasks; ++t) run_task(t);
    }
}

// Operands that change every call (attention). Very small M (decoding one
// token) uses dot/axpy directly: packing would cost as much as the math.
void matmul_nk(Backend be, int M, int N, int K, const float* A, int lda, const float* W, int ldw, float* C,
               int ldc, const float* bias, bool accumulate) {
    switch (be) {
        case Backend::Naive: return gemm_naive_nk(M, N, K, A, lda, W, ldw, C, ldc, bias, accumulate);
        case Backend::Tiled: return gemm_tiled_nk(M, N, K, A, lda, W, ldw, C, ldc, bias, accumulate);
        case Backend::Simd: break;
    }
    if (M <= 2) {
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                float s = dot(A + static_cast<size_t>(i) * lda, W + static_cast<size_t>(j) * ldw, K);
                if (bias) s += bias[j];
                float& c = C[static_cast<size_t>(i) * ldc + j];
                c = accumulate ? c + s : s;
            }
        return;
    }
    PackedB p = pack_b_nk(W, K, N, ldw);
    gemm_packed(M, A, lda, p, C, ldc, bias, accumulate);
}

void matmul_kn(Backend be, int M, int N, int K, const float* A, int lda, const float* B, int ldb, float* C,
               int ldc, bool accumulate) {
    switch (be) {
        case Backend::Naive: return gemm_naive_kn(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
        case Backend::Tiled: return gemm_tiled_kn(M, N, K, A, lda, B, ldb, C, ldc, accumulate);
        case Backend::Simd: break;
    }
    if (M <= 2) {
        for (int i = 0; i < M; ++i) {
            float* c = C + static_cast<size_t>(i) * ldc;
            if (!accumulate) std::memset(c, 0, sizeof(float) * N);
            const float* a = A + static_cast<size_t>(i) * lda;
            for (int k = 0; k < K; ++k) axpy(a[k], B + static_cast<size_t>(k) * ldb, c, N);
        }
        return;
    }
    PackedB p = pack_b_kn(B, K, N, ldb);
    gemm_packed(M, A, lda, p, C, ldc, nullptr, accumulate);
}

}  // namespace ti
