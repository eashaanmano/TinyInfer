// qgemm.cpp: INT8 GEMM with INT32 accumulation and per-channel dequantisation.
//
// Packed layouts (k is processed in pairs so one 32-bit lane holds 2 int16s):
//   B panel (NRQ = 16 columns): for each k-pair kp, 32 bytes:
//        [b(2kp,c0) b(2kp+1,c0) b(2kp,c1) b(2kp+1,c1) ... b(2kp+1,c15)]
//   A panel (MRQ rows): for each k-pair, one int32 per row holding
//        (int16)a(r,2kp) | (int16)a(r,2kp+1) << 16
// AVX2:  vpmovsxbw widens 16 B bytes to int16, vpmaddwd (or vpdpwssd with VNNI)
//        multiplies with the broadcast A pair and adds adjacent products.
// NEON:  vld2q_s8 de-interleaves even/odd k, vmovl_s8 widens, vmlal_n_s16
//        accumulates into int32x4.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "internal.h"
#include "tinyinfer/qgemm.h"

#if defined(__AVX2__)
#include <immintrin.h>
#define TI_Q_AVX2 1
#if defined(__AVX512F__) && defined(__AVX512BW__) && !defined(TI_NO_AVX512)
#define TI_Q_AVX512 1
#endif
#else
#include "neon_compat.h"
#if defined(TI_HAS_NEON)
#define TI_Q_NEON 1
#endif
#endif

namespace ti {

namespace {
#if defined(TI_Q_AVX512)
constexpr int MRQ = 12, NRQ = 32;
#elif defined(TI_Q_AVX2)
constexpr int MRQ = 6, NRQ = 16;
#else
constexpr int MRQ = 4, NRQ = 16;
#endif
constexpr int BPK = 2 * NRQ;  // bytes of packed B per k-pair
constexpr int MCQ = 96;
static_assert(MCQ % MRQ == 0, "MCQ must be a multiple of MRQ");

using detail::ceil_div;
using detail::round_up;

inline int32_t pack_pair(int lo, int hi) {
    return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(lo))) |
                                (static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(hi))) << 16));
}

inline float absmax(const float* x, int n) {
    float m = 0.0f;
#if defined(TI_Q_AVX2)
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 vm = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= n; k += 8) vm = _mm256_max_ps(vm, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + k)));
    alignas(32) float t[8];
    _mm256_store_ps(t, vm);
    for (float v : t) m = std::max(m, v);
    for (; k < n; ++k) m = std::max(m, std::fabs(x[k]));
#else
    for (int k = 0; k < n; ++k) m = std::max(m, std::fabs(x[k]));
#endif
    return m;
}

// Quantise one row of A (length K) and scatter it into the A-panel layout.
// dst points at this row's slot: element kp lives at dst[kp * MRQ].
inline float quantize_row_to_panel(const float* x, int K, int Kp, int32_t* dst) {
    const float amax = absmax(x, K);
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    const float inv = 1.0f / scale;
    int kp = 0;
#if defined(TI_Q_AVX2)
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; 2 * kp + 16 <= K; kp += 8) {
        // 16 floats -> 16 int32 (round to nearest even) -> pairs packed as int16.
        __m256i lo = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 2 * kp), vinv));
        __m256i hi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 2 * kp + 8), vinv));
        // packs_epi32 interleaves 128-bit lanes; permute restores element order.
        __m256i p = _mm256_permute4x64_epi64(_mm256_packs_epi32(lo, hi), 0xD8);
        alignas(32) int32_t t[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(t), p);  // each int32 = (x[2i], x[2i+1]) as int16
        for (int i = 0; i < 8; ++i) dst[static_cast<size_t>(kp + i) * MRQ] = t[i];
    }
#endif
    for (; kp < Kp; ++kp) {
        const int k0 = 2 * kp, k1 = 2 * kp + 1;
        const int q0 = k0 < K ? static_cast<int>(std::nearbyint(x[k0] * inv)) : 0;
        const int q1 = k1 < K ? static_cast<int>(std::nearbyint(x[k1] * inv)) : 0;
        dst[static_cast<size_t>(kp) * MRQ] = pack_pair(std::clamp(q0, -127, 127), std::clamp(q1, -127, 127));
    }
    return scale;
}

// acc[r][c] for an MRQ x NRQ tile, written to C with dequantisation.
inline void store_tile(const int32_t* acc, int mr, int nr, const float* sa, const float* sw, const float* bias,
                       float* C, int ldc) {
    for (int r = 0; r < mr; ++r) {
        float* c = C + static_cast<size_t>(r) * ldc;
        for (int q = 0; q < nr; ++q)
            c[q] = static_cast<float>(acc[r * NRQ + q]) * sa[r] * sw[q] + (bias ? bias[q] : 0.0f);
    }
}

#if defined(TI_Q_AVX512)
TI_ALWAYS_INLINE __m512i dp512(__m512i acc, __m512i a, __m512i b) {
#if defined(__AVX512VNNI__)
    return _mm512_dpwssd_epi32(acc, a, b);
#else
    return _mm512_add_epi32(acc, _mm512_madd_epi16(a, b));
#endif
}

inline __mmask16 lane_mask(int n) {  // first n of 16 lanes
    return n >= 16 ? static_cast<__mmask16>(0xFFFF) : (n <= 0 ? static_cast<__mmask16>(0) : static_cast<__mmask16>((1u << n) - 1u));
}

// 12 x 32 tile: 24 zmm int32 accumulators.
void qkernel(int Kp, const int32_t* TI_RESTRICT Ap, const int8_t* TI_RESTRICT Bp, int mr, int nr, const float* sa,
             const float* sw, const float* bias, float* C, int ldc) {
    __m512i c0[MRQ], c1[MRQ];
#pragma GCC unroll 12
    for (int r = 0; r < MRQ; ++r) {
        c0[r] = _mm512_setzero_si512();
        c1[r] = _mm512_setzero_si512();
    }
    for (int kp = 0; kp < Kp; ++kp) {
        const __m512i b0 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(Bp)));
        const __m512i b1 = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(Bp + 32)));
#pragma GCC unroll 12
        for (int r = 0; r < MRQ; ++r) {
            const __m512i a = _mm512_set1_epi32(Ap[r]);
            c0[r] = dp512(c0[r], a, b0);
            c1[r] = dp512(c1[r], a, b1);
        }
        Ap += MRQ;
        Bp += BPK;
    }
    const __mmask16 m0 = lane_mask(nr), m1 = lane_mask(nr - 16);
    const __m512 w0 = _mm512_maskz_loadu_ps(m0, sw), w1 = _mm512_maskz_loadu_ps(m1, sw + 16);
    const __m512 z0 = bias ? _mm512_maskz_loadu_ps(m0, bias) : _mm512_setzero_ps();
    const __m512 z1 = bias ? _mm512_maskz_loadu_ps(m1, bias + 16) : _mm512_setzero_ps();
    for (int r = 0; r < mr; ++r) {
        const __m512 s = _mm512_set1_ps(sa[r]);
        float* c = C + static_cast<size_t>(r) * ldc;
        _mm512_mask_storeu_ps(c, m0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(c0[r]), _mm512_mul_ps(s, w0), z0));
        _mm512_mask_storeu_ps(c + 16, m1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(c1[r]), _mm512_mul_ps(s, w1), z1));
    }
}

void qkernel_m1(int Kp, const int32_t* TI_RESTRICT Ap, const int8_t* TI_RESTRICT Bp, int nr, float sa, const float* sw,
                const float* bias, float* C) {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i b0 = _mm512_setzero_si512(), b1 = _mm512_setzero_si512();
    int kp = 0;
    for (; kp + 2 <= Kp; kp += 2) {
        const __m512i x0 = _mm512_set1_epi32(Ap[kp * MRQ]), x1 = _mm512_set1_epi32(Ap[(kp + 1) * MRQ]);
        const int8_t* p = Bp + static_cast<size_t>(kp) * BPK;
        a0 = dp512(a0, x0, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p))));
        a1 = dp512(a1, x0, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + 32))));
        b0 = dp512(b0, x1, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + 64))));
        b1 = dp512(b1, x1, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + 96))));
    }
    for (; kp < Kp; ++kp) {
        const __m512i x0 = _mm512_set1_epi32(Ap[kp * MRQ]);
        const int8_t* p = Bp + static_cast<size_t>(kp) * BPK;
        a0 = dp512(a0, x0, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p))));
        a1 = dp512(a1, x0, _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(p + 32))));
    }
    const __mmask16 m0 = lane_mask(nr), m1 = lane_mask(nr - 16);
    const __m512 s = _mm512_set1_ps(sa);
    const __m512 z0 = bias ? _mm512_maskz_loadu_ps(m0, bias) : _mm512_setzero_ps();
    const __m512 z1 = bias ? _mm512_maskz_loadu_ps(m1, bias + 16) : _mm512_setzero_ps();
    _mm512_mask_storeu_ps(C, m0, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a0, b0)),
                                                 _mm512_mul_ps(s, _mm512_maskz_loadu_ps(m0, sw)), z0));
    _mm512_mask_storeu_ps(C + 16, m1, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a1, b1)),
                                                      _mm512_mul_ps(s, _mm512_maskz_loadu_ps(m1, sw + 16)), z1));
}
#define TI_HAVE_QM1_KERNEL 1

#elif defined(TI_Q_AVX2)
TI_ALWAYS_INLINE __m256i dpwssd(__m256i acc, __m256i a, __m256i b) {
#if defined(__AVXVNNI__)
    return _mm256_dpwssd_avx_epi32(acc, a, b);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpwssd_epi32(acc, a, b);
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(a, b));
#endif
}

void qkernel(int Kp, const int32_t* TI_RESTRICT Ap, const int8_t* TI_RESTRICT Bp, int mr, int nr, const float* sa,
             const float* sw, const float* bias, float* C, int ldc) {
    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
    __m256i c40 = _mm256_setzero_si256(), c41 = _mm256_setzero_si256();
    __m256i c50 = _mm256_setzero_si256(), c51 = _mm256_setzero_si256();
    for (int kp = 0; kp < Kp; ++kp) {
        const __m256i b0 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(Bp)));
        const __m256i b1 = _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(Bp + 16)));
        __m256i a;
        a = _mm256_set1_epi32(Ap[0]); c00 = dpwssd(c00, a, b0); c01 = dpwssd(c01, a, b1);
        a = _mm256_set1_epi32(Ap[1]); c10 = dpwssd(c10, a, b0); c11 = dpwssd(c11, a, b1);
        a = _mm256_set1_epi32(Ap[2]); c20 = dpwssd(c20, a, b0); c21 = dpwssd(c21, a, b1);
        a = _mm256_set1_epi32(Ap[3]); c30 = dpwssd(c30, a, b0); c31 = dpwssd(c31, a, b1);
        a = _mm256_set1_epi32(Ap[4]); c40 = dpwssd(c40, a, b0); c41 = dpwssd(c41, a, b1);
        a = _mm256_set1_epi32(Ap[5]); c50 = dpwssd(c50, a, b0); c51 = dpwssd(c51, a, b1);
        Ap += MRQ;
        Bp += BPK;
    }
    if (mr == MRQ && nr == NRQ) {
        const __m256 w0 = _mm256_loadu_ps(sw), w1 = _mm256_loadu_ps(sw + 8);
        const __m256 z0 = bias ? _mm256_loadu_ps(bias) : _mm256_setzero_ps();
        const __m256 z1 = bias ? _mm256_loadu_ps(bias + 8) : _mm256_setzero_ps();
#define TI_QST(r, x0, x1)                                                                          \
    {                                                                                              \
        const __m256 s = _mm256_set1_ps(sa[r]);                                                    \
        float* c = C + static_cast<size_t>(r) * ldc;                                               \
        _mm256_storeu_ps(c, _mm256_fmadd_ps(_mm256_cvtepi32_ps(x0), _mm256_mul_ps(s, w0), z0));     \
        _mm256_storeu_ps(c + 8, _mm256_fmadd_ps(_mm256_cvtepi32_ps(x1), _mm256_mul_ps(s, w1), z1)); \
    }
        TI_QST(0, c00, c01) TI_QST(1, c10, c11) TI_QST(2, c20, c21)
        TI_QST(3, c30, c31) TI_QST(4, c40, c41) TI_QST(5, c50, c51)
#undef TI_QST
    } else {
        alignas(64) int32_t t[MRQ * NRQ];
        __m256i* o = reinterpret_cast<__m256i*>(t);
        _mm256_store_si256(o + 0, c00);  _mm256_store_si256(o + 1, c01);
        _mm256_store_si256(o + 2, c10);  _mm256_store_si256(o + 3, c11);
        _mm256_store_si256(o + 4, c20);  _mm256_store_si256(o + 5, c21);
        _mm256_store_si256(o + 6, c30);  _mm256_store_si256(o + 7, c31);
        _mm256_store_si256(o + 8, c40);  _mm256_store_si256(o + 9, c41);
        _mm256_store_si256(o + 10, c50); _mm256_store_si256(o + 11, c51);
        store_tile(t, mr, nr, sa, sw, bias, C, ldc);
    }
}

// M == 1 variant (decoding / batch-1): no wasted rows, 4 independent accumulators.
void qkernel_m1(int Kp, const int32_t* TI_RESTRICT Ap, const int8_t* TI_RESTRICT Bp, int nr, float sa, const float* sw,
                const float* bias, float* C) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i b0 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
    int kp = 0;
    for (; kp + 2 <= Kp; kp += 2) {
        const __m256i x0 = _mm256_set1_epi32(Ap[kp * MRQ]), x1 = _mm256_set1_epi32(Ap[(kp + 1) * MRQ]);
        const int8_t* p = Bp + static_cast<size_t>(kp) * BPK;
        a0 = dpwssd(a0, x0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p))));
        a1 = dpwssd(a1, x0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p + 16))));
        b0 = dpwssd(b0, x1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p + 32))));
        b1 = dpwssd(b1, x1, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p + 48))));
    }
    for (; kp < Kp; ++kp) {
        const __m256i x0 = _mm256_set1_epi32(Ap[kp * MRQ]);
        const int8_t* p = Bp + static_cast<size_t>(kp) * BPK;
        a0 = dpwssd(a0, x0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p))));
        a1 = dpwssd(a1, x0, _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p + 16))));
    }
    alignas(32) int32_t t[MRQ * NRQ];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), _mm256_add_epi32(a0, b0));
    _mm256_store_si256(reinterpret_cast<__m256i*>(t + 8), _mm256_add_epi32(a1, b1));
    store_tile(t, 1, nr, &sa, sw, bias, C, 0);
}
#define TI_HAVE_QM1_KERNEL 1

#elif defined(TI_Q_NEON)
void qkernel(int Kp, const int32_t* TI_RESTRICT Ap, const int8_t* TI_RESTRICT Bp, int mr, int nr, const float* sa,
             const float* sw, const float* bias, float* C, int ldc) {
    int32x4_t acc[MRQ][4];
    for (int r = 0; r < MRQ; ++r)
        for (int g = 0; g < 4; ++g) acc[r][g] = vdupq_n_s32(0);
    for (int kp = 0; kp < Kp; ++kp) {
        const int8x16x2_t b = vld2q_s8(Bp);  // val[0]: k even, val[1]: k odd, 16 columns each
        const int16x8_t e_lo = vmovl_s8(vget_low_s8(b.val[0])), e_hi = vmovl_s8(vget_high_s8(b.val[0]));
        const int16x8_t o_lo = vmovl_s8(vget_low_s8(b.val[1])), o_hi = vmovl_s8(vget_high_s8(b.val[1]));
        for (int r = 0; r < MRQ; ++r) {
            const int32_t pr = Ap[r];
            const int16_t a0 = static_cast<int16_t>(pr & 0xFFFF);
            const int16_t a1 = static_cast<int16_t>((pr >> 16) & 0xFFFF);
            acc[r][0] = vmlal_n_s16(vmlal_n_s16(acc[r][0], vget_low_s16(e_lo), a0), vget_low_s16(o_lo), a1);
            acc[r][1] = vmlal_n_s16(vmlal_n_s16(acc[r][1], vget_high_s16(e_lo), a0), vget_high_s16(o_lo), a1);
            acc[r][2] = vmlal_n_s16(vmlal_n_s16(acc[r][2], vget_low_s16(e_hi), a0), vget_low_s16(o_hi), a1);
            acc[r][3] = vmlal_n_s16(vmlal_n_s16(acc[r][3], vget_high_s16(e_hi), a0), vget_high_s16(o_hi), a1);
        }
        Ap += MRQ;
        Bp += BPK;
    }
    alignas(64) int32_t t[MRQ * NRQ];
    for (int r = 0; r < MRQ; ++r)
        for (int g = 0; g < 4; ++g) vst1q_s32(t + r * NRQ + 4 * g, acc[r][g]);
    store_tile(t, mr, nr, sa, sw, bias, C, ldc);
}

#else
void qkernel(int Kp, const int32_t* Ap, const int8_t* Bp, int mr, int nr, const float* sa, const float* sw,
             const float* bias, float* C, int ldc) {
    int32_t t[MRQ * NRQ] = {};
    for (int kp = 0; kp < Kp; ++kp) {
        for (int r = 0; r < MRQ; ++r) {
            const int a0 = static_cast<int16_t>(Ap[r] & 0xFFFF);
            const int a1 = static_cast<int16_t>((Ap[r] >> 16) & 0xFFFF);
            for (int q = 0; q < NRQ; ++q) t[r * NRQ + q] += a0 * Bp[2 * q] + a1 * Bp[2 * q + 1];
        }
        Ap += MRQ;
        Bp += BPK;
    }
    store_tile(t, mr, nr, sa, sw, bias, C, ldc);
}
#endif

}  // namespace

float quantize_row_symmetric(const float* x, int n, int8_t* q) {
    const float amax = absmax(x, n);
    const float scale = amax > 0.0f ? amax / 127.0f : 1.0f;
    for (int i = 0; i < n; ++i) q[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::nearbyint(x[i] / scale)), -127, 127));
    return scale;
}

QPackedB quantize_pack_b_nk(const float* W, int K, int N, int ldw) {
    QPackedB p;
    p.K = K;
    p.N = N;
    p.Kpad = round_up(std::max(K, 1), 2);
    p.Npad = round_up(std::max(N, 1), NRQ);
    p.scale.assign(p.Npad, 0.0f);
    p.data.assign(static_cast<size_t>(p.Npad) * p.Kpad, 0);
    std::vector<int8_t> row(static_cast<size_t>(K));
    for (int n = 0; n < N; ++n) {
        p.scale[n] = quantize_row_symmetric(W + static_cast<size_t>(n) * ldw, K, row.data());
        const int panel = n / NRQ, c = n % NRQ;
        int8_t* base = p.data.data() + static_cast<size_t>(panel) * p.Kpad * NRQ;
        for (int k = 0; k < K; ++k) base[static_cast<size_t>(k / 2) * BPK + 2 * c + (k & 1)] = row[k];
    }
    return p;
}

void qgemm(int M, const float* A, int lda, const QPackedB& B, float* C, int ldc, const float* bias, bool relu) {
    const int K = B.K, N = B.N, Kp = B.Kpad / 2;
    if (M <= 0 || N <= 0) return;
    const int Mpad = round_up(M, MRQ);
    const int nt = detail::use_threads() ? num_threads() : 1;

    // 1) Dynamic per-row activation quantisation straight into the panel layout.
    thread_local avec<int32_t> aq;
    thread_local std::vector<float> sa;
    aq.assign(static_cast<size_t>(Mpad) * Kp, 0);
    sa.assign(Mpad, 0.0f);
    {
        int32_t* aqp = aq.data();
        float* sap = sa.data();
        auto qrow = [&](int m) {
            int32_t* dst = aqp + static_cast<size_t>(m / MRQ) * Kp * MRQ + (m % MRQ);
            sap[m] = quantize_row_to_panel(A + static_cast<size_t>(m) * lda, K, Kp, dst);
        };
        if (nt > 1 && M >= 4 * nt) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
            for (int m = 0; m < M; ++m) qrow(m);
        } else {
            for (int m = 0; m < M; ++m) qrow(m);
        }
    }

    // 2) Integer GEMM over a (row-block x column-chunk) task grid.
    const int n_panels = B.Npad / NRQ;
    const int m_blocks = ceil_div(M, MCQ);
    int ppt = n_panels;
    if (nt > 1) ppt = std::max(1, ceil_div(n_panels, std::max(1, ceil_div(4 * nt, m_blocks))));
    const int j_chunks = ceil_div(n_panels, ppt);
    const int tasks = m_blocks * j_chunks;
    const int32_t* aqp = aq.data();
    const float* sap = sa.data();

    auto run_task = [&](int t) {
        const int ib = t / j_chunks, jb = t % j_chunks;
        const int i0 = ib * MCQ, i1 = std::min(M, i0 + MCQ);
        const int p0 = jb * ppt, p1 = std::min(n_panels, p0 + ppt);
        for (int p = p0; p < p1; ++p) {
            const int j = p * NRQ;
            const int nr = std::min(NRQ, N - j);
            const int8_t* Bp = B.data.data() + static_cast<size_t>(p) * B.Kpad * NRQ;
            for (int i = i0; i < i1; i += MRQ) {
                const int mr = std::min(MRQ, i1 - i);
#if defined(TI_HAVE_QM1_KERNEL)
                if (mr == 1) {
                    qkernel_m1(Kp, aqp + static_cast<size_t>(i / MRQ) * Kp * MRQ, Bp, nr, sap[i], B.scale.data() + j,
                               bias ? bias + j : nullptr, C + static_cast<size_t>(i) * ldc + j);
                    continue;
                }
#endif
                qkernel(Kp, aqp + static_cast<size_t>(i / MRQ) * Kp * MRQ, Bp, mr, nr, sap + i, B.scale.data() + j,
                        bias ? bias + j : nullptr, C + static_cast<size_t>(i) * ldc + j, ldc);
            }
            if (relu)
                for (int i = i0; i < i1; ++i) {
                    float* c = C + static_cast<size_t>(i) * ldc + j;
                    for (int q = 0; q < nr; ++q) c[q] = c[q] > 0.0f ? c[q] : 0.0f;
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

}  // namespace ti
