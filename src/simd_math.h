// simd_math.h: vectorised exp, the one transcendental the hot ops need
// (softmax, GELU via tanh). Cephes-style range reduction:
//   exp(x) = 2^n * exp(r),  n = round(x / ln2),  r = x - n*ln2 in [-ln2/2, ln2/2]
// with a degree-5 polynomial for exp(r). Max relative error ~2e-7 on [-88, 88].
#pragma once

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define TI_MATH_AVX2 1
#else
#include "neon_compat.h"
#if defined(TI_HAS_NEON)
#define TI_MATH_NEON 1
#endif
#endif

namespace ti::detail {

constexpr float kExpHi = 88.3762626647949f;
constexpr float kExpLo = -88.3762626647949f;
constexpr float kLog2e = 1.44269504088896341f;
constexpr float kLn2Hi = 0.693359375f;
constexpr float kLn2Lo = -2.12194440e-4f;
constexpr float kP0 = 1.9875691500E-4f, kP1 = 1.3981999507E-3f, kP2 = 8.3334519073E-3f;
constexpr float kP3 = 4.1665795894E-2f, kP4 = 1.6666665459E-1f, kP5 = 5.0000001201E-1f;

#if defined(TI_MATH_AVX2)
inline __m256 exp_ps(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(kExpLo)), _mm256_set1_ps(kExpHi));
    __m256 fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(kLog2e), _mm256_set1_ps(0.5f)));
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(kLn2Hi), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(kLn2Lo), x);
    __m256 y = _mm256_set1_ps(kP0);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kP1));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kP2));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kP3));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kP4));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(kP5));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i n = _mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(n, 23)));
}
#elif defined(TI_MATH_NEON)
inline float32x4_t exp_ps(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(kExpLo)), vdupq_n_f32(kExpHi));
    float32x4_t fx = vrndmq_f32(vfmaq_f32(vdupq_n_f32(0.5f), x, vdupq_n_f32(kLog2e)));
    x = vfmsq_f32(x, fx, vdupq_n_f32(kLn2Hi));
    x = vfmsq_f32(x, fx, vdupq_n_f32(kLn2Lo));
    float32x4_t y = vdupq_n_f32(kP0);
    y = vfmaq_f32(vdupq_n_f32(kP1), y, x);
    y = vfmaq_f32(vdupq_n_f32(kP2), y, x);
    y = vfmaq_f32(vdupq_n_f32(kP3), y, x);
    y = vfmaq_f32(vdupq_n_f32(kP4), y, x);
    y = vfmaq_f32(vdupq_n_f32(kP5), y, x);
    y = vfmaq_f32(vaddq_f32(x, vdupq_n_f32(1.0f)), y, vmulq_f32(x, x));
    int32x4_t n = vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127));
    return vmulq_f32(y, vreinterpretq_f32_s32(vshlq_n_s32(n, 23)));
}
#endif

}  // namespace ti::detail
