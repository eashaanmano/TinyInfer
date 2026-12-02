// ops.cpp: softmax, layernorm, GELU, conv helpers, Linear and attention.
#include "tinyinfer/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "internal.h"
#include "simd_math.h"

namespace ti {

using detail::use_threads;

// ---------------------------------------------------------------------------
// elementwise
// ---------------------------------------------------------------------------
void relu_inplace(float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) x[i] = x[i] > 0.0f ? x[i] : 0.0f;
}

void add_inplace(float* y, const float* x, int64_t n) {
    for (int64_t i = 0; i < n; ++i) y[i] += x[i];
}

namespace {
constexpr float kGeluC = 0.7978845608028654f;  // sqrt(2/pi)
constexpr float kGeluA = 0.044715f;

TI_NOVEC_FN void gelu_scalar(float* x, int64_t n) {
    TI_NOVEC_LOOP
    for (int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(kGeluC * (v + kGeluA * v * v * v)));
    }
}
}  // namespace

void gelu_tanh_inplace(float* x, int64_t n) {
    if (backend() != Backend::Simd) return gelu_scalar(x, n);
    int64_t i = 0;
#if defined(TI_MATH_AVX2)
    const __m256 c = _mm256_set1_ps(kGeluC), a = _mm256_set1_ps(kGeluA), one = _mm256_set1_ps(1.0f),
                 two = _mm256_set1_ps(2.0f), half = _mm256_set1_ps(0.5f);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 u = _mm256_mul_ps(c, _mm256_fmadd_ps(_mm256_mul_ps(a, v), _mm256_mul_ps(v, v), v));
        // tanh(u) = 1 - 2 / (exp(2u) + 1)
        const __m256 e = detail::exp_ps(_mm256_mul_ps(two, u));
        const __m256 th = _mm256_sub_ps(one, _mm256_div_ps(two, _mm256_add_ps(e, one)));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(half, v), _mm256_add_ps(one, th)));
    }
#elif defined(TI_MATH_NEON)
    const float32x4_t c = vdupq_n_f32(kGeluC), a = vdupq_n_f32(kGeluA), one = vdupq_n_f32(1.0f),
                      two = vdupq_n_f32(2.0f), half = vdupq_n_f32(0.5f);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        const float32x4_t u = vmulq_f32(c, vfmaq_f32(v, vmulq_f32(a, v), vmulq_f32(v, v)));
        const float32x4_t e = detail::exp_ps(vmulq_f32(two, u));
        const float32x4_t th = vsubq_f32(one, vdivq_f32(two, vaddq_f32(e, one)));
        vst1q_f32(x + i, vmulq_f32(vmulq_f32(half, v), vaddq_f32(one, th)));
    }
#endif
    if (i < n) gelu_scalar(x + i, n - i);
}

// ---------------------------------------------------------------------------
// softmax
// ---------------------------------------------------------------------------
namespace {

TI_NOVEC_FN void softmax_row_scalar(float* x, int n, float scale) {
    float m = -INFINITY;
    TI_NOVEC_LOOP
    for (int i = 0; i < n; ++i) m = std::max(m, x[i] * scale);
    float s = 0.0f;
    TI_NOVEC_LOOP
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] * scale - m);
        s += x[i];
    }
    const float inv = 1.0f / s;
    TI_NOVEC_LOOP
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// softmax(scale * x) in place; scale folds the 1/sqrt(d) of attention in.
void softmax_row(float* x, int n, float scale) {
    if (backend() != Backend::Simd) return softmax_row_scalar(x, n, scale);
    int i = 0;
    float m = -INFINITY, s = 0.0f;
#if defined(TI_MATH_AVX2)
    const __m256 vs = _mm256_set1_ps(scale);
    __m256 vm = _mm256_set1_ps(-INFINITY);
    for (; i + 8 <= n; i += 8) vm = _mm256_max_ps(vm, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    alignas(32) float t[8];
    _mm256_store_ps(t, vm);
    for (float v : t) m = std::max(m, v);
    for (; i < n; ++i) m = std::max(m, x[i] * scale);
    const __m256 vmax = _mm256_set1_ps(m);
    __m256 vsum = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 e = detail::exp_ps(_mm256_fmsub_ps(_mm256_loadu_ps(x + i), vs, vmax));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    _mm256_store_ps(t, vsum);
    for (float v : t) s += v;
    for (; i < n; ++i) {
        x[i] = std::exp(x[i] * scale - m);
        s += x[i];
    }
    const __m256 vinv = _mm256_set1_ps(1.0f / s);
    i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv));
    for (; i < n; ++i) x[i] *= 1.0f / s;
#elif defined(TI_MATH_NEON)
    const float32x4_t vs = vdupq_n_f32(scale);
    float32x4_t vm = vdupq_n_f32(-INFINITY);
    for (; i + 4 <= n; i += 4) vm = vmaxq_f32(vm, vmulq_f32(vld1q_f32(x + i), vs));
    m = vmaxvq_f32(vm);
    for (; i < n; ++i) m = std::max(m, x[i] * scale);
    const float32x4_t vmax = vdupq_n_f32(m);
    float32x4_t vsum = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t e = detail::exp_ps(vsubq_f32(vmulq_f32(vld1q_f32(x + i), vs), vmax));
        vst1q_f32(x + i, e);
        vsum = vaddq_f32(vsum, e);
    }
    s = vaddvq_f32(vsum);
    for (; i < n; ++i) {
        x[i] = std::exp(x[i] * scale - m);
        s += x[i];
    }
    const float32x4_t vinv = vdupq_n_f32(1.0f / s);
    i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vinv));
    for (; i < n; ++i) x[i] *= 1.0f / s;
#else
    softmax_row_scalar(x, n, scale);
    (void)i; (void)m; (void)s;
#endif
}

}  // namespace

void softmax_rows(float* x, int rows, int cols, int ld) {
    if (use_threads() && backend() == Backend::Simd && rows >= 4 * num_threads()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads())
#endif
        for (int r = 0; r < rows; ++r) softmax_row(x + static_cast<size_t>(r) * ld, cols, 1.0f);
    } else {
        for (int r = 0; r < rows; ++r) softmax_row(x + static_cast<size_t>(r) * ld, cols, 1.0f);
    }
}

// ---------------------------------------------------------------------------
// layernorm (two-pass: mean, then variance of the centred values, which is
// more accurate than E[x^2] - E[x]^2 in FP32)
// ---------------------------------------------------------------------------
namespace {

TI_NOVEC_FN void layernorm_row_scalar(const float* x, float* y, int n, const float* g, const float* b, float eps) {
    float mean = 0.0f;
    TI_NOVEC_LOOP
    for (int i = 0; i < n; ++i) mean += x[i];
    mean /= static_cast<float>(n);
    float var = 0.0f;
    TI_NOVEC_LOOP
    for (int i = 0; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    const float rstd = 1.0f / std::sqrt(var / static_cast<float>(n) + eps);
    TI_NOVEC_LOOP
    for (int i = 0; i < n; ++i) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
}

void layernorm_row(const float* x, float* y, int n, const float* g, const float* b, float eps) {
    if (backend() != Backend::Simd) return layernorm_row_scalar(x, y, n, g, b, eps);
#if defined(TI_MATH_AVX2)
    int i = 0;
    __m256 vs = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) vs = _mm256_add_ps(vs, _mm256_loadu_ps(x + i));
    alignas(32) float t[8];
    _mm256_store_ps(t, vs);
    float sum = 0.0f;
    for (float v : t) sum += v;
    for (; i < n; ++i) sum += x[i];
    const float mean = sum / static_cast<float>(n);
    const __m256 vmean = _mm256_set1_ps(mean);
    __m256 vv = _mm256_setzero_ps();
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(x + i), vmean);
        vv = _mm256_fmadd_ps(d, d, vv);
    }
    _mm256_store_ps(t, vv);
    float var = 0.0f;
    for (float v : t) var += v;
    for (; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    const float rstd = 1.0f / std::sqrt(var / static_cast<float>(n) + eps);
    const __m256 vr = _mm256_set1_ps(rstd);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 xn = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmean), vr);
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(xn, _mm256_loadu_ps(g + i), _mm256_loadu_ps(b + i)));
    }
    for (; i < n; ++i) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
#elif defined(TI_MATH_NEON)
    int i = 0;
    float32x4_t vs = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) vs = vaddq_f32(vs, vld1q_f32(x + i));
    float sum = vaddvq_f32(vs);
    for (; i < n; ++i) sum += x[i];
    const float mean = sum / static_cast<float>(n);
    const float32x4_t vmean = vdupq_n_f32(mean);
    float32x4_t vv = vdupq_n_f32(0.0f);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(x + i), vmean);
        vv = vfmaq_f32(vv, d, d);
    }
    float var = vaddvq_f32(vv);
    for (; i < n; ++i) var += (x[i] - mean) * (x[i] - mean);
    const float rstd = 1.0f / std::sqrt(var / static_cast<float>(n) + eps);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t xn = vmulq_n_f32(vsubq_f32(vld1q_f32(x + i), vmean), rstd);
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(b + i), xn, vld1q_f32(g + i)));
    }
    for (; i < n; ++i) y[i] = (x[i] - mean) * rstd * g[i] + b[i];
#else
    layernorm_row_scalar(x, y, n, g, b, eps);
#endif
}

}  // namespace

void layernorm_rows(const float* x, float* y, int rows, int cols, const float* gamma, const float* beta,
                    float eps) {
    if (use_threads() && backend() == Backend::Simd && rows >= 4 * num_threads()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads())
#endif
        for (int r = 0; r < rows; ++r)
            layernorm_row(x + static_cast<size_t>(r) * cols, y + static_cast<size_t>(r) * cols, cols, gamma, beta, eps);
    } else {
        for (int r = 0; r < rows; ++r)
            layernorm_row(x + static_cast<size_t>(r) * cols, y + static_cast<size_t>(r) * cols, cols, gamma, beta, eps);
    }
}

// ---------------------------------------------------------------------------
// convolution helpers
// ---------------------------------------------------------------------------
void im2col(const float* in, int C, int H, int W, int kh, int kw, int sh, int sw, int ph, int pw, float* col) {
    const int Ho = conv_out_dim(H, kh, sh, ph), Wo = conv_out_dim(W, kw, sw, pw);
    const int Kc = C * kh * kw;
    // Output pixels whose whole kernel window is inside the image horizontally
    // take a branch-free copy; only the border columns pay for bounds checks.
    const int ox_lo = std::min(Wo, std::max(0, (pw + sw - 1) / sw));
    const int lim = W + pw - kw;  // last interior window start is ox*sw - pw <= W - kw
    const int ox_hi = lim < 0 ? ox_lo : std::max(ox_lo, std::min(Wo, lim / sw + 1));
    auto do_row = [&](int oy) {
        float* rows = col + static_cast<size_t>(oy) * Wo * Kc;  // this output row's Wo patches (L1-sized)
        for (int c = 0; c < C; ++c) {
            const float* plane = in + static_cast<size_t>(c) * H * W;
            for (int ky = 0; ky < kh; ++ky) {
                const int iy = oy * sh - ph + ky;
                const int off = (c * kh + ky) * kw;
                if (iy < 0 || iy >= H) {
                    for (int ox = 0; ox < Wo; ++ox) std::fill_n(rows + static_cast<size_t>(ox) * Kc + off, kw, 0.0f);
                    continue;
                }
                const float* prow = plane + static_cast<size_t>(iy) * W;
                auto border = [&](int ox) {
                    float* dst = rows + static_cast<size_t>(ox) * Kc + off;
                    for (int kx = 0; kx < kw; ++kx) {
                        const int ix = ox * sw - pw + kx;
                        dst[kx] = (ix >= 0 && ix < W) ? prow[ix] : 0.0f;
                    }
                };
                for (int ox = 0; ox < ox_lo; ++ox) border(ox);
                if (kw == 3) {
                    for (int ox = ox_lo; ox < ox_hi; ++ox) {
                        float* dst = rows + static_cast<size_t>(ox) * Kc + off;
                        const float* s = prow + (ox * sw - pw);
                        dst[0] = s[0];
                        dst[1] = s[1];
                        dst[2] = s[2];
                    }
                } else {
                    for (int ox = ox_lo; ox < ox_hi; ++ox)
                        std::copy_n(prow + (ox * sw - pw), kw, rows + static_cast<size_t>(ox) * Kc + off);
                }
                for (int ox = ox_hi; ox < Wo; ++ox) border(ox);
            }
        }
    };
    if (use_threads() && backend() == Backend::Simd && Ho >= 2 * num_threads()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads())
#endif
        for (int oy = 0; oy < Ho; ++oy) do_row(oy);
    } else {
        for (int oy = 0; oy < Ho; ++oy) do_row(oy);
    }
}

void maxpool2d(const float* in, int C, int H, int W, int k, int s, float* out) {
    const int Ho = (H - k) / s + 1, Wo = (W - k) / s + 1;  // floor mode, no padding (PyTorch default)
    for (int c = 0; c < C; ++c) {
        const float* p = in + static_cast<size_t>(c) * H * W;
        float* o = out + static_cast<size_t>(c) * Ho * Wo;
        for (int oy = 0; oy < Ho; ++oy)
            for (int ox = 0; ox < Wo; ++ox) {
                float m = -INFINITY;
                for (int ky = 0; ky < k; ++ky)
                    for (int kx = 0; kx < k; ++kx) m = std::max(m, p[static_cast<size_t>(oy * s + ky) * W + ox * s + kx]);
                o[oy * Wo + ox] = m;
            }
    }
}

void im2col_hwc(const float* in, int C, int H, int W, int kh, int kw, int sh, int sw, int ph, int pw, float* col) {
    if (C == 1) return im2col(in, 1, H, W, kh, kw, sh, sw, ph, pw, col);  // identical layout when C == 1
    const int Ho = conv_out_dim(H, kh, sh, ph), Wo = conv_out_dim(W, kw, sw, pw);
    const int Kc = kh * kw * C;
    const size_t cbytes = sizeof(float) * static_cast<size_t>(C);
    auto do_row = [&](int oy) {
        for (int ox = 0; ox < Wo; ++ox) {
            float* dst = col + (static_cast<size_t>(oy) * Wo + ox) * Kc;
            for (int ky = 0; ky < kh; ++ky) {
                const int iy = oy * sh - ph + ky;
                for (int kx = 0; kx < kw; ++kx, dst += C) {
                    const int ix = ox * sw - pw + kx;
                    if (iy < 0 || iy >= H || ix < 0 || ix >= W) {
                        std::memset(dst, 0, cbytes);
                    } else {
                        const float* src = in + (static_cast<size_t>(iy) * W + ix) * C;
                        if (C >= 16) std::memcpy(dst, src, cbytes);
                        else for (int c = 0; c < C; ++c) dst[c] = src[c];  // avoid a libc call for a few floats
                    }
                }
            }
        }
    };
    if (use_threads() && backend() == Backend::Simd && Ho >= 2 * num_threads()) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(num_threads())
#endif
        for (int oy = 0; oy < Ho; ++oy) do_row(oy);
    } else {
        for (int oy = 0; oy < Ho; ++oy) do_row(oy);
    }
}

void maxpool2d_hwc(const float* in, int C, int H, int W, int k, int s, float* out) {
    const int Ho = (H - k) / s + 1, Wo = (W - k) / s + 1;
    for (int oy = 0; oy < Ho; ++oy)
        for (int ox = 0; ox < Wo; ++ox) {
            float* o = out + (static_cast<size_t>(oy) * Wo + ox) * C;
            const float* first = in + (static_cast<size_t>(oy * s) * W + ox * s) * C;
            std::memcpy(o, first, sizeof(float) * C);
            for (int ky = 0; ky < k; ++ky)
                for (int kx = 0; kx < k; ++kx) {
                    const float* p = in + (static_cast<size_t>(oy * s + ky) * W + ox * s + kx) * C;
                    for (int c = 0; c < C; ++c) o[c] = std::max(o[c], p[c]);  // contiguous: vectorises
                }
        }
}

void transpose(const float* in, int rows, int cols, float* out, bool relu) {
    constexpr int B = 32;  // cache-blocked so both sides are touched in L1-sized tiles
    for (int i0 = 0; i0 < rows; i0 += B)
        for (int j0 = 0; j0 < cols; j0 += B) {
            const int i1 = std::min(rows, i0 + B), j1 = std::min(cols, j0 + B);
            if (relu) {
                for (int j = j0; j < j1; ++j)
                    for (int i = i0; i < i1; ++i)
                        out[static_cast<size_t>(j) * rows + i] = std::max(0.0f, in[static_cast<size_t>(i) * cols + j]);
            } else {
                for (int j = j0; j < j1; ++j)
                    for (int i = i0; i < i1; ++i) out[static_cast<size_t>(j) * rows + i] = in[static_cast<size_t>(i) * cols + j];
            }
        }
}

// ---------------------------------------------------------------------------
// Linear
// ---------------------------------------------------------------------------
void Linear::prepare(Backend backend, bool int8) {
    be = backend;
    use_int8 = int8;
    if (int8) {
        qpacked = quantize_pack_b_nk(w.data(), in, out, in);
        avec<float>().swap(w);  // free the FP32 copy: memory numbers stay honest
    } else if (backend == Backend::Simd) {
        packed = pack_b_nk(w.data(), in, out, in);
        avec<float>().swap(w);
    }
}

void Linear::forward(const float* x, int M, float* y, bool relu) const {
    const float* b = bias.empty() ? nullptr : bias.data();
    if (use_int8) return qgemm(M, x, in, qpacked, y, out, b, relu);
    switch (be) {
        case Backend::Naive: gemm_naive_nk(M, out, in, x, in, w.data(), in, y, out, b, false); break;
        case Backend::Tiled: gemm_tiled_nk(M, out, in, x, in, w.data(), in, y, out, b, false); break;
        case Backend::Simd: return gemm_packed(M, x, in, packed, y, out, b, false, relu);
    }
    if (relu) relu_inplace(y, static_cast<int64_t>(M) * out);
}

size_t Linear::weight_bytes() const {
    return w.size() * sizeof(float) + bias.size() * sizeof(float) + packed.bytes() + qpacked.bytes();
}

// ---------------------------------------------------------------------------
// attention
// ---------------------------------------------------------------------------
void causal_attention(const float* q, int ldq, const float* kcache, const float* vcache, int max_ctx, int T,
                      int start, int H, int hd, float* out, int ldo) {
    const Backend be = backend();
    const int Tk = start + T;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    auto one_head = [&](int h) {
        thread_local avec<float> scores;
        scores.resize(static_cast<size_t>(T) * Tk);
        const float* K = kcache + static_cast<size_t>(h) * max_ctx * hd;
        const float* V = vcache + static_cast<size_t>(h) * max_ctx * hd;
        // S = Q_h K_h^T : [T, Tk]. Q_h is read in place through its row stride.
        matmul_nk(be, T, Tk, hd, q + static_cast<size_t>(h) * hd, ldq, K, hd, scores.data(), Tk);
        for (int t = 0; t < T; ++t) {
            float* row = scores.data() + static_cast<size_t>(t) * Tk;
            const int valid = start + t + 1;  // causal: keys 0..start+t
            if (be == Backend::Simd) softmax_row(row, valid, scale);
            else softmax_row_scalar(row, valid, scale);
            std::fill(row + valid, row + Tk, 0.0f);
        }
        // O_h = P V_h : [T, hd], written straight into this head's columns.
        matmul_kn(be, T, hd, Tk, scores.data(), Tk, V, hd, out + static_cast<size_t>(h) * hd, ldo);
    };

    if (use_threads() && be == Backend::Simd && H > 1) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads())
#endif
        for (int h = 0; h < H; ++h) one_head(h);
    } else {
        for (int h = 0; h < H; ++h) one_head(h);
    }
}

}  // namespace ti
