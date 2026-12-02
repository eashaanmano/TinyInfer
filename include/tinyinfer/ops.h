// ops.h: the non-GEMM operators. Every op has a scalar path (used by the
// Naive/Tiled backends) and a SIMD path (used by the Simd backend).
#pragma once

#include <cstdint>

#include "tinyinfer/gemm.h"
#include "tinyinfer/qgemm.h"
#include "tinyinfer/runtime.h"
#include "tinyinfer/tensor.h"

namespace ti {

// ---- elementwise -----------------------------------------------------------
void relu_inplace(float* x, int64_t n);
void gelu_tanh_inplace(float* x, int64_t n);  // GPT-2 style tanh approximation
void add_inplace(float* y, const float* x, int64_t n);

// ---- row-wise ---------------------------------------------------------------
// Numerically stable softmax over each of `rows` rows of length `cols`.
void softmax_rows(float* x, int rows, int cols, int ld);
// y = (x - mean) / sqrt(var + eps) * gamma + beta, per row.
void layernorm_rows(const float* x, float* y, int rows, int cols, const float* gamma,
                    const float* beta, float eps);

// ---- convolution helpers ----------------------------------------------------
// im2col for one CHW image into a row-per-output-pixel matrix:
//   col[(oy*Wo + ox), (c*kh + ky)*kw + kx]
// so conv2d becomes C[Ho*Wo, Cout] = col * W^T with W reshaped [Cout, C*kh*kw].
void im2col(const float* in, int C, int H, int W, int kh, int kw, int sh, int sw, int ph, int pw,
            float* col);
inline int conv_out_dim(int in, int k, int s, int p) { return (in + 2 * p - k) / s + 1; }

void maxpool2d(const float* in, int C, int H, int W, int k, int s, float* out);

// Channels-last (HWC) variants used by the model runner. In HWC the C channels
// of a pixel are contiguous, so im2col copies whole channel vectors and pooling
// vectorises across channels; the GEMM output [Ho*Wo, Cout] is already HWC, so
// no transpose is needed between layers.
//   col[(oy*Wo + ox), (ky*kw + kx)*C + c]   (weights reordered to [Cout, kh, kw, C] at load)
void im2col_hwc(const float* in, int C, int H, int W, int kh, int kw, int sh, int sw, int ph, int pw, float* col);
void maxpool2d_hwc(const float* in, int C, int H, int W, int k, int s, float* out);
// out[c, i] = in[i, c]  (optionally max(0, .) on the way: conv + ReLU fusion)
void transpose(const float* in, int rows, int cols, float* out, bool relu = false);

// ---- linear layer -----------------------------------------------------------
// Holds a weight in whichever forms the chosen backend needs. The raw [N,K]
// copy is dropped after packing when only the packed form is used, so memory
// numbers reflect what the backend actually needs.
struct Linear {
    int in = 0, out = 0;
    avec<float> w;     // [out, in]   (Naive / Tiled)
    avec<float> bias;  // [out] or empty
    PackedB packed;    // FP32 SIMD
    QPackedB qpacked;  // INT8
    bool use_int8 = false;
    Backend be = Backend::Simd;

    void prepare(Backend backend, bool int8);
    // y[M, out] = x[M, in] * W^T + b   (then max(0, .) if relu: fused epilogue)
    void forward(const float* x, int M, float* y, bool relu = false) const;
    size_t weight_bytes() const;
};

// ---- attention --------------------------------------------------------------
// Causal multi-head attention for `T` new query rows at absolute positions
// [start, start+T), against a KV cache holding positions [0, start+T).
//   q      : [T, ldq] with head h at columns h*hd .. h*hd+hd-1
//   kcache : [H, max_ctx, hd]   vcache : [H, max_ctx, hd]
//   out    : [T, ldo] (same head layout as q)
void causal_attention(const float* q, int ldq, const float* kcache, const float* vcache, int max_ctx,
                      int T, int start, int H, int hd, float* out, int ldo);

}  // namespace ti
