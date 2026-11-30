// qgemm.h: INT8 quantised GEMM.
//
// Scheme (same family as ONNX Runtime / FBGEMM dynamic quantisation):
//   * Weights: symmetric INT8, one scale per output channel (row of W[N,K]),
//     computed once at load time:  s_w[n] = max_k |W[n,k]| / 127.
//   * Activations: symmetric INT8, one scale per row (token / pixel), computed
//     at run time:                 s_a[m] = max_k |A[m,k]| / 127.
//   * Accumulation in INT32, then  C[m,n] = acc * s_a[m] * s_w[n] + bias[n].
//
// AVX2 kernel: int8 values are widened to int16 and multiplied pairwise with
// vpmaddwd (or vpdpwssd with AVX-VNNI). This avoids the int16 saturation bug of
// the u8*s8 vpmaddubsw trick at the cost of some peak throughput.
#pragma once

#include <cstdint>
#include <vector>

#include "tinyinfer/tensor.h"

namespace ti {

struct QPackedB {
    int K = 0, N = 0;
    int Kpad = 0;  // K rounded up to even (pairs)
    int Npad = 0;  // N rounded up to NR
    avec<int8_t> data;        // panels: [N/NR][K/2][NR][2]
    std::vector<float> scale; // per output channel, size N
    bool empty() const { return data.empty(); }
    size_t bytes() const { return data.size() + scale.size() * sizeof(float); }
};

QPackedB quantize_pack_b_nk(const float* W, int K, int N, int ldw);

// C[M,N] = dequant( quant(A)[M,K] * Wq^T ) + bias (then max(0, .) if relu).  Overwrites C.
void qgemm(int M, const float* A, int lda, const QPackedB& B, float* C, int ldc, const float* bias,
           bool relu = false);

// Helpers exposed for tests: symmetric per-row quantisation.
float quantize_row_symmetric(const float* x, int n, int8_t* q);

}  // namespace ti
