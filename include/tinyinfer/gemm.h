// gemm.h: FP32 matrix multiplication at every rung of the optimisation ladder.
//
// Two operand layouts appear in inference:
//   "NK" : C[M,N] = A[M,K] * W^T, with W stored [N,K]. This is PyTorch's
//          nn.Linear layout, a conv weight reshaped to [Cout, Cin*kh*kw], and
//          Q*K^T in attention.
//   "KN" : C[M,N] = A[M,K] * B,   with B stored [K,N]. This is P*V in attention.
//
// The fast path (BLIS-style) packs B once into NR-wide column panels and packs
// A on the fly into MR-tall row panels, then runs an MR x NR register-tile
// micro-kernel. Weights are packed once at model load time.
#pragma once

#include "tinyinfer/runtime.h"
#include "tinyinfer/tensor.h"

namespace ti {

// Micro-kernel tile shape for the compiled ISA (see gemm_simd.cpp).
int gemm_mr();
int gemm_nr();
int gemm_kc();
int gemm_mc();

struct PackedB {
    int K = 0;     // logical rows of B (reduction dim)
    int N = 0;     // logical cols of B
    int Npad = 0;  // N rounded up to a multiple of NR
    avec<float> data;
    bool empty() const { return data.empty(); }
    size_t bytes() const { return data.size() * sizeof(float); }
};

PackedB pack_b_kn(const float* B, int K, int N, int ldb);  // B is [K,N]
PackedB pack_b_nk(const float* W, int K, int N, int ldw);  // W is [N,K]

// C[M,N] (+)= A[M,K] * B + bias[N].  If accumulate is false C is overwritten.
// relu applies max(0, .) in the epilogue while the tile is still in cache.
void gemm_packed(int M, const float* A, int lda, const PackedB& B, float* C, int ldc,
                 const float* bias, bool accumulate, bool relu = false);

// Reference rungs (single-threaded, scalar).
void gemm_naive_nk(int M, int N, int K, const float* A, int lda, const float* W, int ldw,
                   float* C, int ldc, const float* bias, bool accumulate);
void gemm_naive_kn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                   float* C, int ldc, bool accumulate);
void gemm_tiled_nk(int M, int N, int K, const float* A, int lda, const float* W, int ldw,
                   float* C, int ldc, const float* bias, bool accumulate);
void gemm_tiled_kn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                   float* C, int ldc, bool accumulate);

// Backend-dispatching helpers for operands that change every call (e.g. attention).
void matmul_nk(Backend be, int M, int N, int K, const float* A, int lda, const float* W, int ldw,
               float* C, int ldc, const float* bias = nullptr, bool accumulate = false);
void matmul_kn(Backend be, int M, int N, int K, const float* A, int lda, const float* B, int ldb,
               float* C, int ldc, bool accumulate = false);

}  // namespace ti
