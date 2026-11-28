// gemm_ref.cpp: the first two rungs of the ladder, kept scalar on purpose.
//   naive : the textbook triple loop.
//   tiled : cache blocking (MB x NB x KB) plus a 4x4 register tile, which cuts
//           loads per FMA from 2 to 0.5 and keeps the working set in L1/L2.
#include <algorithm>

#include "internal.h"
#include "tinyinfer/gemm.h"

namespace ti {

namespace {
constexpr int MB = 64, NB = 64, KB = 256;

TI_NOVEC_FN void init_c(int M, int N, float* C, int ldc, const float* bias, bool accumulate) {
    if (accumulate && !bias) return;
    for (int i = 0; i < M; ++i) {
        float* c = C + static_cast<size_t>(i) * ldc;
        TI_NOVEC_LOOP
        for (int j = 0; j < N; ++j) {
            float b = bias ? bias[j] : 0.0f;
            c[j] = accumulate ? c[j] + b : b;
        }
    }
}
}  // namespace

TI_NOVEC_FN void gemm_naive_nk(int M, int N, int K, const float* A, int lda, const float* W, int ldw,
                               float* C, int ldc, const float* bias, bool accumulate) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            const float* a = A + static_cast<size_t>(i) * lda;
            const float* w = W + static_cast<size_t>(j) * ldw;
            TI_NOVEC_LOOP
            for (int k = 0; k < K; ++k) s += a[k] * w[k];
            if (bias) s += bias[j];
            float& c = C[static_cast<size_t>(i) * ldc + j];
            c = accumulate ? c + s : s;
        }
    }
}

TI_NOVEC_FN void gemm_naive_kn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                               float* C, int ldc, bool accumulate) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            const float* a = A + static_cast<size_t>(i) * lda;
            TI_NOVEC_LOOP
            for (int k = 0; k < K; ++k) s += a[k] * B[static_cast<size_t>(k) * ldb + j];
            float& c = C[static_cast<size_t>(i) * ldc + j];
            c = accumulate ? c + s : s;
        }
    }
}

TI_NOVEC_FN void gemm_tiled_nk(int M, int N, int K, const float* A, int lda, const float* W, int ldw,
                               float* C, int ldc, const float* bias, bool accumulate) {
    init_c(M, N, C, ldc, bias, accumulate);
    for (int i0 = 0; i0 < M; i0 += MB) {
        const int i1 = std::min(M, i0 + MB);
        for (int j0 = 0; j0 < N; j0 += NB) {
            const int j1 = std::min(N, j0 + NB);
            for (int k0 = 0; k0 < K; k0 += KB) {
                const int k1 = std::min(K, k0 + KB);
                for (int i = i0; i < i1; i += 4) {
                    const int mr = std::min(4, i1 - i);
                    for (int j = j0; j < j1; j += 4) {
                        const int nr = std::min(4, j1 - j);
                        if (mr == 4 && nr == 4) {
                            float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
                            float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
                            const float* a0 = A + static_cast<size_t>(i) * lda;
                            const float* a1 = a0 + lda;
                            const float* a2 = a1 + lda;
                            const float* a3 = a2 + lda;
                            const float* w0 = W + static_cast<size_t>(j) * ldw;
                            const float* w1 = w0 + ldw;
                            const float* w2 = w1 + ldw;
                            const float* w3 = w2 + ldw;
                            TI_NOVEC_LOOP
                            for (int k = k0; k < k1; ++k) {
                                const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                                const float y0 = w0[k], y1 = w1[k], y2 = w2[k], y3 = w3[k];
                                c00 += x0 * y0; c01 += x0 * y1; c02 += x0 * y2; c03 += x0 * y3;
                                c10 += x1 * y0; c11 += x1 * y1; c12 += x1 * y2; c13 += x1 * y3;
                                c20 += x2 * y0; c21 += x2 * y1; c22 += x2 * y2; c23 += x2 * y3;
                                c30 += x3 * y0; c31 += x3 * y1; c32 += x3 * y2; c33 += x3 * y3;
                            }
                            float* c = C + static_cast<size_t>(i) * ldc + j;
                            c[0] += c00; c[1] += c01; c[2] += c02; c[3] += c03; c += ldc;
                            c[0] += c10; c[1] += c11; c[2] += c12; c[3] += c13; c += ldc;
                            c[0] += c20; c[1] += c21; c[2] += c22; c[3] += c23; c += ldc;
                            c[0] += c30; c[1] += c31; c[2] += c32; c[3] += c33;
                        } else {
                            for (int r = 0; r < mr; ++r)
                                for (int q = 0; q < nr; ++q) {
                                    const float* a = A + static_cast<size_t>(i + r) * lda;
                                    const float* w = W + static_cast<size_t>(j + q) * ldw;
                                    float s = 0.0f;
                                    TI_NOVEC_LOOP
                                    for (int k = k0; k < k1; ++k) s += a[k] * w[k];
                                    C[static_cast<size_t>(i + r) * ldc + j + q] += s;
                                }
                        }
                    }
                }
            }
        }
    }
}

TI_NOVEC_FN void gemm_tiled_kn(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
                               float* C, int ldc, bool accumulate) {
    init_c(M, N, C, ldc, nullptr, accumulate);
    for (int i0 = 0; i0 < M; i0 += MB) {
        const int i1 = std::min(M, i0 + MB);
        for (int j0 = 0; j0 < N; j0 += NB) {
            const int j1 = std::min(N, j0 + NB);
            for (int k0 = 0; k0 < K; k0 += KB) {
                const int k1 = std::min(K, k0 + KB);
                for (int i = i0; i < i1; i += 4) {
                    const int mr = std::min(4, i1 - i);
                    for (int j = j0; j < j1; j += 4) {
                        const int nr = std::min(4, j1 - j);
                        if (mr == 4 && nr == 4) {
                            float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
                            float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
                            const float* a0 = A + static_cast<size_t>(i) * lda;
                            const float* a1 = a0 + lda;
                            const float* a2 = a1 + lda;
                            const float* a3 = a2 + lda;
                            TI_NOVEC_LOOP
                            for (int k = k0; k < k1; ++k) {
                                const float* b = B + static_cast<size_t>(k) * ldb + j;
                                const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
                                const float y0 = b[0], y1 = b[1], y2 = b[2], y3 = b[3];
                                c00 += x0 * y0; c01 += x0 * y1; c02 += x0 * y2; c03 += x0 * y3;
                                c10 += x1 * y0; c11 += x1 * y1; c12 += x1 * y2; c13 += x1 * y3;
                                c20 += x2 * y0; c21 += x2 * y1; c22 += x2 * y2; c23 += x2 * y3;
                                c30 += x3 * y0; c31 += x3 * y1; c32 += x3 * y2; c33 += x3 * y3;
                            }
                            float* c = C + static_cast<size_t>(i) * ldc + j;
                            c[0] += c00; c[1] += c01; c[2] += c02; c[3] += c03; c += ldc;
                            c[0] += c10; c[1] += c11; c[2] += c12; c[3] += c13; c += ldc;
                            c[0] += c20; c[1] += c21; c[2] += c22; c[3] += c23; c += ldc;
                            c[0] += c30; c[1] += c31; c[2] += c32; c[3] += c33;
                        } else {
                            for (int r = 0; r < mr; ++r)
                                for (int q = 0; q < nr; ++q) {
                                    const float* a = A + static_cast<size_t>(i + r) * lda;
                                    float s = 0.0f;
                                    TI_NOVEC_LOOP
                                    for (int k = k0; k < k1; ++k) s += a[k] * B[static_cast<size_t>(k) * ldb + j + q];
                                    C[static_cast<size_t>(i + r) * ldc + j + q] += s;
                                }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace ti
