// internal.h: helpers shared by the kernel translation units (not installed).
#pragma once

#include "tinyinfer/runtime.h"

#ifdef _OPENMP
#include <omp.h>
#endif

// The Naive/Tiled rungs must stay scalar, otherwise -O3 auto-vectorisation
// would quietly hand them SIMD and blur the ablation.
#if defined(__clang__)
#define TI_NOVEC_FN
#define TI_NOVEC_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#elif defined(__GNUC__)
#define TI_NOVEC_FN __attribute__((optimize("no-tree-vectorize", "no-tree-slp-vectorize")))
#define TI_NOVEC_LOOP
#else
#define TI_NOVEC_FN
#define TI_NOVEC_LOOP
#endif

#if defined(_MSC_VER)
#define TI_RESTRICT __restrict
#define TI_ALWAYS_INLINE __forceinline
#else
#define TI_RESTRICT __restrict__
#define TI_ALWAYS_INLINE inline __attribute__((always_inline))
#endif

namespace ti::detail {

// True when it is worth opening an OpenMP parallel region here: more than one
// thread requested and we are not already inside a parallel region (nested
// regions would oversubscribe the cores).
inline bool use_threads() {
#ifdef _OPENMP
    return num_threads() > 1 && !omp_in_parallel();
#else
    return false;
#endif
}

inline int round_up(int x, int m) { return (x + m - 1) / m * m; }
inline int ceil_div(int x, int m) { return (x + m - 1) / m; }

}  // namespace ti::detail
