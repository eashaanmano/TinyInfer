// runtime.h: backend selection, threading, ISA info, timing and memory stats.
#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace ti {

// Each backend is one rung of the optimisation ladder, so the benchmark can
// attribute speedups to individual techniques.
//   Naive : textbook loops, compiler auto-vectorisation disabled.
//   Tiled : cache blocking + 4x4 register blocking, still scalar (no SIMD).
//   Simd  : BLIS-style packed GEMM with an AVX2/NEON micro-kernel, vectorised
//           softmax/layernorm/GELU. Uses OpenMP threads when threads > 1.
enum class Backend { Naive = 0, Tiled = 1, Simd = 2 };

const char* backend_name(Backend b);
Backend parse_backend(const std::string& s);  // "naive" | "tiled" | "simd"

void set_backend(Backend b);
Backend backend();

// Threads only apply to the Simd backend (Naive/Tiled are single-threaded
// reference rungs). Without OpenMP this is always 1.
void set_num_threads(int n);
int num_threads();
bool openmp_enabled();

// Which micro-kernel was compiled in: "AVX2+FMA", "AVX2+FMA+AVX-VNNI", "NEON", "scalar".
const char* simd_isa();
const char* int8_isa();

class Timer {
public:
    Timer() : t0_(std::chrono::steady_clock::now()) {}
    void reset() { t0_ = std::chrono::steady_clock::now(); }
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
    }

private:
    std::chrono::steady_clock::time_point t0_;
};

// Resident set size in bytes (current and process peak). Linux/macOS.
int64_t current_rss_bytes();
int64_t peak_rss_bytes();

}  // namespace ti
