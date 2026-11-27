#include "tinyinfer/runtime.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

#include "tinyinfer/tensor.h"
#if !defined(__AVX2__)
#include "neon_compat.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

namespace ti {

namespace {
Backend g_backend = Backend::Simd;
int g_threads = 1;
}  // namespace

std::string shape_str(const std::vector<int64_t>& shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ", ";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

const char* backend_name(Backend b) {
    switch (b) {
        case Backend::Naive: return "naive";
        case Backend::Tiled: return "tiled";
        case Backend::Simd: return "simd";
    }
    return "?";
}

Backend parse_backend(const std::string& s) {
    if (s == "naive") return Backend::Naive;
    if (s == "tiled") return Backend::Tiled;
    if (s == "simd") return Backend::Simd;
    throw std::invalid_argument("unknown backend '" + s + "' (expected naive|tiled|simd)");
}

void set_backend(Backend b) { g_backend = b; }
Backend backend() { return g_backend; }

void set_num_threads(int n) {
#ifdef _OPENMP
    g_threads = std::max(1, n);
    omp_set_num_threads(g_threads);
#else
    (void)n;
    g_threads = 1;
#endif
}

int num_threads() { return g_threads; }

bool openmp_enabled() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

const char* simd_isa() {
#if defined(__AVX512F__) && defined(__FMA__) && !defined(TI_NO_AVX512)
    return "AVX-512F";
#elif defined(__AVX2__) && defined(__FMA__)
    return "AVX2+FMA";
#elif defined(TI_SIMDE_NEON)
    return "NEON (SIMDe emulation)";
#elif defined(TI_HAS_NEON)
    return "NEON";
#else
    return "scalar";
#endif
}

const char* int8_isa() {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && !defined(TI_NO_AVX512)
    return "AVX-512 VNNI (vpdpwssd zmm)";
#elif defined(__AVX512F__) && defined(__AVX512BW__) && !defined(TI_NO_AVX512)
    return "AVX-512BW (vpmaddwd zmm)";
#elif defined(__AVX2__) && defined(__AVXVNNI__)
    return "AVX2+AVX-VNNI (vpdpwssd)";
#elif defined(__AVX2__)
    return "AVX2 (vpmaddwd)";
#elif defined(TI_HAS_NEON)
    return "NEON (vmlal_s16)";
#else
    return "scalar";
#endif
}

int64_t current_rss_bytes() {
#if defined(__linux__)
    long pages = 0, resident = 0;
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (!f) return -1;
    if (std::fscanf(f, "%ld %ld", &pages, &resident) != 2) resident = -1;
    std::fclose(f);
    return resident < 0 ? -1 : static_cast<int64_t>(resident) * sysconf(_SC_PAGESIZE);
#elif defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
        return -1;
    return static_cast<int64_t>(info.resident_size);
#else
    return -1;
#endif
}

int64_t peak_rss_bytes() {
#if defined(__linux__)
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<int64_t>(ru.ru_maxrss) * 1024;  // KiB on Linux
#elif defined(__APPLE__)
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<int64_t>(ru.ru_maxrss);  // bytes on macOS
#else
    return -1;
#endif
}

}  // namespace ti
