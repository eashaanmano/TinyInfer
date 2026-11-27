// neon_compat.h: pick up NEON intrinsics on AArch64, or SIMDe's portable
// implementation of them (scripts/test_neon_emulated.sh) so the NEON kernels
// can be unit-tested on an x86 machine.
#pragma once

#if defined(TI_SIMDE_NEON)
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <simde/arm/neon.h>
#define TI_HAS_NEON 1
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define TI_HAS_NEON 1
#endif
