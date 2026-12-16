/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// RCCL_IS_GFX125X() for rccl-tests device code. Guard gfx125x code with
// `#if RCCL_IS_GFX125X()`, never with the individual __gfx125*__ macros.
//
// It comes from the RCCL being built against when that RCCL installs
// nccl_device/rccl_arch.h. Older RCCL installs lack the header, so the fallback
// below repeats its #if line; keep the two identical.
// projects/rccl/maint/check-gfx125x-guards.py checks that they match.

#ifndef RCCL_TESTS_ARCH_H_
#define RCCL_TESTS_ARCH_H_

#if defined(__has_include)
#if __has_include(<nccl_device/rccl_arch.h>)
#include <nccl_device/rccl_arch.h>
#endif
#endif

#ifndef RCCL_IS_GFX125X
#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx1251__)
#define RCCL_IS_GFX125X() 1
#else
#define RCCL_IS_GFX125X() 0
#endif
#endif

#endif // RCCL_TESTS_ARCH_H_
