/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * RCCL_IS_GFX125X() is for capability, not policy. Device code uses it where
 * gfx1250, gfx1250-strict and gfx1251 need the same hardware behavior
 * (instructions, LL128 line size, LDS). Performance choices such as the
 * unroll-32 pin and host tuning stay keyed on the arch name, because they were
 * measured on gfx1250 only.
 *
 * Guard gfx125x device code with `#if RCCL_IS_GFX125X()`, never with the
 * individual __gfx125*__ macros. It is function-like so that using it without
 * this header is a preprocessor error rather than a silent 0.
 *
 * RCCL_GFX125X_ARCH_NAMES is the same list as gcnArchName prefixes, for host
 * code that must agree with the device (rcclIsGfx125x() in archinfo.h). Change
 * both together; test/test_check_gfx125x_guards.py checks that they match.
 *
 * src/device/generate.py parses the #if line below, so keep it on one line.
 ************************************************************************/

#ifndef _NCCL_DEVICE_RCCL_ARCH_H_
#define _NCCL_DEVICE_RCCL_ARCH_H_

#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx1251__)
#define RCCL_IS_GFX125X() 1
#else
#define RCCL_IS_GFX125X() 0
#endif

// "gfx1250" also prefix-matches gfx1250-strict.
#define RCCL_GFX125X_ARCH_NAMES "gfx1250", "gfx1251"

#endif // _NCCL_DEVICE_RCCL_ARCH_H_
