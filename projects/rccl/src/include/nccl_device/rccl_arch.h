/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Guard gfx125x device code with `#if RCCL_IS_GFX125X()`, never with the
 * individual __gfx125*__ macros. It is function-like so that using it without
 * this header is a preprocessor error rather than a silent 0. Host code that
 * must agree with it uses rcclIsGfx125x() from archinfo.h.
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

#endif // _NCCL_DEVICE_RCCL_ARCH_H_
