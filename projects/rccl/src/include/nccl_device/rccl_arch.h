/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * Device-arch family predicates. Guard gfx125x code with `#if IS_GFX125X`
 * (or `!IS_GFX125X`), never with the individual __gfx125*__ macros:
 * maint/check-gfx125x-guards.py rejects those anywhere else in RCCL.
 *
 * Include this header directly in every file that uses IS_GFX125X. An
 * undefined identifier in #if evaluates to 0, so a missing include would
 * silently drop the gfx125x path; the check enforces the include as well.
 *
 * src/device/generate.py reads the macro list below and expands it into the
 * guards it writes, because cmake/DeviceLinker.cmake picks each kernel's
 * targets by matching __gfx*__ tokens in those guards.
 ************************************************************************/

#ifndef _NCCL_DEVICE_RCCL_ARCH_H_
#define _NCCL_DEVICE_RCCL_ARCH_H_

#if defined(__gfx1250__) || defined(__gfx1250_strict__) || defined(__gfx1251__)
#define IS_GFX125X 1
#else
#define IS_GFX125X 0
#endif

#endif // _NCCL_DEVICE_RCCL_ARCH_H_
