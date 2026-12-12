#ifndef _NCCL_DEVICE_RCCL_PTR_H_
#define _NCCL_DEVICE_RCCL_PTR_H_

/*
Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

#include <cstdint>

// Defines a series of global address space pointers.  Casting to these
// pointers in hot code paths should improve performance since global
// aperture vector instrutions like global_store_dwordx4 can be used.
// These are cheaper than flat loads and stores.
// Verify the intended effect by inspecting assembly.  If you see
// flat in the name of the emitted instruction, something is wrong.
using u64_gptr = __attribute__((address_space(1))) uint64_t*;
using u32_gptr = __attribute__((address_space(1))) uint32_t*;
using u16_gptr = __attribute__((address_space(1))) uint16_t*;
using u8_gptr = __attribute__((address_space(1))) uint8_t*;

#ifdef __HIP_DEVICE_COMPILE__
#if (defined(__gfx942__) || defined(__gfx950__) || (defined(__gfx1250__) || defined(__gfx1250_strict__))) && \
  __has_builtin(__builtin_amdgcn_global_load_b128) && __has_builtin(__builtin_amdgcn_global_store_b128) && \
  !defined(DWORDX4_INTRINSICS_FORCE_OFF)
#define RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS 1
// #pragma message "RCCL DWORDX4 Builtins Enabled on GFX942/GFX950/GFX1250"
#else
#define RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS 0
// #pragma message "RCCL DWORDX4 Builtins Disabled"
#endif
#else
#define RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS 0
#endif

// Values of comm.cheapPostSendFenceOff. Code that reads it as a bool takes the full fence for any non-zero value.
#define RCCL_POST_SEND_FENCE_CHEAP 0
#define RCCL_POST_SEND_FENCE_FULL 1
// gfx950 auto: the kernel decides per block, see rcclUseCheapPostSendFence().
#define RCCL_POST_SEND_FENCE_GPU_SENDS 2

// skip_fence for Simple post-send.
// RCCL_POST_SEND_FENCE_CHEAP without the builtins: only an unregistered
// collective (registeredOrP2p == false) may use the cheap fence.
// RCCL_POST_SEND_FENCE_GPU_SENDS: needs the builtins, an unregistered
// collective (registeredOrSendRecv == false) and gpuSends: no proxy or copy
// engine serves a send connection of the communicator or any connection of
// the block (RCCL_DEV_FLAG_GPU_SENDS and ncclBlockConnsGpuProduced()).
__host__ __device__ constexpr bool rcclUseCheapPostSendFence(bool haveBuiltins, int cheapOff, bool registeredOrP2p,
                                                             bool registeredOrSendRecv, bool gpuSends) {
  if (cheapOff == RCCL_POST_SEND_FENCE_CHEAP) return haveBuiltins || !registeredOrP2p;
  if (cheapOff == RCCL_POST_SEND_FENCE_GPU_SENDS) return haveBuiltins && gpuSends && !registeredOrSendRecv;
  return false;
}
#define RCCL_USE_CHEAP_POST_SEND_FENCE(cheapOff, registeredOrP2p, registeredOrSendRecv, gpuSends) \
  rcclUseCheapPostSendFence(RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS, (cheapOff), (registeredOrP2p),     \
                            (registeredOrSendRecv), (gpuSends))

// Point-to-point has no collective work. Registered IPC/NVLS (regUsed) and
// network (netRegUsed) buffers are cacheable, so both keep the full fence
// when the builtins are absent. prims_simple.h passes ncclDevWorkColl*.
template <typename CollWork>
__host__ __device__ inline bool rcclSimplePostSendRegisteredOrP2p(const CollWork* collWork) {
  return collWork == nullptr || collWork->regUsed || collWork->netRegUsed;
}

// ncclSend/ncclRecv (p2p) and registered buffers keep the full fence under
// RCCL_POST_SEND_FENCE_GPU_SENDS. A collective primitive built without
// collWork cannot be in a registered mode.
template <typename CollWork>
__host__ __device__ constexpr bool rcclSimplePostSendRegisteredOrSendRecv(bool p2p, const CollWork* collWork) {
  return p2p || (collWork != nullptr && (collWork->regUsed || collWork->netRegUsed));
}

#ifdef __HIP_DEVICE_COMPILE__
#if (defined(__gfx1250__) || defined(__gfx1250_strict__)) && \
  __has_builtin(__builtin_amdgcn_cooperative_atomic_load_8x16B) && \
  __has_builtin(__builtin_amdgcn_cooperative_atomic_store_8x16B) && \
  !defined(COOPERATIVE_ATOMIC_INTRINSICS_FORCE_OFF)
#define RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS 1
// #pragma message "RCCL Cooperative Atomic Builtins Enabled on GFX1250"
#else
#define RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS 0
// #pragma message "RCCL Cooperative Atomic Builtins Disabled"
#endif
#else
#define RCCL_HAVE_COOPERATIVE_ATOMIC_BUILTINS 0
#endif

typedef __attribute__((__vector_size__(4 * sizeof(unsigned int)))) unsigned int v4u;
typedef __attribute__((address_space(1))) v4u* v4u_gptr;

typedef __attribute__((__vector_size__(4 * sizeof(int)))) int v4i;
typedef __attribute__((address_space(1))) v4i* v4i_gptr;

// "" means system scope, "agent" means device.  Adding this here because I don't think it's obvious otherwise that
// "" means system scope.
#define RCCL_SYSTEM_SYNCSCOPE ""

// System-scope 128-bit load/store for the device-API headers. Prefer the av builtins: upstream LLVM (e.g.
// Triton) lacks the AMD-only global_{load,store}_b128 intrinsics. Both lower to the same instructions.
#ifdef __HIP_DEVICE_COMPILE__
#if (defined(__gfx942__) || defined(__gfx950__) || (defined(__gfx1250__) || defined(__gfx1250_strict__))) && \
  __has_builtin(__builtin_amdgcn_av_load_b128) && __has_builtin(__builtin_amdgcn_av_store_b128) && \
  !defined(DWORDX4_INTRINSICS_FORCE_OFF)
#define RCCL_HAVE_AV_B128_BUILTINS 1
#else
#define RCCL_HAVE_AV_B128_BUILTINS 0
#endif
#else
#define RCCL_HAVE_AV_B128_BUILTINS 0
#endif

#define RCCL_HAVE_SYS_B128 (RCCL_HAVE_AV_B128_BUILTINS || RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS)
#if RCCL_HAVE_AV_B128_BUILTINS
#define RCCL_STORE_B128_SYS(ptr, vec) __builtin_amdgcn_av_store_b128((v4u_gptr)(ptr), (vec), __MEMORY_SCOPE_SYSTEM)
#define RCCL_LOAD_B128_SYS(ptr) __builtin_amdgcn_av_load_b128((v4u_gptr)(ptr), __MEMORY_SCOPE_SYSTEM)
#elif RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS
#define RCCL_STORE_B128_SYS(ptr, vec) __builtin_amdgcn_global_store_b128((v4u_gptr)(ptr), (vec), RCCL_SYSTEM_SYNCSCOPE)
#define RCCL_LOAD_B128_SYS(ptr) __builtin_amdgcn_global_load_b128((v4u_gptr)(ptr), RCCL_SYSTEM_SYNCSCOPE)
#endif

// Observed on gfx1250: sibling DPX P2P into a cacheable comm FIFO is not
// coherent under plain/nontemporal load or store. Default hipMalloc and
// cuMem/VMM hung; uncached (hipDeviceMallocUncached) did not. System-scope
// b128 load *and* store both observe the peer. Restricted to gfx1250, the
// only arch measured. Following up with HIP/compilers.
#if RCCL_HAVE_GLOBAL_DWORDX4_BUILTINS && (defined(__gfx1250__) || defined(__gfx1250_strict__))
#define RCCL_LL_FIFO_SYS_SCOPE 1
#else
#define RCCL_LL_FIFO_SYS_SCOPE 0
#endif
// Deprecated alias for RCCL_LL_FIFO_SYS_SCOPE; kept for source-level backward
// compatibility with out-of-tree users of this installed header.
#define RCCL_LL_FIFO_SYS_SCOPE_LOAD RCCL_LL_FIFO_SYS_SCOPE

#endif // _NCCL_DEVICE_RCCL_PTR_H_
