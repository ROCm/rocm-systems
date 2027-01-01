/*
Copyright (c) 2023 Advanced Micro Devices, Inc. All rights reserved.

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

#ifndef ARCHINFO_H_
#define ARCHINFO_H_

#include <stdint.h>
#include <string.h>
#include <initializer_list>

#include "nccl_device/rccl_arch.h"

/*
#include <hip/hip_runtime_api.h>
#include <hip/hip_runtime.h>
*/

void GcnArchNameFormat(char* gcnArchName, char* out);
void convertGcnArchToGcnArchName(const char* gcnArch, const char** gcnArchName);
int GetGcnArchName(int deviceId, char* out);
// The rate wall_clock64() ticks at on deviceId, in kHz (hipDeviceAttributeWallClockRate), or 0 if the runtime
// reports none. Every host conversion of device timestamps to nanoseconds should take its rate from here, so that
// the progress counters and the profiler agree on what a tick is.
int GetDeviceWallClockRateInKhz(int deviceId);
bool IsArchMatch(char const* arch, char const* target);

/* Host Code: gfx117x, like gfx1151, is an APU deployed one GPU per node; it has no host
 * policies of its own yet and takes gfx1151's. */
inline bool rcclIsGfx1151Gfx117x(char const* arch) {
  return IsArchMatch(arch, "gfx1151") || IsArchMatch(arch, "gfx117");
}

/* Host Code: the arches device code compiles for under RCCL_IS_GFX125X(), taken from
 * RCCL_GFX125X_ARCH_NAMES beside it in rccl_arch.h. Use it wherever the host must agree
 * with a device-side RCCL_IS_GFX125X() choice. Tuning policy keys on "gfx1250" instead. */
inline bool rcclIsGfx125x(char const* arch) {
  for (char const* name : {RCCL_GFX125X_ARCH_NAMES}) {
    if (IsArchMatch(arch, name)) return true;
  }
  return false;
}

/* Host Code: Must match NCCL_LL128_LINESIZE / NCCL_LL128_LINEELEMS in device
 * code for the same arch. */
inline int rcclLL128LineElemsFromArch(char const* arch) {
  return rcclIsGfx125x(arch) ? 128 / (int)sizeof(uint64_t) : 64 / (int)sizeof(uint64_t);
}
inline int rcclLL128DataElemsFromArch(char const* arch) {
  return rcclLL128LineElemsFromArch(arch) - 1;
}

/* Host Code: lines per thread is 8 on gfx12xx (matches NCCL upstream's 128 byte
 * non tearing line layout) and 4 on gfx9xx (64 byte lines). Total elems per
 * thread is linesPerThread * dataElemsPerLine, so gfx12xx = 8 * 15 = 120 and
 * gfx9xx = 4 * 7 = 28. Derived from rcclLL128DataElemsFromArch so the value
 * stays in sync if the line size ever changes. */
inline int rcclLL128ElemsPerThreadFromArch(char const* arch) {
  int linesPerThread = rcclIsGfx125x(arch) ? 8 : 4;
  return linesPerThread * rcclLL128DataElemsFromArch(arch);
}

/* Host Code: Must match NCCL_LL128_SHMEM_ELEMS_PER_THREAD in device code for the same arch. */
inline int rcclLL128ShmemElemsPerThreadFromArch(char const* arch) {
  return rcclIsGfx125x(arch) ? 32 : 8;
}

/* Host Code: Must match the rccl_float8 / rccl_bfloat8 typedef selection in rccl_float8.h
 * for HIP 6.3 and newer. Device code takes the OCP types only on the arches below. gfx942
 * takes the FNUZ types, and every other arch falls back to the software implementation,
 * which is FNUZ as well. Below HIP 6.3 every arch takes that fallback, whose
 * rcclFp8ToFloat ignores this answer. */
inline bool rcclFp8DeviceIsFnuz(char const* arch) {
  return !(IsArchMatch(arch, "gfx950") || IsArchMatch(arch, "gfx117") || IsArchMatch(arch, "gfx1200") ||
           IsArchMatch(arch, "gfx1201") || rcclIsGfx125x(arch));
}

#endif // ARCHINFO_H
