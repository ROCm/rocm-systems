/*
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier: MIT
*/

#include "inc/amd_hsa_codeobj_debug_event.h"

namespace rocr {
namespace amd {
namespace hsa {
namespace loader {

// EXPERIMENTAL: found through dynsym; no shared state or legacy r_debug interaction.
extern "C"
#if defined(__clang__)
    __attribute__((noinline, optnone, visibility("default")))
#elif defined(__GNUC__)
    __attribute__((noinline, noclone, visibility("default")))
#else
    __declspec(noinline)
#endif
    void
    _amdgpu_codeobj_debug_event(const amd_codeobj_debug_event_t* event) {
#if defined(__linux__)
  __asm__ __volatile__("" : : "r"(event) : "memory");
#else
  (void)event;
#endif
}

}  // namespace loader
}  // namespace hsa
}  // namespace amd
}  // namespace rocr
