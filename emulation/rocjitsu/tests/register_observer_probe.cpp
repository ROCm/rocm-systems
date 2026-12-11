// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/register_access.h"

// The loader passes null, but RTLD_NOW must still resolve both observers
// used by plugins that read registers from synchronous callbacks.
extern "C" RJ_API_EXPORT void rj_probe_register_observer(rocjitsu::ThreadContext *context,
                                                         uint32_t sgpr, uint32_t vgpr) {
  // The module must also be able to emit Wavefront RTTI for this downcast.
  auto *wf = dynamic_cast<rocjitsu::amdgpu::Wavefront *>(context);
  if (!wf) {
    return;
  }
  const rocjitsu::amdgpu::RegisterAccess registers(*wf);
  static_cast<void>(registers.read_sgpr(sgpr));
  static_cast<void>(registers.read_vgpr(vgpr, /*lane=*/0));
}
