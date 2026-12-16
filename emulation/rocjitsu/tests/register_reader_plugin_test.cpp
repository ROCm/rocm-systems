// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/plugins/plugin_exports.h"

namespace {

class RegisterReaderPlugin final : public rocjitsu::ExecutionPlugin {
public:
  explicit RegisterReaderPlugin(const char *) : ExecutionPlugin("register-reader") {}

  void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &,
                                        rocjitsu::amdgpu::Wavefront &wave) override {
    const rocjitsu::amdgpu::RegisterAccess registers(wave);
    static_cast<void>(registers.read_sgpr(wave.sgpr_alloc().base));
    static_cast<void>(registers.read_vgpr(wave.vgpr_alloc().base, 0));
  }
};

} // namespace

ROCJITSU_DEFINE_PLUGIN(RegisterReaderPlugin, "register-reader", "{}")
