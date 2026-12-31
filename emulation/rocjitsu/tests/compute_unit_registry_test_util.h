// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_unit_registry_test_util.h
/// @brief Compute unit creation through both factories, for tests whose image links a
/// fixture ISA registry.

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit_isa.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/diagnostic.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>

namespace rocjitsu::test {

/// A model's CU class, completed with the configured architecture's ISA.
class ModelComputeUnit : public amdgpu::ExecComputeUnit<simdojo::ExecMode::FUNCTIONAL> {
public:
  using amdgpu::ExecComputeUnit<simdojo::ExecMode::FUNCTIONAL>::ExecComputeUnit;
};

inline amdgpu::ComputeUnitCore::Config
config_for(IsaFamily arch, rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID) {
  amdgpu::ComputeUnitCore::Config config{};
  config.arch = arch;
  config.target = target;
  config.num_wf_slots = 2;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  return config;
}

class ComputeUnitRegistryFixture : public ::testing::Test {
protected:
  void SetUp() override { l2.set_backing_memory(&memory); }

  /// Create a model CU and a built-in CU, expect both outcomes to match, and return the
  /// model CU's diagnostic, which is empty on success.
  std::string create(const amdgpu::ComputeUnitCore::Config &config, bool expect_created) {
    util::StringDiagnostic model;
    std::unique_ptr<ModelComputeUnit> model_cu = amdgpu::create_compute_unit<ModelComputeUnit>(
        "model_cu", config, &memory, &l2, model.emitter());
    EXPECT_EQ(model_cu != nullptr, expect_created);
    util::StringDiagnostic core;
    std::unique_ptr<amdgpu::ComputeUnitCore> core_cu = amdgpu::ComputeUnitCore::create(
        "core_cu", config, &memory, &l2, simdojo::ExecMode::FUNCTIONAL, core.emitter());
    EXPECT_EQ(core_cu != nullptr, expect_created);
    EXPECT_EQ(model.message(), core.message());
    return model.message();
  }

  amdgpu::GpuMemory memory{"registry_memory"};
  amdgpu::L2Cache l2{"registry_l2"};
};

} // namespace rocjitsu::test
