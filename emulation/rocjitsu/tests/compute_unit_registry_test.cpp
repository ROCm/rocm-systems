// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_unit_registry_test.cpp
/// @brief Compute unit validation against an image whose registry links full CDNA5 and
/// model-only RDNA4, and no other architecture.

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit_isa.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "util/diagnostic.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>

namespace {
using namespace rocjitsu;
using namespace rocjitsu::amdgpu;

/// A model's CU class, completed with the configured architecture's ISA.
class ModelComputeUnit : public ExecComputeUnit<simdojo::ExecMode::FUNCTIONAL> {
public:
  using ExecComputeUnit<simdojo::ExecMode::FUNCTIONAL>::ExecComputeUnit;
};

ComputeUnitCore::Config config_for(IsaFamily arch,
                                   rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID) {
  ComputeUnitCore::Config config{};
  config.arch = arch;
  config.target = target;
  config.num_wf_slots = 2;
  config.sgprs_per_wf = 104;
  config.vgprs_per_wf = 256;
  config.lds_size_kb = 64;
  return config;
}

class ComputeUnitRegistryTest : public ::testing::Test {
protected:
  void SetUp() override { l2.set_backing_memory(&memory); }

  /// Create a model CU and a built-in CU, expect both outcomes to match, and return the
  /// model CU's diagnostic, which is empty on success.
  std::string create(const ComputeUnitCore::Config &config, bool expect_created) {
    util::StringDiagnostic model;
    std::unique_ptr<ModelComputeUnit> model_cu =
        create_compute_unit<ModelComputeUnit>("model_cu", config, &memory, &l2, model.emitter());
    EXPECT_EQ(model_cu != nullptr, expect_created);
    util::StringDiagnostic core;
    std::unique_ptr<ComputeUnitCore> core_cu = ComputeUnitCore::create(
        "core_cu", config, &memory, &l2, simdojo::ExecMode::FUNCTIONAL, core.emitter());
    EXPECT_EQ(core_cu != nullptr, expect_created);
    EXPECT_EQ(model.message(), core.message());
    return model.message();
  }

  GpuMemory memory{"registry_memory"};
  L2Cache l2{"registry_l2"};
};

TEST_F(ComputeUnitRegistryTest, AcceptsTheExecutableArchitecture) {
  EXPECT_EQ(create(config_for(IsaFamily::Cdna5), true), "");
  EXPECT_EQ(create(config_for(IsaFamily::Cdna5, ROCJITSU_CODE_TARGET_GFX1250), true), "");
}

TEST_F(ComputeUnitRegistryTest, RejectsAnArchitectureThatIsNotLinked) {
  EXPECT_THAT(create(config_for(IsaFamily::Cdna3), false),
              testing::HasSubstr("architecture is not linked into this image"));
}

TEST_F(ComputeUnitRegistryTest, RejectsADecodeOnlyConcreteTarget) {
  EXPECT_THAT(create(config_for(IsaFamily::Rdna4, ROCJITSU_CODE_TARGET_GFX1200), false),
              testing::HasSubstr("execution is not implemented for the concrete GPU target"));
}

TEST_F(ComputeUnitRegistryTest, RejectsADecodeOnlyArchitecture) {
  EXPECT_THAT(create(config_for(IsaFamily::Rdna4), false),
              testing::HasSubstr("execution is not implemented for the architecture"));
}

} // namespace
