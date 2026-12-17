// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "checkpoint_generated.h"
#include "config_test_util.h"
#include "embedded_schema.h"
#include "rj_arith/rj_arith.h"
#include "rj_array/rj_array.h"
#include "rocjitsu/config/checkpoint.h"
#include "rocjitsu/config/config_common.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/config/effective_config.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/execution_backend.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/operand.h"
#include "rocjitsu/isa/arch/amdgpu/shared/dpp_sdwa_ops.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/soc.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "scoped_temp.h"
#include "test_paths.h"
#include "util/diagnostic.h"

#include <array>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
thread_local std::optional<uint64_t> expected_copy_cpu;
thread_local unsigned observed_copies;
} // namespace

extern "C" decltype(rj_internal_array_copy_u32) __real_rj_internal_array_copy_u32;
extern "C" void __wrap_rj_internal_array_copy_u32(uint64_t cpu, uint32_t *dst, const uint32_t *src,
                                                  int count, uint32_t mask) {
  if (expected_copy_cpu) {
    EXPECT_EQ(cpu, *expected_copy_cpu);
    ++observed_copies;
  }
  __real_rj_internal_array_copy_u32(cpu, dst, src, count, mask);
}

namespace rocjitsu {
namespace {
class ArithConfigTest : public testing::Test {
protected:
  void SetUp() override {
    util::StringDiagnostic diagnostic;
    auto result =
        config::read_config_file(test::config_path("gfx1201_r9700.json"), diagnostic.emitter());
    ASSERT_TRUE(result.succeeded()) << diagnostic.message();
    base_config_ = std::move(result).value();
  }

  std::string arithmetic_config(const std::string &policy) const {
    auto json = base_config_;
    if (!policy.empty()) {
      json.insert(json.find('{') + 1, "\"arithmetic\": " + policy + ",");
    }
    return json;
  }

private:
  std::string base_config_;
};

TEST_F(ArithConfigTest, LaunchOverridesSelectEveryModeAndPreserveDiagnostics) {
  const auto source = arithmetic_config(R"({"semantics":"bit_exact_nan_fp_status","strict":true})");
  for (const auto name : {"loose", "bit_exact", "bit_exact_nan", "bit_exact_nan_fp_status"}) {
    SCOPED_TRACE(name);
    const auto mode = amdgpu::parse_arithmetic_policy(name).value().semantics;
    auto json =
        config::json_with_launch_overrides(source, {.cpu_thread_budget = 1,
                                                    .wait_checking = config::WaitChecking::Off,
                                                    .arithmetic = {{mode, false}}});
    ASSERT_TRUE(json.succeeded());
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json.value(), loaded));
    EXPECT_FALSE(
        loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->config().arithmetic.strict);
    EXPECT_EQ(
        loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->config().arithmetic.semantics,
        mode);
  }
  EXPECT_TRUE(config::json_with_launch_overrides(
                  arithmetic_config(R"({"semantics":"bogus"})"),
                  {.arithmetic = {{amdgpu::ArithmeticSemantics::BitExact, false}}})
                  .failed());
  auto typo = config::json_with_launch_overrides(
      arithmetic_config(R"({"semantics":"loose","typo":1})"),
      {.arithmetic = {{amdgpu::ArithmeticSemantics::BitExactNan, false}}});
  ASSERT_TRUE(typo.succeeded());
  config::LoadedConfig rejected;
  EXPECT_FALSE(test::load_valid_config_from_string(typo.value(), rejected));
  for (uint8_t reserved : {4, 7}) {
    EXPECT_TRUE(
        config::json_with_launch_overrides(
            source, {.arithmetic = {{static_cast<amdgpu::ArithmeticSemantics>(reserved), false}}})
            .failed());
  }
}

TEST_F(ArithConfigTest, DefaultsAndTopLevelPolicyReachExecution) {
  config::LoadedConfig defaults;
  ASSERT_TRUE(test::load_valid_config_from_string(arithmetic_config(""), defaults));
  auto *cu = defaults.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  EXPECT_EQ(cu->config().arithmetic.semantics, amdgpu::ArithmeticSemantics::Loose);
  EXPECT_EQ(cu->arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK,
            RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
  config::LoadedConfig configured;
  ASSERT_TRUE(test::load_valid_config_from_string(
      arithmetic_config(R"({"semantics":"bit_exact","strict":true})"), configured));
  cu = configured.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
  EXPECT_TRUE(cu->arithmetic_flags() & RJ_INTERNAL_ARITH_STRICT);
  EXPECT_EQ(cu->arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK,
            RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT);
}

TEST_F(ArithConfigTest, HostDispatchIsIndependentForLiveSimulations) {
  auto source = arithmetic_config(R"({"semantics":"bit_exact_nan"})");
  config::LoadedConfig automatic, baseline;
  ASSERT_TRUE(test::load_valid_config_from_string(source, automatic));
  source.insert(source.find('{') + 1, R"("host_cpu_level":"scalar",)");
  ASSERT_TRUE(test::load_valid_config_from_string(source, baseline));

  ScopedIsaExecutionBackend backend(&rdna4::execution_backend());
  const uint64_t native = rj_internal_cpu_init_flags(nullptr);
  for (auto *simulation : {&baseline, &automatic, &baseline}) {
    auto *cu = simulation->soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    const uint64_t expected = simulation == &automatic ? native : RJ_INTERNAL_CPU_BASELINE;
    EXPECT_EQ(cu->host_cpu_flags(), expected);
    EXPECT_EQ(cu->arithmetic_flags(), expected | RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN);
    cu->limit_arithmetic_cpu_level(RJ_INTERNAL_CPU_X86_64_ZEN4);
    EXPECT_EQ(cu->arithmetic_flags(),
              rj_internal_arith_limit_cpu_flags(expected, RJ_INTERNAL_CPU_X86_64_ZEN4) |
                  RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN);

    // Exercise the CU's array dispatch after another simulation has been initialized.
    auto *wave = cu->dispatch_wf(0, 0, 32, 8);
    ASSERT_NE(wave, nullptr);
    const uint32_t reg = wave->vgpr_alloc().base;
    cu->write_vgpr(reg, 3, 0x12345678);
    cu->write_vgpr(reg + 1, 3, 0xabcdef01);
    rdna4::Operand vgpr(64, rdna4::OperandType::OPR_VGPR, 0);
    StagedOperand staged(vgpr, wave->wf_size());
    staged.set_lane64(3, 0xabcdef0112345678ULL);
    amdgpu::RegisterAccess regs(*wave);
    for (const Operand *source : std::array<const Operand *, 2>{&vgpr, &staged}) {
      uint32_t lo[4]{}, hi[4]{};
      auto single = regs.read_operand(*source, 0xf);
      ASSERT_TRUE(single.has_storage());
      auto pair = regs.read_operand64(*source, 0xf);
      ASSERT_TRUE(pair.has_storage());

      expected_copy_cpu = expected;
      observed_copies = 0;
      single.copy_to(lo, 0, 4);
      EXPECT_EQ(lo[3], 0x12345678U);
      EXPECT_EQ(observed_copies, 1u);
      pair.copy_words_to(lo, hi, 0, 4);
      expected_copy_cpu.reset();
      EXPECT_EQ(observed_copies, 3u);
      EXPECT_EQ(lo[3], 0x12345678U);
      EXPECT_EQ(hi[3], 0xabcdef01U);
    }
    wave->halt();
  }
}

TEST_F(ArithConfigTest, RejectsUnknownHostCpuLevel) {
  for (const auto *name : {"", "zen4", R"(scalar\u0000suffix)"}) {
    auto source = arithmetic_config("");
    source.insert(source.find('{') + 1, std::string(R"("host_cpu_level":")") + name + R"(",)");
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(
        config::load_config_from_string(source, kEmbeddedSchema, diagnostic.emitter()).failed());
    EXPECT_NE(diagnostic.message().find("host_cpu_level"), std::string::npos);
  }
}

TEST_F(ArithConfigTest, EveryModeAndEmptyObjectReachExecution) {
  for (const auto *name : {"loose", "bit_exact", "bit_exact_nan", "bit_exact_nan_fp_status"}) {
    const std::string policy = std::string("{\"semantics\":\"") + name + "\"}";
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(arithmetic_config(policy), loaded));
    auto *cu = loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0);
    auto policy_value = amdgpu::parse_arithmetic_policy(name);
    ASSERT_TRUE(policy_value.succeeded());
    EXPECT_EQ(cu->arithmetic_flags() & RJ_INTERNAL_ARITH_SEMANTICS_MASK,
              (static_cast<uint64_t>(policy_value.value().semantics) << 16));
  }
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(arithmetic_config("{}"), loaded));
  EXPECT_EQ(loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->arithmetic_flags() &
                RJ_INTERNAL_ARITH_SEMANTICS_MASK,
            RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
}

TEST_F(ArithConfigTest, RejectsMisspelledFieldsWithoutRestrictingOtherObjects) {
  util::StringDiagnostic diagnostic;
  auto invalid = config::load_config_from_string(
      arithmetic_config(R"({"semantic":"bit_exact_nan_fp_status"})"), kEmbeddedSchema,
      diagnostic.emitter());
  EXPECT_TRUE(invalid.failed());
  EXPECT_NE(diagnostic.message().find("semantic"), std::string::npos);
  auto json = arithmetic_config("{}");
  json.insert(json.find('{') + 1, R"("future_unrelated_setting": true,)");
  config::LoadedConfig loaded;
  EXPECT_TRUE(test::load_valid_config_from_string(json, loaded));
  for (bool before_arithmetic : {false, true}) {
    auto empty_key = arithmetic_config("{}");
    auto at = before_arithmetic ? empty_key.find('{') + 1 : empty_key.rfind('}');
    empty_key.insert(at, before_arithmetic ? R"("": 42,)" : R"(,"": 42)");
    config::LoadedConfig with_empty_key;
    EXPECT_TRUE(test::load_valid_config_from_string(empty_key, with_empty_key));
  }
}

TEST_F(ArithConfigTest, ArithmeticPolicyAcceptsUtf8Bom) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(
      "\xef\xbb\xbf" + arithmetic_config(R"({"semantics":"loose"})"), loaded));
  EXPECT_EQ(loaded.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->arithmetic_flags() &
                RJ_INTERNAL_ARITH_SEMANTICS_MASK,
            RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
}

TEST_F(ArithConfigTest, RejectsInvalidAndRemovedSemanticsNames) {
  for (const char *name :
       {"invalid", "compatibility", "exact_empirical", "bit_exact_empirical",
        "bit_exact_empirical_allow_loose", "bit_exact_empirical_no_fp_status", "4", "7"}) {
    const std::string policy = std::string("{\"semantics\":\"") + name + "\"}";
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(config::load_config_from_string(arithmetic_config(policy), kEmbeddedSchema,
                                                diagnostic.emitter())
                    .failed());
    EXPECT_NE(diagnostic.message().find("arithmetic.semantics: Arithmetic semantics must be loose, "
                                        "bit_exact, bit_exact_nan, or bit_exact_nan_fp_status"),
              std::string::npos)
        << diagnostic.message();
  }
}

TEST_F(ArithConfigTest, RejectsMisplacedArithmeticAtAnyHardwareScope) {
  for (std::string_view field : {R"("arithmetic":{})", R"("arithmetic_strict":false)",
                                 R"("arithmetic_semantics":"loose")"}) {
    auto json = arithmetic_config(R"({"semantics":"loose"})");
    const auto device = json.find("\"device\"");
    ASSERT_NE(device, json.npos);
    json.insert(json.find('{', device) + 1, std::string(field) + ',');
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(
        config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter()).failed());
    EXPECT_NE(diagnostic.message().find("top-level arithmetic"), std::string::npos);
  }
}

TEST_F(ArithConfigTest, InvalidPerCuEntriesCannotBeHidden) {
  for (auto entry :
       {R"({"key":"arithmetic_semantics","value":null})", R"({"key":"arithmetic_semantics"})",
        R"({"key":"arithmetic_semantics","value":"invalid"},
                        {"key":"arithmetic_semantics","value":"loose"})"}) {
    auto json = arithmetic_config(R"({"semantics":"loose"})");
    const auto cu = json.find("\"type\": \"compute_unit\"");
    const auto entries = json.find('[', json.find("\"config\"", cu));
    ASSERT_NE(entries, std::string::npos);
    json.insert(entries + 1, std::string(entry) + ',');
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(
        config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter()).failed());
    EXPECT_NE(diagnostic.message().find("arithmetic_semantics"), std::string::npos);
  }
}

TEST_F(ArithConfigTest, UnknownPerCuArithmeticControlsAreRejected) {
  for (auto key : {"arithmetic_fallback", "arithmetic_state_reporting", "arithmetic_semantic"}) {
    for (auto policy : {"", R"({"semantics":"loose"})"}) {
      auto json = arithmetic_config(policy);
      const auto cu = json.find("\"type\": \"compute_unit\"");
      ASSERT_NE(cu, std::string::npos);
      const auto entries = json.find('[', json.find("\"config\"", cu));
      ASSERT_NE(entries, std::string::npos);
      json.insert(entries + 1, std::string("{\"key\":\"") + key + "\",\"value\":\"strict\"},");
      util::StringDiagnostic diagnostic;
      EXPECT_TRUE(
          config::load_config_from_string(json, kEmbeddedSchema, diagnostic.emitter()).failed());
      EXPECT_NE(diagnostic.message().find(key), std::string::npos);
    }
  }
}

TEST_F(ArithConfigTest, CheckpointRequiresUniformArithmetic) {
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(
      arithmetic_config(R"({"semantics":"bit_exact_nan_fp_status","strict":true})"), loaded));
  auto *se = loaded.soc()->xcd(0)->shader_engine(0);
  ASSERT_GE(se->num_compute_units(), 2u);
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rj_arith-policy-"));
  util::StringDiagnostic diagnostic;
  ASSERT_TRUE(config::save_checkpoint(file.path(), *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, diagnostic.emitter())
                  .succeeded())
      << diagnostic.message();
  auto bytes = config::read_config_file(file.path(), diagnostic.emitter());
  ASSERT_TRUE(bytes.succeeded());
  const auto *saved = fb::GetSimulationCheckpoint(bytes.value().data());
  ASSERT_NE(saved->config()->arithmetic(), nullptr);
  EXPECT_EQ(saved->config()->vm()->gpu()->xcd()->shader_engine()->compute_unit()->arithmetic(),
            nullptr);
  for (const auto *cu : *saved->compute_units()) {
    EXPECT_EQ(cu->arithmetic(), nullptr);
  }
  config::LoadedConfig restored;
  ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
  auto *restored_se = restored.soc()->xcd(0)->shader_engine(0);
  for (unsigned i = 0; i < 2; ++i) {
    auto *before = se->compute_unit(i);
    auto *after = restored_se->compute_unit(i);
    EXPECT_EQ(after->config().arithmetic.semantics, before->config().arithmetic.semantics);
    EXPECT_EQ(after->arithmetic_flags(), before->arithmetic_flags());
  }
  se->compute_unit(1)->restore_arithmetic_policy(
      {amdgpu::ArithmeticSemantics::BitExactNanFpStatus, false});
  EXPECT_TRUE(config::save_checkpoint(file.path(), *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, diagnostic.emitter())
                  .failed());
  EXPECT_NE(diagnostic.message().find("nonuniform arithmetic"), std::string::npos);
}

TEST_F(ArithConfigTest, CheckpointRejectsNonuniformCuMembership) {
  // Six CUs arranged 2/3/1 cannot round-trip through a uniform 2/2/2 template.
  const char *json = R"({
    "config_version": 3,
    "num_threads": 1, "vm": {"arch": "rdna4"},
    "topology": {"root": {"name": "soc", "type": "soc", "children": [
      {"name": "vram", "type": "gpu_memory"},
      {"name": "xcd0", "type": "xcd", "children": [
        {"name": "l2", "type": "l2_cache"},
        {"name": "cp", "type": "command_processor"},
        {"name": "se0", "type": "shader_engine", "children": [
          {"name": "cu[0:2]", "type": "compute_unit"}]},
        {"name": "se1", "type": "shader_engine", "children": [
          {"name": "cu[0:3]", "type": "compute_unit"}]},
        {"name": "se2", "type": "shader_engine", "children": [
          {"name": "cu0", "type": "compute_unit"}]}
      ]}
    ]}, "links": []}
  })";
  config::LoadedConfig loaded;
  ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
  loaded.soc()->xcd(0)->shader_engine(2)->compute_unit(0)->restore_arithmetic_policy(
      {amdgpu::ArithmeticSemantics::BitExactNanFpStatus});
  test::ScopedTempFile file;
  ASSERT_TRUE(file.initialize("rocjitsu-rj_arith-topology-"));
  util::StringDiagnostic diagnostic;
  EXPECT_TRUE(config::save_checkpoint(file.path(), *loaded.soc(), 0, loaded.engine_config,
                                      loaded.cpu_dispatch_threads, diagnostic.emitter())
                  .failed());
  EXPECT_NE(diagnostic.message().find("nonuniform compute-unit topology"), std::string::npos);
}

TEST_F(ArithConfigTest, CheckpointRejectsUnserializedCus) {
  const std::string cu = R"({"name":"cu0","type":"compute_unit"})";
  const std::string cp = R"({"name":"cp","type":"command_processor"},)";
  const std::string xcd = R"({"name":"xcd0","type":"xcd","children":[
    {"name":"l2","type":"l2_cache"},)";
  for (const auto &children :
       {xcd + cp + cu + "]}", cp + cu,
        cp + cu + ',' + xcd + R"({"name":"se0","type":"shader_engine","children":[)" + cu +
            "]}]}"}) {
    auto json = R"({"config_version":3,"num_threads":1,"vm":{"arch":"rdna4"},
      "arithmetic":{"semantics":"bit_exact_nan_fp_status"},
      "topology":{"root":{"name":"soc","type":"soc","children":[
        {"name":"vram","type":"gpu_memory"},)" +
                children + "]},\"links\":[]}}";
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    auto *soc = loaded.soc();
    std::unique_ptr<VirtualMachine> vm;
    for (bool wrapped : {false, true}) {
      SCOPED_TRACE(wrapped);
      if (wrapped) {
        loaded.take_root().release();
        vm = std::make_unique<VirtualMachine>(std::unique_ptr<SoC>(soc), false);
      }
      test::ScopedTempFile file;
      ASSERT_TRUE(file.initialize("rocjitsu-unserialized-cu-"));
      util::StringDiagnostic diagnostic;
      EXPECT_TRUE(config::save_checkpoint(file.path(), *soc, 0, loaded.engine_config,
                                          loaded.cpu_dispatch_threads, diagnostic.emitter())
                      .failed());
      EXPECT_NE(diagnostic.message().find("serialization does not cover every CU"),
                std::string::npos);
    }
  }
}

TEST_F(ArithConfigTest, CheckpointUsesPerGpuComponentRoot) {
  const char *json = R"({"config_version":3,"num_threads":1,"vm":{"arch":"rdna4"},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu0","type":"compute_unit"}]}]}]},"links":[]}})";
  config::LoadedConfig loaded;
  std::vector<std::unique_ptr<SoC>> socs;
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    auto *soc = loaded.soc();
    loaded.take_root().release();
    socs.emplace_back(soc);
  }
  VirtualMachine vm(std::move(socs), {0, 1}, false);
  for (int i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-per-gpu-checkpoint-"));
    util::StringDiagnostic diagnostic;
    EXPECT_TRUE(config::save_checkpoint(file.path(), *vm.soc(i), 0, loaded.engine_config,
                                        loaded.cpu_dispatch_threads, diagnostic.emitter())
                    .succeeded())
        << diagnostic.message();
  }
}

TEST_F(ArithConfigTest, LegacyCheckpointRequiresOneEffectivePolicy) {
  struct Case {
    bool exact_template;
    bool exact_cu0;
    bool exact_cu1;
  };
  for (auto [exact_template, exact_cu0, exact_cu1] :
       {Case{false, false, false}, Case{true, false, false}, Case{false, true, true},
        Case{false, false, true}}) {
    flatbuffers::FlatBufferBuilder builder;
    auto policy = fb::CreateArithmeticPolicyConfig(
        builder, builder.CreateString("bit_exact_nan_fp_status"), true);
    fb::ComputeUnitConfigBuilder cu_builder(builder);
    cu_builder.add_num_wf_slots(1);
    cu_builder.add_sgprs_per_wf(104);
    cu_builder.add_vgprs_per_wf(256);
    cu_builder.add_lds_size_kb(64);
    if (exact_template) {
      cu_builder.add_arithmetic(policy);
    }
    auto cu = cu_builder.Finish();
    auto se = fb::CreateShaderEngineConfig(builder, 2, cu);
    auto xcd = fb::CreateXcdConfig(builder, 1, se);
    auto gpu = fb::CreateAmdgpuConfig(builder, 1, 0, xcd);
    auto vm = fb::CreateVirtualMachineConfig(builder, builder.CreateString("rdna4"), gpu);
    auto config = fb::CreateSimulationConfig(builder, 0, 1, builder.CreateString("functional"), vm);
    std::vector<flatbuffers::Offset<fb::ComputeUnitState>> units;
    for (bool exact : {exact_cu0, exact_cu1}) {
      fb::ComputeUnitStateBuilder unit(builder);
      if (exact) {
        unit.add_arithmetic(policy);
      }
      units.push_back(unit.Finish());
    }
    auto states = builder.CreateVector(units);
    builder.Finish(fb::CreateSimulationCheckpoint(builder, 0, config, states));
    test::ScopedTempFile file;
    ASSERT_TRUE(file.initialize("rocjitsu-missing-policy-"));
    ASSERT_TRUE(file.write(std::string_view(
        reinterpret_cast<const char *>(builder.GetBufferPointer()), builder.GetSize())));
    if (!exact_template && exact_cu0 != exact_cu1) {
      util::StringDiagnostic diagnostic;
      EXPECT_TRUE(config::restore_checkpoint(file.path(), diagnostic.emitter()).failed());
      EXPECT_NE(diagnostic.message().find("nonuniform checkpoint arithmetic"), std::string::npos);
      continue;
    }
    config::LoadedConfig restored;
    ASSERT_TRUE(test::restore_valid_checkpoint(file.path(), restored));
    EXPECT_EQ(restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->config().arithmetic.strict,
              exact_template || exact_cu0);
    EXPECT_EQ(restored.soc()->xcd(0)->shader_engine(0)->compute_unit(0)->arithmetic_flags() &
                  RJ_INTERNAL_ARITH_SEMANTICS_MASK,
              (exact_template || exact_cu0) ? RJ_INTERNAL_ARITH_SEMANTICS_BIT_EXACT_NAN_FP_STATUS
                                            : RJ_INTERNAL_ARITH_SEMANTICS_LOOSE);
  }
}
} // namespace
} // namespace rocjitsu
