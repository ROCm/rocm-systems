// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file xcd_distribution_test.cpp
/// @brief AQL launch-register ABI and workgroup distribution across a SoC's XCDs.

#include "aql_queue.h"
#include "config_test_util.h"
#include "decode_test_util.h"
#include "gws_test_encoding.h"
#include "instruction_failure_test_util.h"
#include "rocjitsu/isa/isa_family.h"
#include "test_paths.h"

#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/config/config_common.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/arch/amdgpu/cdna5/isa.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/gws_device.h"
#include "rocjitsu/vm/amdgpu/cu/register_access.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/partitioning.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/soc.h"

#include "simdojo/sim/simulation.h"
#include "simdojo/sim/topology.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
RJ_DIAGNOSTIC_POP

#include <gtest/gtest.h>

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <format>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace rocjitsu;

const std::string CONFIG_PATH = test::config_path("gfx950_mi350x.json");
const std::string CDNA5_CONFIG_PATH = test::config_path("gfx1250_mi455x.json");
// CDNA3 (GWS-capable, multi-XCD) for the cross-XCD GWS rendezvous regressions.
const std::string CDNA3_CONFIG_PATH = test::config_path("gfx942_cdna3.json");

constexpr uint32_t kTotalXcds = 8;
constexpr uint32_t kCusPerXcd = 36; // 4 SEs x 9 CUs
constexpr uint32_t kTotalCus = kTotalXcds * kCusPerXcd;
constexpr uint64_t kKdAddr = 0x10000;
constexpr uint64_t kScratchKdAddr = 0x20000;
constexpr uint64_t kCdna5ScratchKdAddr = 0x30000;
constexpr uint64_t kCdna5PlainKdAddr = 0x40000;
constexpr uint64_t kDefaultScratchPool = 0x1'0000'0000ULL;
constexpr uint32_t kWavefrontSize = 64;
constexpr uint32_t kCdna5WavefrontSize = 32;

/// How many worker threads the fixture's engine runs on.
enum class Threading {
  /// One thread drives every XCD. Any ordering between two XCDs is then a
  /// property of the single drain loop rather than of the code under test.
  Single,
  /// One thread per XCD, via the XCD-aware partitioning policy. This is what puts
  /// two command processors on genuinely opposing threads, so the cross-CP inbox
  /// lock ordering and the cross-thread shard handoff are actually exercised.
  ThreadPerXcd,
};

/// A SoC loaded from the requested config (gfx950 by default), with a trivial kernel.
struct XcdDistributionFixture {
  config::LoadedConfig loaded;
  std::unique_ptr<simdojo::SimulationEngine> engine;
  SoC *soc = nullptr;
  amdgpu::GpuMemory *memory = nullptr;

  void initialize(Threading threading = Threading::Single, uint32_t dispatch_threads = 1,
                  const std::string &config_path = CONFIG_PATH) {
    ASSERT_TRUE(test::load_valid_config(config_path, loaded));
    initialize_loaded(threading, dispatch_threads);
  }

  void initialize_loaded(Threading threading = Threading::Single, uint32_t dispatch_threads = 1) {
    util::StringDiagnostic admission_diagnostic;
    soc = loaded.soc();
    memory = loaded.memory();
    soc->set_dispatch_threads(dispatch_threads);
    // load_config() resolves an unset num_threads to one partition per XCD, so
    // Single has to pin one worker rather than just leave the config alone.
    loaded.engine_config.num_threads =
        threading == Threading::ThreadPerXcd
            ? amdgpu::clamp_xcd_partition_count(soc, static_cast<uint32_t>(soc->num_xcds()))
            : 1u;
    engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);
    engine->topology().set_root(loaded.take_root());
    ASSERT_TRUE(loaded.wire_links(engine->topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    util::FailureOr<uint32_t> maybe_s_endpgm_4 = build_s_endpgm(rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(maybe_s_endpgm_4.succeeded());
    if (loaded.engine_config.num_threads > 1 &&
        !amdgpu::partition_topology_by_xcds(engine->topology(), soc,
                                            loaded.engine_config.num_threads)) {
      ADD_FAILURE() << "multi-threaded topology requires per-XCD partitioning";
    }
    ASSERT_TRUE(engine->create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();

    using namespace rocjitsu::amdhsa;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                       ((256 / 8) - 1)); // CDNA4 VGPR granularity is 8
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                       ((104 / 8) - 1));
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKdAddr);
    memory->write32(kKdAddr + sizeof(kernel_descriptor_t), maybe_s_endpgm_4.value());
  }
};

/// A loaded gfx1250 SoC with a private-segment kernel used to verify that the
/// physical XCD topology also defines the device-wide scratch layout.
struct Cdna5ScratchTopologyFixture {
  config::LoadedConfig loaded;
  std::unique_ptr<simdojo::SimulationEngine> engine;
  SoC *soc = nullptr;
  amdgpu::GpuMemory *memory = nullptr;

  void initialize(simdojo::ExecMode mode = simdojo::ExecMode::FUNCTIONAL) {
    util::StringDiagnostic admission_diagnostic;
    auto json = config::read_config_file(CDNA5_CONFIG_PATH, admission_diagnostic.emitter());
    ASSERT_TRUE(json.succeeded()) << admission_diagnostic.message();
    if (mode == simdojo::ExecMode::CLOCKED) {
      auto &text = json.value();
      constexpr std::string_view kFunctional = R"("functional")";
      const auto pos = text.find(kFunctional);
      ASSERT_NE(pos, std::string::npos);
      text.replace(pos, kFunctional.size(), R"("clocked")");
    }
    ASSERT_TRUE(test::load_valid_config_from_string(json.value(), loaded));
    initialize_loaded();
  }

  void initialize_loaded() {
    util::StringDiagnostic admission_diagnostic;
    soc = loaded.soc();
    memory = loaded.memory();
    loaded.engine_config.num_threads = 1;
    util::FailureOr<uint32_t> maybe_s_endpgm_2 = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(maybe_s_endpgm_2.succeeded());
    util::FailureOr<uint32_t> maybe_s_endpgm_3 = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(maybe_s_endpgm_3.succeeded());
    engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);
    engine->topology().set_root(loaded.take_root());
    ASSERT_TRUE(loaded.wire_links(engine->topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    ASSERT_TRUE(engine->create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();

    using namespace rocjitsu::amdhsa;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
    kd.private_segment_fixed_size = 64;
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kCdna5ScratchKdAddr);
    memory->write32(kCdna5ScratchKdAddr + sizeof(kernel_descriptor_t), maybe_s_endpgm_3.value());
    kd.private_segment_fixed_size = 0;
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kCdna5PlainKdAddr);
    memory->write32(kCdna5PlainKdAddr + sizeof(kernel_descriptor_t), maybe_s_endpgm_2.value());
  }
};

void install_scratch_kernel(amdgpu::GpuMemory &memory, uint32_t private_bytes,
                            rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4) {
  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  const uint32_t vgpr_granule = arch == rocjitsu::IsaFamily::Cdna5 ? 16 : 8;
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     ((256 / vgpr_granule) - 1));
  // CDNA4 uses this count; CDNA5 ignores it and allocates its fixed scalar file.
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                     ((104 / 8) - 1));
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
  kd.private_segment_fixed_size = private_bytes;
  memory.load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kScratchKdAddr);
  util::FailureOr<uint32_t> maybe_s_endpgm_1 = build_s_endpgm(arch);
  ASSERT_TRUE(maybe_s_endpgm_1.succeeded());
  memory.write32(kScratchKdAddr + sizeof(kernel_descriptor_t), maybe_s_endpgm_1.value());
}

// Minimal CDNA3 (GFX9) DS GWS op issue for the cross-XCD rendezvous regressions.
// The opcode map and the count-carrying ADDR choice come from gws_test_encoding.h
// (shared with ds_gws_test.cpp), so this keeps only the fixture-specific execute
// setup: these run through the CU execute path (no instruction fetch), so a
// config-loaded CU can be driven directly.
namespace gws_cdna3 {
constexpr uint8_t kCountVgpr = 4;

void issue(amdgpu::ComputeUnitCore &cu, Decoder &decoder, test::GwsOp op, amdgpu::Wavefront &wf,
           uint32_t count = 0) {
  const bool has_count = test::gws_has_addr(op);
  if (has_count) {
    cu.write_vgpr(wf.vgpr_alloc().base + kCountVgpr, /*lane=*/0, count);
  }
  const auto words = cdna3::build_ds(test::gws_opcode(rocjitsu::IsaFamily::Cdna3, op),
                                     {.gds = 1, .addr = has_count ? kCountVgpr : uint8_t{0}});
  std::unique_ptr<Instruction> inst(decode_valid(decoder, words.data()));
  ASSERT_NE(inst, nullptr);
  ASSERT_TRUE(cu.execute_instruction(inst.get(), wf).succeeded());
}
} // namespace gws_cdna3

/// Index of the XCD whose command processor is @p cp.
uint32_t assigned_xcd_index(const SoC &soc, const amdgpu::CommandProcessor *cp) {
  for (uint32_t xi = 0; xi < soc.num_xcds(); ++xi) {
    if (soc.xcd(xi)->command_processor() == cp) {
      return xi;
    }
  }
  ADD_FAILURE() << "command processor does not belong to this SoC";
  return 0;
}

// Records the interleaving of workgroup dispatch and completion across all XCDs.
class WorkgroupOrderPlugin : public ExecutionPlugin {
public:
  explicit WorkgroupOrderPlugin(std::function<void()> on_first_dispatch = {})
      : ExecutionPlugin("xcd-wg-order"), on_first_dispatch_(std::move(on_first_dispatch)) {}

  void onAmdgpuDispatchExecutionBegin(uint32_t) override {
    if (auto callback = std::exchange(on_first_dispatch_, {})) {
      callback();
    }
  }

  void onAmdgpuWorkgroupDispatched(uint32_t dispatch_id, uint32_t, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *>) override {
    if (first_dispatched_.find(dispatch_id) == first_dispatched_.end()) {
      first_dispatched_[dispatch_id] = step_;
    }
    ++step_;
  }

  void onAmdgpuWorkgroupCompleted(uint32_t dispatch_id, uint32_t) override {
    last_completed_[dispatch_id] = step_++;
  }

  /// Step at which the first workgroup of @p dispatch_id was placed on any XCD.
  uint64_t first_dispatched(uint32_t dispatch_id) const {
    auto it = first_dispatched_.find(dispatch_id);
    return it == first_dispatched_.end() ? UINT64_MAX : it->second;
  }
  /// Step at which the last workgroup of @p dispatch_id retired on any XCD.
  uint64_t last_completed(uint32_t dispatch_id) const {
    auto it = last_completed_.find(dispatch_id);
    return it == last_completed_.end() ? UINT64_MAX : it->second;
  }
  size_t dispatch_count() const { return first_dispatched_.size(); }

  /// Dispatch ids in the order their first workgroup was placed.
  std::vector<uint32_t> dispatch_ids() const {
    std::vector<uint32_t> ids;
    for (const auto &[id, step] : first_dispatched_) {
      ids.push_back(id);
    }
    std::ranges::sort(
        ids, [&](uint32_t a, uint32_t b) { return first_dispatched(a) < first_dispatched(b); });
    return ids;
  }

private:
  std::function<void()> on_first_dispatch_;
  uint64_t step_ = 0;
  std::map<uint32_t, uint64_t> first_dispatched_;
  std::map<uint32_t, uint64_t> last_completed_;
};

/// Records the grid-wide dispatch callbacks alongside workgroup completion.
///
/// @details Ordering comes from the shared counter rather than from wall clock:
/// the lock that guards it also serializes the callbacks, so the steps are a
/// total order consistent with the order the plugin actually observed them, even
/// with one thread per XCD.
class ExecutionSpanPlugin : public ExecutionPlugin {
public:
  struct Event {
    uint32_t dispatch_id;
    uint64_t step;
  };

  ExecutionSpanPlugin() : ExecutionPlugin("xcd-exec-span") {}

  void onAmdgpuDispatchExecutionBegin(uint32_t dispatch_id) override {
    std::lock_guard<std::mutex> lock(mutex_);
    begins_.push_back({dispatch_id, step_++});
  }

  void onAmdgpuWorkgroupCompleted(uint32_t, uint32_t) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++workgroups_completed_;
    last_workgroup_step_ = step_++;
  }

  void onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ends_.push_back({dispatch_id, step_++});
  }

  std::vector<Event> begins() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return begins_;
  }
  std::vector<Event> ends() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return ends_;
  }
  uint32_t workgroups_completed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return workgroups_completed_;
  }
  /// Step at which the last workgroup anywhere on the device retired.
  uint64_t last_workgroup_step() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_workgroup_step_;
  }

private:
  mutable std::mutex mutex_;
  uint64_t step_ = 0;
  uint32_t workgroups_completed_ = 0;
  uint64_t last_workgroup_step_ = 0;
  std::vector<Event> begins_;
  std::vector<Event> ends_;
};

/// Records whether each dispatched wave retained the queue's address-space identity.
class AddressSpaceIdentityPlugin : public ExecutionPlugin {
public:
  explicit AddressSpaceIdentityPlugin(amdgpu::AddressSpaceHandle expected)
      : ExecutionPlugin("xcd-address-space-identity"), expected_(expected) {}

  void onAmdgpuWorkgroupDispatched(uint32_t, uint32_t, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *> waves) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++workgroups_;
    for (const auto *wave : waves) {
      retained_ = retained_ && wave->address_space() == expected_;
    }
  }

  bool retained() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return retained_;
  }

  uint32_t workgroups() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return workgroups_;
  }

private:
  amdgpu::AddressSpaceHandle expected_;
  mutable std::mutex mutex_;
  bool retained_ = true;
  uint32_t workgroups_ = 0;
};

/// Records the scratch base assigned to the first wave of each workgroup.
class ScratchAddressPlugin : public ExecutionPlugin {
public:
  ScratchAddressPlugin() : ExecutionPlugin("xcd-scratch-address") {}

  void onAmdgpuWorkgroupDispatched(uint32_t, uint32_t wg_id, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *> waves) override {
    ASSERT_EQ(waves.size(), 1u);
    if (!waves.empty()) {
      scratch_bases_[wg_id] = waves.front()->scratch_base();
    }
  }

  const std::map<uint32_t, uint64_t> &scratch_bases() const { return scratch_bases_; }

private:
  std::map<uint32_t, uint64_t> scratch_bases_;
};

/// Observe the ABI inputs before a kernel prologue consumes them.
class ScratchAbiPlugin : public ExecutionPlugin {
public:
  explicit ScratchAbiPlugin(bool check_descriptor = false)
      : ExecutionPlugin("xcd-scratch-abi"), check_descriptor_(check_descriptor) {}

  void onAmdgpuWorkgroupDispatched(uint32_t, uint32_t wg_id, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *> waves) override {
    ASSERT_EQ(waves.size(), 2u);
    for (uint32_t wave_index = 0; wave_index < waves.size(); ++wave_index) {
      auto &wf = *waves[wave_index];
      amdgpu::RegisterAccess regs(wf);
      const uint32_t base = wf.sgpr_alloc().base;
      const uint64_t initial =
          uint64_t{regs.read_sgpr(base + 4)} | (uint64_t{regs.read_sgpr(base + 5)} << 32);
      const uint32_t wave_offset = regs.read_sgpr(base + 8);
      if (check_descriptor_) {
        EXPECT_EQ((regs.read_sgpr(base + 3) >> 21) & 3u, wf.wf_size() == 32 ? 2u : 3u);
        EXPECT_EQ(regs.read_sgpr(base), static_cast<uint32_t>(kDefaultScratchPool));
        EXPECT_EQ(regs.read_sgpr(base + 1) & 0xffffu, kDefaultScratchPool >> 32);
      }
      EXPECT_EQ(regs.read_sgpr(base + 6), wg_id);
      const bool has_wave_id = wf.cu().arch() == rocjitsu::IsaFamily::Rdna2;
      EXPECT_EQ(regs.read_sgpr(base + 7), 2u | (wave_index << 6) |
                                              (has_wave_id ? wave_index << 20 : 0u) |
                                              (wave_index == 0 ? 1u << 31 : 0u));
      EXPECT_EQ(initial, kDefaultScratchPool);
      EXPECT_EQ(initial + wave_offset, wf.scratch_base());
      EXPECT_TRUE(offsets_.insert(wave_offset).second);
    }
  }

  const std::set<uint32_t> &offsets() const { return offsets_; }

private:
  std::set<uint32_t> offsets_;
  bool check_descriptor_;
};

TEST(ScratchDispatchAbiTest, SuppliesQueueBaseAndDistinctOffsetsAfterSystemSgprs) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(
      fx.initialize(Threading::Single, 1, test::config_path("gfx90a_mi210_kmd.json")));
  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  kd.private_segment_fixed_size = 64;
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 7);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 12);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 6);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO, 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT, 1);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                     KERNEL_CODE_PROPERTY_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER, 1);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_SGPR_FLAT_SCRATCH_INIT,
                     1);
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kScratchKdAddr);
  const util::FailureOr<uint32_t> endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna2);
  ASSERT_TRUE(endpgm.succeeded());
  fx.memory->write32(kScratchKdAddr + sizeof(kd), endpgm.value());
  auto plugin = std::make_unique<ScratchAbiPlugin>();
  auto *observed = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);
  auto queue = test::make_fanout_queue(fx.memory, fx.soc->assign_queue_owner_cp(0));
  queue->dispatch(kScratchKdAddr, 8 * 128, 128);
  fx.engine->run();
  EXPECT_EQ(observed->offsets().size(), 16u);
}

TEST(ScratchDispatchAbiTest, KfdQueueFillsLegacyRdnaDescriptorForBothWaveSizes) {
  for (const auto &[config, arch] : {std::pair{"rdna1", rocjitsu::IsaFamily::Rdna1},
                                     std::pair{"rdna2", rocjitsu::IsaFamily::Rdna2}}) {
    for (uint32_t wave_size : {32u, 64u}) {
      SCOPED_TRACE(testing::Message() << config << " wave=" << wave_size);
      // The fixture's doorbell poller must stop before its backing leaves scope.
      uint64_t doorbell = 1;
      XcdDistributionFixture fx;
      const std::string json = std::string(R"({
        "config_version": 1,
        "num_threads": 1,
        "vm": {"arch": ")") + config +
                               R"(", "gpu": {"device": {"num_sdma_engines": 0}}},
        "topology": {"root": {"name": "soc", "type": "soc", "children": [
          {"name": "vram", "type": "gpu_memory"},
          {"name": "xcd[0:1]", "type": "xcd", "children": [
            {"name": "l2", "type": "l2_cache"},
            {"name": "cp", "type": "command_processor"},
            {"name": "se[0:1]", "type": "shader_engine", "children": [
              {"name": "cu[0:8]", "type": "compute_unit"}
            ]}
          ]}
        ]}, "links": [
          {"pattern": "xcd[i].cp.req_[j] -> xcd[i].se[0].cu[j].cpl",
           "for_ranges": [{"var_name": "i", "start": 0, "end": 1},
                          {"var_name": "j", "start": 0, "end": 8}],
           "latency": 1, "weight": 2},
          {"pattern": "xcd[i].se[0].cu[j].req -> xcd[i].l2.cpl_[j]",
           "for_ranges": [{"var_name": "i", "start": 0, "end": 1},
                          {"var_name": "j", "start": 0, "end": 8}],
           "latency": 1, "weight": 10}
        ]}
      })";
      ASSERT_TRUE(test::load_valid_config_from_string(json, fx.loaded, 1));
      ASSERT_NO_FATAL_FAILURE(fx.initialize_loaded());
      using namespace rocjitsu::amdhsa;
      kernel_descriptor_t kd{};
      kd.kernel_code_entry_byte_offset = sizeof(kd);
      kd.private_segment_fixed_size = 64;
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 7);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 6);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO, 1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT, 1);
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                         KERNEL_CODE_PROPERTY_ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER, 1);
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                         KERNEL_CODE_PROPERTY_ENABLE_SGPR_FLAT_SCRATCH_INIT, 1);
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32,
                         wave_size == 32);
      fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kScratchKdAddr);
      const util::FailureOr<uint32_t> endpgm = build_s_endpgm(arch);
      ASSERT_TRUE(endpgm.succeeded());
      fx.memory->write32(kScratchKdAddr + sizeof(kd), endpgm.value());
      auto plugin = std::make_unique<ScratchAbiPlugin>(true);
      auto *observed = plugin.get();
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      ASSERT_TRUE(group->add(std::move(plugin)));
      fx.soc->set_plugin_group(group);
      constexpr uint64_t queue_address = 0x40000;
      amd_queue_v2_t queue_desc{};
      queue_desc.scratch_backing_memory_location = kDefaultScratchPool;
      queue_desc.scratch_resource_descriptor[0] = static_cast<uint32_t>(kDefaultScratchPool);
      queue_desc.scratch_resource_descriptor[1] = (kDefaultScratchPool >> 32) | (1u << 31);
      queue_desc.scratch_resource_descriptor[2] = 0x100000;
      queue_desc.scratch_resource_descriptor[3] = 0x21814facu & ~(3u << 21);
      queue_desc.compute_tmpring_size = 256 | (4u << 12);
      queue_desc.write_dispatch_id = 1;
      fx.memory->load_image(reinterpret_cast<const uint8_t *>(&queue_desc), sizeof(queue_desc),
                            queue_address);
      hsa_kernel_dispatch_packet_t packet{};
      packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      packet.setup = 1;
      packet.workgroup_size_x = 2 * wave_size;
      packet.workgroup_size_y = packet.workgroup_size_z = 1;
      packet.grid_size_x = packet.workgroup_size_x;
      packet.grid_size_y = packet.grid_size_z = 1;
      packet.kernel_object = kScratchKdAddr;
      fx.memory->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                            test::AqlQueue::DEFAULT_RING_ADDR);
      amdgpu::ComputeQueueConfig hardware{};
      hardware.queue_id = 1;
      hardware.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
      hardware.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
      hardware.read_ptr_va = queue_address + offsetof(amd_queue_t, read_dispatch_id);
      hardware.write_ptr_va = queue_address + offsetof(amd_queue_t, write_dispatch_id);
      hardware.doorbell_base = &doorbell;
      hardware.doorbell_mode = amdgpu::QueueDoorbellMode::HostPolled;
      hardware.uses_kfd_queue_abi = true;
      auto *cp = fx.soc->assign_queue_owner_cp(0);
      ASSERT_NE(cp, nullptr);
      cp->register_queue(std::move(hardware));
      fx.engine->schedule_event_now(cp->doorbell_event());
      fx.engine->run();
      EXPECT_EQ(observed->offsets().size(), 2u);
      EXPECT_EQ(fx.memory->read64(queue_address + offsetof(amd_queue_t, read_dispatch_id)), 1u);
    }
  }
}

/// Observe generation-specific workgroup-info fields before kernel execution.
class WorkgroupInfoPlugin : public ExecutionPlugin {
public:
  explicit WorkgroupInfoPlugin(bool ttmp_ids = false, uint32_t info_slot = 2)
      : ExecutionPlugin("xcd-workgroup-info"), ttmp_ids_(ttmp_ids), info_slot_(info_slot) {}

  void onAmdgpuWorkgroupDispatched(uint32_t, uint32_t, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *> waves) override {
    ASSERT_EQ(waves.size(), 2u);
    for (uint32_t wave_index = 0; wave_index < waves.size(); ++wave_index) {
      auto &wf = *waves[wave_index];
      amdgpu::RegisterAccess regs(wf);
      const uint32_t info = regs.read_sgpr(wf.sgpr_alloc().base + info_slot_);
      const uint32_t expected = ttmp_ids_
                                    ? 2u | (wave_index << 6)
                                    : (wave_index == 0 ? 1u << 31 : 0) | (wave_index << 20) | 2u;
      EXPECT_EQ(info, expected);
      if (ttmp_ids_) {
        EXPECT_EQ(regs.read_sgpr(wf.sgpr_alloc().base + info_slot_ + 1), 0u);
        EXPECT_EQ(regs.read_sgpr(wf.sgpr_alloc().base + info_slot_ + 2), 0u);
      }
      ++observed_;
    }
  }

  uint32_t observed() const { return observed_; }

private:
  bool ttmp_ids_;
  uint32_t info_slot_;
  uint32_t observed_ = 0;
};

TEST(WorkgroupInfoDispatchTest, Cdna3AndCdna4IncludeWaveId) {
  for (const char *config : {"gfx942_cdna3.json", "gfx950_mi350x.json"}) {
    SCOPED_TRACE(config);
    XcdDistributionFixture fx;
    ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::Single, 1, test::config_path(config)));
    using namespace rocjitsu::amdhsa;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 7);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 12);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO, 1);
    RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                       KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKdAddr);
    auto plugin = std::make_unique<WorkgroupInfoPlugin>();
    auto *observed = plugin.get();
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::move(plugin)));
    fx.soc->set_plugin_group(group);
    auto queue = test::make_fanout_queue(fx.memory, fx.soc->assign_queue_owner_cp(0));
    queue->dispatch(kKdAddr, 128, 128);
    fx.engine->run();
    EXPECT_EQ(observed->observed(), 2u);
  }
}

TEST(WorkgroupInfoDispatchTest, ZeroUserSgprsPutInfoFirstInBothAqlQueuePaths) {
  for (const char *config : {"gfx942_cdna3.json", "gfx950_mi350x.json"}) {
    const rocjitsu::IsaFamily arch = std::string_view(config).starts_with("gfx942")
                                         ? rocjitsu::IsaFamily::Cdna3
                                         : rocjitsu::IsaFamily::Cdna4;
    for (bool kfd : {false, true}) {
      SCOPED_TRACE(testing::Message() << config << " KFD=" << kfd);
      // The queue poller retains this address until the fixture tears it down.
      uint64_t doorbell = 1;
      XcdDistributionFixture fx;
      ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::Single, 1, test::config_path(config)));
      using namespace rocjitsu::amdhsa;
      kernel_descriptor_t kd{};
      kd.kernel_code_entry_byte_offset = sizeof(kd);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 7);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                         12);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO, 1);
      EXPECT_EQ(kernel_descriptor_initial_sgpr_count(arch, kd), 1u);
      fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKdAddr);
      const util::FailureOr<uint32_t> endpgm = build_s_endpgm(arch);
      ASSERT_TRUE(endpgm.succeeded());
      fx.memory->write32(kKdAddr + sizeof(kd), endpgm.value());
      auto plugin = std::make_unique<WorkgroupInfoPlugin>(false, 0);
      WorkgroupInfoPlugin *observed = plugin.get();
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      ASSERT_TRUE(group->add(std::move(plugin)));
      fx.soc->set_plugin_group(group);
      auto *cp = fx.soc->assign_queue_owner_cp(0);
      ASSERT_NE(cp, nullptr);
      if (!kfd) {
        auto queue = test::make_fanout_queue(fx.memory, cp);
        queue->dispatch(kKdAddr, 128, 128);
        fx.engine->run();
      } else {
        constexpr uint64_t kQueueAddress = 0x40000;
        amd_queue_v2_t queue_desc{};
        queue_desc.write_dispatch_id = 1;
        fx.memory->load_image(reinterpret_cast<const uint8_t *>(&queue_desc), sizeof(queue_desc),
                              kQueueAddress);
        hsa_kernel_dispatch_packet_t packet{};
        packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
        packet.setup = 1;
        packet.workgroup_size_x = 128;
        packet.workgroup_size_y = packet.workgroup_size_z = 1;
        packet.grid_size_x = 128;
        packet.grid_size_y = packet.grid_size_z = 1;
        packet.kernel_object = kKdAddr;
        fx.memory->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                              test::AqlQueue::DEFAULT_RING_ADDR);
        amdgpu::ComputeQueueConfig hardware{};
        hardware.queue_id = 1;
        hardware.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
        hardware.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
        hardware.read_ptr_va = kQueueAddress + offsetof(amd_queue_t, read_dispatch_id);
        hardware.write_ptr_va = kQueueAddress + offsetof(amd_queue_t, write_dispatch_id);
        hardware.doorbell_base = &doorbell;
        hardware.doorbell_mode = amdgpu::QueueDoorbellMode::HostPolled;
        hardware.uses_kfd_queue_abi = true;
        cp->register_queue(std::move(hardware));
        fx.engine->schedule_event_now(cp->doorbell_event());
        fx.engine->run();
      }
      EXPECT_EQ(observed->observed(), 2u);
    }
  }
}

TEST(WorkgroupInfoDispatchTest, ArchitectedWorkgroupIdsDoNotShiftAqlInfo) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const char *config =
        arch == rocjitsu::IsaFamily::Rdna4 ? "gfx1201_r9700.json" : "gfx1250_mi455x.json";
    SCOPED_TRACE(config);
    XcdDistributionFixture fx;
    ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::Single, 1, test::config_path(config)));
    using namespace rocjitsu::amdhsa;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kd);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT, 7);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 12);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_INFO, 1);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_Y, 1);
    EXPECT_EQ(kernel_descriptor_initial_sgpr_count(arch, kd), 3u);
    RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                       KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
    fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKdAddr);
    const util::FailureOr<uint32_t> endpgm = build_s_endpgm(arch);
    ASSERT_TRUE(endpgm.succeeded());
    fx.memory->write32(kKdAddr + sizeof(kd), endpgm.value());
    auto plugin = std::make_unique<WorkgroupInfoPlugin>(true);
    auto *observed = plugin.get();
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::move(plugin)));
    fx.soc->set_plugin_group(group);
    auto queue = test::make_fanout_queue(fx.memory, fx.soc->assign_queue_owner_cp(0));
    const uint32_t group_size = arch == rocjitsu::IsaFamily::Cdna5 ? 64 : 128;
    queue->dispatch(kKdAddr, group_size * 2, group_size);
    fx.engine->run();
    EXPECT_EQ(observed->observed(), 4u);
  }
}

/// Count queue-dispatched workgroups and record the largest physical wave slot.
class WaveSlotPlugin : public ExecutionPlugin {
public:
  struct Stats {
    uint32_t dispatched = 0;
    uint32_t completed = 0;
    uint32_t max_slot = 0;
  };

  WaveSlotPlugin() : ExecutionPlugin("xcd-wave-slot") {}

  void onAmdgpuWorkgroupDispatched(uint32_t dispatch_id, uint32_t, uint32_t, uint32_t,
                                   std::span<amdgpu::Wavefront *> waves) override {
    ASSERT_EQ(waves.size(), 1u);
    if (waves.empty()) {
      return;
    }
    auto &stats = stats_[dispatch_id];
    ++stats.dispatched;
    stats.max_slot = std::max(stats.max_slot, waves.front()->wf_id());
  }

  void onAmdgpuWorkgroupCompleted(uint32_t dispatch_id, uint32_t) override {
    ++stats_[dispatch_id].completed;
  }

  const std::map<uint32_t, Stats> &stats() const { return stats_; }

private:
  std::map<uint32_t, Stats> stats_;
};

/// Identity translator and transport adapter used only to put the ordinary
/// simulator backing behind a real generation-checked GpuVm handle.
class SparseGpuVmAccess final : public amdgpu::AddressSpaceTranslator,
                                public amdgpu::PhysicalMemoryAccess {
public:
  struct HostWindow {
    uint64_t base = 0;
    size_t size = 0;
    size_t extent = amdgpu::GpuMemory::PAGE_SIZE;
  };

  explicit SparseGpuVmAccess(amdgpu::GpuMemory &memory,
                             std::optional<HostWindow> host_window = std::nullopt)
      : memory_(&memory), host_window_(host_window),
        host_bytes_(host_window ? host_window->size : 0) {}

  bool provision_host_window(size_t size) {
    if (!host_window_ || size > host_window_->extent) {
      return false;
    }
    host_window_->size = size;
    host_bytes_.resize(size);
    return true;
  }

  size_t scratch_probe_bytes() const {
    return scratch_probe_bytes_.load(std::memory_order_relaxed);
  }

  amdgpu::VmTranslationResult probe_translation(uint64_t address, std::size_t size,
                                                amdgpu::VmAccessKind access) const override {
    if (host_window_ && address >= host_window_->base &&
        address - host_window_->base < host_window_->extent) {
      const size_t page_bytes =
          amdgpu::GpuMemory::PAGE_SIZE - (address & amdgpu::GpuMemory::PAGE_MASK);
      scratch_probe_bytes_.fetch_add(std::min(size, page_bytes), std::memory_order_relaxed);
    }
    return translate(address, size, access);
  }

  amdgpu::VmTranslationResult translate(uint64_t address, std::size_t size,
                                        amdgpu::VmAccessKind) const override {
    if (size == 0 || size - 1 > std::numeric_limits<uint64_t>::max() - address) {
      return {.outcome = amdgpu::VmAccessOutcome::Malformed, .translation = {}};
    }
    if (host_window_ && address >= host_window_->base &&
        address - host_window_->base < host_window_->extent) {
      const uint64_t offset = address - host_window_->base;
      if (offset > host_window_->size || size > host_window_->size - static_cast<size_t>(offset)) {
        return {.outcome = amdgpu::VmAccessOutcome::Faulted, .translation = {}};
      }
    }
    return {
        .outcome = amdgpu::VmAccessOutcome::Complete,
        .translation = {.domain = amdgpu::VmMemoryDomain::Local,
                        .address = address,
                        .contiguous_bytes =
                            amdgpu::GpuMemory::PAGE_SIZE - (address & amdgpu::GpuMemory::PAGE_MASK),
                        .mtype = amdgpu::Mtype::RW,
                        .permissions = {.readable = true, .writable = true, .executable = true}}};
  }

  amdgpu::VmAccessOutcome read(amdgpu::VmMemoryDomain domain, uint64_t address,
                               std::span<std::byte> bytes) override {
    if (domain != amdgpu::VmMemoryDomain::Local) {
      return amdgpu::VmAccessOutcome::Malformed;
    }
    memory_->read_block(
        address, std::span<uint8_t>(reinterpret_cast<uint8_t *>(bytes.data()), bytes.size()));
    return amdgpu::VmAccessOutcome::Complete;
  }

  amdgpu::VmAccessOutcome write(amdgpu::VmMemoryDomain domain, uint64_t address,
                                std::span<const std::byte> bytes) override {
    if (domain != amdgpu::VmMemoryDomain::Local) {
      return amdgpu::VmAccessOutcome::Malformed;
    }
    memory_->write_block(
        address,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size()));
    return amdgpu::VmAccessOutcome::Complete;
  }

  amdgpu::AtomicLoadResult atomic_load(amdgpu::VmMemoryDomain domain, uint64_t address,
                                       uint32_t width) override {
    if (domain != amdgpu::VmMemoryDomain::Local) {
      return {.outcome = amdgpu::VmAccessOutcome::Malformed};
    }
    if (!valid_atomic(address, width)) {
      return {.outcome = amdgpu::VmAccessOutcome::Malformed};
    }
    uint64_t observed = 0;
    const bool complete = memory_->atomic_modify(
        address, width, [&](const uint8_t *bytes) { std::memcpy(&observed, bytes, width); });
    return {.outcome =
                complete ? amdgpu::VmAccessOutcome::Complete : amdgpu::VmAccessOutcome::Faulted,
            .value = observed};
  }

  amdgpu::VmAccessOutcome atomic_store(amdgpu::VmMemoryDomain domain, uint64_t address,
                                       uint32_t width, uint64_t value) override {
    if (domain != amdgpu::VmMemoryDomain::Local) {
      return amdgpu::VmAccessOutcome::Malformed;
    }
    if (!valid_atomic(address, width)) {
      return amdgpu::VmAccessOutcome::Malformed;
    }
    const bool complete = memory_->atomic_modify(
        address, width, [&](uint8_t *bytes) { std::memcpy(bytes, &value, width); });
    return complete ? amdgpu::VmAccessOutcome::Complete : amdgpu::VmAccessOutcome::Faulted;
  }

  amdgpu::AtomicCompareExchangeResult compare_exchange(amdgpu::VmMemoryDomain domain,
                                                       uint64_t address, uint32_t width,
                                                       uint64_t expected,
                                                       uint64_t desired) override {
    if (domain != amdgpu::VmMemoryDomain::Local) {
      return {.outcome = amdgpu::VmAccessOutcome::Malformed};
    }
    if (!valid_atomic(address, width)) {
      return {.outcome = amdgpu::VmAccessOutcome::Malformed};
    }
    uint64_t observed = 0;
    bool exchanged = false;
    const bool complete = memory_->atomic_modify(address, width, [&](uint8_t *bytes) {
      std::memcpy(&observed, bytes, width);
      exchanged = observed == expected;
      if (exchanged) {
        std::memcpy(bytes, &desired, width);
      }
    });
    return {.outcome =
                complete ? amdgpu::VmAccessOutcome::Complete : amdgpu::VmAccessOutcome::Faulted,
            .observed = observed,
            .exchanged = exchanged};
  }

  std::byte *resolve_host_pointer(amdgpu::VmMemoryDomain domain, uint64_t address,
                                  std::size_t size) const override {
    if (domain != amdgpu::VmMemoryDomain::Local || !host_window_ || address < host_window_->base) {
      return nullptr;
    }
    const uint64_t offset = address - host_window_->base;
    if (offset > host_window_->size || size > host_window_->size - static_cast<size_t>(offset)) {
      return nullptr;
    }
    return const_cast<std::byte *>(host_bytes_.data()) + offset;
  }

private:
  static bool valid_atomic(uint64_t address, uint32_t width) {
    return (width == sizeof(uint16_t) || width == sizeof(uint32_t) || width == sizeof(uint64_t)) &&
           (address & (width - 1)) == 0;
  }

  amdgpu::GpuMemory *memory_;
  std::optional<HostWindow> host_window_;
  std::vector<std::byte> host_bytes_;
  mutable std::atomic<size_t> scratch_probe_bytes_{0};
};

} // namespace

// Fan-out is a property of the queue, not of the device. A queue registered
// directly against one command processor, as a test that wants that command
// processor's CUs to itself does, keeps the whole grid on that one XCD. Opting
// in is what spreads it; see FanoutQueueGridSpreadsOverAllXcds.
TEST(XcdDistributionTest, QueueWithoutFanoutKeepsGridOnOneXcd) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);
  ASSERT_EQ(fx.soc->all_cus().size(), kTotalCus);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  test::AqlQueue queue(fx.memory, cp);
  queue.dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), kTotalCus);

  size_t xcds_used = 0;
  for (auto count : counts) {
    xcds_used += count > 0 ? 1 : 0;
  }
  EXPECT_EQ(xcds_used, 1u) << "expected the whole grid confined to one XCD";

  // ...and it must be the XCD the queue was actually assigned to. Cardinality
  // alone would still pass if the grid ran on the wrong one.
  EXPECT_EQ(counts[assigned_xcd_index(*fx.soc, cp)], kTotalCus);
}

// A queue marked for fan-out spreads each dispatch over every XCD, round-robin
// one workgroup at a time. The permutation is part of the contract: kernels that
// swizzle their workgroup index for cache locality assume workgroup i runs on XCD
// i % num_xcds.
TEST(XcdDistributionTest, FanoutQueueGridSpreadsOverAllXcds) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);
  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), kTotalCus);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], kTotalCus / kTotalXcds) << "xcd" << xi;
  }
}

TEST(XcdDistributionTest, CuMaskRoutesGridAwayFromOwningXcd) {
  for (Threading threading : {Threading::Single, Threading::ThreadPerXcd}) {
    XcdDistributionFixture fx;
    ASSERT_NO_FATAL_FAILURE(fx.initialize(threading));
    auto *owner = fx.soc->xcd(3)->command_processor();
    auto queue = test::make_fanout_queue(fx.memory, owner);
    amdgpu::QueueCuSelection selected(std::in_place);
    selected->push_back(fx.soc->xcd(0)->command_processor()->compute_units().front());
    selected->push_back(fx.soc->xcd(7)->command_processor()->compute_units().front());
    owner->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, selected);
    selected->clear(); // The queue owns its selection independently of the caller.
    queue->dispatch(kKdAddr, 10 * kWavefrontSize, kWavefrontSize);
    queue->dispatch_with_barrier(kKdAddr, 6 * kWavefrontSize, kWavefrontSize);
    fx.engine->run();
    const auto counts = fx.soc->dispatched_workgroups_per_xcd();
    for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
      EXPECT_EQ(counts[xi], xi == 0 || xi == 7 ? 8u : 0u) << "xcd" << xi;
    }
  }
}

static void run_cu_mask_transition(Threading threading, bool explicit_barrier) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(threading));
  if (threading == Threading::ThreadPerXcd) {
    ASSERT_GT(fx.loaded.engine_config.num_threads, 1u);
  }

  auto *owner = fx.soc->xcd(0)->command_processor();
  auto queue = test::make_fanout_queue(fx.memory, owner);
  owner->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0,
                                std::vector{owner->compute_units().front()});

  // Change the mask and submit B when A begins on its owner's thread. A has
  // more workgroups than its one enabled CU can hold, so it remains in flight.
  // The plugin group serializes callbacks in both engine threading modes.
  constexpr uint32_t kFirstWgs = 256;
  constexpr uint32_t kSecondWgs = 6;
  auto plugin = std::make_unique<WorkgroupOrderPlugin>([&] {
    auto *target = fx.soc->xcd(7)->command_processor();
    owner->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0,
                                  std::vector{target->compute_units().front()});
    if (explicit_barrier) {
      hsa_kernel_dispatch_packet_t barrier{};
      barrier.header = HSA_PACKET_TYPE_BARRIER_AND | (1u << HSA_PACKET_HEADER_BARRIER);
      queue->submit(barrier);
      queue->dispatch(kKdAddr, kSecondWgs * kWavefrontSize, kWavefrontSize);
    } else {
      queue->dispatch_with_barrier(kKdAddr, kSecondWgs * kWavefrontSize, kWavefrontSize);
    }
  });
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  queue->dispatch(kKdAddr, kFirstWgs * kWavefrontSize, kWavefrontSize);
  fx.engine->run();

  const auto counts = fx.soc->dispatched_workgroups_per_xcd();
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], xi == 0 ? kFirstWgs : xi == 7 ? kSecondWgs : 0u) << "xcd" << xi;
    EXPECT_EQ(fx.soc->xcd(xi)->command_processor()->accepted_entry_count_for_test(
                  /*queue_id=*/1, /*process_id=*/0),
              explicit_barrier ? 3u : 2u)
        << "xcd" << xi << " must retain the queue history even when excluded by the CU mask";
  }
  const auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u);
  ASSERT_NE(order->last_completed(ids[0]), UINT64_MAX);
  ASSERT_NE(order->last_completed(ids[1]), UINT64_MAX);
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "the newly enabled XCD started B while A was still running on the previously enabled XCD";
}

TEST(XcdDistributionTest, CuMaskTransitionPreservesBarrierBitOrdering) {
  ASSERT_NO_FATAL_FAILURE(run_cu_mask_transition(Threading::Single, /*explicit_barrier=*/false));
}

TEST(XcdDistributionTest, CuMaskTransitionPreservesBarrierBitOrderingThreaded) {
  ASSERT_NO_FATAL_FAILURE(
      run_cu_mask_transition(Threading::ThreadPerXcd, /*explicit_barrier=*/false));
}

TEST(XcdDistributionTest, CuMaskTransitionPreservesBarrierPacketOrdering) {
  ASSERT_NO_FATAL_FAILURE(run_cu_mask_transition(Threading::Single, /*explicit_barrier=*/true));
}

TEST(XcdDistributionTest, CuMaskTransitionPreservesBarrierPacketOrderingThreaded) {
  ASSERT_NO_FATAL_FAILURE(
      run_cu_mask_transition(Threading::ThreadPerXcd, /*explicit_barrier=*/true));
}

TEST(XcdDistributionTest, EmptyCuMaskDefersFetchUntilQueueIsEnabled) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  auto *owner = fx.soc->xcd(0)->command_processor();
  auto queue = test::make_fanout_queue(fx.memory, owner);
  owner->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0,
                                amdgpu::QueueCuSelection(std::in_place));
  queue->dispatch(kKdAddr, kWavefrontSize, kWavefrontSize);
  (void)fx.engine->step();
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), 0u);
  owner->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, std::nullopt);
  fx.engine->run();
  counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), 1u);
}

TEST(XcdDistributionTest, FanoutPreservesAddressSpaceIdentityThroughEveryWave) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  auto vm_access = std::make_shared<SparseGpuVmAccess>(*fx.memory);
  const amdgpu::AddressSpaceHandle address_space =
      fx.soc->gpu_vm().register_translated(/*vmid=*/0, vm_access, vm_access);
  ASSERT_TRUE(address_space);

  auto plugin = std::make_unique<AddressSpaceIdentityPlugin>(address_space);
  auto *identity = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp, /*queue_id=*/1,
                                       test::AqlQueue::DEFAULT_RING_ADDR, address_space);

  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(fx.soc->xcd(xi)->command_processor()->queue_address_space_for_test(
                  /*queue_id=*/1, /*process_id=*/0),
              address_space)
        << "xcd" << xi << " lost the queue address-space identity";
  }

  queue->dispatch(kKdAddr, kTotalXcds * kWavefrontSize, kWavefrontSize);
  fx.engine->run();

  EXPECT_EQ(identity->workgroups(), kTotalXcds);
  EXPECT_TRUE(identity->retained());
  const auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], 1u) << "xcd" << xi << " did not execute its address-space shard";
    EXPECT_EQ(fx.soc->xcd(xi)->command_processor()->first_accepted_address_space_for_test(
                  /*queue_id=*/1, /*process_id=*/0),
              address_space)
        << "xcd" << xi << " lost the dispatch address-space identity";
  }
}

// The split must not depend on which XCD the queue landed on: rank is the XCD's
// own index, so the workgroup-to-XCD mapping is the same for every queue.
TEST(XcdDistributionTest, FanoutIsIndependentOfOwningXcd) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  // Ask for an ordinal that lands the queue on an XCD other than xcd0.
  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/3);
  ASSERT_NE(cp, nullptr);
  ASSERT_NE(cp, fx.soc->xcd(0)->command_processor());

  auto queue = test::make_fanout_queue(fx.memory, cp);
  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], kTotalCus / kTotalXcds) << "xcd" << xi;
  }
}

// A grid with fewer workgroups than XCDs still reaches one workgroup per XCD for
// as far as it goes; the remaining XCDs take an empty share. The empty shares are
// what keep every XCD's view of the queue in step, so ordering still works.
TEST(XcdDistributionTest, GridSmallerThanXcdCountSpreadsOnePerXcd) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);
  constexpr uint32_t kWgs = kTotalXcds - 3;
  queue->dispatch(kKdAddr, kWgs * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), kWgs);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], xi < kWgs ? 1u : 0u) << "xcd" << xi;
  }
}

TEST(XcdDistributionTest, EachShardNeedsOneCuThatFitsTheWholeWorkgroup) {
  struct Layout {
    uint32_t slots;
    uint32_t sgprs;
    uint32_t group_bytes;
    bool wgp = false;
    bool masked = false;
    uint32_t max_sgprs = 112;
    uint32_t max_vgprs = 256;
  };
  // XCD 0's second CU always has four slots. Vary its first CU so either
  // both lack slots, only the narrow CU has eight slots, or neither CU
  // has enough LDS. XCD 1 can run the group in all three cases.
  // In RDNA WGP mode the eight waves must fit on the same half of the
  // pair as the registers, including with both pairs explicitly enabled.
  constexpr Layout kLayouts[] = {{4, 112, 0},
                                 {8, 104, 0},
                                 {8, 112, 192 * 1024},
                                 {8, 104, 0, true},
                                 {8, 104, 0, true, true},
                                 {8, 64, 192 * 1024, false, false, 64, 256},
                                 {8, 112, 192 * 1024, false, false, 112, 128}};
  for (const std::string mode : {"functional", "clocked"}) {
    SCOPED_TRACE(mode);
    for (const auto &[slots, sgprs, group_bytes, wgp, masked, max_sgprs, max_vgprs] : kLayouts) {
      SCOPED_TRACE(testing::Message()
                   << slots << " slots, " << sgprs << " SGPRs, " << group_bytes << " bytes of LDS, "
                   << "WGP=" << wgp << ", masked=" << masked);
      const auto registers = [&](uint32_t scalar) {
        return std::format(
            R"({{"key":"sgprs_per_wf","value":"{}"}},{{"key":"vgprs_per_wf","value":"{}"}})",
            scalar, max_vgprs);
      };
      const std::string first_cu = R"({"key":"num_wf_slots","value":")" + std::to_string(slots) +
                                   R"("},)" + registers(sgprs);
      const std::string json = R"({
        "config_version":1,"max_ticks":100000,"num_threads":1,"exec_mode":")" +
                               mode + R"(",
        "vm":{"arch":")" + (wgp ? "rdna2" : "cdna5") +
                               R"("},"topology":{"root":{"name":"soc","type":"soc","children":[
          {"name":"vram","type":"gpu_memory"},
          {"name":"xcd0","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu0","type":"compute_unit","config":[)" +
                               first_cu + R"(]},
              {"name":"cu1","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"4"},)" +
                               registers(max_sgprs) + R"(]}]}]},
          {"name":"xcd1","type":"xcd","children":[
            {"name":"l2","type":"l2_cache"},{"name":"cp","type":"command_processor"},
            {"name":"se0","type":"shader_engine","children":[
              {"name":"cu[0:2]","type":"compute_unit","config":[
                {"key":"num_wf_slots","value":"8"},)" +
                               registers(max_sgprs) + R"(,
                {"key":"lds_size_kb","value":"320"}]}]}]}
        ]},"links":[
          {"pattern":"xcd[i].cp.req_[j] -> xcd[i].se0.cu[j].cpl","latency":1,"weight":2,
           "for_ranges":[{"var_name":"i","start":0,"end":2},{"var_name":"j","start":0,"end":2}]},
          {"pattern":"xcd[i].se0.cu[j].req -> xcd[i].l2.cpl_[j]","latency":1,"weight":10,
           "for_ranges":[{"var_name":"i","start":0,"end":2},{"var_name":"j","start":0,"end":2}]}
        ]}})";
      config::LoadedConfig loaded;
      ASSERT_TRUE(test::load_valid_config_from_string(json, loaded, 1));
      auto *soc = loaded.soc();
      auto *memory = loaded.memory();
      util::StringDiagnostic diagnostic;
      simdojo::SimulationEngine engine(loaded.engine_config);
      engine.topology().set_root(loaded.take_root());
      ASSERT_TRUE(loaded.wire_links(engine.topology(), diagnostic.emitter()).succeeded());
      ASSERT_TRUE(engine.create(diagnostic.emitter()).succeeded());
      using namespace rocjitsu::amdhsa;
      kernel_descriptor_t kd{};
      kd.kernel_code_entry_byte_offset = sizeof(kd);
      kd.group_segment_fixed_size = group_bytes;
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32,
                         1);
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, wgp);
      if (!wgp) {
        // gfx1250 wave32 needs twelve blocks for its 192 VGPRs and 106 SGPRs.
        RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                           11);
      }
      memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKdAddr);
      const auto end = build_s_endpgm(wgp ? IsaFamily::Rdna2 : IsaFamily::Cdna5);
      ASSERT_TRUE(end.succeeded());
      memory->write32(kKdAddr + sizeof(kd), end.value());
      auto *owner = soc->xcd(0)->command_processor();
      auto queue = test::make_fanout_queue(memory, owner);
      if (masked) {
        std::vector<amdgpu::ComputeUnitCore *> selected;
        soc->for_each_cu([&](auto *cu) { selected.push_back(cu); });
        owner->set_queue_cu_selection(1, 0, selected);
      }
      constexpr uint16_t kThreads = 8 * 32;
      queue->dispatch(kKdAddr, 2 * kThreads, kThreads);
      engine.run();

      const bool fits = max_sgprs >= 106 && max_vgprs >= 192;
      EXPECT_EQ(soc->dispatched_workgroups_per_xcd(), (std::vector<uint64_t>{0, fits ? 2u : 0u}));
      EXPECT_EQ(owner->queue_faulted_for_test(/*queue_id=*/1, /*process_id=*/0), !fits);
      EXPECT_EQ(memory->read64(test::AqlQueue::DEFAULT_READ_PTR_ADDR), fits ? 1u : 0u);
    }
  }
}

TEST(XcdDistributionTest, ClustersSkipXcdsWhereNoShaderEngineFitsThem) {
  for (bool include_xcd0 : {false, true}) {
    SCOPED_TRACE(testing::Message() << "include_xcd0=" << include_xcd0);
    Cdna5ScratchTopologyFixture fx;
    ASSERT_NO_FATAL_FAILURE(fx.initialize(simdojo::ExecMode::CLOCKED));
    auto *owner = fx.soc->xcd(0)->command_processor();
    auto queue = test::make_fanout_queue(fx.memory, owner);
    amdgpu::QueueCuSelection selected(std::in_place);
    if (include_xcd0) {
      // One CU on each of XCD 0's shader engines: five workgroups per engine.
      selected->push_back(fx.soc->xcd(0)->shader_engine(0)->compute_unit(0));
      selected->push_back(fx.soc->xcd(0)->shader_engine(1)->compute_unit(0));
    }
    // Two CUs on one of XCD 1's shader engines: ten workgroups.
    selected->push_back(fx.soc->xcd(1)->shader_engine(0)->compute_unit(0));
    selected->push_back(fx.soc->xcd(1)->shader_engine(0)->compute_unit(8));
    owner->set_queue_cu_selection(/*queue_id=*/1, /*process_id=*/0, selected);

    constexpr uint8_t kClusterSize = 8;
    queue->dispatch_clustered(kCdna5PlainKdAddr, 1, kClusterSize, kCdna5WavefrontSize, 0,
                              64 * 1024);
    fx.engine->run();

    const auto counts = fx.soc->dispatched_workgroups_per_xcd();
    for (uint32_t xi = 0; xi < fx.soc->num_xcds(); ++xi) {
      EXPECT_EQ(counts[xi], xi == 1 ? kClusterSize : 0u) << "xcd" << xi;
      EXPECT_FALSE(fx.soc->xcd(xi)->command_processor()->queue_faulted_for_test(
          /*queue_id=*/1, /*process_id=*/0))
          << "xcd" << xi;
    }
  }
}

TEST(XcdDistributionTest, RuntimeScratchClusterCanUseTheWiderPeer) {
  constexpr uint64_t kGfx1250KfdQueue = 0xF0010000, kGfx1250KfdDoorbell = 0xF0020000;
  for (uint32_t owner : {0u, 1u}) {
    SCOPED_TRACE(owner);
    Cdna5ScratchTopologyFixture fx;
    ASSERT_NO_FATAL_FAILURE(fx.initialize(simdojo::ExecMode::CLOCKED));
    fx.soc->xcd(0)->command_processor()->set_scratch_slots_per_cu(1);
    fx.soc->xcd(1)->command_processor()->set_scratch_slots_per_cu(32);
    amd_queue_v2_t queue_desc{};
    queue_desc.scratch_backing_memory_location = kDefaultScratchPool;
    // The ring provides 64 waves per engine and 64 private bytes per lane.
    queue_desc.compute_tmpring_size = 64u | ((64 * kCdna5WavefrontSize / 256) << 12);
    queue_desc.write_dispatch_id = 1;
    fx.memory->load_image(reinterpret_cast<const uint8_t *>(&queue_desc), sizeof(queue_desc),
                          kGfx1250KfdQueue);
    fx.memory->write64(kGfx1250KfdDoorbell, 1);
    amdgpu::AmdExtKernelDispatchPacket packet{};
    packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
    packet.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
    packet.setup = 1;
    packet.workgroup_size_x = 4 * kCdna5WavefrontSize;
    packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.cluster_count_x = packet.cluster_count_y = packet.cluster_count_z = 1;
    packet.cluster_size_x = 8;
    packet.cluster_size_y = packet.cluster_size_z = 1;
    packet.kernel_object = kCdna5ScratchKdAddr;
    fx.memory->load_image(reinterpret_cast<const uint8_t *>(&packet), sizeof(packet),
                          test::AqlQueue::DEFAULT_RING_ADDR);

    amdgpu::ComputeQueueConfig queue{};
    queue.queue_id = 1;
    queue.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
    queue.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
    queue.read_ptr_va = kGfx1250KfdQueue + offsetof(amd_queue_t, read_dispatch_id);
    queue.write_ptr_va = kGfx1250KfdQueue + offsetof(amd_queue_t, write_dispatch_id);
    queue.doorbell_va = kGfx1250KfdDoorbell;
    queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
    queue.uses_kfd_queue_abi = true;
    queue.xcd_fanout = true;
    auto *cp = fx.soc->xcd(owner)->command_processor();
    ASSERT_NE(cp->register_queue(std::move(queue)), 0u);
    amdgpu::QueueCuSelection selected(std::in_place);
    selected->push_back(fx.soc->xcd(0)->shader_engine(0)->compute_unit(0));
    selected->push_back(fx.soc->xcd(1)->shader_engine(0)->compute_unit(1));
    cp->set_queue_cu_selection(1, 0, selected);
    fx.engine->schedule_event_now(cp->doorbell_event());
    fx.engine->run();
    EXPECT_EQ(fx.memory->read64(kGfx1250KfdQueue + offsetof(amd_queue_t, read_dispatch_id)), 1u);
    EXPECT_EQ(fx.soc->dispatched_workgroups_per_xcd()[1], 8u);
    EXPECT_FALSE(cp->queue_faulted_for_test(1, 0));
  }
}

// A dispatch too small to reach every XCD still has to hold up a following
// barrier'd packet on the XCDs it never touched. Those XCDs only know the packet
// exists because fan-out gives them an empty share of it, so this is the case
// that breaks if empty shares are skipped as an optimization.
TEST(XcdDistributionTest, BarrierAfterSmallDispatchStillOrders) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  // Two workgroups: only two of the eight XCDs run any of it.
  queue->dispatch(kKdAddr, 2 * kWavefrontSize, kWavefrontSize);
  queue->dispatch_with_barrier(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "an XCD with no share of the first dispatch started the barrier'd one early";
}

// A one-workgroup grid is assigned to xcd0 even when another XCD owns the
// queue.  The owner therefore has an empty kernel shard, but it still has to
// publish that share, advance past the packet, and wait for grid-wide retirement
// before it exposes the completion signal or admits a barrier'd follower.
TEST(XcdDistributionTest, EmptyOwnerShardCompletesAndOrdersBarrieredFollower) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::ThreadPerXcd));

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  constexpr uint64_t kSignalAddr = 0x68000;
  constexpr uint32_t kSignalValueOffset = 8;
  fx.memory->write64(kSignalAddr + kSignalValueOffset, 1);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/3);
  ASSERT_NE(cp, nullptr);
  ASSERT_EQ(assigned_xcd_index(*fx.soc, cp), 3u);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  hsa_kernel_dispatch_packet_t first{};
  first.header = HSA_PACKET_TYPE_KERNEL_DISPATCH | (1u << HSA_PACKET_HEADER_BARRIER);
  first.setup = 1;
  first.workgroup_size_x = kWavefrontSize;
  first.workgroup_size_y = 1;
  first.workgroup_size_z = 1;
  first.grid_size_x = kWavefrontSize;
  first.grid_size_y = 1;
  first.grid_size_z = 1;
  first.kernel_object = kKdAddr;
  first.completion_signal.handle = kSignalAddr;
  queue->submit(first);
  queue->dispatch_with_barrier(kKdAddr, kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  EXPECT_EQ(fx.memory->read64(kSignalAddr + kSignalValueOffset), 0u)
      << "the empty owner shard prevented grid-wide completion publication";

  const auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(counts[0], 2u);
  for (uint32_t xi = 1; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], 0u) << "xcd" << xi << " unexpectedly received a workgroup";
  }

  const auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "the barrier'd follower started before the one-workgroup grid retired";
}

// A barrier packet whose dependency is still unsatisfied stops the owner from
// reading further, and that is the only thing holding the dispatch behind it
// back on every XCD. Barrier packets are never handed to peers -- only kernel
// shards are -- so a peer's replica would see Kernel/Kernel with nothing between
// them. If shards were issued at fetch time rather than gated on the owner
// getting past the barrier, every peer would run the second dispatch while the
// barrier was still stalled.
TEST(XcdDistributionTest, BarrierOnPriorDispatchOrdersEveryXcd) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  // The barrier waits on the first dispatch's own completion signal, so it clears
  // only once that dispatch has retired device-wide. amd_signal_t::value lives 8
  // bytes into the signal object.
  constexpr uint64_t kDepSignalAddr = 0x60000;
  constexpr uint32_t kSignalValueOffset = 8;
  fx.memory->write64(kDepSignalAddr + kSignalValueOffset, 1);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  hsa_kernel_dispatch_packet_t first{};
  first.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  first.setup = 1;
  first.workgroup_size_x = kWavefrontSize;
  first.workgroup_size_y = 1;
  first.workgroup_size_z = 1;
  first.grid_size_x = kTotalCus * kWavefrontSize;
  first.grid_size_y = 1;
  first.grid_size_z = 1;
  first.kernel_object = kKdAddr;
  first.completion_signal.handle = kDepSignalAddr;
  queue->submit(first);

  queue->barrier_and(kDepSignalAddr);
  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  // Both dispatches ran, spread over every XCD.
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), 2 * kTotalCus);

  auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u);
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "an XCD started the post-barrier dispatch before the barrier's dependency cleared";
}

// A packet that runs no shader has no grid to split, so every XCD gets the entry
// itself rather than a share of it. It is still one packet owed one completion:
// the copies carry no signal, or an IB would decrement its signal once per XCD.
TEST(XcdDistributionTest, FanoutReplicatesNonKernelPacketsButSignalsThemOnce) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  // amd_signal_t::value lives 8 bytes into the signal object. Not 1, so a signal
  // written rather than decremented is also visible.
  constexpr uint64_t kSignalAddr = 0x70000;
  constexpr uint32_t kSignalValueOffset = 8;
  constexpr uint64_t kInitialValue = 5;
  fx.memory->write64(kSignalAddr + kSignalValueOffset, kInitialValue);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);
  queue->pm4_ib(kSignalAddr);

  fx.engine->run();

  EXPECT_EQ(fx.memory->read64(kSignalAddr + kSignalValueOffset), kInitialValue - 1)
      << "a replicated packet must still signal once, not once per XCD";
}

// The replication itself. Every XCD must accept its share of the kernel and then
// the following IB.
//
// The acceptance count and first two packet kinds are read from each CP AFTER the
// run. Together they prove that the kernel and then the IB reached each queue
// without requiring them to coexist there: with one thread per XCD, a peer may
// legitimately retire its kernel shard before the owner fans out the IB behind it.
TEST(XcdDistributionTest, EveryXcdAcceptsNonKernelPacketsInQueueOrder) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::ThreadPerXcd));

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);
  queue->pm4_ib();

  fx.engine->run();

  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    auto *xcd_cp = fx.soc->xcd(xi)->command_processor();
    EXPECT_EQ(xcd_cp->accepted_entry_count_for_test(/*queue_id=*/1, /*process_id=*/0), 2u)
        << "xcd" << xi << " did not accept the kernel share and the IB behind it";
    const auto kinds =
        xcd_cp->first_accepted_entry_kinds_for_test(/*queue_id=*/1, /*process_id=*/0);
    EXPECT_EQ(kinds[0], amdgpu::DispatchPacketKind::Kernel)
        << "xcd" << xi << " did not accept the kernel share first";
    EXPECT_EQ(kinds[1], amdgpu::DispatchPacketKind::NonKernel)
        << "xcd" << xi << " did not accept the IB after the kernel share";
  }
}

// The mix that makes the replication load-bearing: a barrier'd kernel sitting
// behind a packet that runs no shader. A peer reads its ordering from the entries
// ahead of the barrier'd packet in its own queue, so unless the IB is placed there
// too the peer decides against a shorter prefix than the owner's.
TEST(XcdDistributionTest, BarrierdKernelBehindAnIbOrdersOnEveryXcd) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::ThreadPerXcd));

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);
  queue->pm4_ib();
  queue->dispatch_with_barrier(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), uint64_t{2} * kTotalCus);

  auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u) << "the IB runs no shader, so only the two kernels report workgroups";
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "an XCD started the barrier'd kernel while a peer still ran the one before the IB";
}

// Fan-out copies a dispatch id onto peer XCDs, and completion bookkeeping looks
// entries up by that id. If two XCDs could mint the same id, a peer holding both
// a shard of one dispatch and its own dispatch with the same id would credit
// workgroup completions to whichever it found first. Drive this through real
// dispatches on queues owned by different XCDs rather than the id counter alone.
TEST(XcdDistributionTest, DispatchIdsAreDisjointAcrossXcds) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  // One queue per XCD, so every XCD mints ids for dispatches of its own while
  // also holding shards minted by the other seven.
  std::vector<std::unique_ptr<test::AqlQueue>> queues;
  for (uint32_t qi = 0; qi < kTotalXcds; ++qi) {
    auto *cp = fx.soc->assign_queue_owner_cp(qi);
    ASSERT_NE(cp, nullptr);
    uint64_t ring = 0xF0000000ULL + qi * 0x100000ULL;
    // Distinct queue ids: a fan-out queue is replicated onto every XCD, and each
    // CP routes an incoming shard back by (queue_id, process_id).
    queues.push_back(test::make_fanout_queue(fx.memory, cp, /*queue_id=*/qi + 1, ring));
    queues.back()->dispatch(kKdAddr, kTotalXcds * kWavefrontSize, kWavefrontSize);
  }

  fx.engine->run();

  // Every dispatch must be distinguishable; a collision would have merged two of
  // them into one id and lost a completion.
  EXPECT_EQ(order->dispatch_count(), kTotalXcds);
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}),
            uint64_t{kTotalXcds} * kTotalXcds);
}

// Two fanned-out dispatches, the second carrying the AQL barrier bit. The barrier
// means no later packet starts until every preceding packet has completed, which
// for a fanned-out dispatch is a property of the whole grid: an XCD that finished
// its own share of the first dispatch must still not begin the second while a
// peer is running.
//
// Resource pressure cannot show this — these workgroups retire immediately and
// never fill the device — so observe the interleaving directly. Since fan-out
// gives every shard of a dispatch the same dispatch id, "first workgroup of the
// second dispatch placed anywhere" must come after "last workgroup of the first
// dispatch retired anywhere".
TEST(XcdDistributionTest, BarrierBitWaitsForEveryXcdsShare) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);
  queue->dispatch_with_barrier(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), uint64_t{2} * kTotalCus);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], 2 * (kTotalCus / kTotalXcds)) << "xcd" << xi;
  }

  // Fan-out shares one dispatch id per dispatch, so exactly two ids appear.
  auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u) << "expected exactly two distinct dispatch ids";
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "an XCD began the barrier'd dispatch before every XCD retired the previous one";
}

// Queue ownership still rotates across XCDs. With fan-out that no longer decides
// where the work runs, but it does spread ring reads and completion signalling.
TEST(XcdDistributionTest, QueuesRotateAcrossXcds) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);
  ASSERT_EQ(fx.soc->all_cus().size(), kTotalCus);

  constexpr uint32_t kWgsPerQueue = kCusPerXcd;
  std::vector<std::unique_ptr<test::AqlQueue>> queues;
  for (uint32_t qi = 0; qi < kTotalXcds; ++qi) {
    auto *cp = fx.soc->assign_queue_owner_cp(qi);
    ASSERT_NE(cp, nullptr);
    uint64_t ring = 0xF0000000ULL + qi * 0x100000ULL;
    queues.push_back(std::make_unique<test::AqlQueue>(fx.memory, cp, ring, 4096, ring + 0x10000,
                                                      ring + 0x10008, ring + 0x10010));
    queues.back()->dispatch(kKdAddr, kWgsPerQueue * kWavefrontSize, kWavefrontSize);
  }

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], kWgsPerQueue) << "xcd" << xi;
  }
}

// The counter is documented as a lifetime running total, so a second dispatch on
// the same queue must add to it rather than replace it. Both other tests submit
// one packet per command processor, so they would still pass if the counter were
// reset or overwritten per packet; this samples the histogram around the second
// dispatch and checks the delta as well as the accumulated total.
TEST(XcdDistributionTest, CounterAccumulatesAcrossDispatchesOnOneQueue) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);
  ASSERT_EQ(fx.soc->all_cus().size(), kTotalCus);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  const uint32_t xi = assigned_xcd_index(*fx.soc, cp);

  constexpr uint32_t kFirstWgs = kCusPerXcd;
  constexpr uint32_t kSecondWgs = kCusPerXcd / 2;

  test::AqlQueue queue(fx.memory, cp);
  queue.dispatch(kKdAddr, kFirstWgs * kWavefrontSize, kWavefrontSize);
  queue.dispatch(kKdAddr, kSecondWgs * kWavefrontSize, kWavefrontSize);
  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(counts[xi], kFirstWgs + kSecondWgs)
      << "counter must accumulate across packets, not restart per packet";
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}),
            uint64_t{kFirstWgs} + kSecondWgs);
}

// The id classes must stay disjoint across the 32-bit wrap, which
// DispatchIdsAreDisjointAcrossXcds cannot reach: it is ~2^29 dispatches per XCD
// away. The case that breaks is a non-power-of-two XCD count, which XcdShard
// explicitly permits -- letting the counter run off the end of the type keeps
// the classes disjoint only when the count divides 2^32. With stride 3, rank 0
// would step 4294967295 -> 2 and collide with rank 1's class.
TEST(XcdDistributionTest, DispatchIdClassesStayDisjointAcrossTheWrap) {
  using amdgpu::CommandProcessor;
  constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();

  for (uint32_t stride : {1u, 3u, 5u, 6u, 7u, 8u}) {
    // Walk each rank's class from just below the top, through the wrap, and on
    // past its restart, collecting every id any rank can produce there.
    std::map<uint32_t, uint32_t> owner_of_id;
    for (uint32_t rank = 0; rank < stride; ++rank) {
      const uint32_t base = 1 + rank;

      // Fast-forward to the last id of this class without enumerating it.
      const uint32_t last = base + ((kMax - base) / stride) * stride;
      ASSERT_LE(last, kMax);
      ASSERT_GT(last, kMax - stride) << "last really is the final id of the class";

      uint32_t id = last;
      for (int step = 0; step < 4; ++step) {
        EXPECT_EQ(id % stride, base % stride)
            << "stride " << stride << " rank " << rank << " left its residue class";
        auto [it, inserted] = owner_of_id.emplace(id, rank);
        EXPECT_TRUE(inserted || it->second == rank)
            << "stride " << stride << ": id " << id << " minted by rank " << rank << " and rank "
            << it->second;
        id = CommandProcessor::step_dispatch_id(id, base, stride);
      }
      // The wrap returns to the class's own base, never past the end of it.
      EXPECT_EQ(CommandProcessor::step_dispatch_id(last, base, stride), base)
          << "stride " << stride << " rank " << rank;
    }
  }
}

// Every other fan-out test leaves completion_signal at zero, so none of them
// enters fire_signal at all: the owner-only signalling rule is unexercised, and
// the barrier and plugin assertions would still pass if the user-visible signal
// were never written, or were written once per XCD.
//
// A fanned-out grid is split eight ways, so a signal fired per share would land
// eight decrements instead of one. Check the value itself, not just that it
// moved.
//
// Two independent mechanisms keep it at one: fan_out_dispatch() zeroes each
// peer's completion_signal, and drain_completions() fires only for the shard
// that is not a peer. Defeating either alone still yields one decrement, so this
// pins the property rather than either implementation of it.
void run_fanout_completion_signal(Threading threading, uint32_t dispatch_threads = 1) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(threading, dispatch_threads));
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);

  // amd_signal_t::value lives 8 bytes into the signal object.
  constexpr uint64_t kSignalAddr = 0x50000;
  constexpr uint32_t kSignalValueOffset = 8;
  constexpr uint64_t kInitialValue = 5;
  fx.memory->write64(kSignalAddr + kSignalValueOffset, kInitialValue);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  test::AqlQueue queue(fx.memory, cp, test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/true);

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = kWavefrontSize;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = kTotalCus * kWavefrontSize;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.kernel_object = kKdAddr;
  pkt.completion_signal.handle = kSignalAddr;
  queue.submit(pkt);

  fx.engine->run();

  // The grid really was spread, or this would prove nothing about fan-out.
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), kTotalCus);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    ASSERT_EQ(counts[xi], kTotalCus / kTotalXcds) << "xcd" << xi;
  }

  EXPECT_EQ(fx.memory->read64(kSignalAddr + kSignalValueOffset), kInitialValue - 1)
      << "the dispatch must decrement its completion signal once, not once per XCD";
}

TEST(XcdDistributionTest, FanoutFiresTheCompletionSignalExactlyOnce) {
  ASSERT_NO_FATAL_FAILURE(run_fanout_completion_signal(Threading::Single));
}

// The same, with one engine thread per XCD. On a single thread the XCD that
// completes the grid and the XCD that owns the signal are driven by the same
// drain loop, so the wake that rouses a parked owner is never actually needed.
// Here they are on different threads and it is.
TEST(XcdDistributionTest, FanoutFiresTheCompletionSignalExactlyOnceThreaded) {
  ASSERT_NO_FATAL_FAILURE(run_fanout_completion_signal(Threading::ThreadPerXcd));
}

TEST(XcdDistributionTest, SharedPoolFiresTheCompletionSignalExactlyOnceThreaded) {
  // Eight XCD engines share three pool workers and join their batches independently.
  ASSERT_NO_FATAL_FAILURE(
      run_fanout_completion_signal(Threading::ThreadPerXcd, /*dispatch_threads=*/4));
}

// The two ordering regressions above run on a single engine thread, where every
// XCD is driven by one drain loop and two command processors never actually run
// at the same time. That leaves the properties they check resting on an
// accident of the drain order: the cross-CP inbox lock ordering, the
// cross-thread shard handoff, and wake_all_xcds() rousing a peer parked behind a
// barrier are all unexercised.
//
// Re-run both with one thread per XCD. ExecutionPluginGroup already serializes
// the callbacks WorkgroupOrderPlugin records, so the observations stay valid.

TEST(XcdDistributionTest, DispatchIdsAreDisjointAcrossXcdsThreaded) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::ThreadPerXcd));
  ASSERT_GT(fx.loaded.engine_config.num_threads, 1u) << "fixture did not actually go concurrent";

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  // One queue per XCD, so the XCDs are opposing owners: each mints ids for its
  // own dispatches while concurrently holding shards minted by the other seven.
  std::vector<std::unique_ptr<test::AqlQueue>> queues;
  for (uint32_t qi = 0; qi < kTotalXcds; ++qi) {
    auto *cp = fx.soc->assign_queue_owner_cp(qi);
    ASSERT_NE(cp, nullptr);
    uint64_t ring = 0xF0000000ULL + qi * 0x100000ULL;
    queues.push_back(test::make_fanout_queue(fx.memory, cp, /*queue_id=*/qi + 1, ring));
    queues.back()->dispatch(kKdAddr, kTotalXcds * kWavefrontSize, kWavefrontSize);
  }

  fx.engine->run();

  EXPECT_EQ(order->dispatch_count(), kTotalXcds)
      << "two XCDs minted the same dispatch id and their completions merged";
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}),
            uint64_t{kTotalXcds} * kTotalXcds);
}

void run_threaded_fanout_barrier(uint32_t dispatch_threads) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::ThreadPerXcd, dispatch_threads));
  ASSERT_GT(fx.loaded.engine_config.num_threads, 1u) << "fixture did not actually go concurrent";

  auto plugin = std::make_unique<WorkgroupOrderPlugin>();
  auto *order = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);

  queue->dispatch(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);
  queue->dispatch_with_barrier(kKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), uint64_t{2} * kTotalCus);
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    EXPECT_EQ(counts[xi], 2 * (kTotalCus / kTotalXcds)) << "xcd" << xi;
  }

  auto ids = order->dispatch_ids();
  ASSERT_EQ(ids.size(), 2u) << "expected exactly two distinct dispatch ids";
  EXPECT_GT(order->first_dispatched(ids[1]), order->last_completed(ids[0]))
      << "an XCD began the barrier'd dispatch while a peer still ran the previous one";
}

TEST(XcdDistributionTest, BarrierBitWaitsForEveryXcdsShareThreaded) {
  ASSERT_NO_FATAL_FAILURE(run_threaded_fanout_barrier(/*dispatch_threads=*/1));
}

TEST(XcdDistributionTest, SharedPoolBarrierBitWaitsForEveryXcdsShareThreaded) {
  // Exercise barrier ordering when peer XCDs execute and join shared-pool work concurrently.
  ASSERT_NO_FATAL_FAILURE(run_threaded_fanout_barrier(/*dispatch_threads=*/4));
}

// One matched begin/end pair is owed per packet, not per share, and the pair
// spans the whole grid rather than the owner's part of it. The hard case is a
// grid smaller than the XCD count whose owner draws an empty share: begin cannot
// be pinned to the XCD that read the packet, because that XCD never places a
// workgroup, so it is claimed by whichever XCD places the grid's first one --
// while end stays with the owner. Threaded, so the two are genuinely different
// CPs on different threads and the claim is a real race rather than a formality.
TEST(XcdDistributionTest, FanoutReportsOneExecutionPairWhenTheOwnerShareIsEmpty) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(Threading::ThreadPerXcd));
  ASSERT_GT(fx.loaded.engine_config.num_threads, 1u) << "fixture did not actually go concurrent";

  auto plugin = std::make_unique<ExecutionSpanPlugin>();
  auto *span = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  // Fewer workgroups than XCDs, on a queue owned by an XCD past the end of the
  // grid, so the owner's share really is empty.
  constexpr uint32_t kWgs = 2;
  static_assert(kWgs < kTotalXcds, "the owner can only draw an empty share on a small grid");
  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/3);
  ASSERT_NE(cp, nullptr);
  const uint32_t owner_xcd = assigned_xcd_index(*fx.soc, cp);
  ASSERT_GE(owner_xcd, kWgs) << "the owning XCD must fall outside the grid for this test";

  auto queue = test::make_fanout_queue(fx.memory, cp);
  queue->dispatch(kKdAddr, kWgs * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), kWgs);
  ASSERT_EQ(counts[owner_xcd], 0u)
      << "the owning XCD was supposed to draw an empty share, so this proves nothing";

  auto begins = span->begins();
  auto ends = span->ends();
  ASSERT_EQ(begins.size(), 1u) << "a fanned-out dispatch owes exactly one execution begin";
  ASSERT_EQ(ends.size(), 1u) << "a fanned-out dispatch owes exactly one execution end";
  EXPECT_EQ(begins.front().dispatch_id, ends.front().dispatch_id)
      << "the begin and end must name the same dispatch";
  EXPECT_EQ(span->workgroups_completed(), kWgs);
  EXPECT_LT(begins.front().step, ends.front().step);
  EXPECT_GT(ends.front().step, span->last_workgroup_step())
      << "execution end was reported before the grid's last workgroup retired";
}

TEST(XcdDistributionTest, RuntimeQueueScratchUsesItsOwnBackingWithoutSyntheticAllocation) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  KfdProcess process(7);
  class Reporter : public amdgpu::MemoryFaultReporter {
  public:
    std::atomic_uint faults{0};
    void report_memory_fault(uint32_t, uint64_t, amdgpu::MemoryFaultCause) override {
      faults.fetch_add(1, std::memory_order_relaxed);
    }
  } reporter;
  amdgpu::LegacyGpuVmAdapter legacy_vm(fx.soc->gpu_vm(), fx.memory);
  const amdgpu::AddressSpaceHandle address_space =
      legacy_vm.register_address_space(process.process_id(), &process.page_table_,
                                       &process.page_table_mutex_, process.page_table_generation());
  ASSERT_TRUE(address_space);
  ASSERT_TRUE(legacy_vm.set_fault_reporter(address_space, &reporter));

  constexpr uint32_t kPrivateBytes = 16;
  constexpr size_t kScratchSize = kPrivateBytes * kWavefrontSize * kTotalCus;
  void *const mapping = mmap(nullptr, kScratchSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  auto release = [](void *address) { munmap(address, kScratchSize); };
  std::unique_ptr<void, decltype(release)> reservation(mapping, release);
  const uint64_t scratch_va = reinterpret_cast<uint64_t>(reservation.get());
  std::vector<uint8_t> backing(kScratchSize);
  process.map_pages(scratch_va, backing.data(), backing.size());
  std::atomic_uint allocations{0};
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    amdgpu::CommandProcessor *cp = fx.soc->xcd(xi)->command_processor();
    cp->set_scratch_backing_resolver([&](uint32_t) { return scratch_va; });
    cp->set_scratch_backing_allocator([&](uint32_t pid, uint64_t va, size_t size) {
      EXPECT_EQ(pid, process.process_id());
      EXPECT_EQ(va, scratch_va);
      EXPECT_EQ(size, backing.size());
      EXPECT_EQ(reporter.faults.load(std::memory_order_relaxed), 0u);
      if (allocations.load(std::memory_order_relaxed) == 0) {
        process.map_pages(va, backing.data(), backing.size());
        allocations.fetch_add(1, std::memory_order_relaxed);
      }
      return true;
    });
  }

  using namespace rocjitsu::amdhsa;
  struct alignas(64) Kernel {
    kernel_descriptor_t kd{};
    uint32_t endpgm = 0;
  } kernel;
  util::FailureOr<uint32_t> maybe_s_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(maybe_s_endpgm.succeeded());
  kernel.endpgm = maybe_s_endpgm.value();
  constexpr uint64_t kKernelVa = 0x20000;
  constexpr uint64_t kRingVa = 0x30000;
  constexpr uint64_t kQueueVa = 0x40000;
  kernel.kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  kernel.kd.private_segment_fixed_size = kPrivateBytes;
  RJ_AMDHSA_BITS_SET(kernel.kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                     3);
  RJ_AMDHSA_BITS_SET(kernel.kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                     1);
  alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
  hsa_kernel_dispatch_packet_t &pkt = ring[0];
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = kWavefrontSize;
  pkt.workgroup_size_y = pkt.workgroup_size_z = 1;
  pkt.grid_size_x = kTotalCus * kWavefrontSize;
  pkt.grid_size_y = pkt.grid_size_z = 1;
  pkt.kernel_object = kKernelVa;
  amd_queue_t queue_desc{};
  queue_desc.write_dispatch_id = 1;
  queue_desc.scratch_backing_memory_location = scratch_va;
  // CDNA4 WAVES counts slots per XCC. Restrict residency to the backing
  // provided by this queue; waves reuse those physical slots after completion.
  queue_desc.compute_tmpring_size =
      (kTotalCus / kTotalXcds) |
      ((1024 / isa_properties(rocjitsu::IsaFamily::Cdna4).compute_tmpring_wavesize_granule) << 12);
  process.map_pages(kKernelVa, &kernel, sizeof(kernel));
  process.map_pages(kRingVa, ring.data(), sizeof(ring));
  process.map_pages(kQueueVa, &queue_desc, sizeof(queue_desc));
  uint64_t doorbell = 1;
  amdgpu::ComputeQueueConfig hw{};
  hw.address_space = address_space;
  hw.process_id = process.process_id();
  hw.queue_id = 1;
  hw.ring_base_va = kRingVa;
  hw.ring_size = sizeof(ring);
  hw.read_ptr_va = kQueueVa + offsetof(amd_queue_t, read_dispatch_id);
  hw.write_ptr_va = kQueueVa + offsetof(amd_queue_t, write_dispatch_id);
  hw.doorbell_base = &doorbell;
  hw.doorbell_mode = amdgpu::QueueDoorbellMode::HostPolled;
  hw.uses_kfd_queue_abi = true;
  hw.xcd_fanout = true;
  amdgpu::CommandProcessor *cp = fx.soc->assign_queue_owner_cp(0);
  cp->register_queue(std::move(hw));
  fx.engine->schedule_event_now(cp->doorbell_event());
  fx.engine->run();

  EXPECT_EQ(queue_desc.read_dispatch_id, 1u);
  EXPECT_EQ(allocations.load(std::memory_order_relaxed), 0u);
  EXPECT_EQ(reporter.faults.load(std::memory_order_relaxed), 0u);
  for (uint64_t count : fx.soc->dispatched_workgroups_per_xcd()) {
    EXPECT_EQ(count, kTotalCus / kTotalXcds);
  }
  cp->unregister_queue(1, process.process_id());
  EXPECT_TRUE(legacy_vm.set_fault_reporter(address_space, nullptr));
  EXPECT_TRUE(legacy_vm.unregister_address_space(address_space));
}

// Scratch is the one resource a shard cannot size from its own share. A wave's
// scratch slot is indexed by its *grid-wide* workgroup id, so the high-index
// workgroups a peer XCD runs address the far end of the pool. Sizing the
// allocation from an XCD's own share would leave that end unbacked, and the
// allocator would then be re-entered mid-dispatch, remapping the pool VA out
// from under waves already spilling into it.
//
// Every fan-out test elsewhere uses a kernel with no scratch, so none of them
// reaches this path at all. Record what the allocator is actually asked for.
TEST(XcdDistributionTest, FanoutSizesScratchForTheWholeGridNotOneShare) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);

  constexpr uint32_t kPrivateBytes = 64;
  constexpr uint64_t kPerWave = uint64_t{kPrivateBytes} * kWavefrontSize;
  constexpr uint64_t kWavesPerWg = 1;
  constexpr uint64_t kGridWide = kPerWave * kTotalCus * kWavesPerWg;
  ASSERT_NO_FATAL_FAILURE(install_scratch_kernel(*fx.memory, kPrivateBytes));

  auto vm_access = std::make_shared<SparseGpuVmAccess>(
      *fx.memory,
      SparseGpuVmAccess::HostWindow{.base = kDefaultScratchPool, .size = 0, .extent = kGridWide});
  constexpr uint32_t kProcessId = 17;
  const amdgpu::AddressSpaceHandle address_space =
      fx.soc->gpu_vm().register_translated(kProcessId, vm_access, vm_access);
  ASSERT_TRUE(address_space);

  struct ScratchRequest {
    uint64_t gpu_va;
    size_t size;
  };
  std::vector<ScratchRequest> requests;
  std::mutex requests_mutex;
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    fx.soc->xcd(xi)->command_processor()->set_scratch_backing_allocator(
        [&, vm_access](uint32_t process_id, uint64_t gpu_va, size_t size) -> bool {
          {
            std::lock_guard<std::mutex> lock(requests_mutex);
            requests.push_back({gpu_va, size});
          }
          EXPECT_EQ(process_id, kProcessId);
          EXPECT_EQ(gpu_va, kDefaultScratchPool);
          return vm_access->provision_host_window(size);
        });
  }

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(
      fx.memory, cp, /*queue_id=*/1, test::AqlQueue::DEFAULT_RING_ADDR, address_space, kProcessId);
  queue->dispatch(kScratchKdAddr, kTotalCus * kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  // The grid really was spread, or the sizing claim below is untested.
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  for (uint32_t xi = 0; xi < kTotalXcds; ++xi) {
    ASSERT_EQ(counts[xi], kTotalCus / kTotalXcds) << "xcd" << xi;
  }

  ASSERT_FALSE(requests.empty()) << "the scratch path was never reached";

  // Every request is sized against the whole grid, not the requesting XCD's
  // share. This is the claim that matters: a wave's slot is indexed by its
  // grid-wide workgroup id, so a share-sized pool would be an eighth as large
  // and the workgroups above it would spill past the end of it.
  const uint64_t share_wide = kPerWave * (kTotalCus / kTotalXcds) * kWavesPerWg;
  for (const auto &request : requests) {
    EXPECT_EQ(request.size, kGridWide)
        << "scratch was sized from a shard's share rather than from the whole grid";
    EXPECT_NE(request.size, share_wide) << "sized from this XCD's own share";
  }

  EXPECT_EQ(requests.size(), kTotalXcds)
      << "each shard should ensure backing once before admitting waves";
}

// Every CP learns its fan-out rank from SoC::initialize(). Scratch addressing
// must consume that same immutable topology: keeping a separate frontend-owned
// XCC identity lets PCI/MES queues leave every CP at the default XCC zero and
// aliases corresponding wave slots across all eight XCDs.
TEST(XcdDistributionTest, Cdna5FanoutUsesDistinctScratchSlicesAcrossXcds) {
  Cdna5ScratchTopologyFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);

  auto plugin = std::make_unique<ScratchAddressPlugin>();
  auto *addresses = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);
  queue->dispatch(kCdna5ScratchKdAddr, kTotalXcds * kCdna5WavefrontSize, kCdna5WavefrontSize);

  fx.engine->run();

  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), kTotalXcds);
  for (uint32_t xcc = 0; xcc < kTotalXcds; ++xcc) {
    EXPECT_EQ(counts[xcc], 1u) << "xcd" << xcc;
  }

  ASSERT_EQ(addresses->scratch_bases().size(), kTotalXcds);
  const auto *xcd = fx.soc->xcd(0);
  ASSERT_EQ(xcd->num_shader_engines(), 2u);
  const auto *se = xcd->shader_engine(0);
  ASSERT_EQ(se->num_compute_units(), 16u);
  constexpr uint64_t kPerWave = 64 * kCdna5WavefrontSize;
  const uint64_t waves_per_se =
      static_cast<uint64_t>(se->num_compute_units()) * se->compute_unit(0)->scratch_slots_per_cu();
  const uint64_t xcc_stride = xcd->num_shader_engines() * waves_per_se * kPerWave;
  std::set<uint64_t> unique_bases;
  for (const auto &[workgroup, scratch_base] : addresses->scratch_bases()) {
    EXPECT_EQ(scratch_base, kDefaultScratchPool + workgroup * xcc_stride)
        << "workgroup " << workgroup << " must use its physical XCC scratch offset";
    unique_bases.insert(scratch_base);
  }
  EXPECT_EQ(unique_bases.size(), kTotalXcds)
      << "corresponding wave slots on different XCDs shared private memory";
}

TEST(XcdDistributionTest, ClockedScratchRotationKeepsXcdWaveSlotsDisjoint) {
  for (bool kfd : {false, true}) {
    // KFD advertises one engine per XCD, even though XCD 0 has two. A VM
    // queue has no ring geometry and the XCDs have different local strides.
    const std::string json = std::format(R"({{"config_version":1,"exec_mode":"clocked",
      "num_threads":1,"vm":{{"arch":"cdna5","gpu":{{"device":{{"num_sdma_engines":0,
      "num_shader_engines":1}}}}}},"topology":{{"root":{{"name":"soc","type":"soc","children":[
      {{"name":"vram","type":"gpu_memory"}},
      {{"name":"xcd0","type":"xcd","children":[{{"name":"cp","type":"command_processor"}},
       {{"name":"l2","type":"l2_cache"}},{{"name":"se[0:2]","type":"shader_engine","children":[
       {{"name":"cu","type":"compute_unit","config":[{{"key":"num_wf_slots","value":"4"}}]}}]}}]}},
      {{"name":"xcd1","type":"xcd","children":[{{"name":"cp","type":"command_processor"}},
       {{"name":"l2","type":"l2_cache"}},{{"name":"se[0:{}]","type":"shader_engine","children":[
       {{"name":"cu","type":"compute_unit","config":[{{"key":"num_wf_slots","value":"2"}}]}}]}}]}}
      ]}}}}}})",
                                         kfd ? 1 : 2);
    for (uint32_t owner : {0u, 1u}) {
      SCOPED_TRACE(testing::Message() << "KFD=" << kfd << ", owner=" << owner);
      Cdna5ScratchTopologyFixture fx;
      ASSERT_TRUE(test::load_valid_config_from_string(json, fx.loaded, 1));
      ASSERT_NO_FATAL_FAILURE(fx.initialize_loaded());
      auto plugin = std::make_unique<ScratchAddressPlugin>();
      auto *addresses = plugin.get();
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      ASSERT_TRUE(group->add(std::move(plugin)));
      fx.soc->set_plugin_group(group);

      constexpr uint64_t kQueue = 0xF0010000, kDoorbell = 0xF0020000;
      constexpr uint32_t kRingWavesPerXcc = 10;
      constexpr uint32_t kWaveBytes = 64 * kCdna5WavefrontSize;
      amd_queue_v2_t descriptor{};
      descriptor.scratch_backing_memory_location = kDefaultScratchPool;
      descriptor.compute_tmpring_size = kRingWavesPerXcc | ((kWaveBytes / 256) << 12);
      descriptor.write_dispatch_id = 1;
      fx.memory->load_image(reinterpret_cast<const uint8_t *>(&descriptor), sizeof(descriptor),
                            kQueue);
      fx.memory->write64(kDoorbell, 1);
      hsa_kernel_dispatch_packet_t pkt{};
      pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      pkt.setup = 1;
      pkt.workgroup_size_x = kCdna5WavefrontSize;
      pkt.workgroup_size_y = pkt.workgroup_size_z = 1;
      pkt.grid_size_x = 3 * kCdna5WavefrontSize;
      pkt.grid_size_y = pkt.grid_size_z = 1;
      pkt.kernel_object = kCdna5ScratchKdAddr;
      fx.memory->load_image(reinterpret_cast<const uint8_t *>(&pkt), sizeof(pkt),
                            test::AqlQueue::DEFAULT_RING_ADDR);
      amdgpu::ComputeQueueConfig queue{};
      queue.queue_id = 1;
      queue.ring_base_va = test::AqlQueue::DEFAULT_RING_ADDR;
      queue.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
      queue.read_ptr_va = kQueue + offsetof(amd_queue_t, read_dispatch_id);
      queue.write_ptr_va = kQueue + offsetof(amd_queue_t, write_dispatch_id);
      queue.doorbell_va = kDoorbell;
      queue.doorbell_mode = amdgpu::QueueDoorbellMode::VmPolled;
      queue.uses_kfd_queue_abi = kfd;
      queue.xcd_fanout = true;
      auto *cp = fx.soc->xcd(owner)->command_processor();
      ASSERT_NE(cp->register_queue(std::move(queue)), 0u);
      fx.engine->schedule_event_now(cp->doorbell_event());
      fx.engine->run();

      EXPECT_EQ(fx.memory->read64(kQueue + offsetof(amd_queue_t, read_dispatch_id)), 1u);
      ASSERT_EQ(addresses->scratch_bases().size(), 3u);
      std::set<uint64_t> distinct;
      for (const auto &[wg, address] : addresses->scratch_bases()) {
        EXPECT_GE(address, kDefaultScratchPool) << wg;
        if (kfd) {
          EXPECT_LE(address + kWaveBytes, kDefaultScratchPool + 2 * kRingWavesPerXcc * kWaveBytes);
        }
        distinct.insert(address);
      }
      EXPECT_EQ(distinct.size(), 3u);
      EXPECT_FALSE(cp->queue_faulted_for_test(1, 0));
    }
  }
}

TEST(XcdDistributionTest, Cdna5ScratchCapacityKeepsEveryCuAddressable) {
  Cdna5ScratchTopologyFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  auto *cp = fx.soc->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);
  ASSERT_EQ(cp->compute_units().size(), 32u);

  constexpr uint32_t kScratchSlotsPerCu = 32;
  constexpr uint32_t kCusPerShaderEngine = 16;
  constexpr uint32_t kScratchSlotsPerShaderEngine = kScratchSlotsPerCu * kCusPerShaderEngine;
  for (const auto *cu : cp->compute_units()) {
    EXPECT_EQ(cu->num_wf_slots(), 64u);
    EXPECT_EQ(cu->scratch_slots_per_cu(), kScratchSlotsPerCu);
    EXPECT_LT(cu->scratch_scoreboard_base(), kScratchSlotsPerShaderEngine);
    EXPECT_TRUE(
        cu->can_accept_workgroup(/*num_wfs=*/1, /*lds_bytes=*/0, kScratchSlotsPerShaderEngine));
  }

  auto *cu = cp->compute_units().front();
  std::vector<amdgpu::Wavefront *> scratch_waves;
  for (uint32_t slot = 0; slot < kScratchSlotsPerCu; ++slot) {
    auto *wave = cu->dispatch_wf(slot, /*pc=*/0, /*num_sgprs=*/1, /*num_vgprs=*/1,
                                 kCdna5WavefrontSize, kScratchSlotsPerShaderEngine);
    ASSERT_NE(wave, nullptr) << "scratch slot " << slot;
    scratch_waves.push_back(wave);
  }
  EXPECT_EQ(cu->dispatch_wf(kScratchSlotsPerCu, /*pc=*/0, /*num_sgprs=*/1, /*num_vgprs=*/1,
                            kCdna5WavefrontSize, kScratchSlotsPerShaderEngine),
            nullptr)
      << "scratch-backed residency exceeded the advertised per-CU capacity";

  auto *general_wave = cu->dispatch_wf(kScratchSlotsPerCu, /*pc=*/0, /*num_sgprs=*/1,
                                       /*num_vgprs=*/1, kCdna5WavefrontSize);
  ASSERT_NE(general_wave, nullptr)
      << "the scratch limit incorrectly removed a general execution slot";
  for (auto *wave : scratch_waves) {
    cu->free_wavefront_resources(*wave);
  }
  cu->free_wavefront_resources(*general_wave);
}

TEST(XcdDistributionTest, Cdna5QueueAdmissionCapsScratchButKeepsGeneralWaveSlots) {
  Cdna5ScratchTopologyFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  auto *cp = fx.soc->xcd(0)->command_processor();
  ASSERT_NE(cp, nullptr);

  auto plugin = std::make_unique<WaveSlotPlugin>();
  auto *slots = plugin.get();
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::move(plugin)));
  fx.soc->set_plugin_group(group);

  test::AqlQueue queue(fx.memory, cp);
  constexpr uint32_t kScratchWorkgroups = 1056; // More than 32 slots on each of 32 CUs.
  queue.dispatch(kCdna5ScratchKdAddr, kScratchWorkgroups * kCdna5WavefrontSize,
                 kCdna5WavefrontSize);
  constexpr uint32_t kGeneralWorkgroups = 2048; // Fill all 64 execution slots on each CU.
  queue.dispatch_with_barrier(kCdna5PlainKdAddr, kGeneralWorkgroups * kCdna5WavefrontSize,
                              kCdna5WavefrontSize);
  fx.engine->run();

  ASSERT_EQ(slots->stats().size(), 2u);
  const auto &scratch = slots->stats().begin()->second;
  EXPECT_EQ(scratch.dispatched, kScratchWorkgroups);
  EXPECT_EQ(scratch.completed, kScratchWorkgroups);
  EXPECT_LT(scratch.max_slot, 32u)
      << "scratch-backed waves escaped the 32-slot per-CU admission limit";

  const auto &general = std::next(slots->stats().begin())->second;
  EXPECT_EQ(general.dispatched, kGeneralWorkgroups);
  EXPECT_EQ(general.completed, kGeneralWorkgroups);
  EXPECT_GE(general.max_slot, 32u)
      << "the scratch limit reduced residency for a kernel without private memory";
}

/// The wave slots of the two compute units of a shader engine.
using EngineWaveSlots = std::array<uint32_t, 2>;

/// A gfx1250 SoC with one XCD per entry of @p xcds, each with one shader engine
/// per entry of its list, of two compute units that have those wave slots, and
/// 32 scratch IDs per compute unit. With @p wgps, each compute unit is a
/// single-CU WGP.
std::string cdna5_xcds(const std::vector<std::vector<EngineWaveSlots>> &xcds, bool wgps) {
  std::string children;
  for (size_t xcd = 0; xcd < xcds.size(); ++xcd) {
    std::string engines;
    for (size_t se = 0; se < xcds[xcd].size(); ++se) {
      std::string cus;
      for (uint32_t cu = 0; cu < 2; ++cu) {
        const std::string entry = std::format(R"({{"name": "cu{}", "type": "compute_unit",
            "config": [{{"key": "num_wf_slots", "value": "{}"}}]}})",
                                              cu, xcds[xcd][se][cu]);
        cus += (cu == 0 ? "" : ", ") +
               (wgps ? std::format(R"({{"name": "wgp{}", "type": "wgp", "children": [{}]}})", cu,
                                   entry)
                     : entry);
      }
      engines += std::format(R"(, {{"name": "se{}", "type": "shader_engine", "children": [{}]}})",
                             se, cus);
    }
    children += std::format(R"(, {{"name": "xcd{}", "type": "xcd", "children": [
        {{"name": "l2", "type": "l2_cache"}}, {{"name": "cp", "type": "command_processor"}}{}]}})",
                            xcd, engines);
  }
  return R"({"config_version": 1, "num_threads": 1, "vm": {"arch": "cdna5", "gpu": {"device":
      {"num_sdma_engines": 0, "max_slots_scratch_cu": 32}}},
      "topology": {"root": {"name": "soc", "type": "soc", "children": [
        {"name": "vram", "type": "gpu_memory"})" +
         children + R"(]}, "links": []}})";
}

/// cdna5_xcds() with one shader engine per XCD, whose compute units have the
/// wave slots of that XCD's entry of @p wave_slots.
std::string cdna5_one_engine_xcds(const std::vector<EngineWaveSlots> &wave_slots, bool wgps) {
  std::vector<std::vector<EngineWaveSlots>> xcds;
  for (const EngineWaveSlots &slots : wave_slots) {
    xcds.push_back({slots});
  }
  return cdna5_xcds(xcds, wgps);
}

/// A gfx1250 kernel that keeps each work-item's flat ID plus 1 in its private
/// memory while every lane of the grid stores its own, then stores what it
/// reloads at that index of the array that its first kernel argument points
/// to.
/// @details Each lane stores the value to scratch, writes it back to the
/// device and adds 1 to the counter at kernel argument byte 16. It waits until
/// the counter reaches the second kernel argument, the grid's lane count, then
/// invalidates its caches and reloads the value. Two waves that share a
/// scratch slot overwrite each other's values before either reloads.
/// Workgroups have one 32-lane wave.
std::vector<uint32_t> cdna5_scratch_round_trip_kernel() {
  constexpr uint8_t kTtmp9 = 117;      // Workgroup ID X.
  constexpr uint16_t kInlineInt = 128; // Source operand selector of the integer 0.
  constexpr uint8_t kNull = amdgpu::kModernNullSelector;
  constexpr uint8_t kScopeDevice = 2;
  constexpr uint32_t kCounterOffset = 16;
  std::vector<uint32_t> code;
  const auto append = [&](const auto &words) {
    code.insert(code.end(), words.begin(), words.end());
  };
  // s[4:5] = output address. s6 = lanes in the grid.
  append(cdna5::build_smem(cdna5::kSLoadB128Smem, {.sbase = 0, .sdata = 4, .soffset = kNull}));
  append(cdna5::build_sopp(cdna5::kSWaitKmcntSopp, {.simm16 = 0}));
  // v1 = flat ID = workgroup ID * 32 + v0. v2 = v1 + 1. v6 = 0. v7 = 1.
  append(cdna5::build_sop2(cdna5::kSLshlB32Sop2,
                           {.ssrc0 = kTtmp9, .ssrc1 = kInlineInt + 5, .sdst = 8}));
  append(cdna5::build_vop2(cdna5::kVAddNcU32Vop2, {.src0 = 8, .vsrc1 = 0, .vdst = 1}));
  append(cdna5::build_vop2(cdna5::kVAddNcU32Vop2, {.src0 = kInlineInt + 1, .vsrc1 = 1, .vdst = 2}));
  append(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = kInlineInt, .vdst = 6}));
  append(cdna5::build_vop1(cdna5::kVMovB32Vop1, {.src0 = kInlineInt + 1, .vdst = 7}));
  // Store v2 to private memory and write it back to the device.
  append(cdna5::build_vscratch(cdna5::kScratchStoreB32Vscratch, {.saddr = kNull, .vsrc = 2}));
  append(cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
  append(cdna5::build_vglobal(cdna5::kGlobalWbVglobal, {.scope = kScopeDevice}));
  append(cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
  // Count this lane, then poll the counter until it reaches s6.
  append(cdna5::build_vglobal(
      cdna5::kGlobalAtomicAddU32Vglobal,
      {.saddr = 0, .scope = kScopeDevice, .vsrc = 7, .vaddr = 6, .ioffset = kCounterOffset}));
  append(cdna5::build_sopp(cdna5::kSWaitStorecntSopp, {.simm16 = 0}));
  const size_t poll = code.size();
  append(cdna5::build_vglobal(cdna5::kGlobalAtomicAddU32Vglobal, {.saddr = 0,
                                                                  .vdst = 5,
                                                                  .scope = kScopeDevice,
                                                                  .th = 1,
                                                                  .vsrc = 6,
                                                                  .vaddr = 6,
                                                                  .ioffset = kCounterOffset}));
  append(cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
  // VCC = lanes that read a count below s6.
  append(cdna5::build_vopc(cdna5::kVCmpGtU32Vopc, {.src0 = 6, .vsrc1 = 5}));
  const auto back =
      static_cast<int16_t>(static_cast<int64_t>(poll) - static_cast<int64_t>(code.size() + 1));
  append(cdna5::build_sopp(cdna5::kSCbranchVccnzSopp, {.simm16 = static_cast<uint16_t>(back)}));
  // Drop cached copies of private memory, then reload v2 into v3.
  append(cdna5::build_vglobal(cdna5::kGlobalInvVglobal, {.scope = kScopeDevice}));
  append(cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
  append(cdna5::build_vscratch(cdna5::kScratchLoadB32Vscratch, {.saddr = kNull, .vdst = 3}));
  append(cdna5::build_sopp(cdna5::kSWaitLoadcntSopp, {.simm16 = 0}));
  // v4 = v1 * 4.
  append(
      cdna5::build_vop2(cdna5::kVLshlrevB32Vop2, {.src0 = kInlineInt + 2, .vsrc1 = 1, .vdst = 4}));
  append(cdna5::build_vglobal(cdna5::kGlobalStoreB32Vglobal, {.saddr = 4, .vsrc = 3, .vaddr = 4}));
  append(cdna5::build_sopp(cdna5::kSEndpgmSopp));
  return code;
}

/// Run one 32-lane workgroup per XCD of the gfx1250 SoC @p config on a fan-out
/// queue without a queue-provided scratch stride. Each workgroup stores its
/// lanes' values to scratch and reloads them once every lane of the grid has
/// stored. Expect XCD i to have @p engines[i] shader engines with a per-engine
/// scratch bound of @p bounds[i], every XCD to provision the same pool, and
/// every lane to reload its own value.
void expect_cdna5_fanout_scratch_round_trip(const std::string &config,
                                            std::span<const uint32_t> engines,
                                            std::span<const uint32_t> bounds) {
  XcdDistributionFixture fx;
  ASSERT_TRUE(test::load_valid_config_from_string(config, fx.loaded, 1));
  ASSERT_NO_FATAL_FAILURE(fx.initialize_loaded());
  const auto num_xcds = static_cast<uint32_t>(bounds.size());
  ASSERT_EQ(fx.soc->num_xcds(), num_xcds);
  for (uint32_t xcd = 0; xcd < num_xcds; ++xcd) {
    ASSERT_EQ(fx.soc->xcd(xcd)->num_shader_engines(), engines[xcd]);
    ASSERT_EQ(fx.soc->xcd(xcd)->command_processor()->scratch_waves_per_se(), bounds[xcd]);
  }

  using namespace rocjitsu::amdhsa;
  constexpr uint64_t kKernelAddress = 0x50000;
  constexpr uint64_t kArgumentsAddress = 0x60000;
  constexpr uint64_t kOutputAddress = 0x61000;
  const uint32_t lanes = num_xcds * kCdna5WavefrontSize;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kd);
  kd.private_segment_fixed_size = 4;
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties,
                     KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR, 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_PRIVATE_SEGMENT, 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 2);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_SGPR_WORKGROUP_ID_X, 1);
  const std::vector<uint32_t> code = cdna5_scratch_round_trip_kernel();
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernelAddress);
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(code.data()),
                        code.size() * sizeof(uint32_t), kKernelAddress + sizeof(kd));
  const std::array<uint64_t, 3> arguments = {kOutputAddress, lanes, 0};
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(arguments.data()), sizeof(arguments),
                        kArgumentsAddress);

  // The memory is already backed, so the allocator only records each XCD's
  // pool size.
  std::vector<std::vector<size_t>> pool_sizes(num_xcds);
  for (uint32_t xcd = 0; xcd < num_xcds; ++xcd) {
    fx.soc->xcd(xcd)->command_processor()->set_scratch_backing_allocator(
        [&pool_sizes, xcd](uint32_t, uint64_t, size_t size) {
          pool_sizes[xcd].push_back(size);
          return true;
        });
  }
  auto *cp = fx.soc->xcd(0)->command_processor();
  auto queue = test::make_fanout_queue(fx.memory, cp);
  queue->dispatch(kKernelAddress, lanes, kCdna5WavefrontSize, kArgumentsAddress);
  fx.engine->run();

  EXPECT_EQ(fx.soc->dispatched_workgroups_per_xcd(), std::vector<uint64_t>(num_xcds, 1));
  EXPECT_FALSE(cp->queue_faulted_for_test(1, 0));
  // Every XCD sizes the pool for the device: as many engines per XCD as the
  // XCD with the most, each with the largest bound. A queue without a
  // scratch wave size gives each wave a 1 KiB slice.
  const uint64_t slots = uint64_t{num_xcds} * std::ranges::max(engines) * std::ranges::max(bounds);
  ASSERT_FALSE(pool_sizes[0].empty());
  const size_t pool_size = pool_sizes[0][0];
  EXPECT_EQ(pool_size, slots * 1024u);
  for (uint32_t xcd = 0; xcd < num_xcds; ++xcd) {
    EXPECT_FALSE(pool_sizes[xcd].empty()) << "XCD " << xcd;
    for (const size_t size : pool_sizes[xcd]) {
      EXPECT_EQ(size, pool_size) << "XCD " << xcd;
    }
  }
  for (uint32_t workgroup = 0; workgroup < num_xcds; ++workgroup) {
    uint32_t wrong = 0;
    for (uint32_t lane = 0; lane < kCdna5WavefrontSize; ++lane) {
      const uint32_t id = workgroup * kCdna5WavefrontSize + lane;
      wrong += fx.memory->read32(kOutputAddress + id * sizeof(uint32_t)) != id + 1;
    }
    EXPECT_EQ(wrong, 0u) << "workgroup " << workgroup << " read another's private memory";
  }
}

// Without a queue-provided stride, every XCD's scratch slots start at its
// index times the device's largest per-engine bound. With each XCD's own
// bound, XCD 2's slots (2 x 60) and XCD 3's (3 x 40) would both start at 120.
TEST(XcdDistributionTest, Cdna5FanoutScratchStrideIsTheLargestXcdBound) {
  for (const bool wgps : {false, true}) {
    SCOPED_TRACE(wgps ? "single-CU WGPs" : "compute units");
    expect_cdna5_fanout_scratch_round_trip(
        cdna5_one_engine_xcds({{{32, 32}}, {{32, 32}}, {{28, 28}}, {{8, 8}}}, wgps),
        std::array<uint32_t, 4>{1, 1, 1, 1}, std::array<uint32_t, 4>{64, 64, 60, 40});
  }
}

// Every XCD's scratch slots also start at its index times the device's
// largest shader-engine count, and every XCD sizes the pool with it. With
// each XCD's own count, XCD 1's first engine (1 x 2 x 64) and XCD 2
// (2 x 1 x 64) would both start at slot 128, and XCDs 0, 2 and 3 would size
// a pool of 4 x 1 x 64 slots.
TEST(XcdDistributionTest, Cdna5FanoutScratchUsesTheLargestXcdEngineCount) {
  for (const bool wgps : {false, true}) {
    SCOPED_TRACE(wgps ? "single-CU WGPs" : "compute units");
    expect_cdna5_fanout_scratch_round_trip(
        cdna5_xcds({{{32, 32}}, {{32, 32}, {32, 32}}, {{28, 28}}, {{16, 16}}}, wgps),
        std::array<uint32_t, 4>{1, 2, 1, 1}, std::array<uint32_t, 4>{64, 64, 60, 48});
  }
}

// XCD 0 models three shader engines and XCD 1 models one. Each XCD gets its
// own part of the runtime ring, split across three engines for placement.
TEST(XcdDistributionTest, RuntimeScratchStaysInTheRingWhicheverXcdOwnsTheQueue) {
  struct Ring {
    IsaFamily arch;
    uint32_t advertised_engines;
    uint32_t waves;
    bool valid;
  };
  const Ring rings[] = {
      {IsaFamily::Cdna5, 1, 64, true}, // Per advertised engine: 21 slots per modeled engine.
      {IsaFamily::Cdna3, 1, 64, true}, // Per XCC: 21 slots, one wave left unused.
      {IsaFamily::Cdna3, 2, 63,
       false}, // Divisible by three modeled engines, but not two advertised.
      {IsaFamily::Cdna3, 1, 2, false}, // Valid per XCC, too small for one slot per engine.
  };
  for (const auto &[arch, advertised_engines, waves, valid] : rings) {
    const bool cdna5 = arch == IsaFamily::Cdna5;
    SCOPED_TRACE(testing::Message() << (cdna5 ? "gfx1250" : "gfx942") << ", " << advertised_engines
                                    << " advertised engines, " << waves << " waves");
    const std::string compute_unit = R"({"name": "cu0", "type": "compute_unit"})";
    const std::string json = std::format(
        R"({{"config_version": 1, "num_threads": 1, "vm": {{"arch": "{1}", "gpu": {{"device":
      {{"num_sdma_engines": 0, "num_shader_engines": {2}}}}}}},
      "topology": {{"root": {{"name": "soc", "type": "soc", "children": [
        {{"name": "vram", "type": "gpu_memory"}},
        {{"name": "xcd0", "type": "xcd", "children": [
          {{"name": "l2", "type": "l2_cache"}}, {{"name": "cp", "type": "command_processor"}},
          {{"name": "se0", "type": "shader_engine", "children": [{0}]}},
          {{"name": "se[1:3]", "type": "shader_engine", "children": [{0}]}}]}},
        {{"name": "xcd1", "type": "xcd", "children": [
          {{"name": "l2", "type": "l2_cache"}}, {{"name": "cp", "type": "command_processor"}},
          {{"name": "se0", "type": "shader_engine", "children": [
            {{"name": "cu[0:3]", "type": "compute_unit"}}]}}]}}]}}, "links": []}}}})",
        compute_unit, cdna5 ? "cdna5" : "cdna3", advertised_engines);
    const uint32_t wave_size = cdna5 ? kCdna5WavefrontSize : kWavefrontSize;
    constexpr uint32_t kWaveBytes = 1024;
    constexpr uint32_t kXccs = 2;
    const size_t ring_bytes = size_t{kXccs} * waves * kWaveBytes * (cdna5 ? advertised_engines : 1);
    for (uint32_t owner = 0; owner < kXccs; ++owner) {
      SCOPED_TRACE(owner);
      // The fixture's doorbell poller must stop before its backing leaves scope.
      uint64_t doorbell = 1;
      XcdDistributionFixture fx;
      ASSERT_TRUE(test::load_valid_config_from_string(json, fx.loaded, 1));
      ASSERT_NO_FATAL_FAILURE(fx.initialize_loaded());
      ASSERT_EQ(fx.soc->num_xcds(), kXccs);
      ASSERT_EQ(fx.soc->xcd(0)->num_shader_engines(), 3u);
      ASSERT_EQ(fx.soc->xcd(1)->num_shader_engines(), 1u);
      KfdProcess process(7);
      class Reporter : public amdgpu::MemoryFaultReporter {
      public:
        std::atomic_uint faults{0};
        void report_memory_fault(uint32_t, uint64_t, amdgpu::MemoryFaultCause) override {
          faults.fetch_add(1, std::memory_order_relaxed);
        }
      } reporter;
      amdgpu::LegacyGpuVmAdapter legacy_vm(fx.soc->gpu_vm(), fx.memory);
      const amdgpu::AddressSpaceHandle address_space = legacy_vm.register_address_space(
          process.process_id(), &process.page_table_, &process.page_table_mutex_,
          process.page_table_generation());
      ASSERT_TRUE(address_space);
      ASSERT_TRUE(legacy_vm.set_fault_reporter(address_space, &reporter));

      // Only the ring is mapped; the reservation past it is not.
      void *const mapping =
          mmap(nullptr, 2 * ring_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      ASSERT_NE(mapping, MAP_FAILED);
      auto release = [ring_bytes](void *address) { munmap(address, 2 * ring_bytes); };
      std::unique_ptr<void, decltype(release)> reservation(mapping, release);
      const uint64_t scratch_va = reinterpret_cast<uint64_t>(reservation.get());
      std::vector<uint8_t> backing(ring_bytes);
      process.map_pages(scratch_va, backing.data(), backing.size());

      using namespace rocjitsu::amdhsa;
      struct alignas(64) Kernel {
        kernel_descriptor_t kd{};
        uint32_t endpgm = 0;
      } kernel;
      const util::FailureOr<uint32_t> endpgm = build_s_endpgm(arch);
      ASSERT_TRUE(endpgm.succeeded());
      kernel.endpgm = endpgm.value();
      kernel.kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
      kernel.kd.private_segment_fixed_size = kWaveBytes / wave_size;
      RJ_AMDHSA_BITS_SET(kernel.kd.kernel_code_properties,
                         KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, cdna5);
      constexpr uint64_t kKernelVa = 0x20000;
      constexpr uint64_t kRingVa = 0x30000;
      constexpr uint64_t kQueueVa = 0x40000;
      alignas(64) std::array<hsa_kernel_dispatch_packet_t, 64> ring{};
      hsa_kernel_dispatch_packet_t &pkt = ring[0];
      pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
      pkt.setup = 1;
      pkt.workgroup_size_x = wave_size;
      pkt.workgroup_size_y = pkt.workgroup_size_z = 1;
      pkt.grid_size_x = kXccs * wave_size;
      pkt.grid_size_y = pkt.grid_size_z = 1;
      pkt.kernel_object = kKernelVa;
      amd_queue_t queue_desc{};
      queue_desc.write_dispatch_id = 1;
      queue_desc.scratch_backing_memory_location = scratch_va;
      queue_desc.compute_tmpring_size =
          waves | ((kWaveBytes / isa_properties(arch).compute_tmpring_wavesize_granule) << 12);
      process.map_pages(kKernelVa, &kernel, sizeof(kernel));
      process.map_pages(kRingVa, ring.data(), sizeof(ring));
      process.map_pages(kQueueVa, &queue_desc, sizeof(queue_desc));
      amdgpu::ComputeQueueConfig hw{};
      hw.address_space = address_space;
      hw.process_id = process.process_id();
      hw.queue_id = 1;
      hw.ring_base_va = kRingVa;
      hw.ring_size = sizeof(ring);
      hw.read_ptr_va = kQueueVa + offsetof(amd_queue_t, read_dispatch_id);
      hw.write_ptr_va = kQueueVa + offsetof(amd_queue_t, write_dispatch_id);
      hw.doorbell_base = &doorbell;
      hw.doorbell_mode = amdgpu::QueueDoorbellMode::HostPolled;
      hw.uses_kfd_queue_abi = true;
      hw.xcd_fanout = true;
      amdgpu::CommandProcessor *cp = fx.soc->xcd(owner)->command_processor();
      cp->register_queue(std::move(hw));
      fx.engine->schedule_event_now(cp->doorbell_event());
      fx.engine->run();

      EXPECT_EQ(queue_desc.read_dispatch_id, valid ? 1u : 0u);
      EXPECT_EQ(reporter.faults.load(std::memory_order_relaxed), 0u);
      EXPECT_EQ(fx.soc->dispatched_workgroups_per_xcd(),
                std::vector<uint64_t>(kXccs, valid ? 1 : 0));
      bool faulted = false;
      fx.soc->for_each_cp([&](amdgpu::CommandProcessor *xcd_cp) {
        faulted |= xcd_cp->queue_faulted_for_test(1, process.process_id());
      });
      EXPECT_EQ(faulted, !valid);
      cp->unregister_queue(1, process.process_id());
      EXPECT_TRUE(legacy_vm.set_fault_reporter(address_space, nullptr));
      EXPECT_TRUE(legacy_vm.unregister_address_space(address_space));
    }
  }
}

// Model a spill as soon as each wave is admitted, without relying on host
// scheduling to place the spill before another XCD grows the shared pool.
TEST(XcdDistributionTest, GrowingScratchPreservesAlreadyAdmittedWaves) {
  for (const bool cdna5 : {false, true}) {
    SCOPED_TRACE(cdna5 ? "gfx1250 physical scratch slots" : "gfx950 logical scratch slots");
    XcdDistributionFixture fx;
    ASSERT_NO_FATAL_FAILURE(fx.initialize(
        Threading::Single, 1, cdna5 ? test::config_path("gfx1250_mi455x.json") : CONFIG_PATH));
    const auto &cus = fx.soc->all_cus();
    ASSERT_FALSE(cus.empty());
    const uint32_t wave_size = cus.front()->wf_size();
    const uint32_t total_cus = static_cast<uint32_t>(cus.size());
    constexpr uint32_t kPrivateBytes = 64;
    const size_t per_wave = kPrivateBytes * wave_size;
    size_t scratch_slots = total_cus;
    if (cdna5) {
      scratch_slots = 0;
      for (const auto *cu : cus) {
        scratch_slots += cu->scratch_slots_per_cu();
      }
    }
    const size_t pool_bytes = per_wave * scratch_slots;
    ASSERT_NO_FATAL_FAILURE(
        install_scratch_kernel(*fx.memory, kPrivateBytes,
                               cdna5 ? rocjitsu::IsaFamily::Cdna5 : rocjitsu::IsaFamily::Cdna4));

    // A preceding dispatch left enough backing for the first wave, but not the
    // new grid. Provision the missing tail before admitting any new waves.
    auto vm_access = std::make_shared<SparseGpuVmAccess>(
        *fx.memory, SparseGpuVmAccess::HostWindow{
                        .base = kDefaultScratchPool, .size = per_wave, .extent = pool_bytes});
    constexpr uint32_t kProcessId = 17;
    const auto address_space =
        fx.soc->gpu_vm().register_translated(kProcessId, vm_access, vm_access);
    ASSERT_TRUE(address_space);
    uint32_t allocations = 0;
    for (uint32_t xi = 0; xi < fx.soc->num_xcds(); ++xi) {
      auto *cp = fx.soc->xcd(xi)->command_processor();
      cp->set_scratch_backing_allocator([&](uint32_t, uint64_t gpu_va, size_t size) {
        EXPECT_EQ(gpu_va, kDefaultScratchPool);
        EXPECT_EQ(size, pool_bytes);
        if (allocations != 0) {
          return true;
        }
        ++allocations;
        std::vector<uint8_t> tail(size - per_wave);
        fx.memory->write_block(gpu_va + per_wave, tail);
        return vm_access->provision_host_window(size);
      });
    }

    class SpillPlugin final : public ExecutionPlugin {
    public:
      SpillPlugin(amdgpu::GpuMemory &memory, const uint32_t &allocations)
          : ExecutionPlugin("scratch-spills"), memory_(memory), allocations_(allocations) {}
      void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wf) override {
        EXPECT_EQ(allocations_, 1u) << "wave admitted before the whole pool was provisioned";
        memory_.write32(wf.scratch_base(), kSentinel + wf.wg_id());
        ++admitted;
      }
      void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) override {
        EXPECT_EQ(memory_.read32(wf.scratch_base()), kSentinel + wf.wg_id())
            << "scratch backing changed after wave admission";
        ++halted;
      }
      uint32_t admitted = 0;
      uint32_t halted = 0;

    private:
      enum : uint32_t { kSentinel = 0x12345678 };
      amdgpu::GpuMemory &memory_;
      const uint32_t &allocations_;
    };
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    auto plugin = std::make_unique<SpillPlugin>(*fx.memory, allocations);
    auto *spills = plugin.get();
    ASSERT_TRUE(group->add(std::move(plugin)));
    fx.soc->set_plugin_group(group);
    auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
    ASSERT_NE(cp, nullptr);
    auto queue =
        test::make_fanout_queue(fx.memory, cp, /*queue_id=*/1, test::AqlQueue::DEFAULT_RING_ADDR,
                                address_space, kProcessId);
    queue->dispatch(kScratchKdAddr, total_cus * wave_size, wave_size);
    fx.engine->run();

    EXPECT_EQ(allocations, 1u);
    EXPECT_EQ(spills->admitted, total_cus);
    EXPECT_EQ(spills->halted, total_cus);
    // Provisioning must not probe every unused physical scratch slot on each
    // shard. Bound the work by the wave slices that can actually execute.
    EXPECT_LE(vm_access->scratch_probe_bytes(), 2 * per_wave * total_cus);
  }
}

TEST(XcdDistributionTest, ScratchAllocatorFailureStopsBeforeWaveAdmission) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  constexpr uint32_t kPrivateBytes = 64;
  ASSERT_NO_FATAL_FAILURE(install_scratch_kernel(*fx.memory, kPrivateBytes));

  auto vm_access = std::make_shared<SparseGpuVmAccess>(
      *fx.memory, SparseGpuVmAccess::HostWindow{.base = kDefaultScratchPool, .size = 0});
  const amdgpu::AddressSpaceHandle address_space =
      fx.soc->gpu_vm().register_translated(/*vmid=*/17, vm_access, vm_access);
  ASSERT_TRUE(address_space);

  uint32_t allocator_calls = 0;
  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  cp->set_scratch_backing_allocator([&](uint32_t, uint64_t, size_t) {
    ++allocator_calls;
    return false;
  });
  test::AqlQueue queue(fx.memory, cp, test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/false,
                       /*queue_id=*/1, address_space, /*process_id=*/17);
  queue.dispatch(kScratchKdAddr, kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  EXPECT_EQ(allocator_calls, 1u);
  const auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), 0u)
      << "a failed scratch allocation admitted a wavefront";
}

TEST(XcdDistributionTest, ScratchRequiresTheCompleteWaveSlice) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  constexpr uint32_t kPrivateBytes = 64;
  ASSERT_NO_FATAL_FAILURE(install_scratch_kernel(*fx.memory, kPrivateBytes));

  // The first byte resolves, which is enough for the old point probe, while the
  // rest of this wave's 4 KiB scratch slice is deliberately absent.
  auto vm_access = std::make_shared<SparseGpuVmAccess>(
      *fx.memory, SparseGpuVmAccess::HostWindow{.base = kDefaultScratchPool, .size = 1});
  const amdgpu::AddressSpaceHandle address_space =
      fx.soc->gpu_vm().register_translated(/*vmid=*/17, vm_access, vm_access);
  ASSERT_TRUE(address_space);

  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  test::AqlQueue queue(fx.memory, cp, test::AqlQueue::DEFAULT_RING_ADDR,
                       test::AqlQueue::DEFAULT_RING_SIZE, test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, /*xcd_fanout=*/false,
                       /*queue_id=*/1, address_space, /*process_id=*/17);
  queue.dispatch(kScratchKdAddr, kWavefrontSize, kWavefrontSize);

  fx.engine->run();

  const auto counts = fx.soc->dispatched_workgroups_per_xcd();
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), 0u)
      << "a one-byte scratch mapping was accepted for a complete wave";
}

// Production construction (config loader): GWS resources are device-global, and
// under XCD fan-out a single dispatch scatters its workgroups across XCDs (see
// FanoutQueueGridSpreadsOverAllXcds), so the whole SoC must share ONE GWS store
// across every CU of every XCD -- not one store per XCD. Regression for CUs
// falling back to a per-XCD (or private default) store when assembled from a
// config file, which would break a cross-XCD rendezvous.
TEST(XcdDistributionTest, ConfigLoaderSharesOneGwsStoreAcrossXcds) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize());
  ASSERT_EQ(fx.soc->num_xcds(), kTotalXcds);

  const amdgpu::GwsDevice *device_store = fx.soc->gws_device().get();
  ASSERT_NE(device_store, nullptr) << "SoC has no device-global GWS store";

  std::set<const amdgpu::GwsDevice *> stores;
  for (uint32_t xi = 0; xi < fx.soc->num_xcds(); ++xi) {
    auto *xcd = fx.soc->xcd(xi);
    EXPECT_EQ(xcd->gws_device().get(), device_store) << "xcd " << xi << " has a private GWS store";
    stores.insert(xcd->gws_device().get());
    const auto &cus = xcd->command_processor()->compute_units();
    EXPECT_FALSE(cus.empty());
    for (auto *cu : cus) {
      EXPECT_EQ(&cu->gws_device(), device_store)
          << "xcd " << xi << " CU does not share the device-global GWS store";
    }
  }
  // One device-global store is shared across every XCD.
  EXPECT_EQ(stores.size(), 1u);
}

TEST(XcdDistributionTest, CrossXcdGwsBarrierRendezvous) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(
      fx.initialize(Threading::Single, /*dispatch_threads=*/1, CDNA3_CONFIG_PATH));
  ASSERT_GE(fx.soc->num_xcds(), 2u);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);

  // The released arrival retires at an s_endpgm (direct-memory fetch; the wave has
  // no address space and vmid 0, so it fetches straight from VRAM).
  constexpr uint64_t kPc = 0x200000;
  fx.memory->write32(kPc, cdna3::build_sopp(cdna3::kSEndpgmSopp)[0]);

  auto *cu0 = fx.soc->xcd(0)->command_processor()->compute_units().front();
  auto *cu1 = fx.soc->xcd(1)->command_processor()->compute_units().front();
  ASSERT_NE(cu0, nullptr);
  ASSERT_NE(cu1, nullptr);
  // The fix shares one device-global store across XCDs.
  ASSERT_EQ(&cu0->gws_device(), &cu1->gws_device());

  auto *wf0 = cu0->dispatch_wf(/*wg_id=*/0, kPc, 102, 16);
  auto *wf1 = cu1->dispatch_wf(/*wg_id=*/1, /*pc=*/0, 102, 16);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  cu0->begin_workgroup(/*dispatch_id=*/0, /*wg_id=*/0, /*wf_count=*/1);
  cu1->begin_workgroup(/*dispatch_id=*/0, /*wg_id=*/1, /*wf_count=*/1);
  for (auto *wf : {wf0, wf1}) {
    wf->set_exec(0x1);
    wf->set_m0(0);
  }

  cu0->gws_init(*wf0, 0, 1);
  gws_cdna3::issue(*cu0, *decoder, test::GwsOp::kBarrier, *wf0, /*count=*/1);
  EXPECT_EQ(wf0->state(), amdgpu::WfState::GWS_WAIT)
      << "cross-XCD barrier arrival proceeded before its peer (per-XCD residency)";

  // wf1 (XCD1) is the releasing arrival; the peer parked on XCD0 wakes when XCD0
  // next runs its GWS maintenance (cross-XCD wake is poll-applied). wf1 is never
  // stepped, so it stays RUNNING at pc 0.
  gws_cdna3::issue(*cu1, *decoder, test::GwsOp::kBarrier, *wf1, /*count=*/1);
  EXPECT_EQ(wf1->state(), amdgpu::WfState::RUNNING);
  for (int i = 0; i < 4 && wf0->state() == amdgpu::WfState::GWS_WAIT; ++i) {
    cu0->step();
  }
  EXPECT_NE(wf0->state(), amdgpu::WfState::GWS_WAIT);

  if (!wf0->is_halted()) {
    wf0->halt();
  }
  wf1->halt();
}

TEST(XcdDistributionTest, CrossXcdGwsPWaitsForProducerSignal) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(
      fx.initialize(Threading::Single, /*dispatch_threads=*/1, CDNA3_CONFIG_PATH));
  ASSERT_GE(fx.soc->num_xcds(), 2u);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);

  // The consumer retires at an s_endpgm once released (direct-memory fetch).
  constexpr uint64_t kPc = 0x200000;
  fx.memory->write32(kPc, cdna3::build_sopp(cdna3::kSEndpgmSopp)[0]);

  auto *cu0 = fx.soc->xcd(0)->command_processor()->compute_units().front();
  auto *cu1 = fx.soc->xcd(1)->command_processor()->compute_units().front();
  ASSERT_NE(cu0, nullptr);
  ASSERT_NE(cu1, nullptr);
  ASSERT_EQ(&cu0->gws_device(), &cu1->gws_device());

  // Consumer on XCD0 (dispatch 0), runnable producer on XCD1 (dispatch 1, same
  // process). The producer is never stepped, so it stays RUNNING and can signal.
  auto *consumer = cu0->dispatch_wf(/*wg_id=*/0, kPc, 102, 16);
  auto *producer = cu1->dispatch_wf(/*wg_id=*/0, /*pc=*/0, 102, 16);
  ASSERT_NE(consumer, nullptr);
  ASSERT_NE(producer, nullptr);
  consumer->set_dispatch_id(0);
  producer->set_dispatch_id(1);
  cu0->begin_workgroup(/*dispatch_id=*/0, /*wg_id=*/0, /*wf_count=*/1);
  cu1->begin_workgroup(/*dispatch_id=*/1, /*wg_id=*/0, /*wf_count=*/1);
  for (auto *wf : {consumer, producer}) {
    wf->set_exec(0x1);
    wf->set_m0(0);
  }

  gws_cdna3::issue(*cu0, *decoder, test::GwsOp::kSemaP, *consumer);
  ASSERT_EQ(consumer->state(), amdgpu::WfState::GWS_WAIT);

  for (int i = 0; i < 8; ++i) {
    cu0->step();
  }
  EXPECT_EQ(consumer->state(), amdgpu::WfState::GWS_WAIT)
      << "parked P resumed before the producer signaled";

  gws_cdna3::issue(*cu1, *decoder, test::GwsOp::kSemaV, *producer);
  for (int i = 0; i < 4 && consumer->state() == amdgpu::WfState::GWS_WAIT; ++i) {
    cu0->step();
  }
  EXPECT_NE(consumer->state(), amdgpu::WfState::GWS_WAIT);

  producer->halt();
  if (!consumer->is_halted()) {
    consumer->halt();
  }
}

TEST(XcdDistributionTest, CrossXcdGwsPWaitsForLaterProducerDispatch) {
  XcdDistributionFixture fx;
  ASSERT_NO_FATAL_FAILURE(
      fx.initialize(Threading::Single, /*dispatch_threads=*/1, CDNA3_CONFIG_PATH));
  ASSERT_GE(fx.soc->num_xcds(), 2u);
  auto decoder = Decoder::create(rocjitsu::IsaFamily::Cdna3);
  constexpr uint64_t kPc = 0x200000;
  fx.memory->write32(kPc, cdna3::build_sopp(cdna3::kSEndpgmSopp)[0]);

  auto *owner = fx.soc->xcd(0)->command_processor();
  auto *peer = fx.soc->xcd(1)->command_processor();
  auto *owner_cu = owner->compute_units().front();
  auto *peer_cu = peer->compute_units().front();
  ASSERT_NE(owner_cu, nullptr);
  ASSERT_NE(peer_cu, nullptr);
  ASSERT_EQ(&owner_cu->gws_device(), &peer_cu->gws_device());

  constexpr uint32_t kDispatch = 77;
  auto *consumer = peer_cu->dispatch_wf(/*wg_id=*/1, kPc, 102, 16);
  ASSERT_NE(consumer, nullptr);
  consumer->set_dispatch_id(kDispatch);
  peer_cu->begin_workgroup(/*dispatch_id=*/kDispatch, /*wg_id=*/1, /*wf_count=*/1,
                           /*num_named_barriers=*/0);
  consumer->set_exec(0x1);
  consumer->set_m0(0);
  gws_cdna3::issue(*peer_cu, *decoder, test::GwsOp::kSemaP, *consumer);
  ASSERT_EQ(consumer->state(), amdgpu::WfState::GWS_WAIT);
  for (int i = 0; i < 16; ++i) {
    peer_cu->step();
  }
  EXPECT_EQ(consumer->state(), amdgpu::WfState::GWS_WAIT)
      << "consumer resumed before the producer was dispatched";

  auto *producer = owner_cu->dispatch_wf(/*wg_id=*/0, /*pc=*/0, 102, 16);
  ASSERT_NE(producer, nullptr);
  producer->set_dispatch_id(kDispatch);
  owner_cu->begin_workgroup(/*dispatch_id=*/kDispatch, /*wg_id=*/0, /*wf_count=*/1,
                            /*num_named_barriers=*/0);
  producer->set_exec(0x1);
  producer->set_m0(0);
  gws_cdna3::issue(*owner_cu, *decoder, test::GwsOp::kSemaV, *producer);
  for (int i = 0; i < 8 && consumer->state() == amdgpu::WfState::GWS_WAIT; ++i) {
    peer_cu->step();
  }
  EXPECT_NE(consumer->state(), amdgpu::WfState::GWS_WAIT)
      << "consumer not released by the owner's producer V";

  producer->halt();
  if (!consumer->is_halted()) {
    consumer->halt();
  }
}

namespace {

/// What the RecordingComputeUnits of one SoC are told, from any engine thread.
struct NoticeLog {
  /// One workgroup_placed() notice.
  struct Placement {
    uint32_t dispatch_id = 0;
    uint32_t workgroup_id = 0;
    bool wait_for_predecessors = false;
    uint32_t xcds = 0;
    uint32_t shard_workgroups = 0;
    size_t waves = 0;
    /// Every wave was in PRE_LAUNCH if the CU holds placed waves, else RUNNING.
    bool waves_in_placed_state = false;
    /// The CU had a runnable wave once the workgroup was placed.
    bool runnable = false;
    simdojo::Tick tick = 0;
  };

  /// One wave launch, or one workgroup_withdrawn() or workgroup_completed() notice.
  struct Notice {
    uint32_t dispatch_id = 0;
    uint32_t workgroup_id = 0;
    simdojo::Tick tick = 0;
    const amdgpu::ComputeUnitCore *cu = nullptr;
    std::thread::id thread = std::this_thread::get_id();
  };

  std::mutex mutex;
  std::vector<Placement> placements;
  std::vector<Notice> launches;
  std::vector<Notice> withdrawals;
  std::vector<Notice> completions;
  /// Launches refused for the waves of withdrawn workgroups.
  uint32_t refused_launches = 0;
  /// Ticks at which a clocked driver woke to a runnable wave.
  std::vector<simdojo::Tick> driver_wakes;
};

/// A gfx1250 compute unit that records what the command processor tells it.
/// When it holds placed waves, an event of its own launches each wave kHold
/// ticks after its placement. drive_by_clock() replaces its driver with one
/// that runs one issue cycle per tick, as a clocked timing model does.
class RecordingComputeUnit final
    : public amdgpu::IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, cdna5::Isa> {
public:
  using Base = amdgpu::IsaExecComputeUnit<simdojo::ExecMode::FUNCTIONAL, cdna5::Isa>;
  static constexpr simdojo::Tick kHold = 1000;

  RecordingComputeUnit(std::string name, const Config &config, amdgpu::GpuMemory *memory,
                       amdgpu::L2Cache *l2, bool hold, NoticeLog &log)
      : Base(std::move(name), config, memory, l2), hold_(hold), log_(log) {
    set_memory(memory);
    set_l2(l2);
  }

  bool holds_placed_waves() const override { return hold_; }

  /// Launch only the waves of workgroup @p workgroup_id, holding every other
  /// placed wave until its workgroup is withdrawn.
  void launch_only(uint32_t workgroup_id) { launch_only_ = workgroup_id; }

  /// Launch each held wave at tick @p tick, or kHold ticks after its placement
  /// if that is later.
  void launch_at(simdojo::Tick tick) { launch_at_ = tick; }

  /// Run this CU one issue cycle per tick while it has a runnable wave. Call
  /// once the command processor has attached it, with one dispatch thread.
  void drive_by_clock() {
    set_pool_driven(true);
    set_on_pool_ready([this] { wake_clock(); });
  }

  /// Bind the clock before the CU is attached to the command processor.
  util::Result bind_clock() {
    return bind_issue_driver([this] { wake_clock(); });
  }

  void workgroup_placed(const PlacedWorkgroup &workgroup) override {
    const simdojo::Tick now = current_tick();
    const amdgpu::WfState placed_state =
        hold_ ? amdgpu::WfState::PRE_LAUNCH : amdgpu::WfState::RUNNING;
    {
      const std::lock_guard lock(log_.mutex);
      log_.placements.push_back(
          {.dispatch_id = workgroup.dispatch_id,
           .workgroup_id = workgroup.workgroup_id,
           .wait_for_predecessors = workgroup.wait_for_predecessors,
           .xcds = workgroup.xcds,
           .shard_workgroups = workgroup.shard_workgroups,
           .waves = workgroup.waves.size(),
           .waves_in_placed_state = std::ranges::all_of(
               workgroup.waves,
               [&](const amdgpu::Wavefront *wf) { return wf->state() == placed_state; }),
           .runnable = has_runnable_wfs(),
           .tick = now});
    }
    if (!hold_) {
      return;
    }
    const simdojo::Tick due = std::max(now + kHold, launch_at_);
    for (amdgpu::Wavefront *wf : workgroup.waves) {
      held_.push_back({.due = due,
                       .wave = wf,
                       .generation = wf->dispatch_generation(),
                       .dispatch_id = workgroup.dispatch_id,
                       .workgroup_id = workgroup.workgroup_id});
    }
    schedule_event(&launch_event_, due);
  }

  void workgroup_withdrawn(uint32_t dispatch_id, uint32_t workgroup_id) override {
    uint32_t refused = 0;
    const auto refuse = [&](const HeldWave &held) {
      if (held.dispatch_id != dispatch_id || held.workgroup_id != workgroup_id) {
        return false;
      }
      EXPECT_EQ(held.wave->dispatch_generation(), held.generation);
      EXPECT_FALSE(launch_wave(*held.wave, held.generation)) << "a withdrawn wave launched";
      ++refused;
      return true;
    };
    std::erase_if(held_, refuse);
    std::erase_if(parked_, refuse);
    const std::lock_guard lock(log_.mutex);
    log_.withdrawals.push_back({dispatch_id, workgroup_id, current_tick(), this});
    log_.refused_launches += refused;
  }

  void workgroup_completed(uint32_t dispatch_id, uint32_t workgroup_id) override {
    const std::lock_guard lock(log_.mutex);
    log_.completions.push_back({dispatch_id, workgroup_id, current_tick(), this});
  }

private:
  struct HeldWave {
    simdojo::Tick due;
    amdgpu::Wavefront *wave;
    uint64_t generation;
    uint32_t dispatch_id;
    uint32_t workgroup_id;
  };

  simdojo::Tick current_tick() const { return engine()->context(partition_id()).current_tick(); }

  void launch_due_waves(simdojo::Tick now) {
    while (!held_.empty() && held_.front().due <= now) {
      const HeldWave held = held_.front();
      held_.pop_front();
      if (launch_only_ && held.workgroup_id != *launch_only_) {
        parked_.push_back(held);
        continue;
      }
      EXPECT_EQ(held.wave->dispatch_generation(), held.generation);
      EXPECT_EQ(held.wave->state(), amdgpu::WfState::PRE_LAUNCH);
      EXPECT_TRUE(launch_wave(*held.wave, held.generation));
      const std::lock_guard lock(log_.mutex);
      log_.launches.push_back({held.dispatch_id, held.workgroup_id, now, this});
    }
  }

  void wake_clock() {
    if (driving_ || !has_runnable_wfs()) {
      return;
    }
    driving_ = true;
    const simdojo::Tick now = current_tick();
    {
      const std::lock_guard lock(log_.mutex);
      log_.driver_wakes.push_back(now);
    }
    schedule_event(&cycle_event_, now + 1);
  }

  void run_cycle(simdojo::Tick now) {
    (void)run_issue_cycle(~uint64_t{0});
    if (has_runnable_wfs()) {
      schedule_event(&cycle_event_, now + 1);
      return;
    }
    driving_ = false;
    notify_idle();
  }

  const bool hold_;
  NoticeLog &log_;
  std::deque<HeldWave> held_;
  /// Waves launch_only() keeps held.
  std::vector<HeldWave> parked_;
  std::optional<uint32_t> launch_only_;
  simdojo::Tick launch_at_ = 0;
  bool driving_ = false;
  simdojo::Event launch_event_{
      this, simdojo::EventType::TIMER_CALLBACK,
      [this](simdojo::Tick now, simdojo::Message *) { launch_due_waves(now); }};
  simdojo::Event cycle_event_{this, simdojo::EventType::TIMER_CALLBACK,
                              [this](simdojo::Tick now, simdojo::Message *) { run_cycle(now); }};
};

/// A gfx1250 SoC whose XCDs each have one shader engine of RecordingComputeUnits,
/// with a kernel that only ends.
struct RecordingSocFixture {
  struct Options {
    uint32_t xcds = 1;
    uint32_t cus_per_xcd = 2;
    bool hold = true;
    uint32_t wf_slots = 4;
    uint32_t lds_size_kb = 64;
    Threading threading = Threading::Single;
    uint32_t dispatch_threads = 1;
    bool external_clock = false;
  };

  static constexpr uint64_t kKernel = kCdna5PlainKdAddr;
  static constexpr uint64_t kSignal = 0x50000;

  NoticeLog log;
  config::LoadedConfig loaded;
  std::unique_ptr<simdojo::SimulationEngine> engine;
  SoC *soc = nullptr;
  amdgpu::GpuMemory *memory = nullptr;
  std::vector<RecordingComputeUnit *> cus;

  void initialize(const Options &options) {
    std::string xcds;
    for (uint32_t x = 0; x < options.xcds; ++x) {
      xcds += (x == 0 ? R"({"name":"xcd)" : R"(,{"name":"xcd)") + std::to_string(x) +
              R"(","type":"xcd","children":[{"name":"l2","type":"l2_cache"},)"
              R"({"name":"cp","type":"command_processor"}]})";
    }
    const std::string json = R"({"config_version":1,"max_ticks":10000000,"num_threads":1,)"
                             R"("vm":{"arch":"cdna5","target":"gfx1250"},)"
                             R"("topology":{"root":{"name":"soc","type":"soc","children":[)"
                             R"({"name":"vram","type":"gpu_memory"},)" +
                             xcds + R"(]},"links":[]}})";
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    soc = loaded.soc();
    memory = loaded.memory();
    ASSERT_EQ(soc->num_xcds(), options.xcds);

    // The config declares no shader engines, so these are the only compute units.
    const amdgpu::ComputeUnitCore::Config config{.arch = rocjitsu::IsaFamily::Cdna5,
                                                 .target = ROCJITSU_CODE_TARGET_GFX1250,
                                                 .num_wf_slots = options.wf_slots,
                                                 .sgprs_per_wf = 128,
                                                 .vgprs_per_wf = 256,
                                                 .lds_size_kb = options.lds_size_kb};
    for (uint32_t x = 0; x < options.xcds; ++x) {
      amdgpu::Xcd *xcd = soc->xcd(x);
      auto se = std::make_unique<amdgpu::ShaderEngine>("se0");
      for (uint32_t c = 0; c < options.cus_per_xcd; ++c) {
        auto cu = std::make_unique<RecordingComputeUnit>("cu" + std::to_string(c), config, memory,
                                                         xcd->l2_cache(), options.hold, log);
        if (options.external_clock) {
          ASSERT_TRUE(cu->bind_clock().succeeded());
        }
        cu->set_shader_engine_location(0, c, 0, 0);
        se->add_compute_unit(cu.get());
        xcd->command_processor()->add_compute_unit(cu.get());
        cus.push_back(cu.get());
        se->add_child(std::move(cu));
      }
      xcd->add_shader_engine(se.get());
      xcd->command_processor()->add_spi(&se->spi());
      xcd->add_child(std::move(se));
    }
    soc->set_dispatch_threads(options.dispatch_threads);

    util::StringDiagnostic diagnostic;
    loaded.engine_config.num_threads =
        options.threading == Threading::ThreadPerXcd
            ? amdgpu::clamp_xcd_partition_count(soc, static_cast<uint32_t>(soc->num_xcds()))
            : 1u;
    engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);
    engine->topology().set_root(loaded.take_root());
    ASSERT_TRUE(loaded.wire_links(engine->topology(), diagnostic.emitter()).succeeded())
        << diagnostic.message();
    if (loaded.engine_config.num_threads > 1) {
      ASSERT_TRUE(amdgpu::partition_topology_by_xcds(engine->topology(), soc,
                                                     loaded.engine_config.num_threads));
    }
    ASSERT_TRUE(engine->create(diagnostic.emitter()).succeeded()) << diagnostic.message();

    using namespace rocjitsu::amdhsa;
    util::FailureOr<uint32_t> s_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
    ASSERT_TRUE(s_endpgm.succeeded());
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
    memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernel);
    memory->write32(kKernel + sizeof(kernel_descriptor_t), s_endpgm.value());
  }

  /// Submit a one-dimensional dispatch of @p kernel that decrements kSignal.
  void dispatch(test::AqlQueue &queue, uint32_t workgroups, uint16_t workgroup_size,
                bool barrier = false, uint64_t kernel = kKernel) {
    hsa_kernel_dispatch_packet_t packet{};
    packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    if (barrier) {
      packet.header |= 1u << HSA_PACKET_HEADER_BARRIER;
    }
    packet.setup = 1;
    packet.workgroup_size_x = workgroup_size;
    packet.workgroup_size_y = packet.workgroup_size_z = 1;
    packet.grid_size_x = workgroups * workgroup_size;
    packet.grid_size_y = packet.grid_size_z = 1;
    packet.kernel_object = kernel;
    packet.completion_signal.handle = kSignal;
    queue.submit(packet);
  }

  /// Value of kSignal, which counts down once per completed dispatch.
  int64_t signal_value() const { return static_cast<int64_t>(memory->read64(kSignal + 8)); }
  void set_signal_value(int64_t value) { memory->write64(kSignal + 8, value); }
};

using WorkgroupKey = std::pair<uint32_t, uint32_t>;

/// Placement tick of each placed workgroup, failing on one placed twice.
std::map<WorkgroupKey, simdojo::Tick> placement_ticks(const NoticeLog &log) {
  std::map<WorkgroupKey, simdojo::Tick> placed;
  for (const auto &placement : log.placements) {
    EXPECT_TRUE(
        placed.emplace(WorkgroupKey{placement.dispatch_id, placement.workgroup_id}, placement.tick)
            .second)
        << "workgroup " << placement.workgroup_id << " placed twice";
  }
  return placed;
}

/// Checks that each workgroup in @p placed completed once, after its waves
/// were launched kHold ticks after its placement.
void expect_held_then_completed(const NoticeLog &log,
                                const std::map<WorkgroupKey, simdojo::Tick> &placed) {
  for (const auto &launch : log.launches) {
    const auto found = placed.find({launch.dispatch_id, launch.workgroup_id});
    ASSERT_NE(found, placed.end()) << "launch of a workgroup never placed";
    EXPECT_EQ(launch.tick, found->second + RecordingComputeUnit::kHold);
  }
  ASSERT_EQ(log.completions.size(), placed.size());
  std::set<WorkgroupKey> completed;
  for (const auto &completion : log.completions) {
    const WorkgroupKey key{completion.dispatch_id, completion.workgroup_id};
    const auto found = placed.find(key);
    ASSERT_NE(found, placed.end()) << "completion of a workgroup never placed";
    EXPECT_GT(completion.tick, found->second + RecordingComputeUnit::kHold)
        << "workgroup " << completion.workgroup_id << " ran before its launch";
    EXPECT_TRUE(completed.insert(key).second) << "workgroup completed twice";
  }
}

// A CU that holds placed waves hears of every workgroup of a fanned-out
// dispatch once, with its barrier bit, XCD count and XCD share. Its waves stay
// in PRE_LAUNCH, holding their slots, until its own event launches them, and
// each workgroup then runs and completes once.
void check_held_waves(Threading threading, uint32_t dispatch_threads = 1) {
  constexpr uint32_t kXcds = 4;
  constexpr uint32_t kCusPerXcd = 2;
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.xcds = kXcds,
                                         .cus_per_xcd = kCusPerXcd,
                                         .threading = threading,
                                         .dispatch_threads = dispatch_threads}));
  if (threading == Threading::ThreadPerXcd) {
    ASSERT_GT(fx.loaded.engine_config.num_threads, 1u);
  }
  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/0);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp, /*queue_id=*/7);
  // Twice as many two-wave workgroups as the CUs' four wave slots hold at
  // once, then one-wave workgroups behind the barrier bit.
  constexpr uint32_t kWorkgroups = 4 * kXcds * kCusPerXcd;
  fx.set_signal_value(2);
  fx.dispatch(*queue, kWorkgroups, 2 * kCdna5WavefrontSize);
  fx.dispatch(*queue, kWorkgroups, kCdna5WavefrontSize, /*barrier=*/true);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), 2 * kWorkgroups);
  size_t waves = 0;
  for (const auto &placement : log.placements) {
    EXPECT_EQ(placement.xcds, kXcds);
    EXPECT_EQ(placement.shard_workgroups, kWorkgroups / kXcds);
    ASSERT_TRUE(placement.waves == 1 || placement.waves == 2) << placement.waves;
    EXPECT_EQ(placement.wait_for_predecessors, placement.waves == 1);
    EXPECT_TRUE(placement.waves_in_placed_state);
    waves += placement.waves;
  }
  const auto placed = placement_ticks(log);
  EXPECT_EQ(log.launches.size(), waves);
  expect_held_then_completed(log, placed);
  EXPECT_TRUE(log.withdrawals.empty());
  EXPECT_EQ(fx.signal_value(), 0);
}

TEST(HeldWaveLaunchTest, HoldsEveryWorkgroupUntilLaunched) { check_held_waves(Threading::Single); }

TEST(HeldWaveLaunchTest, HoldsEveryWorkgroupUntilLaunchedThreaded) {
  check_held_waves(Threading::ThreadPerXcd);
}

// The dispatch pool steps a CU only once the CU reports a runnable wave, which
// a held wave becomes when it is launched.
TEST(HeldWaveLaunchTest, HoldsEveryWorkgroupUntilLaunchedOnSharedPool) {
  check_held_waves(Threading::ThreadPerXcd, /*dispatch_threads=*/4);
}

enum class FanoutObserver { Soc, Xcd, Cu, Slot };

void check_fanout_burst_wakes(std::optional<unsigned> observe_from = std::nullopt,
                              FanoutObserver observer = FanoutObserver::Soc) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.xcds = 2, .hold = false, .dispatch_threads = 4}));
  auto *owner = fx.soc->assign_queue_owner_cp(0);
  auto *peer = fx.soc->xcd(1)->command_processor();
  ASSERT_NE(owner, peer);
  auto queue = test::make_fanout_queue(fx.memory, owner);
  fx.set_signal_value(8);

  // One partition drains each burst at the current tick. Execution and
  // retirement wakes begin on the following tick.
  for (unsigned batch = 0; batch < 2; ++batch) {
    if (observe_from == batch) {
      auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
      ASSERT_TRUE(group->add(std::make_unique<ExecutionSpanPlugin>()));
      auto *cu = owner->compute_units().front();
      switch (observer) {
      case FanoutObserver::Soc:
        fx.soc->set_plugin_group(std::move(group));
        break;
      case FanoutObserver::Xcd:
        fx.soc->xcd(0)->set_plugin_group(std::move(group));
        break;
      case FanoutObserver::Cu:
        cu->set_plugin_group(std::move(group));
        break;
      case FanoutObserver::Slot:
        // The order requirement survives detaching the handler. Remove it
        // before execution so this test does not need a held-wave driver.
        cu->set_wave_reservation_handler([](amdgpu::Wavefront &) {});
        cu->set_wave_reservation_handler({});
        break;
      }
    }
    const bool observed = observe_from && batch >= *observe_from;
    const auto passes = peer->doorbell_handle_count_for_test();
    for (unsigned i = 0; i < 4; ++i) {
      fx.dispatch(*queue, 2, kCdna5WavefrontSize, /*barrier=*/true);
    }
    ASSERT_TRUE(fx.engine->step());
    EXPECT_EQ(peer->doorbell_handle_count_for_test() - passes, observed ? 4u : 1u);
  }
  fx.engine->run();
  EXPECT_EQ(placement_ticks(fx.log).size(), 16u);
  EXPECT_EQ(fx.signal_value(), 0);
}

TEST(HeldWaveLaunchTest, FanoutWakesPeerOncePerPendingBurst) { check_fanout_burst_wakes(); }

TEST(HeldWaveLaunchTest, ObservedFanoutKeepsEveryPeerWake) {
  check_fanout_burst_wakes(/*observe_from=*/0);
}

TEST(HeldWaveLaunchTest, AttachingObserverRestoresEveryPeerWake) {
  check_fanout_burst_wakes(/*observe_from=*/1);
}

TEST(HeldWaveLaunchTest, OwnerXcdObserverRestoresEveryPeerWake) {
  check_fanout_burst_wakes(1, FanoutObserver::Xcd);
}

TEST(HeldWaveLaunchTest, OwnerCuObserverRestoresEveryPeerWake) {
  check_fanout_burst_wakes(1, FanoutObserver::Cu);
}

TEST(HeldWaveLaunchTest, OwnerSlotHandlerRestoresEveryPeerWake) {
  check_fanout_burst_wakes(1, FanoutObserver::Slot);
}

void check_idle_fault_progress(bool observed) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.xcds = 2, .hold = false, .dispatch_threads = 4}));
  auto *owner = fx.soc->assign_queue_owner_cp(0);
  auto *peer = fx.soc->xcd(1)->command_processor();
  auto queue = test::make_fanout_queue(fx.memory, owner);

  if (observed) {
    auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
    ASSERT_TRUE(group->add(std::make_unique<ExecutionSpanPlugin>()));
    fx.soc->set_plugin_group(std::move(group));
  }
  amdgpu::ComputeQueueConfig other{};
  other.queue_id = 2;
  other.process_id = 42;
  other.ring_base_va = 0x60000;
  other.ring_size = test::AqlQueue::DEFAULT_RING_SIZE;
  other.read_ptr_va = 0x70000;
  other.write_ptr_va = 0x70008;
  other.queue_desc_va = 0x80000;
  // An unaligned inactive signal faults only when this queue retires.
  fx.memory->write64(other.queue_desc_va + offsetof(amd_queue_t, queue_inactive_signal), 1);
  ASSERT_NE(peer->register_queue(other), 0u);
  fx.engine->schedule_event_now(owner->doorbell_event());
  ASSERT_TRUE(fx.engine->step());

  // Run the owner's doorbell first so its new shard joins the completed
  // entry in the peer's inbox. The first pass faults. The second pass
  // comes from either the healthy shard or the combined burst's retry.
  const auto passes = peer->doorbell_handle_count_for_test();
  fx.set_signal_value(1);
  fx.dispatch(*queue, 2, kCdna5WavefrontSize);
  amdgpu::DispatchEntry retired{};
  retired.kind = amdgpu::DispatchPacketKind::NonKernel;
  retired.dispatch_id = 1000;
  retired.queue_id = other.queue_id;
  retired.process_id = other.process_id;
  retired.completion_notified = true;
  peer->accept_fanout_shard(std::move(retired));

  ASSERT_TRUE(fx.engine->step());
  // One fault retry plus either both shard wakes or their coalesced wake.
  EXPECT_EQ(peer->doorbell_handle_count_for_test() - passes, observed ? 3u : 2u);
  for (unsigned i = 1; i < 8 && fx.signal_value() != 0; ++i) {
    ASSERT_TRUE(fx.engine->step());
  }
  EXPECT_TRUE(peer->queue_faulted_for_test(other.queue_id, other.process_id));
  EXPECT_EQ(placement_ticks(fx.log).size(), 2u);
  EXPECT_EQ(fx.signal_value(), 0);
}

TEST(HeldWaveLaunchTest, IdlePublicationFaultDoesNotStrandPeerWork) {
  check_idle_fault_progress(/*observed=*/false);
}

TEST(HeldWaveLaunchTest, ObservedIdlePublicationFaultPreservesEveryPeerWake) {
  check_idle_fault_progress(/*observed=*/true);
}

TEST(HeldWaveLaunchTest, SharedPoolPlacesNewOwnerAndPeerShardsAtTheSameTick) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(
      {.xcds = 4, .hold = false, .threading = Threading::ThreadPerXcd, .dispatch_threads = 4}));
  auto *cp = fx.soc->assign_queue_owner_cp(/*queue_ordinal=*/2);
  ASSERT_NE(cp, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, cp);
  fx.set_signal_value(2);
  fx.dispatch(*queue, 8, kCdna5WavefrontSize);
  fx.dispatch(*queue, 4, kCdna5WavefrontSize, /*barrier=*/true);
  fx.engine->run();

  const auto placed = placement_ticks(fx.log);
  ASSERT_EQ(placed.size(), 12u);
  const auto &first = fx.log.placements.front();
  const auto &second = fx.log.placements.back();
  ASSERT_NE(first.dispatch_id, second.dispatch_id);
  EXPECT_GT(second.tick, first.tick);
  for (const auto &placement : fx.log.placements) {
    EXPECT_EQ(placement.tick, placement.wait_for_predecessors ? second.tick : first.tick);
  }
  EXPECT_EQ(fx.log.completions.size(), placed.size());
  EXPECT_EQ(fx.signal_value(), 0);
}

enum class OwnerAdmission { SingleDoorbell, DuplicateDoorbell, TailRefetch };

static void check_deferred_owner_placement(OwnerAdmission admission) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(
      {.xcds = 4, .hold = false, .threading = Threading::ThreadPerXcd, .dispatch_threads = 4}));
  auto *owner = fx.soc->assign_queue_owner_cp(2);
  ASSERT_NE(owner, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, owner);
  fx.set_signal_value(1);
  if (admission == OwnerAdmission::TailRefetch) {
    // A barrier stops the first fetch. Its retirement lets the same
    // doorbell handler admit the grid on the second fetch.
    queue->barrier_and();
  }
  fx.dispatch(*queue, 8, kCdna5WavefrontSize);
  if (admission == OwnerAdmission::DuplicateDoorbell) {
    fx.engine->schedule_event_now(owner->doorbell_event());
  }

  // Probe this partition after its doorbells. A peer can already have
  // processed its shard if it drained its async events later than the owner.
  std::optional<uint64_t> owner_at_probe;
  simdojo::Event probe{
      owner, simdojo::EventType::TIMER_CALLBACK,
      [&](simdojo::Tick, simdojo::Message *) { owner_at_probe = owner->dispatched_workgroups(); }};
  fx.engine->schedule_event_now(&probe);
  fx.engine->run();

  ASSERT_TRUE(owner_at_probe);
  EXPECT_EQ(*owner_at_probe, 0u);
  EXPECT_EQ(owner->dispatched_workgroups(), 2u);
  EXPECT_EQ(placement_ticks(fx.log).size(), 8u);
  EXPECT_EQ(fx.signal_value(), 0);
}

TEST(HeldWaveLaunchTest, DuplicateOwnerDoorbellKeepsPlacementAtTheEpochBoundary) {
  check_deferred_owner_placement(OwnerAdmission::SingleDoorbell);
  check_deferred_owner_placement(OwnerAdmission::DuplicateDoorbell);
}

TEST(HeldWaveLaunchTest, TailRefetchKeepsOwnerPlacementAtTheEpochBoundary) {
  check_deferred_owner_placement(OwnerAdmission::TailRefetch);
}

static void check_replacement_placement(bool cancel_after_placement) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(
      {.xcds = 4, .hold = false, .threading = Threading::ThreadPerXcd, .dispatch_threads = 4}));
  auto *owner = fx.soc->assign_queue_owner_cp(0);
  ASSERT_NE(owner, nullptr);
  auto queue = test::make_fanout_queue(fx.memory, owner, /*queue_id=*/1);

  // A single workgroup starts on XCD 0 immediately and arms a CU deadline.
  // A split grid instead leaves a placement event pending. Neither should
  // release the replacement when the next epoch admits it.
  const uint32_t first_grid = cancel_after_placement ? 1u : 8u;
  const uint64_t placed = cancel_after_placement ? 1u : 0u;

  // Queue the next epoch's doorbell ahead of any deferred placement event.
  simdojo::Event post{owner, simdojo::EventType::TIMER_CALLBACK,
                      [&](simdojo::Tick, simdojo::Message *) {
                        fx.engine->schedule_event_now(owner->doorbell_event());
                      }};
  std::optional<uint64_t> owner_at_probe;
  simdojo::Event probe{
      owner, simdojo::EventType::TIMER_CALLBACK,
      [&](simdojo::Tick, simdojo::Message *) { owner_at_probe = owner->dispatched_workgroups(); }};
  simdojo::Event replace{owner, simdojo::EventType::TIMER_CALLBACK,
                         [&](simdojo::Tick, simdojo::Message *) {
                           EXPECT_EQ(owner->dispatched_workgroups(), placed);
                           owner->unregister_queue(/*queue_id=*/1, /*process_id=*/0);
                           queue = test::make_fanout_queue(fx.memory, owner, /*queue_id=*/2);
                           fx.dispatch(*queue, 8, kCdna5WavefrontSize);
                           fx.engine->schedule_event_now(&probe);
                         }};
  fx.set_signal_value(1);
  fx.engine->schedule_event_now(&post);
  queue->dispatch(fx.kKernel, first_grid * kCdna5WavefrontSize, kCdna5WavefrontSize);
  fx.engine->schedule_event_now(&replace);
  fx.engine->run();

  ASSERT_TRUE(owner_at_probe);
  EXPECT_EQ(*owner_at_probe, placed);
  EXPECT_EQ(owner->dispatched_workgroups(), placed + 2);
  EXPECT_EQ(fx.signal_value(), 0);
}

TEST(HeldWaveLaunchTest, CanceledGridCannotReleaseReplacementPlacement) {
  check_replacement_placement(/*cancel_after_placement=*/false);
  check_replacement_placement(/*cancel_after_placement=*/true);
}

// A CU that does not hold placed waves still hears of each workgroup, whose
// waves are RUNNING by then.
TEST(HeldWaveLaunchTest, NonHoldingComputeUnitPlacesRunningWaves) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.hold = false}));
  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor());
  constexpr uint32_t kWorkgroups = 8;
  fx.set_signal_value(1);
  fx.dispatch(queue, kWorkgroups, 2 * kCdna5WavefrontSize);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), kWorkgroups);
  for (const auto &placement : log.placements) {
    EXPECT_TRUE(placement.waves_in_placed_state);
    EXPECT_TRUE(placement.runnable);
  }
  const auto placed = placement_ticks(log);
  std::set<WorkgroupKey> completed;
  for (const auto &completion : log.completions) {
    completed.insert({completion.dispatch_id, completion.workgroup_id});
  }
  EXPECT_EQ(completed.size(), log.completions.size()) << "a workgroup completed twice";
  EXPECT_EQ(completed.size(), placed.size());
  EXPECT_TRUE(log.launches.empty());
  EXPECT_EQ(fx.signal_value(), 0);
}

// Each workgroup of a cluster is placed, launched and completed once.
TEST(HeldWaveLaunchTest, HoldsClusterWorkgroups) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.cus_per_xcd = 4}));
  constexpr uint8_t kClusterSize = 2;
  constexpr uint32_t kClusters = 4;
  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor());
  queue.dispatch_clustered(RecordingSocFixture::kKernel, kClusters, kClusterSize,
                           kCdna5WavefrontSize);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), kClusters * kClusterSize);
  for (const auto &placement : log.placements) {
    EXPECT_TRUE(placement.waves_in_placed_state);
  }
  const auto placed = placement_ticks(log);
  EXPECT_EQ(log.launches.size(), placed.size());
  expect_held_then_completed(log, placed);
  EXPECT_TRUE(log.withdrawals.empty());
}

/// Calls a function as each wave is dispatched.
class WaveDispatchedPlugin final : public ExecutionPlugin {
public:
  explicit WaveDispatchedPlugin(std::function<void()> on_dispatched)
      : ExecutionPlugin("held-wave-dispatched"), on_dispatched_(std::move(on_dispatched)) {}

  void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &) override { on_dispatched_(); }

private:
  std::function<void()> on_dispatched_;
};

// A cluster workgroup withdrawn because its later peer cannot be set up is
// reported withdrawn, and its held wave can no longer be launched. Placed
// again, it then completes with its peer.
TEST(HeldWaveLaunchTest, WithdrawnClusterWorkgroupCannotLaunch) {
  using namespace rocjitsu::amdhsa;
  // Each CU fits one workgroup, so the two peers land on different CUs.
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.wf_slots = 1}));
  constexpr uint32_t kProcessId = 77;
  auto physical = std::make_shared<amdgpu::GpuMemoryPhysicalAccess>(*fx.memory);
  auto address_space = fx.soc->gpu_vm().register_translated(
      kProcessId, std::make_shared<amdgpu::IdentityAddressSpaceTranslator>(), physical);
  ASSERT_TRUE(address_space);
  // Revoking the address space once the first peer is placed makes the second
  // peer's kernarg preload fail, which withdraws the first for a retry.
  bool invalidated = false;
  auto group = std::make_shared<ExecutionPluginGroup>(PluginSinkConfig{});
  ASSERT_TRUE(group->add(std::make_unique<WaveDispatchedPlugin>([&] {
    if (!invalidated) {
      EXPECT_TRUE(fx.soc->gpu_vm().invalidate(address_space));
      invalidated = true;
    }
  })));
  fx.soc->set_plugin_group(group);

  constexpr uint64_t kKernel = 0x60000;
  constexpr uint64_t kKernarg = 0x2000;
  util::FailureOr<uint32_t> s_endpgm = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(s_endpgm.succeeded());
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32, 1);
  RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, 1);
  RJ_AMDHSA_BITS_SET(kd.kernarg_preload, KERNARG_PRELOAD_SPEC_LENGTH, 1);
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernel);
  fx.memory->write32(kKernel + sizeof(kernel_descriptor_t), s_endpgm.value());
  fx.memory->write32(kKernarg, 0x12345678u);
  fx.set_signal_value(1);

  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor(),
                       test::AqlQueue::DEFAULT_RING_ADDR, test::AqlQueue::DEFAULT_RING_SIZE,
                       test::AqlQueue::DEFAULT_READ_PTR_ADDR,
                       test::AqlQueue::DEFAULT_WRITE_PTR_ADDR,
                       test::AqlQueue::DEFAULT_DOORBELL_ADDR, false, 1, address_space, kProcessId);
  amdgpu::AmdExtKernelDispatchPacket packet{};
  packet.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC;
  packet.amd_format = amdgpu::kHsaAmdPacketTypeExtKernelDispatch;
  packet.setup = 1;
  packet.workgroup_size_x = kCdna5WavefrontSize;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.cluster_count_x = packet.cluster_count_y = packet.cluster_count_z = 1;
  packet.cluster_size_x = 2;
  packet.cluster_size_y = packet.cluster_size_z = 1;
  packet.group_segment_size = 64 * 1024;
  packet.kernel_object = kKernel;
  packet.kernarg_address = reinterpret_cast<void *>(kKernarg);
  packet.completion_signal.handle = RecordingSocFixture::kSignal;
  queue.submit(packet);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  EXPECT_TRUE(invalidated);
  ASSERT_EQ(log.withdrawals.size(), 1u) << "the first peer was not withdrawn";
  EXPECT_EQ(log.refused_launches, 1u);
  std::vector<uint32_t> placed;
  for (const auto &placement : log.placements) {
    EXPECT_TRUE(placement.waves_in_placed_state);
    placed.push_back(placement.workgroup_id);
  }
  std::vector<uint32_t> ended{log.withdrawals.front().workgroup_id};
  for (const auto &completion : log.completions) {
    ended.push_back(completion.workgroup_id);
  }
  std::ranges::sort(placed);
  std::ranges::sort(ended);
  EXPECT_EQ(placed, ended);
  EXPECT_EQ(log.completions.size(), 2u);
  EXPECT_EQ(log.launches.size(), 2u);
  EXPECT_EQ(fx.signal_value(), 0);
}

// When a wave fails, its dispatch is aborted on every CU: by the failing CU
// itself, and by the command processor on the others. Every placed workgroup
// that had not finished is withdrawn once, the launched one included, its held
// waves can no longer be launched, and no workgroup completes.
TEST(HeldWaveLaunchTest, AbortedDispatchWithdrawsUnfinishedWorkgroups) {
  using namespace rocjitsu::amdhsa;
  constexpr uint32_t kCus = 2;
  constexpr uint32_t kSlots = 4;
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.cus_per_xcd = kCus, .wf_slots = kSlots}));
  constexpr uint64_t kKernel = 0x60000;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kKernel);
  fx.memory->write32(kKernel + sizeof(kernel_descriptor_t), test::kUndecodableInstruction);
  constexpr uint32_t kFailing = 0;
  for (RecordingComputeUnit *cu : fx.cus) {
    cu->launch_only(kFailing);
  }
  fx.set_signal_value(1);

  // One-wave workgroups fill every slot of both CUs, so all are placed at once.
  constexpr uint32_t kWorkgroups = kCus * kSlots;
  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor());
  hsa_kernel_dispatch_packet_t packet{};
  packet.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  packet.setup = 1;
  packet.workgroup_size_x = kCdna5WavefrontSize;
  packet.workgroup_size_y = packet.workgroup_size_z = 1;
  packet.grid_size_x = kWorkgroups * kCdna5WavefrontSize;
  packet.grid_size_y = packet.grid_size_z = 1;
  packet.kernel_object = kKernel;
  packet.completion_signal.handle = RecordingSocFixture::kSignal;
  queue.submit(packet);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), kWorkgroups);
  const auto placed = placement_ticks(log);
  ASSERT_EQ(log.launches.size(), 1u);
  EXPECT_EQ(log.launches.front().workgroup_id, kFailing);
  std::set<WorkgroupKey> withdrawn;
  std::set<const amdgpu::ComputeUnitCore *> withdrawing_cus;
  for (const auto &withdrawal : log.withdrawals) {
    EXPECT_TRUE(placed.contains({withdrawal.dispatch_id, withdrawal.workgroup_id}))
        << "withdrawal of a workgroup never placed";
    EXPECT_TRUE(withdrawn.insert({withdrawal.dispatch_id, withdrawal.workgroup_id}).second)
        << "workgroup " << withdrawal.workgroup_id << " withdrawn twice";
    withdrawing_cus.insert(withdrawal.cu);
  }
  EXPECT_EQ(withdrawn.size(), placed.size()) << "a placed workgroup was never withdrawn";
  EXPECT_EQ(withdrawing_cus.size(), kCus);
  EXPECT_EQ(log.refused_launches, kWorkgroups - 1);
  EXPECT_TRUE(log.completions.empty());
  EXPECT_EQ(fx.signal_value(), 1);
}

// Two dispatches of one queue share a CU, and their waves start together. The
// first dispatch's wave ends in the step in which the second's fails, so the
// queue fault cancels both dispatches before that workgroup's completion is
// sent. Both workgroups are withdrawn, none completes, and the completion
// signal is untouched.
void check_same_step_queue_fault(bool external_clock) {
  using namespace rocjitsu::amdhsa;
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.cus_per_xcd = 1, .external_clock = external_clock}));
  constexpr uint64_t kFailingKernel = 0x60000;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kFailingKernel);
  fx.memory->write32(kFailingKernel + sizeof(kernel_descriptor_t), test::kUndecodableInstruction);
  fx.cus.front()->launch_at(2 * RecordingComputeUnit::kHold);
  fx.set_signal_value(2);
  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor());
  fx.dispatch(queue, 1, kCdna5WavefrontSize);
  fx.dispatch(queue, 1, kCdna5WavefrontSize, /*barrier=*/false, kFailingKernel);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), 2u);
  const auto placed = placement_ticks(log);
  ASSERT_EQ(log.launches.size(), 2u);
  ASSERT_EQ(log.launches[0].tick, log.launches[1].tick);
  EXPECT_TRUE(log.completions.empty()) << "a canceled workgroup was reported completed";
  std::set<WorkgroupKey> withdrawn;
  for (const auto &withdrawal : log.withdrawals) {
    EXPECT_TRUE(withdrawn.insert({withdrawal.dispatch_id, withdrawal.workgroup_id}).second)
        << "workgroup " << withdrawal.workgroup_id << " withdrawn twice";
  }
  std::set<WorkgroupKey> placed_keys;
  for (const auto &[key, tick] : placed) {
    placed_keys.insert(key);
  }
  EXPECT_EQ(withdrawn, placed_keys);
  EXPECT_EQ(fx.signal_value(), 2);
}

TEST(HeldWaveLaunchTest, QueueFaultWithdrawsWorkgroupEndedInTheSameStep) {
  check_same_step_queue_fault(false);
}

TEST(HeldWaveLaunchTest, ExternalClockWithdrawsWorkgroupEndedInTheSameCycle) {
  check_same_step_queue_fault(true);
}

// A workgroup ends on the thread stepping its CU, which pauses after releasing
// the wave-state lock and before sending the completion. Another thread then
// suspends an unrelated queue, which takes and releases that lock on every CU
// but leaves the completion to the stepping thread.
TEST(HeldWaveLaunchTest, CompletionIsReportedOnTheSteppingThread) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.cus_per_xcd = 1}));
  amdgpu::CommandProcessor *cp = fx.soc->xcd(0)->command_processor();
  test::AqlQueue queue(fx.memory, cp);
  constexpr uint32_t kIdleQueue = 2;
  constexpr uint64_t kIdleRing = 0xF1000000;
  test::AqlQueue idle_queue(fx.memory, cp, kIdleRing, test::AqlQueue::DEFAULT_RING_SIZE,
                            kIdleRing + 0x10000, kIdleRing + 0x10008, kIdleRing + 0x10010,
                            /*xcd_fanout=*/false, kIdleQueue);
  RecordingComputeUnit *cu = fx.cus.front();
  bool suspended = false;
  std::thread::id updater_id;
  std::function<void()> pause = [&] {
    if (fx.log.launches.empty() || cu->has_active_wfs()) {
      cu->set_notification_flush_hook_for_testing(pause);
      return;
    }
    std::thread updater([&] {
      updater_id = std::this_thread::get_id();
      suspended = cp->update_queue(kIdleQueue, /*process_id=*/0, kIdleRing,
                                   test::AqlQueue::DEFAULT_RING_SIZE, /*queue_percentage=*/0);
    });
    updater.join();
  };
  cu->set_notification_flush_hook_for_testing(pause);
  fx.set_signal_value(1);
  fx.dispatch(queue, 1, kCdna5WavefrontSize);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  EXPECT_TRUE(suspended);
  EXPECT_NE(updater_id, std::thread::id{}) << "the completion was sent before the pause";
  ASSERT_EQ(log.launches.size(), 1u);
  ASSERT_EQ(log.completions.size(), 1u);
  EXPECT_EQ(log.completions.front().thread, log.launches.front().thread);
  EXPECT_NE(log.completions.front().thread, updater_id);
  EXPECT_EQ(fx.signal_value(), 0);
}

// Two dispatches of one queue run on two CUs stepped by two dispatch pool
// threads in the same quantum. The first dispatch's workgroup ends, and its
// thread pauses after releasing that CU's wave-state lock, before sending the
// completion. The second dispatch faults on the other thread, whose queue
// fault aborts the first dispatch on the paused CU. That turns the queued
// completion into a withdrawal, which the paused thread sends once it resumes.
TEST(HeldWaveLaunchTest, WithdrawalOfEndedWorkgroupStaysWithItsThread) {
  using namespace rocjitsu::amdhsa;
  using Clock = std::chrono::steady_clock;
  constexpr auto kTimeout = std::chrono::seconds(30);
  RecordingSocFixture fx;
  // One wave slot per CU places the two dispatches on different CUs.
  ASSERT_NO_FATAL_FAILURE(fx.initialize({.cus_per_xcd = 2, .wf_slots = 1, .dispatch_threads = 2}));
  ASSERT_EQ(fx.soc->dispatch_threads(), 2u);
  constexpr uint64_t kFailingKernel = 0x60000;
  kernel_descriptor_t kd{};
  kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
  fx.memory->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), kFailingKernel);
  fx.memory->write32(kFailingKernel + sizeof(kernel_descriptor_t), test::kUndecodableInstruction);

  // The CU that ran the first dispatch pauses; the faulting CU waits for that
  // pause before it sends its fault.
  struct Roles {
    std::mutex mutex;
    std::thread::id ended_thread;
    std::thread::id faulting_thread;
    const amdgpu::ComputeUnitCore *ended_cu = nullptr;
    const amdgpu::ComputeUnitCore *faulting_cu = nullptr;
    /// Withdrawals already sent when the paused thread resumed.
    size_t withdrawals_on_resume = 0;
    bool timed_out = false;
  } roles;
  std::atomic<bool> ended_paused = false;
  const auto withdrawal_from = [&](const amdgpu::ComputeUnitCore *cu) {
    const std::lock_guard lock(fx.log.mutex);
    return std::ranges::any_of(fx.log.withdrawals,
                               [cu](const NoticeLog::Notice &notice) { return notice.cu == cu; });
  };
  const auto time_out = [&] {
    const std::lock_guard lock(roles.mutex);
    roles.timed_out = true;
  };
  std::array<std::function<void()>, 2> pause;
  for (size_t i = 0; i < pause.size(); ++i) {
    pause[i] = [&, i] {
      RecordingComputeUnit *cu = fx.cus[i];
      const amdgpu::ComputeUnitCore *core = cu;
      std::optional<bool> ended;
      {
        const std::lock_guard lock(fx.log.mutex);
        const auto launch = std::ranges::find(fx.log.launches, core, &NoticeLog::Notice::cu);
        if (launch != fx.log.launches.end()) {
          ended = launch->dispatch_id == fx.log.placements.front().dispatch_id;
        }
      }
      if (!ended || cu->has_active_wfs()) {
        cu->set_notification_flush_hook_for_testing(pause[i]);
        return;
      }
      const Clock::time_point deadline = Clock::now() + kTimeout;
      if (*ended) {
        {
          const std::lock_guard lock(roles.mutex);
          roles.ended_thread = std::this_thread::get_id();
          roles.ended_cu = cu;
        }
        ended_paused = true;
        const amdgpu::ComputeUnitCore *faulting_cu = fx.cus[1 - i];
        while (!withdrawal_from(faulting_cu)) {
          if (Clock::now() > deadline) {
            time_out();
            return;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const std::lock_guard log_lock(fx.log.mutex);
        const std::lock_guard lock(roles.mutex);
        roles.withdrawals_on_resume = fx.log.withdrawals.size();
        return;
      }
      {
        const std::lock_guard lock(roles.mutex);
        roles.faulting_thread = std::this_thread::get_id();
        roles.faulting_cu = cu;
      }
      while (!ended_paused) {
        if (Clock::now() > deadline) {
          time_out();
          return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    };
    fx.cus[i]->set_notification_flush_hook_for_testing(pause[i]);
    fx.cus[i]->launch_at(2 * RecordingComputeUnit::kHold);
  }
  fx.set_signal_value(2);
  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor());
  fx.dispatch(queue, 1, kCdna5WavefrontSize);
  fx.dispatch(queue, 1, kCdna5WavefrontSize, /*barrier=*/false, kFailingKernel);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), 2u);
  ASSERT_EQ(log.launches.size(), 2u);
  ASSERT_EQ(log.launches[0].tick, log.launches[1].tick);
  EXPECT_FALSE(roles.timed_out);
  ASSERT_NE(roles.ended_cu, nullptr) << "the ended workgroup's completion was not paused";
  ASSERT_NE(roles.faulting_cu, nullptr) << "the fault was sent before the pause";
  ASSERT_NE(roles.ended_thread, roles.faulting_thread)
      << "one thread stepped both CUs in the same quantum";
  EXPECT_EQ(roles.withdrawals_on_resume, 1u)
      << "the paused workgroup was withdrawn before its thread resumed";
  EXPECT_TRUE(log.completions.empty()) << "a canceled workgroup was reported completed";
  ASSERT_EQ(log.withdrawals.size(), 2u);
  const uint32_t ended_dispatch = log.placements.front().dispatch_id;
  for (const auto &withdrawal : log.withdrawals) {
    const bool ended = withdrawal.dispatch_id == ended_dispatch;
    EXPECT_EQ(withdrawal.cu, ended ? roles.ended_cu : roles.faulting_cu);
    EXPECT_EQ(withdrawal.thread, ended ? roles.ended_thread : roles.faulting_thread)
        << "dispatch " << withdrawal.dispatch_id << " was withdrawn on another thread";
  }
  EXPECT_EQ(log.refused_launches, 0u);
  EXPECT_EQ(fx.signal_value(), 2);
}

// A clocked driver that runs its CU only while the CU has a runnable wave is
// not woken by a held wave's placement, but is woken by its launch.
TEST(HeldWaveLaunchTest, LaunchWakesClockedDriver) {
  RecordingSocFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize({}));
  for (RecordingComputeUnit *cu : fx.cus) {
    cu->drive_by_clock();
  }
  test::AqlQueue queue(fx.memory, fx.soc->xcd(0)->command_processor());
  constexpr uint32_t kWorkgroups = 2;
  fx.set_signal_value(1);
  fx.dispatch(queue, kWorkgroups, kCdna5WavefrontSize);
  fx.engine->run();

  const NoticeLog &log = fx.log;
  ASSERT_EQ(log.placements.size(), kWorkgroups);
  simdojo::Tick first_launch = std::numeric_limits<simdojo::Tick>::max();
  for (const auto &placement : log.placements) {
    EXPECT_FALSE(placement.runnable) << "a held wave counts as runnable";
    first_launch = std::min(first_launch, placement.tick + RecordingComputeUnit::kHold);
  }
  ASSERT_FALSE(log.driver_wakes.empty()) << "launching the waves did not wake the driver";
  for (simdojo::Tick wake : log.driver_wakes) {
    EXPECT_GE(wake, first_launch) << "the driver woke before any wave was launched";
  }
  expect_held_then_completed(log, placement_ticks(log));
  EXPECT_EQ(fx.signal_value(), 0);
}

} // namespace
