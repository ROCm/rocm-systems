// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "aql_queue.h"
#include "config_test_util.h"
#include "halt_snapshot_plugin.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/amdgpu/cu/shader_engine.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "rocjitsu/vm/soc.h"
#include "simdojo/sim/simulation.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu::vm_test {

// SOPP encoding: bits[31:23] = 0x17F (SOPP prefix), bits[22:16] = op.
inline constexpr uint32_t SOPP_S_NOP = 0xBF800000;
inline constexpr uint32_t SOPP_S_ENDPGM = 0xBF810000;
inline constexpr uint32_t SOPP_S_TRAP_1 = 0xBF920001;
// RDNA1/2 TRAPSTS reads carry the read-only DP_RATE[31:29] = 2 (1/16 rate).
inline constexpr uint32_t kGfx10TrapstsDpRate = 2u << 29;

struct VmFixture {
  std::unique_ptr<simdojo::SimulationEngine> engine;
  SoC *soc_ptr = nullptr;
  amdgpu::GpuMemory *gpu_mem = nullptr;

  void initialize(std::string_view arch = "cdna3", uint32_t num_cus = 1, uint32_t num_wf_slots = 10,
                  uint32_t lds_size_kb = 64, std::optional<uint32_t> sgprs_per_wf = std::nullopt,
                  uint32_t vgprs_per_wf = 256, uint32_t num_shader_engines = 1,
                  uint64_t max_ticks = 10000, bool create_engine = true,
                  std::string_view exec_mode = "functional") {
    // Leave space for 106 SGPRs on targets with a fixed wave allocation.
    const bool encoded =
        isa_properties(config::parse_arch(std::string(arch))).descriptor_sgpr_count_encoded;
    const uint32_t sgpr_block = sgprs_per_wf.value_or(encoded ? 104u : 112u);
    std::string cu_range = "cu[0:" + std::to_string(num_cus) + "]";
    std::string shader_engines;
    std::string links;
    uint32_t port = 0;
    for (uint32_t se = 0; se < num_shader_engines; ++se) {
      if (se > 0) {
        shader_engines += ",";
      }
      shader_engines += R"({"name":"se)" + std::to_string(se) +
                        R"(","type":"shader_engine","children":[)"
                        R"({"name":")" +
                        cu_range +
                        R"(","type":"compute_unit","config":[)"
                        R"({"key":"num_wf_slots","value":")" +
                        std::to_string(num_wf_slots) +
                        R"("},)"
                        R"({"key":"sgprs_per_wf","value":")" +
                        std::to_string(sgpr_block) +
                        R"("},)"
                        R"({"key":"vgprs_per_wf","value":")" +
                        std::to_string(vgprs_per_wf) +
                        R"("},)"
                        R"({"key":"lds_size_kb","value":")" +
                        std::to_string(lds_size_kb) +
                        R"("})"
                        R"(]}]})";
      for (uint32_t cu = 0; cu < num_cus; ++cu, ++port) {
        if (!links.empty()) {
          links += ",";
        }
        links += R"({"src":"xcd0.cp.req_)" + std::to_string(port) + R"(","dst":"xcd0.se)" +
                 std::to_string(se) + R"(.cu)" + std::to_string(cu) +
                 R"(.cpl","latency":1,"weight":2})";
        links += R"(,{"src":"xcd0.se)" + std::to_string(se) + R"(.cu)" + std::to_string(cu) +
                 R"(.req","dst":"xcd0.l2.cpl_)" + std::to_string(port) +
                 R"(","latency":1,"weight":10})";
      }
    }

    std::string json = R"({"config_version":1,"max_ticks":)" + std::to_string(max_ticks) +
                       R"(,"exec_mode":")" + std::string(exec_mode) +
                       R"(","num_threads":1,"vm":{"arch":")" + std::string(arch) +
                       R"("},)"
                       R"("topology":{"root":{"name":"soc","type":"soc","children":[)"
                       R"({"name":"vram","type":"gpu_memory"},)"
                       R"({"name":"xcd0","type":"xcd","children":[)"
                       R"({"name":"l2","type":"l2_cache"},)"
                       R"({"name":"cp","type":"command_processor"},)" +
                       shader_engines + R"(]}]},"links":[)" + links + R"(]}})";
    initialize_topology(json, create_engine);
  }

  void initialize_topology(const std::string &json, bool create_engine = true) {
    util::StringDiagnostic admission_diagnostic;
    config::LoadedConfig loaded;
    ASSERT_TRUE(test::load_valid_config_from_string(json, loaded));
    soc_ptr = loaded.soc();
    gpu_mem = loaded.memory();
    engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);
    engine->topology().set_root(loaded.take_root());
    ASSERT_TRUE(loaded.wire_links(engine->topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    if (create_engine) {
      ASSERT_TRUE(engine->create(admission_diagnostic.emitter()).succeeded())
          << admission_diagnostic.message();
    }
  }

  amdgpu::Xcd *xcd(uint32_t idx = 0) { return soc_ptr->xcd(idx); }
  amdgpu::ShaderEngine *se(uint32_t idx = 0) { return soc_ptr->xcd(0)->shader_engine(idx); }
  amdgpu::GpuMemory *mem() { return gpu_mem; }
  amdgpu::ComputeUnitCore *cu(uint32_t idx = 0) { return se()->compute_unit(idx); }
  amdgpu::CommandProcessor *cp(uint32_t idx = 0) { return xcd(idx)->command_processor(); }

  /// Install a HaltSnapshotPlugin that records each wavefront's final register
  /// state at s_endpgm (before resources are freed). Call before dispatching.
  test::HaltSnapshotPlugin *capture_halts() {
    plugin_group_ = test::make_halt_snapshot_group(&snapshot_plugin_);
    soc_ptr->set_plugin_group(plugin_group_);
    return snapshot_plugin_;
  }

  /// Place a single resident wavefront on CU 0 without running it to s_endpgm.
  /// Used by tests that drive individual instructions and then read the register
  /// file directly — the wave stays resident (its resources are not freed) until
  /// the fixture is destroyed.
  amdgpu::Wavefront *dispatch_scratch_wf(uint32_t num_sgprs = 104, uint32_t num_vgprs = 256) {
    return cu()->dispatch_wf(/*wg_id=*/0, /*pc=*/0x1040, num_sgprs, num_vgprs);
  }

  std::shared_ptr<ExecutionPluginGroup> plugin_group_;
  test::HaltSnapshotPlugin *snapshot_plugin_ = nullptr;

  // A zero encoded ACCUM_OFFSET reserves only v0-v3 for ordinary VGPRs.
  void set_accum_offset(uint64_t kernel, uint32_t ordinary_vgprs) {
    using namespace rocjitsu::amdhsa;
    assert(ordinary_vgprs >= 4 && ordinary_vgprs <= 256 && ordinary_vgprs % 4 == 0);
    const uint64_t address = kernel + offsetof(kernel_descriptor_t, compute_pgm_rsrc3);
    uint32_t rsrc3 = mem()->read32(address);
    RJ_AMDHSA_BITS_SET(rsrc3, COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET, ordinary_vgprs / 4 - 1);
    mem()->write32(address, rsrc3);
  }

  /// Write a kernel descriptor + instructions to GPU memory per AMDHSA ABI.
  /// Returns the kernel_object address.
  uint64_t write_kernel(uint64_t addr, const void *code, size_t code_size, uint32_t sgprs = 104,
                        uint32_t vgprs = 256, uint32_t user_sgprs = 2,
                        uint32_t group_segment_fixed_size = 0, bool wgp_mode = false,
                        uint32_t enable_vgpr_workitem_id = 0, uint32_t extra_compute_pgm_rsrc1 = 0,
                        bool wave32 = true) {
    using namespace rocjitsu::amdhsa;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset = sizeof(kernel_descriptor_t);
    RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32,
                       static_cast<uint32_t>(wave32));
    kd.compute_pgm_rsrc1 |= extra_compute_pgm_rsrc1;
    const uint32_t wave_size = kernel_wavefront_size(cu()->arch(), kd);
    const uint32_t vgpr_granule =
        descriptor_vgpr_granularity_for_wavefront(cu()->arch(), wave_size);
    assert(vgpr_granule != 0 && vgprs % vgpr_granule == 0);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                       ((vgprs / vgpr_granule) - 1));
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                       ((sgprs / 8) - 1));
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, user_sgprs);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_WGP_MODE, (wgp_mode ? 1u : 0u));
    kd.group_segment_fixed_size = group_segment_fixed_size;
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_ENABLE_VGPR_WORKITEM_ID,
                       enable_vgpr_workitem_id);
    mem()->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), addr);
    mem()->load_image(static_cast<const uint8_t *>(code), code_size,
                      addr + sizeof(kernel_descriptor_t));
    // These kernels use ordinary VGPRs throughout the allocation.
    if (cu()->arch() == rocjitsu::IsaFamily::Cdna2 || cu()->arch() == rocjitsu::IsaFamily::Cdna3 ||
        cu()->arch() == rocjitsu::IsaFamily::Cdna4) {
      set_accum_offset(addr, std::min(vgprs, amdgpu::ACC_VGPR_OFFSET));
    }
    return addr;
  }
};

// Track each wave incarnation separately: a rollback may reuse the same slot.
class CancellationLifecyclePlugin : public ExecutionPlugin,
                                    public AmdgpuDispatchCancellationObserver {
public:
  CancellationLifecyclePlugin() : ExecutionPlugin("cancellation_lifecycle") {}
  uint32_t launches = 0;
  uint32_t cancellations = 0;
  uint32_t halts = 0;
  uint32_t completed_workgroups = 0;
  uint32_t completed_dispatches = 0;
  std::vector<uint32_t> cancelled_dispatches;
  std::vector<amdgpu::InstructionExecutionError> cancellation_errors;
  std::function<void(amdgpu::Wavefront &)> on_launch;

  void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &wave) override {
    ++launches;
    if (on_launch) {
      on_launch(wave);
    }
  }
  void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wave) override {
    EXPECT_FALSE(wave.is_halted());
    EXPECT_GT(wave.num_sgprs(), 0u);
    cancellation_errors.push_back(wave.instruction_execution_error());
    ++cancellations;
  }
  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &) override { ++halts; }
  void onAmdgpuWorkgroupCompleted(uint32_t, uint32_t) override { ++completed_workgroups; }
  void onAmdgpuDispatchExecutionEnd(uint32_t) override { ++completed_dispatches; }
  void onAmdgpuDispatchCancelled(uint32_t id) override { cancelled_dispatches.push_back(id); }
};

/// @brief Reserve a scratch slot between placement's availability check and wave setup.
class ScratchLeaseRace final : public ExecutionPlugin {
public:
  explicit ScratchLeaseRace(std::function<std::shared_ptr<amdgpu::Pm4ScratchPool>()> find_pool)
      : ExecutionPlugin("scratch-lease-race"), find_pool_(std::move(find_pool)) {}

  void onAmdgpuDispatchExecutionBegin(uint32_t) override {
    pool = find_pool_();
    ASSERT_NE(pool, nullptr);
    util::FailureOr<std::shared_ptr<uint32_t>> acquired = pool->acquire();
    ASSERT_TRUE(acquired.succeeded());
    lease = std::move(acquired.value());
  }
  void onAmdgpuWavefrontDispatched(amdgpu::Wavefront &) override { ++waves; }
  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &) override { ++halts; }

  std::shared_ptr<amdgpu::Pm4ScratchPool> pool;
  std::shared_ptr<uint32_t> lease;
  uint32_t waves = 0;
  uint32_t halts = 0;

private:
  std::function<std::shared_ptr<amdgpu::Pm4ScratchPool>()> find_pool_;
};

inline void init_completion_signal(amdgpu::GpuMemory *mem, uint64_t signal_addr) {
  mem->write64(signal_addr, 0);
  mem->write64(signal_addr + 8, 1);
  mem->write64(signal_addr + 16, 0);
  mem->write32(signal_addr + 24, 0);
}

inline int64_t completion_signal_value(amdgpu::GpuMemory *mem, uint64_t signal_addr) {
  return static_cast<int64_t>(mem->read64(signal_addr + 8));
}

inline hsa_kernel_dispatch_packet_t make_dispatch_packet(uint64_t kernel_object,
                                                         uint64_t signal_addr,
                                                         uint32_t grid_size_x = 64,
                                                         uint16_t workgroup_size_x = 64) {
  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  pkt.setup = 1;
  pkt.workgroup_size_x = workgroup_size_x;
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = grid_size_x;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.kernel_object = kernel_object;
  pkt.completion_signal.handle = signal_addr;
  return pkt;
}

// Drive the engine until the listed CUs have no resident wavefronts. A wavefront
// frees itself at s_endpgm (num_wfs()/has_active_wfs() drop as it halts), so the
// kernel is complete once every listed CU reports idle. Waves that need their final
// register state inspected should capture it via HaltSnapshotPlugin, which snapshots
// at halt regardless of where this loop stops.
inline void step_until_halted(simdojo::SimulationEngine &engine,
                              std::initializer_list<amdgpu::ComputeUnitCore *> cus,
                              uint32_t max_steps = 10000) {
  auto any_active = [&]() {
    for (auto *cu : cus) {
      if (cu->has_active_wfs()) {
        return true;
      }
    }
    return false;
  };
  bool saw_work = false;
  for (uint32_t i = 0; i < max_steps && engine.step(); ++i) {
    if (any_active()) {
      saw_work = true;
    } else if (saw_work) {
      break;
    }
  }
}

} // namespace rocjitsu::vm_test
