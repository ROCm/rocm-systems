// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file dbi_sim.h
/// @brief Minimal single-CU simulator harness shared by the DBI simulator tests.
///
/// Lays out a kernel descriptor plus code in GPU memory (AMDHSA ABI), dispatches
/// one workgroup by default, runs to completion, and reads VGPRs back from the halt
/// snapshot. A wavefront frees its register file at s_endpgm, so the final
/// register state has to come from a HaltSnapshotPlugin captured at halt rather
/// than from the CU. Guest memory can be seeded with write_memory() and read back
/// with run_and_read_memory().
///
/// @warning The descriptor this dispatches is **not** the patched code object's.
/// write_kernel() creates a descriptor with 256 vector registers. CDNA spill
/// probes use 128 ordinary VGPRs and 128 AccVGPRs. The caller supplies the
/// private segment size and initialize() selects the fixture's SGPR allocation.
///
/// The kernarg segment pointer is one place the two descriptors do have to
/// agree, since the DBI entry prologue reads it at a slot fixed at patch time
/// from the patched descriptor's enable bits. set_kernarg() is what makes the
/// synthesized descriptor carry the same properties word, so the CP writes the
/// pointer where the prologue expects it rather than where it happens to land.
/// The entry is another: the DBI entry prologue is a stub the patched descriptor
/// is redirected to, so set_entry_offset() has to name it or the dispatch
/// starts at the original entry and skips the prologue. The simulator does not
/// check the entry's 256-byte alignment, so this cannot catch a misplaced stub.
///
/// Wave size agrees only when a test asks: the synthesized descriptor sets
/// ENABLE_WAVEFRONT_SIZE32 only after set_wave32_dispatch(). Otherwise
/// kernel_wavefront_size() reports 64 and an RDNA target dispatches Wave64
/// however its patched ELF was planned, and initialize()'s wave_size only says
/// how many lanes to dispatch and read back.

#pragma once

#include "../aql_queue.h"
#include "../config_test_util.h"
#include "../dbi_test_util.h"
#include "../halt_snapshot_plugin.h"
#include "rocjitsu/isa/isa_family.h"

#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/soc.h"

#include "simdojo/sim/simulation.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace test {

/// @brief One-CU simulator (CDNA3, CDNA4, or RDNA4, selected by initialize()
///        arch) for executing a patched DBI kernel.
class DbiSim {
public:
  /// @param arch Config/VM arch string: "cdna3", "cdna4", or "rdna4".
  /// @param wave_size 64 for CDNA, 32 for RDNA4.
  /// @param granulated_sgpr_count SGPR allocation field from the synthetic target descriptor.
  void initialize(std::string_view arch, uint32_t wave_size,
                  uint32_t granulated_sgpr_count = kCallableProbeGranulatedSgprCount) {
    util::StringDiagnostic admission_diagnostic;
    wave_size_ = wave_size;
    granulated_sgpr_count_ = granulated_sgpr_count;
    const std::string json =
        std::string(R"({"config_version":3,"max_ticks":100000,"num_threads":1,"vm":{"arch":")") +
        std::string(arch) +
        R"("},)"
        R"("topology":{"root":{"name":"soc","type":"soc","children":[)"
        R"({"name":"vram","type":"gpu_memory"},)"
        R"({"name":"xcd0","type":"xcd","children":[)"
        R"({"name":"l2","type":"l2_cache"},)"
        R"({"name":"cp","type":"command_processor"},)"
        R"({"name":"se0","type":"shader_engine","children":[)"
        R"({"name":"cu[0:1]","type":"compute_unit","config":[)"
        R"({"key":"num_wf_slots","value":"10"},)"
        R"({"key":"sgprs_per_wf","value":"800"},)"
        R"({"key":"vgprs_per_wf","value":"256"},)"
        R"({"key":"lds_size_kb","value":"64"})"
        R"(]}]}]}]},"links":[)"
        R"({"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},)"
        R"({"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10})"
        R"(]}})";
    ASSERT_TRUE(load_valid_config_from_string(json, loaded_));
    soc_ = loaded_.soc();
    mem_ = loaded_.memory();
    engine_ = std::make_unique<simdojo::SimulationEngine>(loaded_.engine_config);
    engine_->topology().set_root(loaded_.take_root());
    ASSERT_TRUE(loaded_.wire_links(engine_->topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    ASSERT_TRUE(engine_->create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    plugin_group_ = make_halt_snapshot_group(&snapshot_plugin_);
    soc_->set_plugin_group(plugin_group_);
  }

  amdgpu::CommandProcessor *cp() { return soc_->xcd(0)->command_processor(); }

  /// @brief Register an additional test plugin after initialize() and before dispatch.
  bool add_plugin(std::unique_ptr<ExecutionPlugin> plugin) {
    return plugin_group_->add(std::move(plugin));
  }

  /// @brief Address of the synthesized descriptor; code follows immediately.
  static constexpr uint64_t KERNEL_ADDR = 0x1000;

  /// @brief Address the kernarg image passed to set_kernarg() is loaded at, and
  ///        therefore the value the CP places in the kernarg SGPR pair.
  static constexpr uint64_t KERNARG_ADDR = 0x40000;

  /// @brief Supply the bytes dispatched as the kernarg segment.
  /// @details Loaded at KERNARG_ADDR on every subsequent run. @p properties goes
  /// into the synthesized descriptor's kernel_code_properties, and the default
  /// declares the kernarg pointer as the only user SGPR, putting it at s[0:1].
  /// Pass more properties only to move the pointer deliberately; @p
  /// user_sgpr_count must then be the total those properties imply, since a
  /// descriptor whose count disagrees with its enable bits places the system
  /// SGPRs somewhere no real kernel would read.
  ///
  /// A DbiSim that is never given kernargs leaves the word 0, which takes the
  /// CP's fallback for internal test dispatches, the else branch of the enable-bit
  /// walk in CommandProcessor::init_wavefront_regs.
  /// That path writes nothing when the dispatch carries no kernarg address.
  void set_kernarg(
      std::vector<uint8_t> bytes,
      uint32_t properties = rocjitsu::amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR,
      uint32_t user_sgpr_count = 2) {
    kernarg_bytes_ = std::move(bytes);
    kernarg_properties_ = properties;
    user_sgpr_count_ = user_sgpr_count;
  }

  /// @brief Copy @p bytes into guest memory at @p addr.
  /// @details Persists for the life of this DbiSim. The harness itself owns the
  /// kernel at 0x1000, the kernargs at KERNARG_ADDR, and the queue rings from
  /// AqlQueue::DEFAULT_RING_ADDR up. A run with private_bytes also gets per-wave
  /// scratch from 0x1'0000'0000, the CP's fallback when a dispatch names no
  /// scratch backing, which this harness never does. Place data clear of all
  /// four.
  void write_memory(uint64_t addr, std::span<const uint8_t> bytes) {
    mem_->load_image(bytes.data(), bytes.size(), addr);
  }

  /// @brief Dispatch Wave32 on an RDNA target, matching a patched descriptor
  ///        with the Wave32 bit set. Requires an initialize() wave_size of 32.
  void set_wave32_dispatch() {
    EXPECT_EQ(wave_size_, 32u) << "set_wave32_dispatch() needs initialize(arch, 32)";
    wave32_dispatch_ = true;
  }

  /// @brief Offset into the code passed to run_*() that dispatch enters at, as
  ///        the patched descriptor's .text-relative entry. Defaults to 0.
  void set_entry_offset(uint64_t offset) { entry_offset_ = offset; }

  /// @brief Dispatch this many workgroups along X, each containing one wave.
  void set_workgroup_count_x(uint32_t count) {
    ASSERT_GT(count, 0u);
    workgroup_count_x_ = count;
  }

  /// @brief Write a kernel_descriptor_t (entry at the set_entry_offset() offset
  ///        into the code) followed by @p code, with @p private_bytes of
  ///        per-lane scratch.
  /// @return The kernel_object address.
  /// @note The descriptor is synthesized, not the patched object's -- see the
  ///   file-level warning.
  uint64_t write_kernel(uint64_t addr, const std::vector<uint32_t> &code, uint32_t private_bytes) {
    using namespace rocjitsu::amdhsa;
    kernel_descriptor_t kd{};
    kd.kernel_code_entry_byte_offset =
        static_cast<int64_t>(sizeof(kernel_descriptor_t) + entry_offset_);
    kd.kernel_code_properties = kernarg_properties_;
    if (wave32_dispatch_) {
      RJ_AMDHSA_BITS_SET(kd.kernel_code_properties, KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32,
                         1);
    }
    const IsaFamily arch = soc_->arch();
    const uint32_t vgpr_granule =
        descriptor_vgpr_granularity_for_wavefront(arch, kernel_wavefront_size(arch, kd));
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT,
                       256 / vgpr_granule - 1);
    if (arch == IsaFamily::Cdna3 || arch == IsaFamily::Cdna4) {
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc3, COMPUTE_PGM_RSRC3_GFX90A_ACCUM_OFFSET, 128 / 4 - 1);
    }
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1, COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                       granulated_sgpr_count_);
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc2, COMPUTE_PGM_RSRC2_USER_SGPR_COUNT, user_sgpr_count_);
    kd.kernarg_size = static_cast<uint32_t>(kernarg_bytes_.size());
    kd.private_segment_fixed_size = private_bytes;

    mem_->load_image(reinterpret_cast<const uint8_t *>(&kd), sizeof(kd), addr);
    mem_->load_image(reinterpret_cast<const uint8_t *>(code.data()), code.size() * sizeof(uint32_t),
                     addr + sizeof(kernel_descriptor_t));
    return addr;
  }

  /// @brief Dispatch @p code and return, for each register in @p regs, its
  ///        per-lane values from @p workgroup_id after the kernel halts.
  ///
  /// @details Reading several registers from one dispatch rather than one each
  /// keeps assertions about them statements about a single execution.
  ///
  /// @return One vector per entry of @p regs, each @p wave_size long; empty when
  ///   the selected workgroup did not halt. Callers must check the size before
  ///   indexing per lane.
  std::vector<std::vector<uint32_t>> run_and_read_vgprs(const std::vector<uint32_t> &code,
                                                        uint32_t private_bytes,
                                                        const std::vector<uint32_t> &regs,
                                                        uint32_t workgroup_id = 0) {
    const WavefrontSnapshot *wf = run(code, private_bytes, 0, workgroup_id);
    if (wf == nullptr) {
      return std::vector<std::vector<uint32_t>>(regs.size());
    }

    std::vector<std::vector<uint32_t>> out(regs.size());
    for (size_t i = 0; i < regs.size(); ++i) {
      out[i].resize(wave_size_);
      for (uint32_t lane = 0; lane < wave_size_; ++lane) {
        out[i][lane] = wf->vgpr(regs[i], lane);
      }
    }
    return out;
  }

  /// @brief Dispatch one workgroup and read each requested VGPR from all waves
  ///        that halted in this dispatch.
  /// @return One vector per register, containing one wave_size block per halted
  ///   wave in halt order. No ordering by wave index is guaranteed.
  std::vector<std::vector<uint32_t>> run_and_read_workgroup_vgprs(const std::vector<uint32_t> &code,
                                                                  uint32_t private_bytes,
                                                                  const std::vector<uint32_t> &regs,
                                                                  uint32_t workgroup_size) {
    const size_t halts_before = snapshot_plugin_->snapshots().size();
    run(code, private_bytes, workgroup_size);
    const std::vector<WavefrontSnapshot> &snapshots = snapshot_plugin_->snapshots();
    std::vector<std::vector<uint32_t>> out(regs.size());
    for (size_t wave = halts_before; wave < snapshots.size(); ++wave) {
      for (size_t i = 0; i < regs.size(); ++i) {
        for (uint32_t lane = 0; lane < wave_size_; ++lane) {
          out[i].push_back(snapshots[wave].vgpr(regs[i], lane));
        }
      }
    }
    return out;
  }

  /// @brief run_and_read_vgprs() for a single register.
  std::vector<uint32_t> run_and_read_vgpr(const std::vector<uint32_t> &code, uint32_t private_bytes,
                                          uint32_t reg) {
    return run_and_read_vgprs(code, private_bytes, {reg}).front();
  }

  /// @brief Dispatch @p code over one wave and return the 64-bit SGPR pair based
  ///        at architectural index @p base after the kernel halts.
  /// @return std::nullopt when no wave halted, so an absent value is
  ///   distinguishable from a genuine zero pair.
  std::optional<uint64_t> run_and_read_sgpr64(const std::vector<uint32_t> &code,
                                              uint32_t private_bytes, uint32_t base) {
    const WavefrontSnapshot *wf = run(code, private_bytes);
    if (wf == nullptr) {
      return std::nullopt;
    }
    return wf->sgpr64(base);
  }

  /// @brief Dispatch @p code over one wave and return the @p size bytes of guest
  ///        memory at @p addr after the kernel halts.
  /// @return std::nullopt when no wave of this dispatch halted, so an absent
  ///   result is distinguishable from memory the kernel left zeroed.
  /// @note A DbiSim runs only its first dispatch. The engine clears its done
  ///   flag only in create(), so a later dispatch never executes and this
  ///   returns std::nullopt for it, even when its kernel would halt.
  std::optional<std::vector<uint8_t>> run_and_read_memory(const std::vector<uint32_t> &code,
                                                          uint32_t private_bytes, uint64_t addr,
                                                          size_t size) {
    // run() also reports a halt from an earlier dispatch, so require that this
    // dispatch added one.
    const size_t halts_before = snapshot_plugin_->snapshots().size();
    run(code, private_bytes);
    if (snapshot_plugin_->snapshots().size() == halts_before) {
      return std::nullopt;
    }
    // This topology's caches already write stores through to GpuMemory, so the
    // flush changes nothing today. It is SoC's documented visibility point, and
    // keeps the read-back correct if a cache here starts holding dirty lines.
    soc_->flush_all();
    std::vector<uint8_t> bytes(size);
    mem_->read_block(addr, bytes);
    return bytes;
  }

private:
  /// @brief Dispatch workgroups and return the selected group's first halt snapshot.
  /// @details A zero workgroup_size selects one wave. Repeated runs retain
  /// snapshots, so the first matching snapshot may be from an earlier run.
  const WavefrontSnapshot *run(const std::vector<uint32_t> &code, uint32_t private_bytes,
                               uint32_t workgroup_size = 0, uint32_t workgroup_id = 0) {
    const uint64_t ko = write_kernel(KERNEL_ADDR, code, private_bytes);
    if (!kernarg_bytes_.empty()) {
      mem_->load_image(kernarg_bytes_.data(), kernarg_bytes_.size(), KERNARG_ADDR);
    }
    // Callers reuse one DbiSim for several dispatches, and each AqlQueue leaves
    // its registration behind on the CP, so every run needs its own queue --
    // its own id, since two live queues sharing one on a CP are rejected (fan-out
    // routes shards back by (queue_id, process_id)), and its own ring and pointer
    // page, since queues sharing a ring would let one doorbell be fetched and
    // dispatched once per registration.
    const uint32_t queue_id = ++queue_seq_;
    const uint64_t ring = AqlQueue::DEFAULT_RING_ADDR + uint64_t{queue_id} * 0x100000ULL;
    AqlQueue queue(mem_, cp(), ring, AqlQueue::DEFAULT_RING_SIZE, ring + 0x10000, ring + 0x10008,
                   ring + 0x10010, /*xcd_fanout=*/false, /*queue_id=*/queue_id);
    const uint32_t threads = workgroup_size == 0 ? wave_size_ : workgroup_size;
    queue.dispatch(ko, /*grid_size_x=*/threads * workgroup_count_x_,
                   /*workgroup_size_x=*/threads, kernarg_bytes_.empty() ? 0 : KERNARG_ADDR);
    engine_->run();

    for (const WavefrontSnapshot &snapshot : snapshot_plugin_->snapshots()) {
      if (snapshot.wg_id == workgroup_id) {
        return &snapshot;
      }
    }
    return nullptr;
  }

  uint32_t wave_size_ = 64;
  uint32_t granulated_sgpr_count_ = kCallableProbeGranulatedSgprCount;
  bool wave32_dispatch_ = false;
  uint32_t queue_seq_ = 0;
  uint32_t workgroup_count_x_ = 1;
  uint64_t entry_offset_ = 0;
  uint32_t kernarg_properties_ = 0;
  uint32_t user_sgpr_count_ = 2;
  std::vector<uint8_t> kernarg_bytes_;
  config::LoadedConfig loaded_;
  SoC *soc_ = nullptr;
  amdgpu::GpuMemory *mem_ = nullptr;
  std::shared_ptr<ExecutionPluginGroup> plugin_group_;
  HaltSnapshotPlugin *snapshot_plugin_ = nullptr;
  std::unique_ptr<simdojo::SimulationEngine> engine_;
};

} // namespace test
} // namespace rocjitsu
