// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file spi.h
/// @brief Shader Processor Input (SPI) — workgroup scheduler within a Shader Engine.
///
/// @details The SPI receives workgroups from the Asynchronous Compute Engine (ACE)
/// and assigns them to Compute Units based on resource availability (WF slots,
/// VGPR, SGPR, LDS). It maintains per-queue ordering (strict WG ID order per
/// AQL queue) and selects the oldest ready WG from the least recently used queue
/// for dispatch. All wavefronts of a workgroup land on the same CU.

#pragma once

#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/isa_traits.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/workgroup_key.h"
#include "rocjitsu/vm/amdgpu/cu/workgroup_processor.h"
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "util/bit.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace rocjitsu {
namespace amdgpu {

/// @brief Shader Processor Input — queues workgroups and dispatches to CUs.
class ShaderProcessorInput {
public:
  /// Fill launch registers after the common wave state has been initialized.
  using WfInitFn = std::function<void(ComputeUnitCore *, Wavefront *, const DispatchEntry &,
                                      uint32_t wg_id, uint32_t wf_idx)>;
  using WgDispatchFn =
      std::function<void(uint32_t wg_id, const DispatchEntry &, std::span<Wavefront *> wfs)>;

  /// @brief A queued workgroup request from an ACE pipe.
  struct WgRequest {
    uint32_t pipe_id;
    uint32_t global_wg_id;
    DispatchEntry *entry;
  };

  /// @brief Resources selected for one workgroup.
  struct WorkgroupPlacement {
    ComputeUnitCore *cu = nullptr;
    Lds *lds = nullptr;
    uint32_t lds_base = 0;
    ShaderProcessorInput *wgp_owner = nullptr;
  };

  explicit ShaderProcessorInput(std::vector<ComputeUnitCore *> cus,
                                uint32_t cus_per_shader_array = 0)
      : cus_(std::move(cus)) {
    cu_to_wgp_.assign(cus_.size(), std::numeric_limits<size_t>::max());
    for_each_wgp_pair(cus_, cus_per_shader_array, [&](size_t i) {
      cu_to_wgp_[i] = wgps_.size();
      cu_to_wgp_[i + 1] = wgps_.size();
      wgps_.push_back(std::make_unique<WgpResource>(cus_[i], cus_[i + 1]));
    });
  }

  /// Visit the first CU of each pair in the order used for WGP placement.
  template <typename Fn>
  static void for_each_wgp_pair(std::span<ComputeUnitCore *const> cus,
                                uint32_t cus_per_shader_array, Fn &&visit) {
    for (size_t i = 0; i + 1 < cus.size();) {
      // Pair consecutive siblings. A CU in a singleton workgroup processor
      // must never share LDS with a CU in the next processor.
      // Inferred pairs also restart at each advertised shader-array boundary.
      const bool array_end = cus_per_shader_array && (i + 1) % cus_per_shader_array == 0;
      if (cus[i]->parent() != cus[i + 1]->parent() ||
          (array_end && !dynamic_cast<const WorkgroupProcessor *>(cus[i]->parent()))) {
        ++i;
        continue;
      }
      visit(i);
      i += 2;
    }
  }

  struct WgpSelection {
    bool has_pairs = false;
    bool selects_pair = false;
    bool splits_pair = false;
  };

  /// @brief Check physical pairs, which can differ from adjacent mask bits.
  WgpSelection wgp_selection(std::span<ComputeUnitCore *const> selection) const {
    const auto selected = [selection](const ComputeUnitCore *cu) {
      return std::ranges::find(selection, cu) != selection.end();
    };
    WgpSelection result{.has_pairs = !wgps_.empty()};
    for (const auto &wgp : wgps_) {
      const bool first = selected(wgp->cu0);
      if (first != selected(wgp->cu1)) {
        result.splits_pair = true;
        break;
      }
      result.selects_pair |= first;
    }
    return result;
  }

  void set_apertures(uint64_t shared_base, uint64_t shared_limit, uint64_t private_base,
                     uint64_t private_limit, bool ptr32 = false) {
    for (auto *cu : cus_) {
      cu->set_apertures(shared_base, shared_limit, private_base, private_limit, ptr32);
    }
  }

  /// CS SGPR ABI: count [5:0], ordered append term [17:6], first wave [31].
  static uint32_t workgroup_info(rocjitsu::IsaFamily arch, uint32_t wave_count, uint32_t wave,
                                 uint32_t term) {
    uint32_t info = wave_count;
    if (arch != rocjitsu::IsaFamily::Cdna3 && arch != rocjitsu::IsaFamily::Cdna4) {
      info |= term << 6;
    }
    if (!isa_properties(arch).uses_ttmp_workgroup_ids) {
      info |= wave == 0 ? 1u << 31 : 0;
      // CDNA3/4 list a 34-bit concatenation. Their [24:20] position follows
      // RDNA2/3's layout and has no gfx942/gfx950 hardware qualification.
      if (arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4 ||
          arch == rocjitsu::IsaFamily::Rdna2 || arch == rocjitsu::IsaFamily::Rdna3 ||
          arch == rocjitsu::IsaFamily::Rdna3_5) {
        info |= wave << 20;
      }
    }
    return info;
  }

  void set_vmid_apertures(uint32_t vmid, uint64_t shared_base, uint64_t shared_limit,
                          uint64_t private_base, uint64_t private_limit) {
    for (auto *cu : cus_) {
      cu->set_vmid_apertures(vmid, shared_base, shared_limit, private_base, private_limit);
    }
  }

  void clear_vmid_apertures() {
    for (auto *cu : cus_) {
      cu->clear_vmid_apertures();
    }
  }

  /// Allocate GFX10 ordered IDs only after a workgroup's placement can commit.
  static void init_ordered_append(ComputeUnitCore &cu, const DispatchEntry &entry,
                                  std::span<Wavefront *> waves) {
    using OrderedAppend = DispatchEntry::OrderedAppend;
    if (entry.ordered_append == OrderedAppend::Disabled) {
      return;
    }
    const bool per_wave = entry.ordered_append == OrderedAppend::PerWave;
    // COMPUTE_DISPATCH_INITIATOR assigns a term per wave or per group on this ring.
    // RDNA1/2's CS SGPR table delivers it in TG_INFO[17:6]. The shader packs that
    // term into M0 with its counter base before issuing DS_ORDERED_COUNT.
    const uint32_t base = cu.gws_device().reserve_ordered_ids(
        entry.process_id, entry.queue_id, per_wave ? entry.wfs_per_workgroup : 1,
        entry.ordered_id_count);
    if (!entry.enable_wg_info) {
      return;
    }
    const uint32_t sgpr =
        entry.num_user_sgprs + entry.enable_wg_id_x + entry.enable_wg_id_y + entry.enable_wg_id_z;
    for (auto *wf : waves) {
      const uint32_t wave = wf->wave_in_group();
      const uint32_t term = (base + (per_wave ? wave : 0)) % entry.ordered_id_count;
      cu.write_sgpr(wf->sgpr_alloc().base + sgpr,
                    workgroup_info(cu.arch(), entry.wfs_per_workgroup, wave, term));
    }
  }

  /// @brief Enqueue a workgroup from an ACE pipe.
  /// @details WGP-mode requests fail without changing the pending queues.
  /// @param emit_error Destination for failure diagnostics.
  util::Result enqueue_wg(uint32_t pipe_id, uint32_t global_wg_id, DispatchEntry *entry,
                          util::DiagnosticEmitter emit_error = {}) {
    if (entry->wgp_mode) {
      return emit_error.emit() << "legacy SPI queue path does not support WGP-mode workgroups";
    }
    if (pipe_id >= pipe_queues_.size()) {
      pipe_queues_.resize(pipe_id + 1);
    }
    pipe_queues_[pipe_id].push_back({pipe_id, global_wg_id, entry});
    return util::Result::success();
  }

  /// @brief Initialize and publish one workgroup immediately after placement.
  /// @details The initializer binds the VM snapshot and fills ABI registers.
  /// Failed setup frees uncommitted waves without firing retirement hooks.
  /// The commit callback installs any cluster pins and publishes observations
  /// before the execution driver is notified. The wave span is borrowed.
  /// @pre Placement and launch run on the CU's partition outside worker
  /// batches. A standalone caller must likewise serialize launch with issue.
  template <typename Initialize, typename Commit>
  static VmAccessOutcome launch_workgroup(const WorkgroupPlacement &placement,
                                          const DispatchEntry &entry, uint32_t global_wg_id,
                                          Initialize initialize, Commit commit) {
    ComputeUnitCore *cu = placement.cu;
    // Keep the common reservation entirely on the stack.
    std::array<Wavefront *, 32> local;
    std::vector<Wavefront *> large;
    std::span<Wavefront *> waves;
    if (entry.wfs_per_workgroup <= local.size()) {
      waves = std::span(local).first(entry.wfs_per_workgroup);
    } else {
      large.resize(entry.wfs_per_workgroup);
      waves = large;
    }
    const auto launch = cu->batch_launch_policy();
    const size_t reserved = cu->dispatch_wfs(
        waves, global_wg_id, entry.kernel_entry_pc, entry.sgprs_per_wf, entry.vgprs_per_wf,
        entry.kernel_wave_size, entry.scratch_wave_limit_per_se, launch);
    auto rollback = [&]() {
      for (Wavefront *wf : waves.first(reserved)) {
        cu->free_wavefront_resources(*wf);
      }
      // Allocation and launch are serialized. Rewind this placement's LDS
      // suffix even if an earlier workgroup still occupies the same pool.
      if (auto *owner = placement.wgp_owner) {
        owner->rollback_wgp_workgroup(entry.dispatch_id, global_wg_id, placement.lds_base);
      } else {
        [[maybe_unused]] const bool restored = cu->restore_lds_cursor(placement.lds_base);
        assert(restored);
        cu->maybe_reset_lds_alloc();
      }
    };
    if (waves.empty() || reserved != waves.size()) {
      rollback();
      return VmAccessOutcome::Malformed;
    }
    // Live queues use the host calibration epoch. An external issue
    // driver supplies simulated time to AQL waves, including live KFD queues.
    const bool host_clock = entry.pm4_abi || (entry.uses_kfd_queue_abi && !cu->externally_driven());
    const auto lds_size = lds_workgroup_window_bytes(cu->arch(), entry.group_segment_fixed_size);
    const WorkgroupCoord coord = entry.relative_wg_coord(global_wg_id);
    const uint32_t cluster_size = entry.cluster_size();
    const uint32_t rank = cluster_size > 1 ? entry.cluster_rank_for_flat_wg_id(global_wg_id) : 0;
    const uint32_t cluster_base =
        cluster_size > 1 ? entry.cluster_base_wg_id(global_wg_id) : global_wg_id;
    for (uint32_t w = 0; w < entry.wfs_per_workgroup; ++w) {
      Wavefront *wf = waves[w];
      wf->set_accum_vgpr_base(entry.accum_vgpr_base);
      wf->set_shared_vgpr_count(entry.shared_vgpr_count);
      wf->set_lds_base(placement.lds_base);
      wf->set_lds_size(lds_size);
      wf->set_lds(placement.lds);
      wf->set_workgroup_dispatch(entry.dispatch_id, entry.wfs_per_workgroup);
      wf->set_queue_packet_id(entry.queue_packet_id);
      wf->set_code_load_bias(entry.code_load_bias);
      wf->set_wave_in_group(w);
      wf->set_address_space(entry.address_space);
      wf->set_execution_effect_guard(entry.execution_effect_possible);
      wf->set_process_id(entry.process_id, entry.process_identity_kind);
      wf->set_system_clock(host_clock);
      wf->set_drm_shader_addresses(entry.drm_shader_addresses);
      wf->set_pm4_failure(entry.pm4_failure);
      wf->set_mode_raw(entry.initial_mode_raw);
      wf->set_ib_sts2_gfx11(entry.initial_ib_sts2);
      wf->set_queue_id(entry.queue_id);
      wf->set_exec(initial_exec_mask_for_wave(entry, coord, w, wf->wf_size()));
      wf->set_wg_coord(coord.x, coord.y, coord.z);
      wf->set_cluster_info(rank, cluster_size, cluster_base);
      const VmAccessOutcome outcome = initialize(wf, w);
      if (outcome != VmAccessOutcome::Complete) {
        rollback();
        return outcome;
      }
    }

    init_ordered_append(*cu, entry, waves);
    cu->begin_workgroup(entry.dispatch_id, global_wg_id, entry.wfs_per_workgroup,
                        entry.num_named_barriers);
    commit(waves);
    cu->commit_workgroup({.dispatch_id = entry.dispatch_id,
                          .workgroup_id = global_wg_id,
                          .wait_for_predecessors = entry.wait_for_predecessors,
                          .xcds = entry.shard.stride(),
                          .shard_workgroups = entry.total_wgs,
                          .waves = waves},
                         launch);
    return VmAccessOutcome::Complete;
  }

  /// @brief Try to dispatch the next ready WG to a CU.
  ///
  /// @details Selects the oldest WG from the least recently used queue
  /// that has a CU with sufficient resources. Creates WFs on the selected CU.
  bool try_dispatch(const WfInitFn &init_wf, const WgDispatchFn &on_wg_dispatch = {}) {
    size_t num_pipes = pipe_queues_.size();
    if (num_pipes == 0) {
      return false;
    }

    for (size_t attempt = 0; attempt < num_pipes; ++attempt) {
      size_t idx = (next_pipe_ + attempt) % num_pipes;
      auto &q = pipe_queues_[idx];
      if (q.empty()) {
        continue;
      }

      auto &wg = q.front();
      auto placement = allocate_workgroup(*wg.entry, wg.global_wg_id);
      if (!placement) {
        continue;
      }

      const auto outcome = launch_workgroup(
          *placement, *wg.entry, wg.global_wg_id,
          [&](Wavefront *wf, uint32_t index) {
            wf->set_vm_access(wg.entry->execution_access);
            init_wf(placement->cu, wf, *wg.entry, wg.global_wg_id, index);
            return VmAccessOutcome::Complete;
          },
          [&](std::span<Wavefront *> waves) {
            if (on_wg_dispatch) {
              on_wg_dispatch(wg.global_wg_id, *wg.entry, waves);
            }
          });
      if (outcome != VmAccessOutcome::Complete) {
        return false;
      }
      q.pop_front();
      next_pipe_ = (idx + 1) % num_pipes;
      return true;
    }
    return false;
  }

  /// @brief Step each CU once (one round-robin pass within this SE).
  bool step() {
    bool any_runnable = false;
    for (auto *cu : cus_) {
      if (!cu->externally_driven() && cu->has_runnable_wfs()) {
        cu->step();
        any_runnable = true;
      }
    }
    return any_runnable;
  }

  /// @brief Check whether any CU in this SE has active wavefronts.
  bool has_active_cus() const {
    for (auto *cu : cus_) {
      if (cu->has_active_wfs()) {
        return true;
      }
    }
    return false;
  }

  /// @brief Check if any WGs are queued or any CU is active.
  bool has_pending() const {
    for (auto &q : pipe_queues_) {
      if (!q.empty()) {
        return true;
      }
    }
    for (auto *cu : cus_) {
      if (cu->has_runnable_wfs()) {
        return true;
      }
    }
    return false;
  }

  /// @brief Run all CUs to idle (functional mode, for test harness use).
  void run_to_idle() {
    while (step()) {
    }
  }

  /// Test physical register capacity independently of transient occupancy.
  static bool eligible(const DispatchEntry &entry, const ComputeUnitCore *cu) {
    return entry.allows_cu(cu) && cu->fits_registers(entry.sgprs_per_wf, entry.vgprs_per_wf);
  }

  /// @brief Legacy: select a CU with capacity for direct dispatch.
  ///
  /// @details Used by dispatch_workgroups() fallback path when SPIs are not
  /// used for queuing. Renamed from dispatch_workgroup().
  ComputeUnitCore *select_cu(const DispatchEntry &entry) {
    if (entry.wgp_mode) {
      return nullptr;
    }
    for (size_t attempt = 0; attempt < cus_.size(); ++attempt) {
      size_t idx = (next_cu_ + attempt) % cus_.size();
      auto *cu = cus_[idx];
      if (!eligible(entry, cu)) {
        continue;
      }
      const size_t wgp_index = cu_to_wgp_[idx];
      if (wgp_index != std::numeric_limits<size_t>::max() &&
          wgps_[wgp_index]->active_workgroups != 0) {
        continue;
      }
      if (!cu->can_accept_workgroup(entry.wfs_per_workgroup, entry.group_segment_fixed_size,
                                    entry.scratch_wave_limit_per_se, entry.vgprs_per_wf)) {
        continue;
      }
      next_cu_ = (idx + 1) % cus_.size();
      return cu;
    }
    return nullptr;
  }

  /// @brief Legacy: direct dispatch (kept for backward compatibility).
  ComputeUnitCore *dispatch_workgroup(const DispatchEntry &entry) { return select_cu(entry); }

  /// @brief Select and reserve all compute/LDS resources for one workgroup.
  std::optional<WorkgroupPlacement> allocate_workgroup(const DispatchEntry &entry,
                                                       uint32_t global_wg_id) {
    if (!entry.wgp_mode) {
      auto *cu = select_cu(entry);
      if (!cu) {
        return std::nullopt;
      }
      return WorkgroupPlacement{cu, &cu->lds(), cu->allocate_lds(entry.group_segment_fixed_size)};
    }

    if (wgps_.empty()) {
      return std::nullopt;
    }
    for (size_t attempt = 0; attempt < wgps_.size(); ++attempt) {
      size_t wgp_index = (next_wgp_ + attempt) % wgps_.size();
      auto &wgp = *wgps_[wgp_index];

      if (!entry.allows_cu(wgp.cu0) || !entry.allows_cu(wgp.cu1)) {
        continue;
      }

      // A WGP allocation cannot overlap CU-mode residents or cluster-pinned
      // CU-local LDS state. Existing WGP-mode workgroups may share the pool.
      if (wgp.active_workgroups == 0 &&
          (wgp.cu0->has_active_wfs() || wgp.cu1->has_active_wfs() ||
           wgp.cu0->lds_allocation_pinned() || wgp.cu1->lds_allocation_pinned())) {
        continue;
      }
      const uint64_t aligned =
          lds_allocation_bytes(wgp.cu0->arch(), entry.group_segment_fixed_size);
      if ((arch_is_rdna(wgp.cu0->arch()) && aligned > arch_lds_bytes(wgp.cu0->arch())) ||
          static_cast<uint64_t>(wgp.next_lds_alloc) + aligned > wgp.lds.size_bytes()) {
        continue;
      }

      ComputeUnitCore *selected = nullptr;
      for (uint32_t half = 0; half < 2; ++half) {
        auto *candidate = ((wgp.next_half + half) & 1u) == 0 ? wgp.cu0 : wgp.cu1;
        if (candidate->fits_registers(entry.sgprs_per_wf, entry.vgprs_per_wf) &&
            candidate->can_accept_workgroup(entry.wfs_per_workgroup, 0,
                                            entry.scratch_wave_limit_per_se, entry.vgprs_per_wf)) {
          selected = candidate;
          wgp.next_half = (wgp.next_half + half + 1) & 1u;
          break;
        }
      }
      if (!selected) {
        continue;
      }

      const uint32_t lds_base = wgp.next_lds_alloc;
      // Like CU-local LDS, paired-WGP LDS retains its physical contents on reuse.
      wgp.lds.materialize_range(lds_base, static_cast<uint32_t>(aligned));
      wgp.next_lds_alloc += static_cast<uint32_t>(aligned);
      ++wgp.active_workgroups;
      resident_wgp_workgroups_[wg_key(entry.dispatch_id, global_wg_id)] = WgpReservation{wgp_index};
      next_wgp_ = (wgp_index + 1) % wgps_.size();
      return WorkgroupPlacement{selected, &wgp.lds, lds_base, this};
    }
    return std::nullopt;
  }

  /// @brief Release a workgroup's paired-WGP reservation.
  bool release_wgp_workgroup(uint32_t dispatch_id, uint32_t global_wg_id) {
    auto resident = resident_wgp_workgroups_.find(wg_key(dispatch_id, global_wg_id));
    if (resident == resident_wgp_workgroups_.end()) {
      return false;
    }
    release_wgp_reservation(resident->second.wgp_index);
    resident_wgp_workgroups_.erase(resident);
    return true;
  }

  /// @brief Release every paired-WGP reservation belonging to a cancelled dispatch.
  /// @details The CP must stop its waves before reclaiming their shared LDS.
  /// Includes reservations whose waves have not launched or were already aborted.
  void release_wgp_dispatch(uint32_t dispatch_id) {
    std::erase_if(resident_wgp_workgroups_, [&](const auto &resident) {
      if (wg_key_dispatch_id(resident.first) != dispatch_id) {
        return false;
      }
      release_wgp_reservation(resident.second.wgp_index);
      return true;
    });
  }

  /// @brief Largest paired LDS available to a workgroup when idle.
  /// Both CUs must be enabled. As in allocate_workgroup(), all waves run
  /// on one half of the same pair that supplies the LDS.
  /// An eligible pair may have zero LDS. No value means no pair can host the waves.
  std::optional<uint64_t> max_wgp_lds_bytes(const DispatchEntry *entry = nullptr) const {
    const auto holds_waves = [&](const ComputeUnitCore *cu) {
      return cu->fits_registers(entry->sgprs_per_wf, entry->vgprs_per_wf) &&
             cu->idle_workgroup_capacity(entry->wfs_per_workgroup, 0,
                                         entry->scratch_wave_limit_per_se,
                                         entry->vgprs_per_wf) != 0;
    };
    std::optional<uint64_t> max_bytes;
    for (const auto &wgp : wgps_) {
      if (entry && (!entry->allows_cu(wgp->cu0) || !entry->allows_cu(wgp->cu1) ||
                    (!holds_waves(wgp->cu0) && !holds_waves(wgp->cu1)))) {
        continue;
      }
      max_bytes = std::max(max_bytes.value_or(0), uint64_t{wgp->lds.size_bytes()});
    }
    return max_bytes;
  }

  const std::vector<ComputeUnitCore *> &compute_units() const { return cus_; }

private:
  struct WgpResource {
    WgpResource(ComputeUnitCore *first, ComputeUnitCore *second)
        : cu0(first), cu1(second), lds(first->config().lds_size_kb + second->config().lds_size_kb) {
    }

    ComputeUnitCore *cu0 = nullptr;
    ComputeUnitCore *cu1 = nullptr;
    Lds lds;
    uint32_t next_lds_alloc = 0;
    uint32_t active_workgroups = 0;
    // A shared cursor would revisit the same half of each pair when the
    // engine has an even number of WGPs.
    uint32_t next_half = 0;
  };

  struct WgpReservation {
    size_t wgp_index = 0;
  };

  void rollback_wgp_workgroup(uint32_t dispatch_id, uint32_t global_wg_id, uint32_t lds_base) {
    auto resident = resident_wgp_workgroups_.find(wg_key(dispatch_id, global_wg_id));
    assert(resident != resident_wgp_workgroups_.end());
    auto &wgp = *wgps_[resident->second.wgp_index];
    wgp.next_lds_alloc = lds_base;
    release_wgp_reservation(resident->second.wgp_index);
    resident_wgp_workgroups_.erase(resident);
  }

  void release_wgp_reservation(size_t wgp_index) {
    assert(wgp_index < wgps_.size());
    auto &wgp = *wgps_[wgp_index];
    assert(wgp.active_workgroups != 0);
    if (--wgp.active_workgroups == 0) {
      wgp.next_lds_alloc = 0;
    }
  }

  std::vector<ComputeUnitCore *> cus_;
  size_t next_cu_ = 0;
  std::vector<std::unique_ptr<WgpResource>> wgps_;
  std::vector<size_t> cu_to_wgp_;
  size_t next_wgp_ = 0;
  std::unordered_map<uint64_t, WgpReservation> resident_wgp_workgroups_;
  std::vector<std::deque<WgRequest>> pipe_queues_;
  size_t next_pipe_ = 0;
};

} // namespace amdgpu
} // namespace rocjitsu
