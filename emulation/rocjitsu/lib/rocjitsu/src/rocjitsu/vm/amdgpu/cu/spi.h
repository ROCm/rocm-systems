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
#include "rocjitsu/vm/amdgpu/dispatch_entry.h"
#include "util/bit.h"
#include "util/diagnostic.h"
#include "util/result.h"

#include <algorithm>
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

class WorkgroupProcessor;

/// @brief Shader Processor Input — queues workgroups and dispatches to CUs.
class ShaderProcessorInput {
public:
  /// Initialize each wave before execution. try_dispatch sets EXEC from the
  /// grid shape. The callback supplies the kernel ABI's workgroup and work-item
  /// ID registers, sets MODE with wf->set_mode_raw(entry.initial_mode_raw), and
  /// loads any gfx11 IB_STS2 launch flags with wf->set_ib_sts2_gfx11(entry.initial_ib_sts2).
  /// See CommandProcessor::init_wavefront_regs and its caller for the ABI setup.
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
  };

  /// @param cus The shader engine's compute units, in order.
  /// @param declared_wgps For each of @p cus, the WGP the topology declares it
  /// in, or null. Empty when none is declared.
  /// @param cus_per_shader_array The advertised number of compute units in
  /// each shader array of @p cus, or zero when unknown.
  /// @details WGP-mode workgroups run on the pairs wgp_pair_starts() forms.
  explicit ShaderProcessorInput(std::vector<ComputeUnitCore *> cus,
                                std::vector<const WorkgroupProcessor *> declared_wgps = {},
                                uint32_t cus_per_shader_array = 0)
      : cus_(std::move(cus)) {
    cu_to_wgp_.assign(cus_.size(), std::numeric_limits<size_t>::max());
    for (const size_t first : wgp_pair_starts(cus_.size(), declared_wgps, cus_per_shader_array)) {
      cu_to_wgp_[first] = wgps_.size();
      cu_to_wgp_[first + 1] = wgps_.size();
      wgps_.push_back(std::make_unique<WgpResource>(cus_[first], cus_[first + 1]));
    }
  }

  /// @brief The pairs of compute units that share their LDS for WGP-mode
  /// workgroups, among @p num_cus compute units in shader-engine order.
  /// @param declared_wgps For each compute unit, the WGP the topology declares
  /// it in, or null. Compute units past its end are declared in none.
  /// @param cus_per_shader_array The advertised number of compute units in
  /// each shader array, or zero when unknown.
  /// @details Two adjacent compute units pair when the topology declares them
  /// in the same WGP, or, for compute units it places directly in the shader
  /// engine, as consecutive pairs that restart at each shader array, so an
  /// inferred pair never spans two arrays. A pair never spans a declared WGP
  /// boundary, and a WGP of one compute unit has no pair.
  /// @returns The index of the first compute unit of each pair, in order.
  static std::vector<size_t>
  wgp_pair_starts(size_t num_cus, std::span<const WorkgroupProcessor *const> declared_wgps,
                  uint32_t cus_per_shader_array) {
    const auto declared = [&](size_t i) -> const WorkgroupProcessor * {
      return i < declared_wgps.size() ? declared_wgps[i] : nullptr;
    };
    std::vector<size_t> starts;
    for (size_t i = 0; i + 1 < num_cus;) {
      const bool array_end = cus_per_shader_array != 0 && (i + 1) % cus_per_shader_array == 0;
      if (declared(i) != declared(i + 1) || (!declared(i) && array_end)) {
        ++i;
        continue;
      }
      starts.push_back(i);
      i += 2;
    }
    return starts;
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

      ComputeUnitCore *cu = placement->cu;
      uint32_t lds_base = placement->lds_base;
      cu->begin_workgroup(wg.entry->dispatch_id, wg.global_wg_id, wg.entry->wfs_per_workgroup,
                          wg.entry->num_named_barriers);
      std::vector<Wavefront *> wg_wfs;
      wg_wfs.reserve(wg.entry->wfs_per_workgroup);
      for (uint32_t w = 0; w < wg.entry->wfs_per_workgroup; ++w) {
        Wavefront *wf =
            cu->dispatch_wf(wg.global_wg_id, wg.entry->kernel_entry_pc, wg.entry->sgprs_per_wf,
                            wg.entry->vgprs_per_wf, wg.entry->kernel_wave_size,
                            wg.entry->scratch_wave_limit_per_se);
        assert(wf && "dispatch_wf failed after select_cu returned a CU");
        wf->set_lds_base(lds_base);
        wf->set_lds_size(
            lds_workgroup_window_bytes(cu->arch(), wg.entry->group_segment_fixed_size));
        wf->set_wave_in_group(w);
        wf->set_lds(placement->lds);
        wf->set_workgroup_dispatch(wg.entry->dispatch_id, wg.entry->wfs_per_workgroup);
        wf->set_accum_vgpr_base(wg.entry->accum_vgpr_base);
        wf->set_shared_vgpr_count(wg.entry->shared_vgpr_count);
        wf->set_address_space(wg.entry->address_space);
        wf->set_process_id(wg.entry->process_id, wg.entry->process_identity_kind);
        wf->set_queue_id(wg.entry->queue_id);
        wf->set_exec(initial_exec_mask_for_wave(*wg.entry, wg.global_wg_id, w, wf->wf_size()));
        init_wf(cu, wf, *wg.entry, wg.global_wg_id, w);
        wg_wfs.push_back(wf);
      }
      init_ordered_append(*cu, *wg.entry, wg_wfs);
      if (on_wg_dispatch) {
        on_wg_dispatch(wg.global_wg_id, *wg.entry, std::span<Wavefront *>(wg_wfs));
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
      if (cu->has_runnable_wfs()) {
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
    bool progress = true;
    while (progress) {
      progress = false;
      for (auto *cu : cus_) {
        if (cu->has_runnable_wfs()) {
          cu->step();
          progress = true;
        }
      }
    }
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
      if (!entry.allows_cu(cu)) {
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

      // The queue's CU mask must enable both halves of the WGP. Register width is
      // checked per half below, because the workgroup's waves run on one of them.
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
        auto *candidate = ((next_wgp_half_ + half) & 1u) == 0 ? wgp.cu0 : wgp.cu1;
        if (candidate->fits_wave_registers(entry.sgprs_per_wf, entry.vgprs_per_wf) &&
            candidate->can_accept_workgroup(entry.wfs_per_workgroup, 0,
                                            entry.scratch_wave_limit_per_se, entry.vgprs_per_wf)) {
          selected = candidate;
          next_wgp_half_ = (next_wgp_half_ + half + 1) & 1u;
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
      return WorkgroupPlacement{selected, &wgp.lds, lds_base};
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

  /// @brief The largest paired-WGP LDS among the pairs whose compute units the
  /// queue of @p entry allows.
  /// @returns std::nullopt without such a pair. A pair without LDS gives zero.
  std::optional<uint32_t> max_wgp_lds_bytes(const DispatchEntry &entry) const {
    std::optional<uint64_t> max_bytes;
    for (const auto &wgp : wgps_) {
      if (entry.allows_cu(wgp->cu0) && entry.allows_cu(wgp->cu1)) {
        max_bytes = std::max(max_bytes.value_or(0), static_cast<uint64_t>(wgp->lds.size_bytes()));
      }
    }
    if (!max_bytes) {
      return std::nullopt;
    }
    return static_cast<uint32_t>(
        std::min<uint64_t>(*max_bytes, std::numeric_limits<uint32_t>::max()));
  }

  /// @brief Whether a WGP whose compute units the queue of @p entry allows has
  /// one compute unit with register blocks wide enough for the waves of
  /// @p entry, which allocate_workgroup() runs on one of the WGP's halves.
  /// @details Unlike can_place_wgp_workgroups(), ignores LDS and wave slots.
  bool has_wgp_half_for_registers(const DispatchEntry &entry) const {
    return std::ranges::any_of(wgps_, [&](const auto &wgp) {
      return entry.allows_cu(wgp->cu0) && entry.allows_cu(wgp->cu1) &&
             (wgp->cu0->fits_wave_registers(entry.sgprs_per_wf, entry.vgprs_per_wf) ||
              wgp->cu1->fits_wave_registers(entry.sgprs_per_wf, entry.vgprs_per_wf));
    });
  }

  /// @brief Whether a WGP of this SPI could hold one WGP-mode workgroup of
  /// @p entry once idle, as allocate_workgroup() places it.
  /// @details The queue's mask must allow both halves of the WGP and the
  /// paired LDS must hold the workgroup. allocate_workgroup() runs all of a
  /// workgroup's waves on one half, so one half of the same WGP must also have
  /// register blocks wide enough for them and room for all of them.
  bool can_place_wgp_workgroups(const DispatchEntry &entry) const {
    return std::ranges::any_of(wgps_, [&](const auto &wgp) {
      if (!entry.allows_cu(wgp->cu0) || !entry.allows_cu(wgp->cu1)) {
        return false;
      }
      const rocjitsu::IsaFamily arch = wgp->cu0->arch();
      const uint64_t aligned = lds_allocation_bytes(arch, entry.group_segment_fixed_size);
      if (aligned > wgp->lds.size_bytes() ||
          (arch_is_rdna(arch) && aligned > arch_lds_bytes(arch))) {
        return false;
      }
      if (entry.wfs_per_workgroup == 0) {
        return true;
      }
      const auto holds_waves = [&](const ComputeUnitCore *half) {
        return half->fits_wave_registers(entry.sgprs_per_wf, entry.vgprs_per_wf) &&
               half->idle_workgroup_capacity(entry.wfs_per_workgroup, 0,
                                             entry.scratch_wave_limit_per_se,
                                             entry.vgprs_per_wf) != 0;
      };
      return holds_waves(wgp->cu0) || holds_waves(wgp->cu1);
    });
  }

  const std::vector<ComputeUnitCore *> &compute_units() const { return cus_; }

  /// @brief The compute unit that runs WGP-mode workgroups with @p cu.
  /// @returns Null when @p cu has no pair or is not one of this SPI's units.
  const ComputeUnitCore *wgp_partner(const ComputeUnitCore *cu) const {
    const auto it = std::ranges::find(cus_, cu);
    if (it == cus_.end()) {
      return nullptr;
    }
    const size_t wgp_index = cu_to_wgp_[static_cast<size_t>(it - cus_.begin())];
    if (wgp_index >= wgps_.size()) {
      return nullptr;
    }
    const WgpResource &wgp = *wgps_[wgp_index];
    return wgp.cu0 == cu ? wgp.cu1 : wgp.cu0;
  }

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
  };

  struct WgpReservation {
    size_t wgp_index = 0;
  };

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
  uint32_t next_wgp_half_ = 0;
  std::unordered_map<uint64_t, WgpReservation> resident_wgp_workgroups_;
  std::vector<std::deque<WgRequest>> pipe_queues_;
  size_t next_pipe_ = 0;
};

} // namespace amdgpu
} // namespace rocjitsu
