// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file memory_pipeline.h
/// @brief Memory pipelines for scalar, global, and local memory operations.

#pragma once

#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/stats/compute_statistics.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/wait_counters.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/device_cache_coherence.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <queue>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace amdgpu {

class L1ScalarCache;
class L1VectorCache;
class L2Cache;
class Lds;

/// Capture an ordered-count operand before the owning wave can be suspended.
bool prepare_ordered_count(Wavefront &wf, VectorMemState &state, uint32_t offset0, uint32_t offset1,
                           uint32_t addr, uint32_t vdst);

/// An unaligned native GFX12 LDS atomic faults before any active lane accesses bytes.
bool native_ds_atomic_misaligned(const VectorMemState &state, rocjitsu::IsaFamily arch,
                                 uint64_t request_lanes);

enum class [[nodiscard]] MemoryAccessCompletion {
  Complete,
  Deferred,
  Failed,
};

using MemoryAccessDeferredCompletion = std::function<void()>;
/// Borrow a callable for one writeback. A synchronous access needs no
/// type-erased ownership or destructor. Only a backend that defers completion
/// calls the factory to acquire an owning callback.
class MemoryAccessCompletionFactory {
public:
  template <typename Factory>
    requires(std::is_object_v<Factory> &&
             std::is_invocable_r_v<MemoryAccessDeferredCompletion, const Factory &>)
  explicit MemoryAccessCompletionFactory(Factory &factory)
      : context_(std::addressof(factory)),
        take_([](const void *context) -> MemoryAccessDeferredCompletion {
          return (*static_cast<const Factory *>(context))();
        }) {}

  MemoryAccessCompletionFactory(const MemoryAccessCompletionFactory &) = delete;
  MemoryAccessCompletionFactory &operator=(const MemoryAccessCompletionFactory &) = delete;
  [[nodiscard]] MemoryAccessDeferredCompletion operator()() const { return take_(context_); }

private:
  const void *context_;
  MemoryAccessDeferredCompletion (*take_)(const void *);
};

/// @brief Base class for a memory pipeline stage (scalar, global, or local).
///
/// @details Functional accesses normally complete synchronously. Unavailable
/// instructions can be retained in issued_ for later retry, while a deferred
/// writeback backend owns its completion callback until the response is ready.
class MemoryPipeline {
public:
  using FaultHandler = std::function<void(Wavefront &, VmAccessOutcome, uint64_t issue_pc)>;
  /// @brief Admit local memory effects for one process and VM snapshot.
  /// @details The spans identify the virtual addresses and access kinds this
  /// issue attempt may touch. A non-Complete outcome prevents the local effect;
  /// a returned permit keeps admitted ingress live until the effect ends.
  using IngressHandler = std::function<MemoryIngressAdmission(uint32_t, const GpuVmAccess &,
                                                              std::span<const MemoryIngressSpan>)>;
  /// A null fill probes resident peer bytes. A returned fill offers sampled
  /// bytes for installation after the requester revalidates its mapping.
  using PeerCacheReadHandler = std::function<bool(uint32_t, const GpuVmAccess &, uint64_t,
                                                  std::span<std::byte>, const PendingCacheFill *)>;
  static constexpr std::size_t MAX_WAIT_COUNTER_TOKENS =
      MemoryIssueInfo::MAX_COUNTER_OBLIGATIONS * MemoryCounterObligation::MAX_COUNTER_INCREMENT;

  static_assert(MAX_WAIT_COUNTER_TOKENS == kMaxIssueCharges,
                "a wave's issue record and the tokens hold the same counters");

  struct WaitCounterTokens {
    static WaitCounterTokens from_issue(const MemoryIssueInfo &issue);
    std::array<WaitCounterType, MAX_WAIT_COUNTER_TOKENS> types{};
    uint8_t size = 0;
  };

  explicit MemoryPipeline(WaitCounterType type) : counter_type_(type) {}
  virtual ~MemoryPipeline();

  struct PipelineEntry {
    Instruction *inst;
    Wavefront *wf;
    WaitCounterTokens counters;
    uint64_t wave_generation;
    uint64_t issue_pc;
    bool routing_observed = false;
  };

  /// @brief Issue a memory instruction to this pipeline.
  ///
  /// In functional mode, memory accesses normally complete synchronously:
  /// the load or store is initiated and completed within this call, and the
  /// wait-counter obligations are released only after complete_access()
  /// finishes all writeback work. A timing backend may return Deferred and
  /// release the counters later through finish_completed_access().
  VmAccessOutcome issue(Instruction *inst, Wavefront &wf);

  /// @brief Issue an instruction and retain it for retry on Unavailable.
  /// @details Returning Complete means the pipeline accepted ownership, whether
  /// the backing completed synchronously or the request was queued. Permanent
  /// failures are returned synchronously and leave no retained instruction.
  VmAccessOutcome issue_deferred(Instruction *inst, Wavefront &wf, bool routing_observed = false);

  /// @brief Issue an instruction and preserve ownership after synchronous completion.
  /// @details A non-null instruction on return has completed writeback and released
  /// its counters for the same wave-slot occupant. Retry and deferred completion
  /// transfer ownership to the pipeline; failures and stale generations destroy it.
  VmAccessOutcome issue_deferred(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                 bool routing_observed = false);

  /// @brief Retry every request that was unavailable on its preceding attempt.
  void tick();

  /// @brief Retry only one queue's retained work without requesting an engine yield.
  /// @details The caller holds the CU wave-state lock and owns this queue's pause.
  void retry_for_queue(uint32_t process_id, uint32_t queue_id);

  bool empty() const { return issued_.empty(); }

  WaitCounterType counter_type() const { return counter_type_; }
  void set_fault_handler(FaultHandler handler) { fault_handler_ = std::move(handler); }
  /// @brief Bind optional observations while the pipeline has no owned instructions.
  void set_statistics(const stats::ScopeHandle &scope, std::string_view pipeline);
  /// @brief Settle outstanding statistics after producer quiescence, before export.
  /// @details Idempotent; does not cancel architectural work or retire callbacks.
  void finish_statistics();
  /// @brief Install local-effect admission for this pipeline.
  /// @details With no handler, local access is admitted without a permit.
  /// The handler receives the issuing process ID, its VM snapshot, and the
  /// spans to check; any returned permit protects the ensuing local effect.
  void set_ingress_handler(IngressHandler handler) { ingress_handler_ = std::move(handler); }
  void set_peer_cache_read_handler(PeerCacheReadHandler handler) {
    peer_cache_read_handler_ = std::move(handler);
  }

  /// @brief Retain an operation whose first access attempt already returned Unavailable.
  void defer_unavailable(Instruction *inst, Wavefront &wf);

  /// @brief Cancel one unavailable side-effect-free load and rewind its issuing PC.
  /// @details Used by debugger suspension so an unresolved load can be saved and
  /// re-issued after restore. Stores, atomics and LDS-destination loads are retained.
  bool rewind_unavailable_load(Wavefront &wf);

  /// @brief Cancel every retained operation belonging to one wave-slot occupant.
  void cancel(Wavefront &wf);

protected:
  bool tracks_lifecycle() const { return statistics_.track_lifecycle(); }

  virtual VmAccessOutcome initiate_access(Instruction &inst, Wavefront &wf) = 0;
  /// Synchronous writeback returns Complete. A backend submitting deferred work
  /// takes one callback and invokes it exactly once when the response is ready,
  /// possibly inline. A failed submission discards the callback and returns
  /// Failed. Earlier lane writes may remain.
  /// The owner serializes deferred callbacks with issue, retry and cancel,
  /// normally under the CU wave-state lock. The pipeline adds no independent lock.
  virtual MemoryAccessCompletion
  complete_access(Instruction &inst, Wavefront &wf,
                  const MemoryAccessCompletionFactory &take_completion) = 0;

  void retry_entries(bool all_queues, uint32_t process_id, uint32_t queue_id);
  template <typename Backend = MemoryPipeline, bool Record = false>
  VmAccessOutcome issue_impl(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                             bool retain_unavailable, bool routing_observed,
                             WaitCounterTokens *charged = nullptr);
  VmAccessOutcome handle_incomplete_issue(const PipelineEntry &entry,
                                          std::unique_ptr<Instruction> &inst,
                                          VmAccessOutcome access, bool retain_unavailable);
  [[nodiscard]] WaitCounterTokens issue_counters(const Instruction &inst) const;
  void acquire_wait_counters(Wavefront &wf, const WaitCounterTokens &counters);
  void release_wait_counters(Wavefront &wf, const WaitCounterTokens &counters);
  /// @brief Record @p counters in @p wf's issue record, once the access keeps them.
  static void record_issue_charges(Wavefront &wf, const WaitCounterTokens &counters);
  bool cancel_wait_check_issue(const PipelineEntry &entry);
  template <typename Backend = MemoryPipeline>
  VmAccessOutcome complete_entry(const PipelineEntry &entry, std::unique_ptr<Instruction> &inst);
  void begin_statistics(Instruction *inst, const Wavefront &wf);
  void finish_statistics(Instruction *inst, MemoryPipelineStatistics::Terminal terminal);

  void finish_completed_access(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                               const WaitCounterTokens &counters, uint64_t wave_generation) {
    if (wf.dispatch_generation() != wave_generation) {
      finish_statistics(inst.get(), MemoryPipelineStatistics::Terminal::Cancelled);
      inst.reset();
      return;
    }
    finish_statistics(inst.get(), MemoryPipelineStatistics::Terminal::Completed);
    const auto *state = inst->data();
    if (state && (state->tag() == GLOBAL_MEM || state->tag() == LOCAL_MEM) &&
        inst->data_as<VectorMemState>()->address_range_violation_lanes) {
      wf.record_rdna2_memory_violation();
    }
    release_wait_counters(wf, counters);
    // Releasing the final counter can retire an ENDING wave. A replacement
    // dispatch must not receive the completed instruction's ownership.
    if (wf.dispatch_generation() != wave_generation) {
      inst.reset();
      return;
    }
    if (state && (state->tag() == GLOBAL_MEM || state->tag() == LOCAL_MEM) &&
        inst->data_as<VectorMemState>()->flat_memory_violation) {
      wf.complete_flat_memory_violation();
    }
    if (wf.state() == WfState::VM_RETRY) {
      wf.set_state(WfState::RUNNING);
    }
  }

  [[nodiscard]] MemoryIngressAdmission
  admit_ingress(uint32_t process_id, const GpuVmAccess &access,
                std::span<const MemoryIngressSpan> spans) const {
    return ingress_handler_ ? ingress_handler_(process_id, access, spans)
                            : MemoryIngressAdmission{};
  }
  [[nodiscard]] bool has_ingress_handler() const { return static_cast<bool>(ingress_handler_); }

  WaitCounterType counter_type_;
  FaultHandler fault_handler_;
  IngressHandler ingress_handler_;
  PeerCacheReadHandler peer_cache_read_handler_;

private:
  friend class ComputeUnitCore;
  // All pipelines owned by a CU set the same hint. Standalone pipelines
  // do not need one. Keep every retry enqueue behind this helper.
  bool *retry_hint_ = nullptr;
  std::queue<PipelineEntry> issued_;
  void enqueue_retry(const PipelineEntry &entry) {
    issued_.push(entry);
    if (retry_hint_) {
      *retry_hint_ = true;
    }
  }

  struct StatisticsOperation {
    Instruction *inst;
    const Wavefront *wf;
    uint64_t wave_generation;
  };
  MemoryPipelineStatistics statistics_;
  // Reuse slots so normal synchronous issue does not allocate. Growth is bounded
  // by the observed maximum number of owned instructions, only when enabled.
  std::vector<StatisticsOperation> statistics_operations_;
};

/// Remove sparse texel misses from the request using the instruction's VM snapshot.
VmAccessOutcome qualify_image_feedback(VectorMemState &state, const GpuVmAccess &vm);

/// Suppress only buffer TFE elements inside published nonresident PRT ranges.
void qualify_buffer_residency(VectorMemState &state, const GpuVmAccess &vm);

/// @brief Scalar memory pipeline for SMEM instructions.
///
/// Routes all scalar loads and stores through the L1 Scalar Cache (K$).
/// Dirty lines are written back to L2 on eviction or via s_dcache_wb.
class ScalarMemPipeline : public MemoryPipeline {
public:
  /// @param l1 L1 Scalar Cache (K$), not owned.
  explicit ScalarMemPipeline(L1ScalarCache *l1)
      : MemoryPipeline(WaitCounterType::LGKMCNT), l1_(l1) {}

protected:
  VmAccessOutcome initiate_access(Instruction &inst, Wavefront &wf) override;
  MemoryAccessCompletion
  complete_access(Instruction &inst, Wavefront &wf,
                  const MemoryAccessCompletionFactory &take_completion) override;

private:
  L1ScalarCache *l1_;
};

/// @brief Global memory pipeline (V$ → L2 → HBM).
class GlobalMemPipeline : public MemoryPipeline {
public:
  // May conservatively admit the bounding interval of a vector operation.
  // Declining leaves exact per-lane classification and ingress to the caller.
  using LocalRangeHandler = std::function<std::optional<MemoryIngressAdmission>(
      uint32_t, const GpuVmAccess &, MemoryIngressSpan)>;
  void set_local_range_handler(LocalRangeHandler handler) {
    local_range_handler_ = std::move(handler);
  }
  using PreparedAtomicBoundaryHandler =
      std::function<util::FailureOr<std::optional<CacheMaintenanceResult>>(uint32_t vmid)>;

  GlobalMemPipeline(L1VectorCache *l1, L2Cache *l2)
      : MemoryPipeline(WaitCounterType::VMCNT), l1_(l1), l2_(l2) {}

  void set_l2(L2Cache *l2) { l2_ = l2; }
  /// @brief Use KFD's owning-GPU prepared boundary for local vector atomics.
  /// @details A retired frontend may decline VMID-zero work so the standalone
  /// boundary remains usable after KFD teardown.
  void set_prepared_atomic_boundary_handler(PreparedAtomicBoundaryHandler handler) {
    prepared_atomic_boundary_handler_ = std::move(handler);
  }

protected:
  VmAccessOutcome initiate_access(Instruction &inst, Wavefront &wf) override;
  MemoryAccessCompletion
  complete_access(Instruction &inst, Wavefront &wf,
                  const MemoryAccessCompletionFactory &take_completion) override;

private:
  VmAccessOutcome initiate_global_access(VectorMemState &state, Wavefront &wf,
                                         uint64_t request_lanes);
  // Per-request mutable state lives only in per_lane_addr, response_data and
  // translated; sampling swaps each tap's versions around this call. The other
  // request fields must be shared by every tap. Translation may refresh an
  // unready request snapshot, so each tap retains its own translation progress.
  VmAccessOutcome initiate_image_metadata_access(VectorMemState &d, Wavefront &wf);
  VmAccessOutcome initiate_texel_access(VectorMemState &state, Wavefront &wf,
                                        uint64_t request_lanes);
  L1VectorCache *l1_;
  L2Cache *l2_;
  PreparedAtomicBoundaryHandler prepared_atomic_boundary_handler_;
  LocalRangeHandler local_range_handler_;
};

/// @brief Local memory pipeline (LDS).
class LocalMemPipeline : public MemoryPipeline {
public:
  LocalMemPipeline() : MemoryPipeline(WaitCounterType::LGKMCNT) {}
  /// Capture synchronous indexed GDS errors before its source locks are registered.
  static void capture_gds_violations(VectorMemState &data, const Wavefront &wf);

private:
  friend class ComputeUnitCore;
  bool try_load_private_lds(const Instruction &inst, Wavefront &wf);

protected:
  VmAccessOutcome initiate_access(Instruction &inst, Wavefront &wf) override;
  MemoryAccessCompletion
  complete_access(Instruction &inst, Wavefront &wf,
                  const MemoryAccessCompletionFactory &take_completion) override;
};

/// @brief Retry queue for CDNA5 tensor DMA operations prepared by ISA execution.
class TensorDmaPipeline : public MemoryPipeline {
public:
  TensorDmaPipeline() : MemoryPipeline(WaitCounterType::TENSORCNT) {}

  /// Account for a terminal first attempt performed by ISA execution, without
  /// acquiring pipeline ownership or wait counters. Unavailable attempts enter
  /// through defer_unavailable() and retain their statistics until settlement.
  void record_initial_outcome(Instruction &inst, const Wavefront &wf,
                              MemoryPipelineStatistics::Terminal terminal);

protected:
  VmAccessOutcome initiate_access(Instruction &inst, Wavefront &wf) override;
  MemoryAccessCompletion
  complete_access(Instruction &inst, Wavefront &wf,
                  const MemoryAccessCompletionFactory &take_completion) override;
};

/// A CU embeds concrete backends. Resolve initiation and writeback statically
/// on initial issue. The extensible MemoryPipeline interface remains available
/// to standalone callers and for retry, with the same ownership protocol.
template <typename Backend> class CuMemoryPipeline final : public Backend {
  friend class MemoryPipeline;

public:
  using Backend::Backend;
  VmAccessOutcome issue_routed(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                               bool routing_observed);
  VmAccessOutcome issue_routed(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                               bool routing_observed, MemoryPipeline::WaitCounterTokens &charged);
};

} // namespace amdgpu
} // namespace rocjitsu
