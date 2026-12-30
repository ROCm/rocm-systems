// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file execution_plugin.h
/// @brief Architecture-neutral plugin interface for execution hooks.
///
/// Hooks are prefixed with their target architecture name (onAmdgpu*).
///
/// Plugins produce diagnostic output via sink().write("message") rather
/// than writing to stderr directly. The sink is assigned by the
/// ExecutionPluginGroup when the plugin is added. See plugin_sink.h.

#pragma once

#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/register_set.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/plugins/kernel_dispatch_info.h"
#include "rocjitsu/vm/plugins/lds_barrier_arrival_observation.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "rocjitsu/vm/plugins/plugin_sink.h"
#include "rocjitsu/vm/plugins/register_hazard_observation.h"
#include "rocjitsu/vm/plugins/tensor_dma_issue_observation.h"
#include "rocjitsu/vm/plugins/tensor_dma_memory_access_observation.h"
#include "rocjitsu/vm/plugins/wavefront_state.h"

#include <cstdint>
#include <span>
#include <string>

namespace rocjitsu {

/// The kind of barrier passed to ExecutionPlugin::onAmdgpuBarrierResolved.
enum class BarrierKind : uint8_t {
  /// A workgroup barrier or workgroup trap barrier. It resolves only after
  /// every wave of the workgroup has arrived or ended.
  Workgroup,
  /// A named barrier. It counts signals against a member count set by the
  /// program and notifies the waves that joined it.
  Named,
  /// A cluster barrier or cluster trap barrier. One signal from any wave of
  /// a workgroup counts for the whole workgroup.
  Cluster,
};

/// Ordinary memory-wait findings for subscribed waves. Each conflicting access
/// is delivered independently of the stderr warning budget. XCNT checks are separate.
class AmdgpuRegisterHazardObserver {
public:
  virtual ~AmdgpuRegisterHazardObserver() = default;
  virtual void onAmdgpuRegisterHazard(const amdgpu::RegisterHazardObservation &finding,
                                      const amdgpu::Wavefront &wave) = 0;
};

/// Optional notification when an implicit instruction wait retires its memory producers.
class AmdgpuImplicitMemoryWaitObserver {
public:
  virtual ~AmdgpuImplicitMemoryWaitObserver() = default;
  virtual void onAmdgpuImplicitMemoryWait(amdgpu::Wavefront &wf,
                                          const amdgpu::WaitFields &fields) = 0;
};

/// Observe the routing and instruction state needed to track dependencies.
/// Implementing this interface subscribes the plugin to routed issues for its
/// hot-hook waves, without constructing a memory traffic observation.
/// All arguments are borrowed for the duration of the callback.
class AmdgpuRoutedMemoryIssueObserver {
public:
  virtual ~AmdgpuRoutedMemoryIssueObserver() = default;
  virtual void onAmdgpuRoutedMemoryIssue(const amdgpu::RoutedMemoryIssue &issue,
                                         const Instruction &inst, amdgpu::Wavefront &wf) = 0;
};

/// @brief A queue discarded a dispatch, including work that never placed a wave.
/// @details Unlike wave cancellation, this excludes retryable placement rollback.
/// Multiple XCDs can discard shares of the same dispatch. Other shares may still
/// be draining, so cleanup must be idempotent and preserve live wave state.
class AmdgpuDispatchCancellationObserver {
public:
  virtual ~AmdgpuDispatchCancellationObserver() = default;
  virtual void onAmdgpuDispatchCancelled(uint32_t dispatch_id) = 0;
};

/// @brief Reports cancellation of an individual previously routed memory issue.
/// @details Requires either routed-memory hook and a matching hot-hook subscription
/// for the wavefront. The instruction and wavefront are borrowed for this call, which precedes
/// deletion of the cancelled instruction. Whole-wave cancellation uses
/// ExecutionPlugin::onAmdgpuWavefrontCancelled() for cleanup.
class AmdgpuMemoryCancellationObserver {
public:
  virtual ~AmdgpuMemoryCancellationObserver() = default;
  virtual void onAmdgpuMemoryAccessCancelled(const Instruction &inst, amdgpu::Wavefront &wf) = 0;
};

/// @brief Observes the LDS portion of a mixed FLAT access after its global lanes succeed.
/// @details Requires memory-routing observation and a matching wave hot-hook subscription.
/// The instruction and wavefront are borrowed for the duration of the callback.
class AmdgpuMixedFlatLdsObserver {
public:
  virtual ~AmdgpuMixedFlatLdsObserver() = default;
  virtual void onAmdgpuMixedFlatLdsAccess(const Instruction &inst, amdgpu::Wavefront &wf) = 0;
};

/// @brief Observes a load into LDS (buffer or global with LDS destination, an
/// async load, or a tensor load) right after it has written its bytes to the
/// wave's LDS.
/// @details Requires memory-routing observation and a matching wave hot-hook
/// subscription. If the plugin also observes issue, both callbacks name the
/// same instruction. Writeback is reported before the load's wait counters
/// complete and before any tensor DMA barrier arrival. Cluster multicast
/// writes through the multicast engine bypass this callback. The instruction
/// and wavefront are borrowed for the duration of the callback.
class AmdgpuLdsDestinationWriteObserver {
public:
  virtual ~AmdgpuLdsDestinationWriteObserver() = default;
  virtual void onAmdgpuLdsDestinationWritten(const Instruction &inst, amdgpu::Wavefront &wf) = 0;
};

/// Observes conditional image returns after translation succeeds, before shader execution resumes.
class AmdgpuImageFeedbackObserver {
public:
  virtual ~AmdgpuImageFeedbackObserver() = default;
  virtual void onAmdgpuImageFeedbackQualified(const Instruction &inst, amdgpu::Wavefront &wf) = 0;
};

/// Changes to the threshold of a named barrier, independent of its signal count.
enum class NamedBarrierThresholdChange {
  Replace,     ///< INIT or SIGNAL assigns a nonzero threshold, even if unchanged.
  Decrement,   ///< LEAVE lowers the threshold.
  LeaveAtZero, ///< LEAVE can still complete a round when the threshold is zero.
};

/// @brief Observes the threshold changes that can affect later named barrier waits.
class AmdgpuNamedBarrierThresholdObserver {
public:
  virtual ~AmdgpuNamedBarrierThresholdObserver() = default;
  /// @brief The wave updated named barrier `id` or left it at threshold zero.
  /// @details Fires before the instruction can signal or complete a round. Uses the
  /// same threading and subscription rules as ExecutionPlugin::onAmdgpuBarrierSignaled().
  virtual void onAmdgpuNamedBarrierThreshold(const amdgpu::Wavefront &wf, uint32_t id,
                                             NamedBarrierThresholdChange change) = 0;
};

/// One round of one barrier: the signals counted between two completions.
/// Passed to the split-barrier hooks so a plugin can match each wave's signal
/// and wait to the round that ordered them.
struct BarrierRound {
  BarrierKind kind = BarrierKind::Workgroup;
  /// The Wavefront completion bit the round sets: 0 named, 1 workgroup,
  /// 2 workgroup trap, 3 cluster, 4 cluster trap.
  uint8_t completion_bit = 0;
  /// The named barrier ID (1-16) for a Named round, otherwise 0.
  uint32_t named_id = 0;
  /// Counts completed rounds of this barrier, and S_BARRIER_INIT, which
  /// discards the signals counted so far. Starts at 0 for each workgroup. A
  /// single-wave workgroup has no barrier state, so on a target with a single
  /// s_barrier instruction each of its rounds reports generation 0.
  uint64_t generation = 0;

  bool operator==(const BarrierRound &) const = default;
};

/// @brief Abstract plugin interface for execution hooks.
///
/// Plugins receive callbacks at key points during simulation execution.
/// Plugin callbacks, policy queries, construction and destruction must not throw.
/// Expected instruction failures use Wavefront::report_instruction_execution_error();
/// callbacks must still preserve issue/completion accounting and cancellation.
/// This is a semantic contract; callback types do not impose noexcept.
/// All hooks have empty default implementations so plugins only override
/// what they need. The no-plugin path has near-zero overhead (the
/// default empty group returns before locking or dispatch).
///
/// Ownership: plugins are owned by an ExecutionPluginGroup via
/// unique_ptr. The group itself is shared (via shared_ptr) between
/// the SoC and all components that fire hooks (CommandProcessor,
/// ComputeUnit, Hart). A static empty group is used as the default
/// so the plugin group pointer is never null.
///
/// Lifecycle callbacks are host-ordered, not part of the hot/infrequent hook
/// locking policy: onInit() completes before simulation callbacks begin, and
/// onShutdown() begins only after all simulation callbacks have stopped. The
/// host must enforce this ordering; lifecycle callbacks do not synchronize
/// with concurrently executing simulation hooks.
class ExecutionPlugin {
public:
  static constexpr uint8_t kFullByteMask = 0xF;
  static constexpr uint8_t kLowHalfByteMask = 0b0011u;
  static constexpr uint8_t kHighHalfByteMask = 0b1100u;

  explicit ExecutionPlugin(std::string name) : name_(std::move(name)) {}
  virtual ~ExecutionPlugin() = default;

  const std::string &name() const { return name_; }

  /// Index into Wavefront::plugin_states_, assigned by the group on add().
  uint32_t slot_index() const { return slot_index_; }

  /// Output sink for this plugin. Use sink().write("msg") for all output.
  PluginSink &sink() { return *sink_; }

  /// Whether high-frequency instruction, memory-routing, tensor-DMA, and register
  /// callbacks must acquire the group's callback lock. By default, infrequent callbacks
  /// exclude only other infrequent callbacks; high-frequency callbacks may
  /// overlap both one another and an infrequent callback. Returning true makes
  /// all callbacks share the same lock. Override after identifying shared mutable
  /// state that cannot be protected within the plugin. The group samples this
  /// policy once when the plugin is added, so implementations must return a stable
  /// value from construction onward.
  virtual bool requires_serial_hot_hooks() const { return false; }

  /// Whether this plugin consumes high-frequency callbacks for @p wf.
  ///
  /// The conservative default preserves the historical behavior. A plugin may
  /// return false after its wavefront-dispatch callback has decided that the
  /// wave is outside its observation scope. The group samples the decision once
  /// after every plugin's wavefront-dispatch callback and reuses it until halt
  /// or cancellation, including rollback before a retry in the same slot.
  /// Reentrant hooks during dispatch, halt or cancellation, hooks without a
  /// wavefront, and hooks after live plugin-group replacement use a live query,
  /// so this method must remain lock-free and thread-safe. The decision must be
  /// stable between dispatch completion and the matching halt or cancellation.
  /// Lifecycle and dispatch/workgroup/wavefront callbacks are unaffected.
  virtual bool observes_hot_hooks_for_wavefront(const amdgpu::Wavefront * /*wf*/) const {
    return true;
  }

  /// Per-hook interest declarations for callbacks on the instruction hot path.
  /// The conservative defaults preserve existing plugins. Implementations may
  /// opt out of callbacks they do not consume; the group samples these stable
  /// capabilities once when the plugin is added.
  virtual bool observes_before_execute_instruction() const { return true; }
  virtual bool observes_after_execute_instruction() const { return true; }
  static constexpr uint64_t kAllAfterExecuteInstructions = ~uint64_t{0};
  /// @brief Instructions with any of these flags fire onAmdgpuAfterExecuteInstruction().
  /// @details The default includes instructions with no flags.
  /// Wavefront::request_plugin_after_execute() fires the hook for all after-execute
  /// observers on the current wave, regardless of their masks.
  virtual uint64_t after_execute_instruction_flags() const { return kAllAfterExecuteInstructions; }
  virtual bool observes_async_instruction_issued() const { return true; }
  virtual bool observes_memory_instruction_routing() const { return true; }
  virtual bool observes_vgpr_reads() const { return true; }
  virtual bool observes_vgpr_writes() const { return true; }
  virtual bool observes_scalar_register_writes() const { return true; }

  /// Opt in to asynchronous arithmetic and its issue notification.
  /// Leave false when relying on synchronous before/after state inspection:
  /// any such plugin disables offload for its group. Async-aware plugins must
  /// handle both issue notifications and synchronous callbacks, since offload can fall back to
  /// synchronous execution. The group samples this capability outside the instruction path. Sampled
  /// once on add(). Register hooks may run on helpers concurrently with issuer hooks for the SAME
  /// wave, and may precede the issue notification. At issue, inspect only instruction/dispatch
  /// metadata and synchronized plugin state: even sources may alias a destination currently being
  /// written. Serializing hooks alone does not meet this contract.
  virtual bool supports_async_instructions() const { return false; }

  // -- Lifecycle hooks ------------------------------------------------------

  /// Called when the emulated driver opens (simulation is ready to accept work).
  /// The host completes this callback before starting simulation callbacks.
  virtual void onInit() {}

  /// Called when the emulated driver closes (simulation is shutting down).
  /// All simulation state is still valid during this callback.
  /// The host starts this callback only after simulation callbacks have stopped.
  virtual void onShutdown() {}

  // -- AMDGPU hooks --------------------------------------------------------

  /// Called before a synchronously executed AMDGPU instruction.
  /// Wavefront state reflects the state prior to the instruction's effects.
  /// Memory instructions expose their decoded issue metadata through
  /// Instruction::amdgpu_memory_issue_info() at this point.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuBeforeExecuteInstruction(uint64_t /*pc*/, const Instruction & /*inst*/,
                                                amdgpu::Wavefront & /*wf*/) {}

  /// Fetch-aware form of onAmdgpuBeforeExecuteInstruction(). The CU supplies
  /// four DWORDs starting at @p pc, including words following a shorter
  /// instruction. For a GFX10 MIMG instruction with NSA=3, the borrowed
  /// window also contains the fifth DWORD. The default forwards to the
  /// original hook.
  virtual void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                                amdgpu::Wavefront &wf,
                                                std::span<const uint32_t> /*fetch_window*/) {
    onAmdgpuBeforeExecuteInstruction(pc, inst, wf);
  }

  /// Called after a synchronously executed AMDGPU instruction.
  /// Wavefront state (wait targets, PC, etc.) reflects the instruction's effects.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuAfterExecuteInstruction(uint64_t /*pc*/, const Instruction & /*inst*/,
                                               amdgpu::Wavefront & /*wf*/) {}

  /// Called on the issuer when an async job is accepted, before PC advance.
  /// The job may already be running or finished; no register snapshot is safe
  /// to inspect here. Replaces the ordinary before/after pair.
  /// Inspect metadata only and do not retain the instruction or wave reference.
  virtual void onAmdgpuAsyncInstructionIssued(uint64_t /*pc*/, const Instruction & /*inst*/,
                                              amdgpu::Wavefront & /*wf*/) {}

  /// Called when an AMDGPU memory instruction is routed to a pipeline.
  /// Fires BEFORE routing decides anything: the instruction still carries the
  /// space it decoded as and the addresses it computed. For what the memory
  /// system will actually see, use onAmdgpuMemoryAccessRouted().
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuRouteMemoryInstruction(const Instruction & /*inst*/,
                                              amdgpu::Wavefront & /*wf*/) {}

  /// Called once routing has settled, with the pipeline the access was issued
  /// to and the addresses it was issued with. Fires for every routed memory
  /// instruction, including one no pipeline accepted, which is reported with
  /// an UNKNOWN route rather than dropped.
  ///
  /// The observation's spans borrow execution-owned storage and are valid
  /// only for the duration of this callback.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation & /*access*/) {}

  /// Wavefront-aware form of onAmdgpuMemoryAccessRouted(). The default keeps
  /// source compatibility with plugins that only need the observation payload.
  /// Plugins with wave-local state can override this form to avoid a shared
  /// identity lookup in concurrent hot callbacks.
  virtual void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                          const amdgpu::Wavefront & /*wf*/) {
    onAmdgpuMemoryAccessRouted(access);
  }

  /// Context-preserving form of onAmdgpuMemoryAccessRouted(). The instruction
  /// and wavefront are borrowed for the duration of the callback and already
  /// reflect the selected route. The default preserves source compatibility by
  /// forwarding to the wavefront-aware hook.
  virtual void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access,
                                          const Instruction & /*inst*/, amdgpu::Wavefront &wf) {
    onAmdgpuMemoryAccessRouted(access, wf);
  }

  /// Called after one tensor DMA instruction and any descriptor-requested
  /// atomic-barrier arrival return normally, when the transfer made at least one
  /// global request, so its transfer fields come from a validated descriptor.
  /// The observation contains only in-bounds global requests attempted, in
  /// execution order. It intentionally does not filter memory access outcomes,
  /// matching the observer boundary.
  /// Its deferred address view is borrowed and valid only during this callback.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void
  onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation & /*access*/) {}

  /// Wavefront-aware form of onAmdgpuTensorDmaMemoryAccess(). See the regular
  /// memory overload above for the compatibility and concurrency contract.
  virtual void onAmdgpuTensorDmaMemoryAccess(const amdgpu::TensorDmaMemoryAccessObservation &access,
                                             const amdgpu::Wavefront & /*wf*/) {
    onAmdgpuTensorDmaMemoryAccess(access);
  }

  /// Called once when a tensor DMA instruction issues, after its descriptor is
  /// read and, unless it is NULL, validated and prepared. A store has already
  /// sampled its LDS source bytes, so changing LDS in the callback does not
  /// change what it writes to global memory. No global request has been made
  /// and a load has written no LDS. This is the tensor DMA counterpart of
  /// onAmdgpuMemoryAccessRouted():
  /// it fires in the issuing wave's instruction step, also when the transfer
  /// later waits for memory, and also for an instruction that moves no data,
  /// such as a NULL descriptor, a NOP tile, a gather with no valid indices or a
  /// store wholly outside the tensor. A transfer deferred until its memory is
  /// available is not reported again when it resumes. The observation's LDS
  /// ranges are byte ranges that can end mid-element; see
  /// TensorDmaIssueObservation. They are
  /// borrowed and valid only during this callback.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation & /*issue*/,
                                       const amdgpu::Wavefront & /*wf*/) {}

  /// Called for each arrival at an LDS barrier cell (CDNA5 ISA 11.2.2), after
  /// the cell has been updated. The DS arrive instructions report one arrival
  /// per active lane whose address is in range, in the simulator's lane order,
  /// within the issuing wave's instruction step and after
  /// onAmdgpuMemoryAccessRouted(); issued with EXEC zero they report nothing.
  /// ds_atomic_barrier_arrive_rtn_b64 with an update value of zero reads the
  /// cell without arriving, and is reported with `old_state == new_state`. A
  /// tensor DMA instruction whose descriptor requests an arrival reports one,
  /// after onAmdgpuTensorDmaIssued() and after the transfer has written LDS;
  /// `wf` is the wave that issued the transfer. A tensor instruction ignores
  /// EXEC (CDNA5 ISA 10.11.1) and reports nothing only for a NULL descriptor.
  /// A transfer deferred until its memory is available arrives when it
  /// resumes, outside any instruction step of its wave and before the wave
  /// issues another instruction.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuLdsBarrierArrived(const amdgpu::LdsBarrierArrivalObservation & /*arrival*/,
                                         const amdgpu::Wavefront & /*wf*/) {}

  /// Called when the command processor has parsed an AQL kernel dispatch packet
  /// and created a DispatchEntry. Fires during packet fetching, before any
  /// workgroups are placed. Multiple packets may be parsed in a single fetch.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo & /*info*/) {}

  /// Called when the command processor begins executing a dispatch — barriers
  /// are satisfied and workgroup placement is about to start.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuDispatchExecutionBegin(uint32_t /*dispatch_id*/) {}

  /// Called when all workgroups of a dispatch have completed execution.
  /// Cancelled dispatches do not receive this callback, even if
  /// onAmdgpuDispatchExecutionBegin was called.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuDispatchExecutionEnd(uint32_t /*dispatch_id*/) {}

  /// Called after a workgroup's wavefronts have been dispatched to a CU.
  /// @param physical_vgpr_count Physical VGPR allocation block size per wavefront.
  /// @param physical_sgpr_count Physical SGPR allocation block size per wavefront.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuWorkgroupDispatched(uint32_t /*dispatch_id*/, uint32_t /*wg_id*/,
                                           uint32_t /*physical_vgpr_count*/,
                                           uint32_t /*physical_sgpr_count*/,
                                           std::span<amdgpu::Wavefront *> /*wavefronts*/) {}

  /// Called when the last wavefront of a workgroup has completed normally.
  /// Cancelled workgroups do not receive this callback.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuWorkgroupCompleted(uint32_t /*dispatch_id*/, uint32_t /*wg_id*/) {}

  /// Called after a wavefront is initialized and before its first instruction.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuWavefrontDispatched(amdgpu::Wavefront & /*wf*/) {}

  /// Called when a wavefront terminates normally, after its memory operations
  /// have drained and before its resources are freed.
  /// This is a terminal notification; report problems through sink().write().
  /// Instruction-execution errors recorded here are discarded with the wave.
  /// Dispatch cancellation uses onAmdgpuWavefrontCancelled instead.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuWavefrontHalted(amdgpu::Wavefront & /*wf*/) {}

  /// Called once when a dispatched wave incarnation is cancelled, while its
  /// registers and plugin state are still available. The wave's instruction-execution
  /// error, if present, is still available. May precede its first instruction.
  /// Cancellation also covers committed cluster placements rolled back after
  /// a later peer fails setup. That dispatch may retry and complete normally;
  /// cancellation alone does not imply permanent dispatch failure.
  /// This is a terminal notification for this incarnation, not successful
  /// workgroup or dispatch completion; it does not also call onAmdgpuWavefrontHalted.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuWavefrontCancelled(amdgpu::Wavefront & /*wf*/) {}

  /// Called when a VGPR is read during instruction execution.
  /// @param wf Owning wavefront, or nullptr if the register is unallocated.
  /// @param physical_reg Physical register index in the VGPR file.
  /// @param lane_mask Bit mask of lanes read by the instruction.
  /// @param byte_mask Sub-dword byte mask (kFullByteMask = full dword).
  /// One callback may report multiple lanes of the same architectural access;
  /// plugins must consume @p lane_mask rather than relying on callback count or
  /// per-lane callback ordering.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuReadVgprLanes(const amdgpu::Wavefront * /*wf*/, uint32_t /*physical_reg*/,
                                     uint64_t /*lane_mask*/,
                                     uint8_t /*byte_mask*/ = kFullByteMask) {}

  /// Called when a VGPR is written during instruction execution.
  /// Memory pipeline completions write raw VGPR storage and do not fire this
  /// hook; this is for instruction-level destination writes.
  ///
  /// Internal storage operations do not produce additional architectural
  /// callbacks.
  /// @param wf Owning wavefront, or nullptr if the register is unallocated.
  /// @param physical_reg Physical register index in the VGPR file.
  /// @param lane_mask Bit mask of lanes written by the instruction.
  /// @param byte_mask Sub-dword byte mask (kFullByteMask = full dword).
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuWriteVgprLanes(const amdgpu::Wavefront * /*wf*/, uint32_t /*physical_reg*/,
                                      uint64_t /*lane_mask*/,
                                      uint8_t /*byte_mask*/ = kFullByteMask) {}

  /// Called when an SGPR is read during instruction execution.
  /// @param wf Owning wavefront, or nullptr if the register is unallocated.
  /// @param physical_reg Physical register index in the SGPR file.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuReadSgpr(const amdgpu::Wavefront * /*wf*/, uint32_t /*physical_reg*/) {}

  /// Called when an architectural scalar register is read during instruction execution.
  /// @param wf Owning wavefront.
  /// @param reg Logical register identity. The class distinguishes ordinary
  ///        SGPRs from TTMPs without exposing their encoded selector values or
  ///        physical storage layout.
  /// May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuReadScalarRegister(const amdgpu::Wavefront *wf, RegisterRef reg) {
    if (!wf || reg.cls != RegClass::SGPR) {
      return;
    }
    for (uint32_t offset = 0; offset < reg.width; ++offset) {
      onAmdgpuReadSgpr(wf, wf->sgpr_alloc().base + reg.index + offset);
    }
  }

  /// Called when an architectural scalar register is written during instruction execution.
  /// Memory completion and runtime initialization remain unobserved storage operations.
  virtual void onAmdgpuWriteScalarRegister(const amdgpu::Wavefront * /*wf*/, RegisterRef /*reg*/) {}

  /// Called with the waves a completed barrier round notified.
  /// Workgroup callbacks include all surviving waves of one workgroup.
  /// Waves that ended before the barrier resolved are not included.
  /// Notification is not synchronization: on targets with s_barrier_signal and
  /// s_barrier_wait, a notified wave is ordered after the round only once
  /// onAmdgpuBarrierWaitPassed() reports that it passed its wait for it.
  /// onAmdgpuBarrierRoundCompleted() says which notified waves the round
  /// armed, that is, whose next wait it releases.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuBarrierResolved(std::span<amdgpu::Wavefront *> /*wavefronts*/,
                                       BarrierKind /*kind*/) {}

  /// Called when a wave's barrier signal is counted toward `round`. Signals the
  /// hardware ignores are not reported, nor is a second signal from one
  /// workgroup to a cluster barrier. Fires before the round can complete, so
  /// the completing signal precedes onAmdgpuBarrierRoundCompleted(). On
  /// targets with a single s_barrier instruction it fires for each member when
  /// the barrier resolves.
  /// Fires once per counted signal, on the thread executing the wave. A named
  /// barrier counts signals, not waves, so one wave can signal a round more
  /// than once. May run concurrently across simulation partitions unless
  /// requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuBarrierSignaled(const amdgpu::Wavefront & /*wf*/,
                                       const BarrierRound & /*round*/) {}

  /// Called when s_get_barrier_state reads a workgroup or named barrier while
  /// `round` has counted signals, after onAmdgpuBarrierSignaled() for each of
  /// them. The round has not completed: its completion resets the count. A
  /// wave that sees the count has observed those signals, without passing a
  /// wait. Reads of a cluster barrier, and of a count of zero, are not
  /// reported. Same threading as onAmdgpuBarrierSignaled().
  virtual void onAmdgpuBarrierStateRead(const amdgpu::Wavefront & /*wf*/,
                                        const BarrierRound & /*round*/) {}

  /// Called when `round` completes. `notified` lists every wave the round
  /// notified, as onAmdgpuBarrierResolved() does. `armed` lists those whose
  /// completion bit the round set: the waves whose next wait on this barrier
  /// it releases. A wave whose bit was still set by an earlier round is
  /// notified but not armed; its wait passes for that round. `armed` is empty
  /// when every notified wave's bit was already set. Fires immediately after
  /// onAmdgpuBarrierResolved(). A round that notifies no wave, such as a named
  /// round no live wave has joined, reports neither.
  /// Infrequent hook; see the concurrency contract on requires_serial_hot_hooks().
  virtual void onAmdgpuBarrierRoundCompleted(std::span<amdgpu::Wavefront *> /*notified*/,
                                             std::span<amdgpu::Wavefront *> /*armed*/,
                                             const BarrierRound & /*round*/) {}

  /// Called when a wave passes s_barrier_wait. `round` is the round whose
  /// completion released it. Fires after onAmdgpuBarrierRoundCompleted() for
  /// that round. The round is the one that set the wave's completion bit; a
  /// bit set by other means, such as a privileged STATE_PRIV write, reports
  /// the round that last set it.
  /// A wave that finds its bit set fires this on the thread executing it. A
  /// wave parked in the wait fires it on the thread that completes the round;
  /// for a cluster round that is the command processor's thread, while the
  /// dispatch workers are stopped. May run concurrently across simulation
  /// partitions unless requires_serial_hot_hooks() returns true.
  virtual void onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront & /*wf*/,
                                         const BarrierRound & /*round*/) {}

  /// Whether this plugin consumes onAmdgpuMemoryAccessRouted(). Building the
  /// observation is real work on the per-instruction path, so a plugin that
  /// does not override the hook should not pay for it. The group samples this
  /// policy once when the plugin is added, so implementations must return a
  /// stable value from construction onward. The conservative default is false:
  /// a plugin that wants the hook says so.
  virtual bool observes_memory_routing() const { return false; }

  /// Whether this plugin consumes onAmdgpuTensorDmaMemoryAccess(). Recording
  /// every copied element is real work on the instruction path, so consumers
  /// opt in explicitly. The group samples this stable policy when the plugin is
  /// added.
  virtual bool observes_tensor_dma_memory_access() const { return false; }

  /// Whether this plugin consumes onAmdgpuTensorDmaIssued(). Building the LDS
  /// ranges is work on the instruction path, so consumers must opt in. The
  /// group samples this stable policy when the plugin is added.
  virtual bool observes_tensor_dma_issue() const { return false; }

  /// Whether this plugin consumes onAmdgpuLdsBarrierArrived(). The group
  /// samples this stable policy when the plugin is added.
  virtual bool observes_lds_barrier_arrival() const { return false; }

  /// Whether this plugin needs typed scalar-register reads or legacy SGPR reads.
  /// The group samples this policy once when the plugin is added. The
  /// conservative default preserves existing plugin behavior: callbacks
  /// continue unless a plugin explicitly opts out.
  virtual bool observes_sgpr_reads() const { return true; }

  /// Opt in to reads of the LDS-direct VALU source. Sampled when the plugin is registered.
  virtual bool observes_lds_direct_reads() const { return false; }
  virtual void onAmdgpuLdsDirectRead(const amdgpu::Wavefront &, uint32_t, uint32_t, uint32_t) {}

private:
  friend class ExecutionPluginGroup;
  std::string name_;
  uint32_t slot_index_ = 0;
  PluginSink *sink_ = &StderrSink::instance();
};

/// Optional interface for plugins that observe a wave entering its trap handler.
/// Separate from ExecutionPlugin to preserve its vtable for loadable plugins.
class AmdgpuTrapEntryObserver {
public:
  virtual ~AmdgpuTrapEntryObserver() = default;
  virtual void onAmdgpuTrapEntered(amdgpu::Wavefront &wf) = 0;
};

} // namespace rocjitsu
