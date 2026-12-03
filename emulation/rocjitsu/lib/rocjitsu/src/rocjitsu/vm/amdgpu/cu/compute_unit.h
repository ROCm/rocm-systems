// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_unit.h
/// @brief AMDGPU compute unit hierarchy: ComputeUnitCore, ExecComputeUnit, and IsaExecComputeUnit.

#pragma once

#include "rocjitsu/base/api.h"
#include "rocjitsu/isa/arch/amdgpu/shared/accvgpr_layout.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_selectors.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/stats/compute_statistics.h"
#include "rocjitsu/vm/amdgpu/cu/arithmetic_policy.h"
#include "rocjitsu/vm/amdgpu/cu/cluster_lds_multicast.h"
#include "rocjitsu/vm/amdgpu/cu/decoded_instruction_cache.h"
#include "rocjitsu/vm/amdgpu/cu/gws_device.h"
#include "rocjitsu/vm/amdgpu/cu/image_addressing.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_cache.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_compute_unit_view.h"
#include "rocjitsu/vm/amdgpu/cu/lds.h"
#include "rocjitsu/vm/amdgpu/cu/memory_pipeline.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/cu/wf_scheduler.h"
#include "rocjitsu/vm/amdgpu/cu/workgroup_key.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_vm_access.h"
#include "rocjitsu/vm/amdgpu/l1_scalar_cache.h"
#include "rocjitsu/vm/amdgpu/l1_vector_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/mtype.h"
#include "rocjitsu/vm/plugins/execution_plugin_group.h"
#include "simdojo/components/register_file.h"
#include "simdojo/components/vector_reg.h"
#include "util/bit.h"
#include "util/diagnostic.h"
#include "util/log.h"
#include "util/result.h"

#include "simdojo/sim/component.h"
#include "simdojo/sim/exec_mode.h"
#include "simdojo/sim/simulation.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocjitsu {
namespace test {
class ComputeUnitTestAccess;
class KfdCuAtomicTestAccess;
} // namespace test
namespace amdgpu {

struct ShaderApertures {
  uint64_t shared_base = 0;
  uint64_t shared_limit = 0;
  uint64_t private_base = 0;
  uint64_t private_limit = 0;
};

/// @brief Reporting policy for pending memory-result register accesses.
enum class MemoryWaitDiagnostics { Off, Warn };

class AsyncInstructionWindow;
class MmaAdmissionCache;
struct AsyncInstructionWindowStorage;
namespace matrix_coexecution {
class ExecutionResources;
class SharedPool;
} // namespace matrix_coexecution

inline constexpr int32_t kWorkgroupBarrierId = -1;
inline constexpr int32_t kWorkgroupTrapBarrierId = -2;
inline constexpr int32_t kClusterBarrierId = -3;
inline constexpr int32_t kClusterTrapBarrierId = -4;

inline constexpr uint8_t kNamedBarrierBit = 0;
inline constexpr uint8_t kWorkgroupBarrierBit = 1;
inline constexpr uint8_t kWorkgroupTrapBarrierBit = 2;
inline constexpr uint8_t kClusterBarrierBit = 3;
inline constexpr uint8_t kClusterTrapBarrierBit = 4;

struct FunctionalQuantumResult {
  bool ran = false;
  bool yielded = false;
  uint64_t iterations = 0;
  uint64_t retry_delay = 0; ///< Minimum delay before polling a stalled CU again.

  uint64_t next_tick_delay() const { return std::max({uint64_t{1}, iterations, retry_delay}); }

  void merge(const FunctionalQuantumResult &other) {
    ran |= other.ran;
    yielded |= other.yielded;
    iterations = std::max(iterations, other.iterations);
    retry_delay = std::max(retry_delay, other.retry_delay);
  }
};

/// @brief A debugger stop claimed under a CU's wave-state lock, published after it drops.
/// @details Publishing a stop serializes every CU of the queue, which takes each
/// CU's wave-state lock. Doing that under the claiming CU's own lock closes an
/// AB-BA cycle with a peer CU whose wave stops at the same time, so the claim
/// is queued and the outermost WaveStateGuard publishes it once unlocked. The
/// guard takes the queue before unlocking, so only the claiming thread
/// publishes it, never another thread whose guard on this CU drops meanwhile.
struct PendingDebugStop {
  enum class Kind : uint8_t { Watchpoint, MemoryViolation, AluException };
  Kind kind = Kind::Watchpoint;
  /// The claiming wave. Its slot outlives the claim, but queue teardown can
  /// reuse it, so the identity below is rechecked before any rollback.
  Wavefront *wave = nullptr;
  uint32_t process_id = 0;
  uint32_t queue_id = 0;
  uint64_t dispatch_generation = 0;
  uint64_t exception_mask = 0;
  /// Retain the exception status for a later debugger query if no debugger is woken.
  bool retain_on_rejection = false;
  /// Enter the guest trap handler, not the runtime, if no debugger accepts the stop.
  bool guest_handler_on_rejection = false;
  /// Debug-stop fields to restore when no debugger accepts the stop.
  Wavefront::DebugStopState saved;
  /// The frontend's token for the debug session the stop was claimed for, or
  /// 0. Publication reports the stop to that session only.
  uint64_t debug_session = 0;
  /// The claim kept a single-step wave from reporting its completed step. A
  /// rollback reports it then, as it was reported when the stop was rejected inline.
  bool step_completion_suppressed = false;

  /// @brief Whether the slot still holds the dispatch that claimed this stop.
  /// @details Call under the claiming CU's wave-state lock.
  bool claimed_by_same_dispatch() const {
    return wave->process_id() == process_id && wave->queue_id() == queue_id &&
           wave->dispatch_generation() == dispatch_generation;
  }
};

/// @brief Base AMDGPU compute unit that owns wavefront slots and register files.
///
/// @details Owns the physical SGPR and VGPR register files and a fixed array of
/// configured wavefront slots. A slot is null until its first dispatch constructs
/// an ISA-specific wavefront, which retains its CU reference and slot index (wf_id)
/// across halt and reuse.
///
/// dispatch_wf() finds the first idle slot, allocates registers, and
/// activates it. When a wavefront reaches s_endpgm it halts: free_wavefront_resources()
/// frees its register allocations and resets the slot for reuse, mirroring how real
/// hardware reclaims a wave's resources at termination (there is no separate lazy
/// retirement pass).
///
/// Each step() call issues one instruction from every RUNNING wavefront, in slot
/// order, using the ISA-specific decoder. A clocked driver that issues from only
/// some of them uses run_issue_cycle().
///
/// The execution shell (event scheduling, activation, idle detection) is
/// provided by ExecComputeUnit<Mode> below. ISA-specific parts (VGPR register
/// file type, instruction execution dispatch, wavefront creation) are
/// implemented by IsaExecComputeUnit<Mode, Isa>. Use the create() factory
/// to construct, or create_compute_unit() for a model's class derived from the shell.
// Observers compile inline register accessors against this polymorphic type.
// Its RTTI must be visible to UBSan's vptr checks in separately loaded DSOs.
class RJ_API_TYPE_EXPORT ComputeUnitCore : public simdojo::CompositeComponent {
  friend class ::rocjitsu::config::Gfx10CheckpointResources;
  friend class AsyncInstructionWindow;

public:
  static constexpr uint32_t kFunctionalQuantum = 1024;
  static constexpr uint32_t kDebugFunctionalQuantum = 64;
  static constexpr uint32_t kMaxNamedBarriers = 16;
  static constexpr uint32_t kMaxMemoryWaitDiagnostics = 16;
  static constexpr uint32_t kMaxIsaDiagnostics = 16;

  /// @brief Configuration for a compute unit.
  struct Config {
    rocjitsu::IsaFamily arch; ///< ISA architecture (determines wave size, decoder).
    rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID; ///< Concrete GPU target.
    uint32_t num_wf_slots; ///< Number of hardware wavefront slots (contexts).
    uint32_t sgprs_per_wf; ///< Scalar GPRs per wavefront (allocation granularity).
    uint32_t vgprs_per_wf; ///< Vector GPRs per wavefront (allocation granularity).
    uint32_t lds_size_kb;  ///< Local Data Share size in kilobytes.
    /// Device tiling identity, when present.
    std::optional<uint32_t> image_gb_addr_config = std::nullopt;
    /// Maximum CU step() iterations per functional slice. One step can issue
    /// one instruction for every runnable wavefront resident on the CU.
    uint32_t functional_quantum = kFunctionalQuantum;
    /// Maximum unpaused CU steps without process instruction progress; zero disables this
    /// inactivity budget.
    uint32_t gws_wait_limit = 1'000'000;
    /// Shared VM resources; null preserves direct-construction environment controls.
    std::shared_ptr<matrix_coexecution::ExecutionResources> async_resources = nullptr;
    /// Report premature memory-result accesses by default.
    MemoryWaitDiagnostics memory_wait_diagnostics = MemoryWaitDiagnostics::Warn;
    /// Opt in to gfx1250 replay-source overwrite diagnostics independently.
    MemoryWaitDiagnostics xcnt_diagnostics = MemoryWaitDiagnostics::Off;

    ArithmeticPolicy arithmetic{};
    std::optional<uint64_t> host_cpu_flags = std::nullopt; ///< Absent for standalone construction.

    /// @brief Whether gfx1250 replay-source diagnostics are enabled.
    bool xcnt_checks_enabled() const {
      return arch == rocjitsu::IsaFamily::Cdna5 && xcnt_diagnostics != MemoryWaitDiagnostics::Off;
    }
    /// @brief Whether either core memory-result or replay-source checking is enabled.
    bool memory_wait_checks_enabled() const {
      return memory_wait_diagnostics != MemoryWaitDiagnostics::Off || xcnt_checks_enabled();
    }
  };

  ~ComputeUnitCore() override;
  /// @brief Number of memory-wait hazards observed, including suppressed reports.
  uint64_t memory_wait_diagnostic_count() const { return memory_wait_diagnostic_count_; }
  /// @brief Number of replay-source hazards, including suppressed reports.
  uint64_t xcnt_diagnostic_count() const { return xcnt_diagnostic_count_; }
  /// @brief Number of ISA diagnostics, including suppressed reports.
  uint64_t isa_diagnostic_count() const {
    return isa_diagnostic_count_.load(std::memory_order_relaxed);
  }
  /// @brief Report static encoding restrictions on the issuing thread.
  void check_static_isa_diagnostics(const Instruction &inst, Wavefront &wf) {
    constexpr uint64_t mask = INVALID_MFMA_BROADCAST | INVALID_VOPD_OPERANDS |
                              INVALID_IU_MODIFIERS | MISALIGNED_SCALAR_DATA |
                              RESERVED_CVT_SCALE_SELECTOR | CHECK_CVT_SCALE_OVERLAP;
    if (inst.flags() & mask) [[unlikely]] {
      report_static_isa_diagnostics(inst, wf);
    }
  }
  void report_static_isa_diagnostics(const Instruction &inst, Wavefront &wf);
  /// @brief Report only conditions explicitly undefined for the executing architecture.
  void report_undefined_behavior(const Wavefront &wf, std::string_view reason);
  /// @brief Register a producer using planned FLAT lanes before execution.
  void track_memory_wait(Instruction &inst, Wavefront &wf);
  /// @brief Format a scoreboard hazard using its owning wavefront context.
  static void report_memory_wait(void *context, const MemoryWaitScoreboard::Hazard &hazard);

  /// @brief Validate ISA support and CU resource limits without allocating execution state.
  /// @details Shared with create() so validation-only callers apply the same checks. The
  /// architecture must be linked into the image with execution support: a concrete target
  /// must implement execution, and without one the architecture's provider must support
  /// execution, as must its default target when the architecture decodes per target.
  /// @param config CU configuration parameters.
  /// @param emit_error Destination for failure diagnostics. Omitting it discards the message.
  /// @returns Success, or diagnosed failure for unsupported targets, architectures linked
  /// only for decoding, or resource limits.
  static util::Result validate(const Config &config, util::DiagnosticEmitter emit_error = {});

  /// @brief Create a compute unit for the given architecture and execution mode.
  /// @details Validation finishes before allocating execution state.
  /// @param name Human-readable name (e.g., "cu0").
  /// @param config CU configuration parameters.
  /// @param memory Shared GPU memory (not owned).
  /// @param l2 Shared L2 cache (owned by the XCD).
  /// @param exec_mode Execution mode for the CU.
  /// @param emit_error Destination for failure diagnostics. Omitting it discards the message.
  /// @returns Owning pointer, or nullptr after diagnosing invalid configuration or execution mode.
  static std::unique_ptr<ComputeUnitCore>
  create(std::string name, const Config &config, GpuMemory *memory, L2Cache *l2,
         simdojo::ExecMode exec_mode = simdojo::ExecMode::FUNCTIONAL,
         util::DiagnosticEmitter emit_error = {});

  /// @brief Activate an idle wavefront slot with the given dispatch parameters.
  ///
  /// @details Finds the first idle slot, allocates SGPR and VGPR register file blocks,
  /// and initializes the slot's dynamic state (wg_id, pc, allocations).
  /// @param wg_id Workgroup ID for this wavefront.
  /// @param pc Kernel entry point (byte address).
  /// @param num_sgprs Number of scalar registers to allocate.
  /// @param num_vgprs Number of vector registers to allocate.
  /// @param wave_size Architectural wave size, or zero for the CU default.
  /// @param scratch_wave_limit_per_se Exclusive upper bound on physical scratch
  ///                                  scoreboard IDs eligible for this dispatch.
  /// @returns Pointer to the activated wavefront, or nullptr if no free slot
  ///          or insufficient register space.
  /// @note With a per-SIMD VGPR file (simd_vgpr_capacity()), the first idle
  ///       slot whose SIMD's file has room for @p num_vgprs is taken.
  /// @note With shader-engine scratch IDs (takes_shader_engine_scratch_ids())
  ///       and a finite @p scratch_wave_limit_per_se, the wavefront still
  ///       takes one of this CU's first scratch_slots_per_cu() slots, so a CU
  ///       hosts at most that many of the dispatch's wavefronts at once, but
  ///       its scratch scoreboard ID no longer depends on the slot: it is the
  ///       lowest ID below the limit that no live wavefront of the shader
  ///       engine holds. Returns nullptr if every such ID is held. Callers
  ///       must hold no CU's wave-state lock (see shader_engine_scratch_ids()).
  Wavefront *dispatch_wf(uint32_t wg_id, uint64_t pc, uint32_t num_sgprs, uint32_t num_vgprs,
                         uint32_t wave_size = 0, uint32_t scratch_wave_limit_per_se = UINT32_MAX);

  /// @brief Reserve waves of one workgroup under a single wave-state lock.
  /// @returns Number of waves reserved, at the front of @p waves. The caller
  /// owns any partial reservation and must release it if placement fails.
  /// @note With a per-SIMD VGPR file (simd_vgpr_capacity()), each wave takes the
  ///       first idle slot whose SIMD's file has room for @p num_vgprs.
  /// @note With shader-engine scratch IDs, each wave takes the lowest free ID
  ///       as dispatch_wf() describes, and reservation stops when none is
  ///       free. Callers must hold no CU's wave-state lock.
  [[nodiscard]] size_t dispatch_wfs(std::span<Wavefront *> waves, uint32_t wg_id, uint64_t pc,
                                    uint32_t num_sgprs, uint32_t num_vgprs, uint32_t wave_size,
                                    uint32_t scratch_wave_limit_per_se);

  /// @brief Activate a specific idle wavefront slot.
  /// @details Used by checkpoint restoration when hardware slot identity is
  /// execution state. Returns nullptr when the requested slot is invalid or busy.
  /// Constructs a wavefront for a null slot, or reuses its retained halted object,
  /// before validating wave width and allocating registers. A failed resource
  /// allocation leaves the slot idle and available for later dispatches.
  Wavefront *dispatch_wf_at(uint32_t wf_id, uint32_t wg_id, uint64_t pc, uint32_t num_sgprs,
                            uint32_t num_vgprs, uint32_t wave_size = 0);

  /// @brief Restore a wave into its recorded slot and optional physical SGPR/VGPR block.
  /// @param shader_engine_scratch_id The shader-engine scratch ID the wave
  ///        holds (takes_shader_engine_scratch_ids()), set as its scratch
  ///        scoreboard ID before the wave is announced; std::nullopt gives the
  ///        slot's fixed ID. The wave holds the ID until it halts.
  /// @returns nullptr, besides the cases of the overload above, when
  ///          @p shader_engine_scratch_id is given and this CU does not take
  ///          shader-engine scratch IDs, the ID is not below
  ///          ShaderEngineScratchOperations::waves_per_se, or a live wavefront
  ///          of the shader engine holds it.
  /// @note With @p shader_engine_scratch_id, callers must hold no CU's
  ///       wave-state lock (see shader_engine_scratch_ids()).
  Wavefront *dispatch_wf_at(uint32_t wf_id, uint32_t wg_id, uint64_t pc, uint32_t num_sgprs,
                            uint32_t num_vgprs, uint32_t wave_size,
                            std::optional<uint32_t> register_block,
                            std::optional<uint32_t> shader_engine_scratch_id = std::nullopt);

  /// @brief Whether dispatch_wf() and dispatch_wfs() leave the waves they place in PRE_LAUNCH.
  /// @details A timing model that decides when each placed wave starts returns
  /// true and calls launch_wave() for each wave of a workgroup it has been told
  /// of through workgroup_placed(). When false, placed waves start RUNNING.
  virtual bool holds_placed_waves() const { return false; }

  /// @brief Start a wave that placement left in PRE_LAUNCH.
  /// @details Moves the wave to RUNNING, ready from the current cycle, and wakes
  /// whatever drives this CU, as placing it RUNNING would have. Call on this
  /// CU's engine thread, from an event rather than from inside a step of this
  /// CU. A wave the debugger or its queue has paused stays paused until resumed.
  /// A slot freed meanwhile may already hold a later wave, so a caller that
  /// keeps a wave across events compares its dispatch_generation() first.
  /// @returns false, changing nothing, unless @p wf is in PRE_LAUNCH, e.g. when
  ///          its workgroup was withdrawn meanwhile (see workgroup_withdrawn()).
  bool launch_wave(Wavefront &wf);

  /// One workgroup the command processor has placed on this CU.
  struct PlacedWorkgroup {
    uint32_t dispatch_id;
    /// Flat workgroup id within the dispatch's grid.
    uint32_t workgroup_id;
    /// The ordering the command processor applied: the dispatch waited for every
    /// earlier packet in its queue to complete before any of its workgroups was
    /// placed. An AQL dispatch takes it from its barrier bit; a PM4 dispatch,
    /// which has no AQL header, always waits.
    bool wait_for_predecessors;
    /// Number of XCDs eligible to receive the dispatch's workgroups, counting
    /// those whose share is empty: a one-workgroup grid fanned out across four
    /// XCDs reports four, though only one XCD places a wave.
    uint32_t xcds;
    /// Number of the dispatch's workgroups this CU's XCD places.
    uint32_t shard_workgroups;
    /// The workgroup's waves, in wave order, all resident on this CU. Valid only
    /// during workgroup_placed(): the span points into the command processor's
    /// placement state, so copying the PlacedWorkgroup does not keep it alive.
    /// A timing model that launches the waves later copies each wave pointer and
    /// its dispatch_generation() before returning.
    std::span<Wavefront *const> waves;
  };

  /// @brief Called once the command processor has placed a workgroup on this CU.
  /// @details Called for every CU, after the waves are fully initialized and
  /// reported to plugins, on the command processor's engine thread, which is
  /// this CU's, while the command processor holds its queue lock: do not call
  /// back into it. The waves are in PRE_LAUNCH when holds_placed_waves() is
  /// true, else RUNNING but not yet stepped. Exactly one workgroup_withdrawn()
  /// or workgroup_completed() follows for the workgroup. The default does
  /// nothing; a timing model schedules the events that launch the waves here.
  virtual void workgroup_placed(const PlacedWorkgroup &) {}

  /// @brief Called when a workgroup placed on this CU is freed without finishing.
  /// @details Its waves are freed and HALTED, launch_wave() returns false for
  /// them, and no workgroup_completed() follows. A workgroup whose waves had all
  /// ended but whose completion was not yet sent is withdrawn too, on the thread
  /// that would have sent the completion. Otherwise called after the wave-state
  /// lock is released, by whichever path freed the workgroup:
  /// - Cluster rollback, when a later workgroup of the same cluster cannot be
  ///   placed: on the command processor's engine thread, under its queue lock.
  /// - Dispatch abort after a wave of this CU fails, and the command processor's
  ///   abort of that queue's other dispatches on this CU: on the thread that
  ///   stepped this CU, a dispatch pool worker when dispatch_threads > 1, once
  ///   the command processor has handled the fault.
  /// - Any other dispatch abort by the command processor, for a queue fault, a
  ///   fault in another CU, or a queue being closed: under its queue lock, on its
  ///   engine thread, on the thread that stepped the failing CU, or on the thread
  ///   that closes the queue, which need not be an engine thread.
  /// Do not call back into the command processor. Off this CU's engine thread,
  /// hand the notice over to that thread rather than scheduling events directly.
  /// A workgroup restored from a checkpoint is withdrawn or completed without
  /// having been placed.
  virtual void workgroup_withdrawn(uint32_t /*dispatch_id*/, uint32_t /*workgroup_id*/) {}

  /// @brief Called when a placed workgroup has finished on this CU.
  /// @details The workgroup's last wave has ended, every wave of it is HALTED
  /// and has released its slot and registers. Called on the thread that ended
  /// the last wave, after that thread releases the wave-state lock and before
  /// the command processor learns of the completion. Another thread that takes
  /// the lock meanwhile, e.g. to reconfigure an unrelated queue, leaves the
  /// notice to it. The thread that ends the wave is the one stepping this CU,
  /// its engine thread or a dispatch pool worker when dispatch_threads > 1,
  /// except for deferred writeback: a wave in ENDING that waits for a deferred
  /// memory response ends when that response releases its last counter, on the
  /// thread that delivers it. A cluster LDS multicast backend that returns
  /// Deferred (set_cluster_lds_multicast_engine()) can deliver its responses on
  /// any thread. A model that schedules events from this hook hands them to this
  /// CU's partition when called on another thread, e.g. with
  /// simdojo::SimulationEngine::schedule_event_async().
  /// A workgroup freed without finishing, by cluster rollback or by an aborted
  /// dispatch, gets workgroup_withdrawn() instead, as does one whose queue faults
  /// in the same step: the fault is handled first.
  virtual void workgroup_completed(uint32_t /*dispatch_id*/, uint32_t /*workgroup_id*/) {}

  /// @brief Advance every RUNNING wavefront by one instruction, then report
  /// residency.
  /// @details Issues one instruction to each wavefront currently in the RUNNING
  /// state (waves stalled on WAITCNT/BARRIER, or halted, issue nothing this tick).
  /// @retval true At least one wavefront is still resident (active), regardless of
  ///         whether any instruction issued this call — so a fully WAITCNT/BARRIER-
  ///         stalled CU still returns true.
  /// @retval false No wavefronts remain resident (the CU is idle).
  bool step() override;

  /// @brief Run one cycle for a clocked driver that chooses which waves issue.
  /// @details Does what step() does each cycle -- retries pipeline work,
  /// applies WAITCNT, barrier, and ending transitions, and counts down every
  /// running wave's S_SLEEP -- but issues an instruction only from the waves in
  /// @p selected_slots, in slot order. A selected wave that is not RUNNING, is
  /// debug-paused, or spends this cycle sleeping does not issue. Nor does one
  /// whose instruction fetch must be retried, or whose vector instruction VSKIP
  /// skips. A driver with nothing to issue still runs the cycle so waiting waves
  /// can wake. Call on this CU's engine thread. Completions reach the CP once
  /// the cycle releases the wave-state lock.
  ///
  /// The driver must own this CU's execution: neither the CU's serial tick nor
  /// the command processor's dispatch pool may issue for it while the driver
  /// calls this. To take ownership, call set_pool_driven(true), which retires
  /// the serial tick and routes the CU's wakeups to its pool-ready callback,
  /// then replace that callback with set_on_pool_ready(). Do both after
  /// CommandProcessor::add_compute_unit(), which sets both itself. This holds
  /// only while the command processor keeps one dispatch thread: with more, its
  /// dispatch pool can run run_quantum() on pool-driven CUs, and changing the
  /// count with set_dispatch_threads() rewrites every CU's pool-driven mode.
  /// Debug builds assert both conditions; the replaced callback and the
  /// deferred cycle below remain the driver's responsibility.
  ///
  /// Dispatch invokes the pool-ready callback synchronously, before the command
  /// processor has finished initializing the wave, so the callback must only
  /// schedule a later cycle and return. Calling this from it can execute a wave
  /// whose EXEC, identity and initial registers are not yet set.
  /// @param selected_slots Bit i selects the wave in slot i.
  /// @returns The selected slots whose wave issued an instruction.
  uint64_t run_issue_cycle(uint64_t selected_slots);

  /// @brief Whether run_issue_cycle(0) would change nothing but the CU's
  /// cycle count and its sleeping waves' remaining sleep.
  /// @details So a clocked driver whose own state is idle may skip such
  /// cycles with skip_idle_issue_cycles() instead of running them. It holds
  /// when the CU's memory pipelines retain no work, no wave waits on GWS or
  /// has GWS progress to publish, wave statistics are off, and no wave would
  /// change state at the cycle's start:
  ///
  /// @code
  ///   WAITCNT, wait satisfied           -> RUNNING          (not idle)
  ///   ENDING, no counter outstanding    -> halt             (not idle)
  ///   BARRIER, whole workgroup there    -> released         (not idle)
  ///   EXPORT_WAIT, PARAM_WAIT           -> polled           (not idle)
  ///   MEMORY_TRAP                       -> trap delivered   (not idle)
  ///   GWS_WAIT                          -> polled           (not idle)
  ///   RUNNING, sleeping, single-step    -> sleep cancelled  (not idle)
  ///   RDNA3.5 FATAL_HALT set, not held  -> debug-halted     (not idle)
  ///   anything else                     -> unchanged        (idle)
  /// @endcode
  ///
  /// A wave waiting on a named or cluster barrier counts as idle: only another
  /// wave's issue or the CP releases it. Nothing that only issuing changes can
  /// change the result, so it keeps holding through the cycles a driver skips
  /// until an event from outside the CU or the driver's own issue does. Such
  /// events are a dispatch, a queue update, a debugger request, a memory
  /// response or wait-counter decrement that makes a WAITCNT wave runnable, and
  /// the CP releasing a cluster barrier.
  bool issue_cycle_idle() const;

  /// @brief Advance the CU as @p cycles calls of run_issue_cycle(0) would,
  /// while issue_cycle_idle() holds.
  /// @details Counts the cycles and burns each running wave's sleep over the
  /// cycles it would have slept in, as those calls would; nothing else changes.
  void skip_idle_issue_cycles(uint64_t cycles);

  /// @brief The wait counters charged by the instruction run_issue_cycle()
  /// last issued from slot @p slot.
  /// @details What every issued instruction counts, so a clocked driver
  /// passes exactly these to WavefrontSlot::issued_memory(), never
  /// InstructionTiming::counters, and an empty record means nothing went
  /// outstanding:
  /// - A memory op's pipeline charges its counters once it has routed the
  ///   access, as its route issues them. For FLAT this can be fewer than
  ///   InstructionTiming::counters reserves: none for an empty-EXEC FLAT on
  ///   CDNA1-4.
  /// - A tensor transfer reports the TENSORCNT it counts outside the pipeline.
  /// - Any other instruction that counts, such as s_sendmsg_rtn_b32 or
  ///   ds_bpermute_b32, completes as it executes and reports
  ///   InstructionTiming::issue_counters(), all that was reserved for it.
  ///   The exception is RDNA4 s_barrier_signal_isfirst in a single-wave
  ///   workgroup, a no-op that charges nothing.
  /// - An access that faults, is cancelled rather than retried, or whose
  ///   writeback is rejected charges nothing, as does an instruction that did
  ///   not issue.
  ///
  /// Only run_issue_cycle() records charges, so functional execution leaves
  /// this empty.
  MemoryPipeline::WaitCounterTokens issue_charges(uint32_t slot) const;

  /// @brief An instruction the CU issued: where it fetched it, and its encoding.
  struct IssuedInstruction {
    uint64_t pc = 0;
    /// The words the CU's fetch read and decoded, through its instruction
    /// cache; empty when the issue stopped before decoding.
    std::span<const uint32_t> encoding;
  };
  /// @brief The instruction run_issue_cycle() last issued from slot @p slot.
  /// @details A clocked driver decodes ahead of the CU to time what it
  /// issues, but the CU fetches its own copy, which differs once code changes
  /// under the driver's decoded copy or under a stale instruction cache line.
  /// This is the copy that executed. Its encoding refers to the wave's record,
  /// valid until run_issue_cycle() next selects the slot.
  IssuedInstruction issued_instruction(uint32_t slot) const;

  /// @brief Bytes the CU's instruction fetch reads for an instruction whose
  /// first word is @p first_word.
  /// @details The fetch window, InstructionCache::kFetchBytes, and a fifth word
  /// only for an RDNA1/2 MIMG with three NSA address words. A clocked driver
  /// fetching ahead reads no more than this, so it cannot fault on bytes the
  /// CU would not fetch.
  static uint32_t instruction_fetch_bytes(rocjitsu::IsaFamily arch, uint32_t first_word);

  /// @brief Receives each memory access the CU routes to a memory pipeline.
  /// @details A clocked driver times a memory access by what it touches: the
  /// lanes' addresses, the access size, and the pipeline it goes to. The CU
  /// performs the access as it routes it, inside run_issue_cycle(), and the
  /// state that describes the access is gone once that returns. The CU calls
  /// memory_routed() with the same MemoryAccessObservation plugins receive
  /// through onAmdgpuMemoryAccessRouted(): after the FLAT shared-aperture
  /// rewrite, with the addresses and the route the memory pipeline is about to
  /// use, and before the pipeline takes the instruction.
  ///
  /// @code
  ///   run_issue_cycle() --> route_memory_inst()
  ///                           |  FLAT aperture rewrite
  ///                           +--> plugins' routed issue and traffic hooks
  ///                           +--> memory_routed(access, inst, wf)
  ///                           v
  ///   SCALAR_MEM / LOCAL_MEM / GLOBAL_MEM pipeline (performs the access)
  /// @endcode
  ///
  /// Only accesses that reach one of those three pipelines are passed: never
  /// one whose route is MemoryRoute::UNKNOWN, nor one a plugin failed. The
  /// listener is not told when a pipeline later cancels an access it took.
  class RoutedMemoryListener {
  public:
    virtual ~RoutedMemoryListener() = default;

    /// @param access The access as the memory system is about to see it. Its
    /// spans refer to CU state valid only for the duration of the call.
    /// @param inst The routed instruction.
    /// @param wf The issuing wave.
    virtual void memory_routed(const MemoryAccessObservation &access, const Instruction &inst,
                               const Wavefront &wf) = 0;
  };
  /// @brief Set the listener of routed memory accesses; null for none.
  /// @details Set it before the CU runs; the CU does not synchronize the
  /// change with its execution. The CU calls the listener on the thread that
  /// runs it, as the instruction issues.
  void set_routed_memory_listener(RoutedMemoryListener *listener) {
    routed_memory_listener_ = listener;
  }

  /// @brief Free a halted wavefront's register allocations and reset its slot.
  /// @details Called from Wavefront::halt() at s_endpgm so a terminated wave
  /// releases its SGPR/VGPR blocks immediately, exactly as hardware reclaims
  /// resources at wave termination. LDS is per-workgroup and reclaimed separately
  /// via maybe_reset_lds_alloc() once the whole workgroup completes.
  void free_wavefront_resources(Wavefront &wf);

  /// @brief Reset the per-WG LDS bump allocator once the CU has fully drained.
  /// @details No-op while any wavefront is resident or a cluster pin is held (peer
  /// cluster workgroups may still multicast into LDS after the source wave halts).
  void maybe_reset_lds_alloc();

  /// @brief Check whether this CU can accept an entire workgroup.
  ///
  /// @details Queries the number of free wavefront slots and register file
  /// blocks without modifying any state. The command processor calls this
  /// before dispatching to guarantee all-or-nothing workgroup placement.
  /// @param num_wfs Number of wavefronts in the workgroup.
  /// @param lds_bytes LDS bytes required by the workgroup.
  /// @param scratch_wave_limit_per_se Exclusive upper bound on physical scratch
  ///                                  scoreboard IDs eligible for this dispatch.
  /// @param vgprs_per_wf VGPRs each wavefront allocates. With a per-SIMD VGPR
  ///                     file (simd_vgpr_capacity()) the wavefronts must also
  ///                     fit their SIMDs' files, placed as dispatch_wfs() would
  ///                     place them one after another; 0 skips that check.
  /// @param pending_shader_engine_scratch_waves Wavefronts of the dispatch
  ///        that the caller has planned on other CUs of this CU's shader
  ///        engine but not yet dispatched. With shader-engine scratch IDs they
  ///        will take free IDs first, so they count against the engine's free
  ///        IDs; with fixed IDs they are ignored.
  /// @returns true if the CU has enough free slots, registers, and LDS, and,
  ///          with shader-engine scratch IDs, its shader engine enough free
  ///          scratch IDs below @p scratch_wave_limit_per_se for
  ///          @p num_wfs and @p pending_shader_engine_scratch_waves together.
  /// @note With shader-engine scratch IDs, callers must hold no CU's
  ///       wave-state lock (see shader_engine_scratch_ids()).
  bool can_accept_workgroup(uint32_t num_wfs, uint32_t lds_bytes = 0,
                            uint32_t scratch_wave_limit_per_se = UINT32_MAX,
                            uint32_t vgprs_per_wf = 0,
                            uint32_t pending_shader_engine_scratch_waves = 0) const;

  /// @brief Execute up to kFunctionalQuantum instructions, then yield.
  virtual bool execute_quantum() = 0;

  /// @brief End the current functional-mode quantum after this instruction.
  ///
  /// Used by wait-like instructions such as s_sleep so other simulated
  /// components can publish the state on which the wavefront is polling.
  void request_functional_yield() { functional_yield_requested_ = true; }

  uint32_t functional_quantum() const {
    return config_.functional_quantum == 0 ? UINT32_MAX : config_.functional_quantum;
  }

  /// @brief Restore the raw configured functional quantum (0 = unbounded).
  void set_functional_quantum(uint32_t quantum) { config_.functional_quantum = quantum; }
  /// @brief Set unpaused steps without process instruction progress; zero disables the budget.
  void set_gws_wait_limit(uint32_t limit) { config_.gws_wait_limit = limit; }

  /// @brief Restore wait policies before populating checkpoint wavefront slots.
  void restore_wait_diagnostics(MemoryWaitDiagnostics memory, MemoryWaitDiagnostics xcnt) {
    assert(!has_active_wfs());
    config_.memory_wait_diagnostics = memory;
    config_.xcnt_diagnostics = xcnt;
  }

  /// @brief Restore arithmetic configuration before resuming checkpoint execution.
  void restore_arithmetic_policy(ArithmeticPolicy policy) {
    assert(!has_active_wfs());
    config_.arithmetic = policy;
    arithmetic_ = ArithmeticExecution(policy, host_cpu_flags());
  }

  /// @brief Select whether the CP continuation event owns functional execution.
  void set_pool_driven(bool value) { pool_driven_ = value; }
  bool pool_driven() const { return pool_driven_; }

  /// @brief Execute up to one functional quantum of step() iterations on this CU.
  /// @returns Whether wavefronts ran and whether one requested an event-loop yield.
  FunctionalQuantumResult run_quantum() {
    InstructionFetchScope fetch_scope(*this);
    const bool debugging = debug_active();
    if (!debugging) {
      fetch_scope.borrow_worker_cache();
    }
    // Publish progress once per process per quantum, outside the instruction hot path.
    class ProgressBatch {
    public:
      explicit ProgressBatch(ComputeUnitCore &cu)
          : cu_(cu), nested_(std::exchange(cu.gws_progress_batch_active_, true)) {}
      ProgressBatch(const ProgressBatch &) = delete;
      ProgressBatch &operator=(const ProgressBatch &) = delete;
      ~ProgressBatch() {
        cu_.gws_progress_batch_active_ = nested_;
        if (!nested_) {
          cu_.publish_gws_instruction_progress();
        }
      }

    private:
      ComputeUnitCore &cu_;
      bool nested_;
    } progress_batch{*this};
    // A request left by direct step() execution must not shorten this quantum.
    functional_yield_requested_ = false;
    gws_wait_yield_requested_ = false;
    FunctionalQuantumResult result;
    const uint32_t quantum = debugging ? kDebugFunctionalQuantum : functional_quantum();
    for (uint32_t i = 0; i < quantum; ++i) {
      if (!has_active_wfs()) {
        break;
      }
      result.ran = true;
      if (!step()) {
        break;
      }
      ++result.iterations;
      if (std::exchange(functional_yield_requested_, false)) {
        result.yielded = true;
        if (gws_wait_yield_requested_) {
          result.retry_delay = std::min(quantum, kFunctionalQuantum);
        }
        break;
      }
    }
    return result;
  }

  /// @brief Schedule the tick event if the CU is not already executing.
  /// Called from dispatch_wf(), the cpl_ port handler, and single-threaded VM
  /// initialization after engine creation but before simulation workers start.
  virtual void schedule_work() = 0;

  /// @brief Schedule the serial CU driver at an absolute simulation tick.
  virtual void schedule_work_at(simdojo::Tick tick) = 0;

  /// @brief Retire the serial CU driver and return its next due tick.
  /// @returns kMaxTick when no serial driver was scheduled.
  virtual simdojo::Tick suspend_scheduled_work() = 0;

  /// @brief Thread-safe scheduling for debugger resume from an ioctl thread.
  virtual void schedule_work_async() = 0;

  /// @brief Check whether this CU has no runnable wavefronts.
  /// @retval true No wavefront can currently execute.
  /// @retval false At least one wavefront can execute.
  virtual bool is_idle() const { return !has_runnable_wfs(); }

  /// @brief Register a callback invoked when this CU becomes idle.
  ///
  /// @details Called after all dispatched wavefronts complete execution.
  /// The command processor uses this to detect when all CUs are done.
  /// @param cb Callback to invoke when idle.
  void set_on_idle(std::function<void()> cb) { on_idle_ = std::move(cb); }

  /// @brief Register the CP wakeup used when a pool-driven CU becomes runnable.
  void set_on_pool_ready(std::function<void()> cb) { on_pool_ready_ = std::move(cb); }

  /// Wake resident waves sleeping in the issuer's workgroup.
  void wake_sleeping_workgroup(const Wavefront &issuer,
                               std::optional<int32_t> named_barrier = std::nullopt);

  /// @brief Register a callback invoked when a barrier releases waves of this CU.
  ///
  /// @details Called once per completed round with the waves of this CU that
  /// the round released from a barrier wait, after they are RUNNING and after
  /// plugins are notified, for workgroup, named and cluster barriers alike.
  /// Members that signalled without waiting are not passed, and a round that
  /// releases no wave of this CU does not call it. Workgroup and named
  /// barriers call it during this CU's execution, under its wave-state lock; a
  /// cluster barrier calls it on the command processor's thread, once for each
  /// CU of the cluster that released waves, with the released waves of all the
  /// cluster's workgroups on that CU. It must not block or call into other
  /// CUs. A timing model can use it to time the released waves' next issue;
  /// functional execution installs none.
  ///
  /// @code
  ///   last member signals --> waiting members RUNNING --> plugins --> cb(released)
  /// @endcode
  /// @param cb Callback, or empty for none. Set it before the CU runs.
  void set_on_barrier_resolved(std::function<void(std::span<Wavefront *>)> cb) {
    on_barrier_resolved_ = std::move(cb);
  }

  struct TrapHandlerConfig {
    uint64_t tba = 0;
    uint64_t tma = 0;
    bool debug_enabled = false;
    // KFD may provide a runtime trap route without a guest trap shader.
    bool runtime_traps = false;
    // The queue's TRAP_EN. KFD clears it on GC 11.0.x until a debugger activates traps.
    bool queue_trap_en = true;
    /// STATUS.TRAP_EN, which also gates ALU exception delivery.
    bool enabled() const { return queue_trap_en && (tba != 0 || runtime_traps); }
  };

  // KFD's built-in controls look up the wave's process. Other frontends
  // may bind state directly, including for a wave with no process identity.
  enum class WaveHandlerOwner { External, KfdProcess };

  /// @brief Resolve the KFD trap handler for a wave's process and GPU.
  using TrapHandlerResolver = std::function<std::optional<TrapHandlerConfig>(const Wavefront &wf)>;
  void set_trap_handler_resolver(TrapHandlerResolver cb,
                                 WaveHandlerOwner owner = WaveHandlerOwner::External) {
    external_trap_resolver_ = cb && owner == WaveHandlerOwner::External;
    trap_handler_resolver_ = std::move(cb);
  }

  using TrapAddressUpdater = std::function<bool(const Wavefront &, bool, uint64_t, uint64_t)>;
  void set_trap_address_updater(TrapAddressUpdater update,
                                WaveHandlerOwner owner = WaveHandlerOwner::External) {
    external_trap_updater_ = update && owner == WaveHandlerOwner::External;
    trap_address_updater_ = std::move(update);
  }

  /// Bind a functional graphics export destination. Completion is synchronous.
  using ShaderExportHandler = std::function<void(const Wavefront &, const ShaderExport &)>;
  void set_shader_export_handler(ShaderExportHandler handler) {
    shader_export_handler_ = std::move(handler);
  }
  /// Query the trap addresses and handler policy for this wave.
  [[nodiscard]] std::optional<TrapHandlerConfig> trap_handler_config(const Wavefront &wf) const {
    return trap_handler_resolver_ ? trap_handler_resolver_(wf) : std::nullopt;
  }

  const std::array<uint32_t, 16> &performance_levels() const { return shader_perf_levels_; }

  using DoorbellResolver = std::function<std::optional<uint32_t>(const Wavefront &)>;
  void set_doorbell_resolver(DoorbellResolver resolver) {
    doorbell_resolver_ = std::move(resolver);
  }

  /// @brief Deliver a scalar message with its issuing wave and live M0/EXEC payload.
  using SendmsgHandler = std::function<bool(Wavefront &wf, uint32_t message)>;
  void set_sendmsg_handler(SendmsgHandler cb, WaveHandlerOwner owner = WaveHandlerOwner::External) {
    external_sendmsg_handler_ = cb && owner == WaveHandlerOwner::External;
    sendmsg_handler_ = std::move(cb);
  }
  /// Deliver a scalar message with its issuing wave and live M0/EXEC payload.
  bool handle_sendmsg(Wavefront &wf, uint32_t message) {
    return sendmsg_handler_ && sendmsg_handler_(wf, message);
  }

  using ShaderTraceHandler = std::function<void(const Wavefront &, uint32_t)>;
  void set_shader_trace_handler(ShaderTraceHandler handler) {
    shader_trace_handler_ = std::move(handler);
  }
  uint32_t shader_perf_level(uint32_t id) const { return shader_perf_levels_.at(id); }

  using QueueExceptionHandler = std::function<bool(
      uint32_t queue_id, uint32_t process_id, uint64_t status, bool retain_failure_for_debugger,
      QueueExceptionDeliveryPolicy delivery_policy)>;
  void set_queue_exception_handler(QueueExceptionHandler cb) {
    queue_exception_handler_ = std::move(cb);
  }

  /// @brief Notify KFD after configured TBA code returns with STATUS.HALT.
  using TrapCompletionHandler = std::function<void(Wavefront &wf)>;
  void set_trap_completion_handler(TrapCompletionHandler cb) {
    trap_completion_handler_ = std::move(cb);
  }
  void notify_trap_complete(Wavefront &wf) {
    if (trap_completion_handler_) {
      trap_completion_handler_(wf);
    }
  }

  /// @brief Callback after a single-stepped wave executes one instruction.
  using SingleStepHandler = std::function<bool(Wavefront &wf)>;

  void set_single_step_handler(SingleStepHandler cb) { single_step_handler_ = std::move(cb); }

  /// @returns True if the frontend claimed the stop. A claim may still be rolled
  /// back once the wave-state lock drops; see @ref PendingDebugStop.
  using WatchpointHandler = std::function<bool(Wavefront &wf, uint64_t address, uint32_t bytes,
                                               bool is_write, bool is_atomic)>;

  void set_watchpoint_handler(WatchpointHandler cb) { watchpoint_handler_ = std::move(cb); }

  using IllegalInstHandler = std::function<bool(Wavefront &wf)>;
  void set_illegal_inst_handler(IllegalInstHandler cb) { illegal_inst_handler_ = std::move(cb); }

  /// @brief Notify a frontend of a non-architectural execution failure.
  /// @returns True if the frontend owns queue-error delivery.
  /// @details Delivery must not retain the wave, which is cancelled before
  /// deferred notification. The engine retains its nonzero exit status
  /// regardless of notification ownership.
  using ExecutionFailureHandler = std::function<bool(Wavefront &wf)>;
  void set_execution_failure_handler(ExecutionFailureHandler cb) {
    execution_failure_handler_ = std::move(cb);
  }

  /// @brief Deliver a completed aperture violation when no trap shader is available.
  using ApertureViolationHandler = std::function<bool(Wavefront &)>;
  void set_aperture_violation_handler(ApertureViolationHandler callback) {
    aperture_violation_handler_ = std::move(callback);
  }

  /// @brief Offer an architectural memory fault to its runtime or debugger owner.
  /// @details Fetch and debugger probes supply the access address and direction.
  /// Deferred data and tensor-DMA faults supply zero/false when lane metadata is
  /// unavailable. The issue PC identifies the faulting instruction in all cases;
  /// data-fault callbacks see the advanced resume PC and may rewind it for XNACK.
  /// @returns True if the frontend owns the fault and retains the wave.
  using MemoryViolationHandler =
      std::function<bool(Wavefront &wf, uint64_t address, bool is_write, uint64_t issue_pc)>;
  void set_memory_violation_handler(MemoryViolationHandler cb) {
    memory_violation_handler_ = std::move(cb);
  }
  /// Offer a committed ALU exception to the debugger or runtime. A declined
  /// event enters the guest TBA when guest_handler is true.
  /// @returns True if the frontend claimed the stop; it may still be rolled back
  /// after the wave-state lock drops, see @ref PendingDebugStop.
  using AluExceptionHandler = std::function<bool(Wavefront &wf, bool guest_handler)>;
  void set_alu_exception_handler(AluExceptionHandler cb) { alu_exception_handler_ = std::move(cb); }

  /// @brief Publishes debugger stops queued by @ref defer_debug_stop.
  struct DebugStopHandler {
    /// Serialize the stop and wake the debugger, with no wave-state lock held.
    /// Returns true if a debugger now owns the stop, after settling it on @p cu
    /// (see @ref settle_accepted_debug_stop); sets the flag to whether the
    /// queue was serialized, for a later runtime-delivery failure.
    std::function<bool(ComputeUnitCore &cu, const PendingDebugStop &,
                       bool &runtime_failure_debuggable)>
        publish;
    /// Undo a stop no debugger accepted, under the wave-state lock. @p wave is
    /// null if the slot no longer holds the wave that claimed the stop.
    std::function<void(Wavefront *wave, const PendingDebugStop &, bool runtime_failure_debuggable)>
        reject;
  };
  /// Bind before execution. The handler must outlive the CU.
  void set_debug_stop_handler(const DebugStopHandler *handler) { debug_stop_handler_ = handler; }
  /// @brief Queue a stop claimed under the wave-state lock for publication after it drops.
  /// @warning Call only from a frontend callback running under a WaveStateGuard.
  void defer_debug_stop(const PendingDebugStop &stop) {
    std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
    assert(wave_state_depth_ != 0 && "a debug stop must be claimed under a WaveStateGuard");
    stop.wave->begin_debug_stop_publication();
    pending_debug_stops_.push_back(stop);
  }
  /// @brief Drop the pending-publication count of a stop a debugger accepted.
  /// @details The frontend calls this before it lets a detach run, so a detach
  /// that follows acceptance releases the wave as it releases any other stop.
  void settle_accepted_debug_stop(const PendingDebugStop &stop) {
    std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
    if (stop.claimed_by_same_dispatch()) {
      stop.wave->end_debug_stop_publication();
      // The debugger owns this memory violation now, and the VM fault with it;
      // a later stop of the wave must not hand that fault to the runtime.
      if (stop.kind == PendingDebugStop::Kind::MemoryViolation) {
        stop.wave->set_memory_violation_claimed(false);
      }
    }
  }

  /// @brief Run @p fn under the wave-state lock without delivering notifications.
  /// @details For callers that hold a lock a delivery must not wait behind, such
  /// as a queue's CWSR publication lock: delivering a runtime exception can wait
  /// for ROCr's acknowledgement. Notifications other threads queued stay with
  /// them; each producer's own outermost guard delivers what it queued. @p fn
  /// must not queue notifications or claim debugger stops: nothing would
  /// deliver them until some later guard drops.
  template <typename F> decltype(auto) with_wave_state_locked_unflushed(F &&fn) {
    std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
#ifndef NDEBUG
    const UnflushedLockCheck check(*this);
#endif
    return std::forward<F>(fn)();
  }

  /// @brief Notify a clocked driver when a dispatch reserves a wave slot.
  /// @details Install before execution. Called on the dispatching engine thread,
  /// under the CU wave-state lock, before the CU schedules work. The wave's slot,
  /// PC, wave size, register allocation and dispatch generation are set. Its
  /// dispatch and process identity, EXEC, MODE, address space and initial
  /// registers are not: the command processor and checkpoint restore apply them
  /// after this returns.
  ///
  /// A reservation is not a launch. A command-processor dispatch that fails
  /// after this call frees the slot without halting the wave, and a wave in
  /// ENDING can retire in a cycle that selects nothing. Track occupancy from
  /// each slot's state and dispatch generation after dispatch and after every
  /// cycle, not from this callback, halts or issued bits. The handler must not
  /// take locks or dispatch.
  using WaveReservationHandler = std::function<void(Wavefront &wf)>;
  void set_wave_reservation_handler(WaveReservationHandler cb) {
    wave_reservation_handler_ = std::move(cb);
  }

  /// @brief Mark a debug session as attached to or detached from this CU.
  /// @details Every transition publishes an I$ invalidation. A debugger writes
  /// breakpoints straight into code memory with none of the maintenance that
  /// invalidates the I$, and it can do so without any wave on this CU issuing
  /// during the session -- attach, plant a breakpoint on a stopped wave, detach.
  /// The invalidation is only published here, not applied: this runs on the
  /// ioctl thread, and the I$ is lock-free precisely because the CU's own thread
  /// is its sole accessor. That thread consumes it at its next fetch.
  void set_debug_active(bool active) {
    if (debug_active_.exchange(active, std::memory_order_relaxed) != active) {
      inst_cache_debug_epoch_.fetch_add(1, std::memory_order_release);
    }
  }
  bool debug_active() const { return debug_active_.load(std::memory_order_relaxed); }

  /// One workgroup whose last wave retired on this CU.
  struct RetiredWorkgroup {
    uint32_t dispatch_id;
    uint32_t workgroup_id;
  };
  using RetirementHandler = std::function<void(std::span<const RetiredWorkgroup>)>;
  /// Bind before execution. Retirement is delivered after releasing the wave-state lock.
  void set_retirement_handler(RetirementHandler handler) { retire_ = std::move(handler); }
  /// The queue scheduler either drives CUs from a worker pool or retries on this event.
  void set_dispatch_driver(bool workers, simdojo::Event &retry) {
    dispatch_worker_owned_ = workers;
    capacity_event_ = workers ? nullptr : &retry;
    set_pool_driven(workers);
  }

  struct QueueFaultSink {
    std::function<void(uint32_t, uint32_t, std::string)> execution_failure;
    std::function<void(uint32_t, uint32_t, uint64_t, std::optional<VmAccessOutcome>)>
        dispatch_failure;
    std::function<bool(uint32_t, uint32_t, uint64_t, bool)> deliver_exception;
  };
  /// The waves of a completed round.
  struct BarrierCompletion {
    /// Every member the round notified.
    std::vector<Wavefront *> members;
    /// The members whose completion bit the round set, so their next wait is
    /// for this round. A member whose bit was still set by an earlier round
    /// keeps that round (CDNA5 ISA 5.6.1).
    std::vector<Wavefront *> armed;
    /// The members released from a pending s_barrier_wait.
    std::vector<Wavefront *> woken;
  };
  /// The round `generation` of the barrier with `completion_bit`.
  static BarrierRound barrier_round(uint8_t completion_bit, uint32_t named_barrier_id,
                                    uint64_t generation);
  /// Set the completion bit of every member of the workgroup's barrier and
  /// release the members waiting on it. Plugins are not notified.
  BarrierCompletion complete_barrier(uint32_t dispatch_id, uint32_t wg_id, uint8_t completion_bit,
                                     uint64_t generation, uint32_t named_barrier_id = 0);
  /// Report a completed round: onAmdgpuBarrierResolved() for its members and
  /// onAmdgpuBarrierRoundCompleted() for its armed members under one plugin
  /// lock, then onAmdgpuBarrierWaitPassed() for each woken member.
  static void notify_barrier_complete(ExecutionPluginGroup &plugins, BarrierCompletion &completion,
                                      const BarrierRound &round);
  /// Pass the waves a round released, its BarrierCompletion::woken, to the
  /// set_on_barrier_resolved() callback, if one is set and any was released.
  void notify_barrier_released(std::span<Wavefront *> woken) const;

  struct ClusterOperations {
    std::function<bool(Wavefront &, int32_t)> signal;
    std::function<uint32_t(const Wavefront &, int32_t, uint32_t)> state;
    std::function<bool(const Wavefront &, int32_t)> valid;
    std::function<std::vector<ClusterLdsTarget>(uint32_t, uint32_t, uint32_t)> lds_targets;
  };
  void set_queue_fault_sink(const QueueFaultSink *sink) { queue_fault_sink_ = sink; }
  void set_cluster_operations(const ClusterOperations *cluster) { cluster_ = cluster; }
  const ClusterOperations *cluster_operations() const { return cluster_; }
  /// @brief What a CU needs from its driver to share its shader engine's
  /// scratch IDs (shares_shader_engine_scratch_ids()).
  struct ShaderEngineScratchOperations {
    /// Every CU the driver dispatches to. Those whose shader_engine_id()
    /// matches this CU's form its shader engine.
    std::function<const std::vector<ComputeUnitCore *> &()> compute_units;
    /// Exclusive bound on a shader engine's scratch scoreboard IDs: the
    /// extent of the CUs' fixed ID ranges (set_scratch_slots_per_cu()).
    std::function<uint32_t()> waves_per_se;
  };
  /// @brief Set the operations through which this CU finds the CUs that share
  /// its shader engine's scratch IDs.
  /// @details CommandProcessor::add_compute_unit() sets them; a CU without
  /// them keeps its fixed scratch IDs (takes_shader_engine_scratch_ids()).
  void set_shader_engine_scratch_operations(const ShaderEngineScratchOperations *operations) {
    shader_engine_scratch_ = operations;
  }
  void set_xcc_id(std::optional<uint32_t> id) { physical_xcc_id_ = id; }

  /// @brief Set the device VM service shared by legacy and PCI/VFIO queues.
  void set_gpu_vm(GpuVm *gpu_vm) {
    inst_cache_.invalidate_all();
    gpu_vm_ = gpu_vm;
    l1_vector_.set_gpu_vm(gpu_vm);
    l1_scalar_.set_gpu_vm(gpu_vm);
  }

  /// @brief Return the device VM service used by translated wavefront accesses.
  GpuVm *gpu_vm() { return gpu_vm_; }
  const GpuVm *gpu_vm() const { return gpu_vm_; }

  /// @brief Gate scalar, vector, and global atomic cache ingress for this CU.
  void set_memory_ingress_handler(MemoryPipeline::IngressHandler handler,
                                  GlobalMemPipeline::LocalRangeHandler local_range = {}) {
    global_mem_pipeline_.set_local_range_handler(std::move(local_range));
    scalar_mem_pipeline_.set_ingress_handler(handler);
    global_mem_pipeline_.set_ingress_handler(std::move(handler));
  }

  /// @brief Install cache-only peer read probes and validated fills.
  void set_peer_cache_read_handlers(MemoryPipeline::PeerCacheReadHandler scalar,
                                    MemoryPipeline::PeerCacheReadHandler vector) {
    scalar_mem_pipeline_.set_peer_cache_read_handler(std::move(scalar));
    global_mem_pipeline_.set_peer_cache_read_handler(std::move(vector));
  }

  /// @brief Install KFD's prepared cache boundary for local vector atomics.
  void
  set_prepared_atomic_boundary_handler(GlobalMemPipeline::PreparedAtomicBoundaryHandler handler) {
    global_mem_pipeline_.set_prepared_atomic_boundary_handler(std::move(handler));
  }

  /// @brief Override the cluster LDS multicast backend.
  ///
  /// @details Passing nullptr restores the immediate functional backend. Timed
  /// models can install a shared fabric object here without changing the ISA
  /// execution path that produces multicast transactions.
  void set_cluster_lds_multicast_engine(ClusterLdsMulticastEngine *engine) {
    cluster_lds_multicast_engine_ = engine ? engine : &default_cluster_lds_multicast_engine_;
  }

  /// @brief Return the active cluster LDS multicast backend.
  ClusterLdsMulticastEngine &cluster_lds_multicast_engine() {
    return *cluster_lds_multicast_engine_;
  }

  /// @brief Whether a drained-topology operation may replace this CU's GWS store.
  bool can_set_gws_device(const std::shared_ptr<GwsDevice> &device) const {
    const auto *replacement = device ? device.get() : &default_gws_device_;
    return replacement == gws_device_ || (!has_active_wfs() && active_wgs_.empty());
  }

  /// @brief Replace the GWS store while this CU is drained.
  /// @details The caller serializes topology changes. Shared ownership pins the
  /// store through CU teardown. A null pointer restores the private default.
  /// Resource counters and credits cannot migrate with active waves/workgroups.
  /// @returns True if accepted, including an unchanged store; false if active.
  bool set_gws_device(std::shared_ptr<GwsDevice> device) {
    GwsDevice *replacement = device ? device.get() : &default_gws_device_;
    if (replacement == gws_device_) {
      gws_device_owner_ = std::move(device);
      return true;
    }
    if (has_active_wfs() || !active_wgs_.empty()) {
      util::Logger::warn("set_gws_device rejected: CU ", name(),
                         " still hosts active waves or workgroups; drain it before re-pointing");
      return false;
    }
    gws_device_owner_ = std::move(device);
    gws_device_ = replacement;
    return true;
  }

  /// @brief Return the device-global GWS store this CU participates in.
  GwsDevice &gws_device() { return *gws_device_; }

  /// @brief Register a new workgroup with its expected WF count.
  /// @details Called by the DispatchController when assigning a WG to this CU.
  /// Initializes the refcount so release_wf() can detect WG completion.
  void begin_workgroup(uint32_t dispatch_id, uint32_t wg_id, uint32_t wf_count,
                       uint32_t num_named_barriers = 0);

  struct Rdna4CheckpointGroup {
    uint32_t dispatch_id, wg_id, live_members;
    uint8_t workgroup_signals, trap_signals;
    bool multiwave;
  };
  std::vector<Rdna4CheckpointGroup> rdna4_checkpoint_groups() const;
  void restore_rdna4_checkpoint_group(const Rdna4CheckpointGroup &group);

  /// @brief Initialize a named barrier's member count and clear its signals.
  void named_barrier_init(Wavefront &wf, int32_t barrier_id, uint32_t member_count);

  /// @brief Associate a wave with one named barrier.
  void named_barrier_join(Wavefront &wf, int32_t barrier_id);

  /// @brief Signal a split-barrier domain and return whether this was its first signal.
  bool barrier_signal(Wavefront &wf, int32_t barrier_id, uint32_t member_count);

  /// @brief Return the packed architectural state of a split-barrier domain.
  uint32_t barrier_state(const Wavefront &wf, int32_t barrier_id) const;

  /// @brief Execute S_GET_BARRIER_STATE: return barrier_state() and, when it
  /// counts signals of a workgroup or named barrier's round in progress,
  /// report the read to plugins with that round.
  uint32_t read_barrier_state(Wavefront &wf, int32_t barrier_id);

  /// @brief Wait on the completion bit selected by a split-barrier ID.
  void barrier_wait(Wavefront &wf, int32_t barrier_id);

  /// @brief Leave the wave's currently joined named barrier.
  bool named_barrier_leave(Wavefront &wf);

  // GWS hooks called by the generated DS execute bodies. These forward to the
  // device-global GWS store this CU participates in; see GwsDevice (gws_device.h)
  // for the authoritative scheduling policy. Rejection or timeout cancels the
  // dispatch and retains GwsFailure and its static detail on the original wave
  // until its slot is reused. An attached engine also receives a fatal exit request.
  /// @brief Seed a GWS resource's shared barrier/semaphore counter.
  void gws_init(Wavefront &wf, uint32_t rid, uint32_t count);
  /// @brief Arrive at a GWS barrier (may park the wave).
  void gws_barrier_arrive(Wavefront &wf, uint32_t rid, uint32_t count);
  /// @brief Signal (V) a GWS semaphore.
  void gws_sema_v(Wavefront &wf, uint32_t rid);
  /// @brief Wait (P) on a GWS semaphore (may park the wave).
  void gws_sema_p(Wavefront &wf, uint32_t rid);
  /// @brief Bulk-signal (BR) a GWS semaphore by @p count credits.
  void gws_sema_br(Wavefront &wf, uint32_t rid, uint32_t count);
  /// @brief Release every wave parked on a GWS resource.
  void gws_sema_release_all(Wavefront &wf, uint32_t rid);

  /// @brief Called by Wavefront::halt() to decrement the WG refcount.
  /// @details When the refcount reaches zero, all WFs in the WG have halted
  /// and the CP is notified via notify_wg_complete.
  void release_wf(uint32_t dispatch_id, uint32_t wg_id,
                  Wavefront::CpCompletionNotice notice = Wavefront::CpCompletionNotice::Send);

  /// @brief Roll back a committed-but-never-run workgroup on a dispatch error.
  /// @details Used to unwind an already-committed cluster peer when a later peer in
  /// the same clustered dispatch fails. Frees the WG's resident waves and drops its
  /// refcount WITHOUT firing the completion hook or CP notify (the WG never executed),
  /// then reclaims LDS if the CU is now idle and unpinned, and calls
  /// workgroup_withdrawn() once the lock is released. The caller is responsible
  /// for unpinning any CP-side cluster LDS pin. Cancellation callbacks and resource
  /// reclamation hold the CU mutex to exclude execution and runtime snapshots.
  void abort_workgroup(uint32_t dispatch_id, uint32_t wg_id);

  /// @brief Cancel every resident wave and pending completion for one dispatch.
  /// @details Used by the command processor after a terminal dispatch fault.
  /// No normal wave/workgroup completion or plugin-completion callback is fired.
  /// Each placed workgroup freed gets workgroup_withdrawn(), sent once the
  /// outermost wave-state guard on this thread releases the lock.
  void abort_dispatch(uint32_t dispatch_id);

  /// @brief Bind statistics before execution begins with no owned memory instructions.
  void set_statistics(const stats::ScopeHandle &scope);
  /// @brief Settle memory instruction accounting after all producers are quiescent.
  void finish_statistics();

  /// @brief Set the execution plugin group (shared ownership).
  /// @details Replacement refreshes resident waves' hot-hook subscriptions but
  /// does not replay dispatch callbacks or migrate or clear wave-local plugin
  /// state. Stateful plugins must tolerate missing initialization and state
  /// left in a reused slot when attached to an already-resident wave.
  void set_plugin_group(std::shared_ptr<ExecutionPluginGroup> pg) {
    std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
    auto replacement = pg ? std::move(pg) : ExecutionPluginGroup::empty_group();
    if (plugin_group_.get() != replacement.get()) {
      // A resident wave's cached decisions belong to the group that observed
      // its dispatch. A replacement group may have the same plugin count but
      // different per-wave subscriptions, so force it onto the live-query path.
      for (const auto &wf : wfs_) {
        if (!wf) {
          continue;
        }
        wf->hot_hook_subscriptions_valid_ = false;
        wf->hot_hook_observer_count_ = 0;
        wf->hot_hook_observes_register_hazards_ = false;
      }
    }
    plugin_group_ = std::move(replacement);
    observes_before_execute_instruction_ = plugin_group_->observes_before_execute_instruction();
    observes_after_execute_instruction_ = plugin_group_->observes_after_execute_instruction();
    after_execute_instruction_flags_ = plugin_group_->after_execute_instruction_flags();
    observes_async_instruction_issued_ = plugin_group_->observes_async_instruction_issued();
    observes_memory_instruction_routing_ = plugin_group_->observes_memory_instruction_routing();
    observes_vgpr_reads_ = plugin_group_->observes_vgpr_reads();
    observes_vgpr_writes_ = plugin_group_->observes_vgpr_writes();
    observes_sgpr_reads_ = plugin_group_->observes_sgpr_reads();
    observes_scalar_register_writes_ = plugin_group_->observes_scalar_register_writes();
    has_memory_routing_observers_ = plugin_group_->has_memory_routing_observers();
    observes_register_access_ = observes_vgpr_reads_ || observes_vgpr_writes_ ||
                                observes_sgpr_reads_ || observes_scalar_register_writes_;
  }

  /// Whether register notifications have a diagnostic or plugin consumer.
  bool observes_register_access() const { return observes_register_access_; }

  /// @brief Return the execution plugin group.
  ExecutionPluginGroup &plugin_group() { return *plugin_group_; }
  const ExecutionPluginGroup &plugin_group() const { return *plugin_group_; }

  /// @brief Return the number of resident (not-yet-halted) wavefront slots.
  /// @details A wave frees its resources and its slot at s_endpgm, so halted
  /// waves are not counted. Equivalent to the number of active wavefronts.
  /// @returns Count of resident wavefront slots.
  size_t num_wfs() const;

  /// @brief Return the total number of wavefront slots.
  /// @returns Total hardware wavefront slot count.
  uint32_t num_wf_slots() const { return config_.num_wf_slots; }

  /// @brief Limit scratch-backed residency without reducing general wave slots.
  /// @details Scratch scoreboard IDs are compact within each shader engine even
  /// when a CU has more execution contexts than scratch slots.
  void set_scratch_slots_per_cu(uint32_t slots) {
    scratch_slots_per_cu_ = std::clamp(slots, 1u, config_.num_wf_slots);
    scratch_scoreboard_base_ = shader_engine_cu_index_ * scratch_slots_per_cu_;
  }

  /// @returns Scratch-backed wavefront slots available on this CU.
  uint32_t scratch_slots_per_cu() const { return scratch_slots_per_cu_; }

  /// @brief Record this CU's physical location within its XCC.
  /// @param shader_engine_id Zero-based shader-engine index within the XCC.
  /// @param cu_index Zero-based CU index within the shader engine.
  /// @param cus_per_shader_array Width of each shader array in CU order; zero means unknown.
  /// @param shader_engine_cu_count Total CUs in the shader engine; zero means unknown.
  void set_shader_engine_location(uint32_t shader_engine_id, uint32_t cu_index,
                                  uint32_t cus_per_shader_array = 0,
                                  uint32_t shader_engine_cu_count = 0) {
    shader_engine_id_ = shader_engine_id;
    shader_engine_cu_index_ = cu_index;
    scratch_scoreboard_base_ = shader_engine_cu_index_ * scratch_slots_per_cu_;
    cus_per_shader_array_ = cus_per_shader_array;
    shader_engine_cu_count_ = shader_engine_cu_count;
    shader_array_cu_id_ = cus_per_shader_array ? cu_index % cus_per_shader_array : 0;
  }

  /// @brief Return this CU's physical shader-engine index.
  uint32_t shader_engine_id() const { return shader_engine_id_; }

  /// @brief Return the physical XCC rank assigned by the device topology.
  std::optional<uint32_t> xcc_id() const;

  /// @brief Return the shader engine CU count, or zero when unknown.
  uint32_t shader_engine_cu_count() const { return shader_engine_cu_count_; }

  /// @brief Return the shader-array width, or zero when the geometry is unknown.
  uint32_t cus_per_shader_array() const { return cus_per_shader_array_; }

  /// @brief Return this CU's index within its shader array when the width is known.
  uint32_t shader_array_cu_id() const { return shader_array_cu_id_; }

  /// @brief Return the first scratch scoreboard slot owned by this CU.
  uint32_t scratch_scoreboard_base() const { return scratch_scoreboard_base_; }

  /// @brief The shader-engine scratch ID that the live wavefront in @p slot
  /// holds (takes_shader_engine_scratch_ids()), for checkpointing.
  /// @returns std::nullopt for an idle slot or a wavefront with a fixed ID.
  std::optional<uint32_t> shader_engine_scratch_id(uint32_t slot) const;

  /// @brief Whether scratch-limited dispatches give this CU's wavefronts
  /// scratch IDs from its shader engine rather than its fixed range.
  /// @details True only when every reservation in the engine is visible to
  /// the allocator: this CU shares its engine's IDs
  /// (shares_shader_engine_scratch_ids()), it has shader-engine scratch
  /// operations (set_shader_engine_scratch_operations()), and every CU they
  /// list in this CU's shader engine shares them too. Otherwise the CU keeps
  /// its fixed IDs, which no other CU of the engine can take. Scans the
  /// listed CUs, so it costs a pass over them.
  /// @pre The listed CUs and their policies do not change while a wavefront
  ///      holds a shader-engine scratch ID.
  bool takes_shader_engine_scratch_ids() const;

  /// @brief Inspect a slot without allocating an idle wavefront.
  /// @param idx Zero-based wavefront slot index.
  /// @returns The retained wavefront, or nullptr if dispatch has never selected the slot.
  /// @details A failed dispatch can leave a halted object. Null slots may precede
  /// resident waves, so inspect all configured slots rather than stopping at a hole.
  /// @pre Hold the wave-state lock, or inspect a quiescent CU.
  Wavefront *wf(size_t idx) { return wfs_[idx].get(); }

  /// @brief Inspect a slot without allocating an idle wavefront (const).
  /// @param idx Zero-based wavefront slot index.
  /// @returns The retained wavefront, or nullptr if dispatch has never selected the slot.
  /// @details Has the same sparse-slot and failed-dispatch behavior as the mutable overload.
  /// @pre Hold the wave-state lock, or inspect a quiescent CU.
  const Wavefront *wf(size_t idx) const { return wfs_[idx].get(); }

  /// @brief Return the CU configuration.
  /// @returns Const reference to the CU configuration.
  const Config &config() const { return config_; }
  uint64_t host_cpu_flags() const { return arithmetic_.host_cpu_flags(); }
  uint64_t arithmetic_flags() const { return arithmetic_.flags(); }

  /// @brief Limit the host arithmetic backend on a quiescent CU before wave dispatch.
  void limit_arithmetic_cpu_level(uint64_t max_level) { arithmetic_.limit_cpu_level(max_level); }

  /// @brief Lazily acquire and cache the VM helper pool.
  matrix_coexecution::SharedPool &async_pool();

  /// @brief Whether this concrete target has the MODE/VGPR-MSB setreg fixup.
  bool setreg_vgpr_msb_fixup() const { return setreg_vgpr_msb_fixup_; }

  /// @brief Return the shared GPU memory.
  /// @returns Pointer to the GPU memory.
  GpuMemory *memory() const { return memory_; }

  /// @brief Return the L1 Scalar Cache (K$).
  L1ScalarCache &l1_scalar() { return l1_scalar_; }

  /// @brief Return the L1 Vector Cache (V$).
  L1VectorCache &l1_vector() { return l1_vector_; }

  /// @brief Return the per-CU instruction cache (I$).
  InstructionCache &instruction_cache() { return inst_cache_; }

  /// @brief Return the shared L2 cache.
  L2Cache *l2() const { return l2_; }

  /// @brief Return the Local Data Share (LDS).
  Lds &lds() { return lds_; }
  const Lds &lds() const { return lds_; }

  /// @brief Clear LDS contents (zero-fill).
  void clear_lds() { lds_.clear(); }

  /// @brief Allocate a per-WG LDS region and return its base offset.
  uint32_t allocate_lds(uint32_t size_bytes) {
    uint32_t base = next_lds_alloc_;
    const uint64_t aligned = lds_allocation_bytes(arch(), size_bytes);
    assert(base + aligned <= lds_.size_bytes());
    // Reusing a physical LDS region does not initialize its contents. Keep the
    // bytes written by prior workgroups until another instruction overwrites them.
    lds_.materialize_range(base, aligned);
    next_lds_alloc_ += aligned;
    return base;
  }

  /// @brief Reset LDS allocation when no resident waves or pinned clusters remain.
  void reset_lds_alloc() { next_lds_alloc_ = 0; }
  uint32_t reserved_lds_bytes() const { return next_lds_alloc_; }

  // Historical checkpoint reservations can use 256-byte placement on any CU. When the
  // next native boundary exceeds capacity, the valid old windows exhaust the allocator.
  bool restore_lds_cursor(uint32_t saved) {
    const uint64_t capacity = lds_.size_bytes();
    const uint64_t next = std::min(capacity, lds_allocation_bytes(arch(), saved));
    if (saved > capacity || saved % 256 != 0 || next > UINT32_MAX) {
      return false;
    }
    next_lds_alloc_ = static_cast<uint32_t>(next);
    return true;
  }

  /// @brief Hold LDS allocation state while a workgroup cluster is resident.
  ///
  /// @details Cluster multicast can target peer workgroups after the source WG
  /// halts. Keep the per-CU LDS allocator pinned until the whole peer cluster
  /// completes so a later WG cannot reuse LDS while peer multicast writes are
  /// still possible, but larger dispatches can reclaim LDS between clusters.
  void pin_lds_until_cluster_retired(uint64_t cluster_key) {
    lds_pinned_clusters_.insert(cluster_key);
  }

  /// @brief Release the LDS allocation pin for a retired workgroup cluster.
  void unpin_lds_for_cluster(uint64_t cluster_key) { lds_pinned_clusters_.erase(cluster_key); }

  /// @brief Return true while any cluster can still receive multicast LDS writes.
  bool lds_allocation_pinned() const { return !lds_pinned_clusters_.empty(); }

  /// @brief Flush all per-CU caches and the shared L2 to backing store.
  ///
  /// @details Both L1 caches use write-through, so flush just invalidates. L2
  /// flushes all dirty lines to the backing MemoryInterface (MSC or HBM).
  /// Takes the CU mutex without delivering CP notifications. Callers performing
  /// queue-wide maintenance must first join their CU workers.
  /// Note: prefer flush_l1() + per-XCD L2 flush to avoid redundant L2 flushes
  /// when multiple CUs share the same L2.
  void flush_all(uint32_t vmid = 0) {
    std::lock_guard lock(wave_state_mutex_);
    util::Logger::vm([&](auto &os) {
      if (l1_vector_.store_count() > 0) {
        os << std::format("CU {}@{} L1 stores: total={} active={} l2_writes={}", this->name(),
                          reinterpret_cast<uintptr_t>(this), l1_vector_.store_count(),
                          l1_vector_.store_active_count(), l1_vector_.store_l2_writes());
      }
    });
    flush_l1(vmid);
    l2_->flush_all(vmid);
  }

  /// @brief Invalidate scalar, vector and instruction caches under the CU mutex.
  /// @details Serializes with execution and runtime snapshots without delivering
  /// CP notifications. Shared L2 maintenance remains the caller's responsibility.
  void flush_l1(uint32_t vmid = 0) {
    std::lock_guard lock(wave_state_mutex_);
    (void)vmid;
    l1_scalar_.invalidate_all();
    l1_vector_.flush_all();
    inst_cache_.invalidate_all();
  }

  void invalidate_scalar_cache() {
    std::lock_guard lock(wave_state_mutex_);
    l1_scalar_.invalidate_all();
  }

  void invalidate_vector_and_instruction_caches() {
    std::lock_guard lock(wave_state_mutex_);
    l1_vector_.invalidate_all();
    inst_cache_.invalidate_all();
  }

  /// @brief Discard this CU's lines for one ordinary VM root at completion.
  /// @details Data L1 tags use the ordinary backing identity; I$ tags use the
  /// address-space generation and translation epoch. This is paired with the
  /// scoped L2 completion flush after the dispatch's work has quiesced.
  void flush_l1_for_completion(const GpuVmAccess &access) {
    std::lock_guard lock(wave_state_mutex_);
    const uint32_t vmid = access.info().vmid;
    const uint64_t cache_identity = access.cache_identity();
    l1_scalar_.invalidate_for_completion(vmid, cache_identity);
    l1_vector_.invalidate_for_completion(vmid, cache_identity);
    inst_cache_.invalidate_for_completion(access.cache_namespace());
  }

  /// @brief Set (or replace) the shared GPU memory pointer.
  ///
  /// Used by the config loader for deferred initialization.
  /// @param memory New GPU memory (not owned).
  void set_memory(GpuMemory *memory) { memory_ = memory; }

  /// @brief Set (or replace) the L2 cache pointer.
  ///
  /// Used by the config loader for deferred initialization.
  /// Also updates the L1 caches' backing store and global memory pipeline.
  /// @param l2 New L2 cache (not owned).
  void set_l2(L2Cache *l2) {
    l2_ = l2;
    l1_scalar_.set_l2(l2);
    l1_vector_.set_l2(l2);
    inst_cache_.set_l2(l2);
    global_mem_pipeline_.set_l2(l2);
  }

  /// @brief Set KFD-provided CU fallback apertures copied into new waves.
  /// @details Wavefront::set_process_id selects a guest VMID/PASID bank through
  /// resolve_shader_apertures when one is available for stock-driver dispatch.
  void set_apertures(uint64_t shared_base, uint64_t shared_limit, uint64_t private_base,
                     uint64_t private_limit, bool ptr32 = false) {
    shared_aperture_base_ = shared_base;
    shared_aperture_limit_ = shared_limit;
    private_aperture_base_ = private_base;
    private_aperture_limit_ = private_limit;
    flat_pointer32_ = arch() == rocjitsu::IsaFamily::Rdna1 && ptr32;
  }

  /// @brief Program the shader aperture register bank selected by a guest VMID.
  void set_vmid_apertures(uint32_t vmid, uint64_t shared_base, uint64_t shared_limit,
                          uint64_t private_base, uint64_t private_limit) {
    if (vmid >= vmid_apertures_.size()) {
      return;
    }
    std::lock_guard lock(vmid_aperture_mutex_);
    vmid_apertures_[vmid] = {shared_base, shared_limit, private_base, private_limit};
    guest_apertures_programmed_.store(true, std::memory_order_release);
  }

  /// @brief Resolve a shader bank for a dispatch identity.
  /// @details Only a hardware VMID selects an indexed bank. A PASID can use
  /// the driver's uniform programmed banks; a missing or divergent bank
  /// refuses that fallback even when the PASID numerically matches a VMID.
  [[nodiscard]] std::optional<ShaderApertures>
  resolve_shader_apertures(uint32_t identity, ProcessIdentityKind kind) const {
    if (identity == 0 || !guest_apertures_programmed_.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    std::lock_guard lock(vmid_aperture_mutex_);
    if (kind == ProcessIdentityKind::Vmid && identity < vmid_apertures_.size() &&
        vmid_apertures_[identity]) {
      return vmid_apertures_[identity];
    }
    std::optional<ShaderApertures> uniform;
    for (uint32_t vmid = 1; vmid < vmid_apertures_.size(); ++vmid) {
      if (!vmid_apertures_[vmid]) {
        continue;
      }
      const ShaderApertures &candidate = *vmid_apertures_[vmid];
      if (uniform && (uniform->shared_base != candidate.shared_base ||
                      uniform->shared_limit != candidate.shared_limit ||
                      uniform->private_base != candidate.private_base ||
                      uniform->private_limit != candidate.private_limit)) {
        return std::nullopt;
      }
      uniform = candidate;
    }
    return uniform;
  }

  /// Report an unresolved guest-programmed bank once per CU. A wave keeps its
  /// base apertures, so a diagnostic is necessary when banks disagree.
  void report_unresolved_apertures(uint32_t identity, ProcessIdentityKind kind);

  void clear_vmid_apertures() {
    std::lock_guard lock(vmid_aperture_mutex_);
    vmid_apertures_.fill(std::nullopt);
    unresolved_aperture_reported_.store(false, std::memory_order_relaxed);
    guest_apertures_programmed_.store(false, std::memory_order_release);
  }

  /// @brief Query SRAM ECC mode. When true, D16 loads zero unused VGPR bits.
  bool sram_ecc() const { return sram_ecc_; }

  // Memory issue interface for instruction execute() bodies.
  //
  // These provide the public interface through which instruction execute()
  // methods issue memory operations. In FUNCTIONAL mode they perform
  // the memory access synchronously through the appropriate cache level.

  /// @brief Issue a scalar memory load through the L1 scalar cache.
  ///
  /// @param addr Dword-aligned scalar address (computed by smem_calculate_address).
  /// @param dst_sgpr Physical SGPR index to write the first loaded dword.
  /// @param dword_count Number of dwords to load (1, 2, 4, 8, or 16).
  /// @param mtype Memory type (default RW — Phase D fills in correct value).

  /// @brief Return the ISA architecture.
  /// @returns Architecture enum value.
  rocjitsu::IsaFamily arch() const { return config_.arch; }

  /// @brief Return the device tiling identity, or standalone CU defaults.
  ImageAddressConfig image_address_config() const {
    return {config_.arch, config_.image_gb_addr_config.value_or(
                              default_image_address_config(config_.arch).gb_addr_config)};
  }

  /// @brief Return the wave size (lanes per wavefront, ISA-defined).
  /// @returns Lanes per wavefront.
  uint32_t wf_size() const { return wf_size_; }

  /// @brief Check whether any wavefront slot is actively executing.
  /// @retval true At least one resident wavefront is not halted.
  /// @retval false All slots are unallocated or halted.
  bool has_active_wfs() const {
    return static_cast<uint32_t>(wave_activity_.load(std::memory_order_acquire)) != 0;
  }

  /// @brief Check whether any wavefront can currently make forward progress.
  /// @details A wave for which debug_paused() is true occupies its slot (so @ref has_active_wfs
  /// stays true and the wave is not retired) but cannot run, so it must not
  /// keep the CU's event loop spinning. Idle detection uses this instead of
  /// @ref has_active_wfs so the engine can quiesce while a wave is stopped at
  /// a breakpoint or suspended by the debugger or runtime.
  /// @retval true At least one resident wave is neither halted nor paused.
  bool has_runnable_wfs() const {
    return (wave_activity_.load(std::memory_order_acquire) >> 32) != 0;
  }

  template <typename F> decltype(auto) with_wave_state_locked(F &&fn) {
    WaveStateGuard lock(*this);
    return std::forward<F>(fn)();
  }

  /// @brief Retry retained memory of a paused queue without issuing instructions.
  /// @details Flushes resulting fault notifications before returning. Snapshot
  /// callers must still reject memory that remains unavailable after this pass.
  void retry_paused_queue_memory(uint32_t process_id, uint32_t queue_id, bool replay_loads = false);

  /// @brief Pause once after releasing the wave-state lock but before flushing
  /// command-processor notifications.
  /// @details Test-only seam for deterministic lock-order regressions. The hook
  /// is consumed by the next outermost wave-state guard and invoked unlocked.
  void set_notification_flush_hook_for_testing(std::function<void()> hook) {
    std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
    notification_flush_hook_for_testing_ = std::move(hook);
  }

  /// @brief Queue one runtime exception and drive the normal unlocked flush path.
  [[nodiscard]] bool defer_queue_exception_for_testing(uint32_t queue_id, uint32_t process_id,
                                                       uint64_t status) {
    return with_wave_state_locked(
        [&] { return defer_queue_exception(nullptr, queue_id, process_id, status); });
  }

  bool has_active_wfs_for_process(uint32_t process_id,
                                  std::optional<uint32_t> queue_id = std::nullopt) const {
    std::lock_guard<std::recursive_mutex> lock(wave_state_mutex_);
    for (const auto &w : wfs_) {
      if (w && !w->is_halted() && w->process_id() == process_id &&
          (!queue_id || w->queue_id() == *queue_id)) {
        return true;
      }
    }
    return false;
  }

  /// @brief CU steps elapsed, also exposed by the shader cycle register.
  uint64_t cycle_count() const { return cycle_counter_; }

  /// Shader-visible model time, continuous across a checkpoint restore even
  /// though the new simulation engine starts its event queue at tick zero.
  uint64_t model_realtime_timestamp() const {
    const auto *sim = engine();
    return model_realtime_origin_ + (sim ? sim->global_time() : 0);
  }

  /// Restore before dispatching recorded waves so their ready cycles share this epoch.
  void restore_cycle_count(uint64_t count) { cycle_counter_ = count; }

  bool restore_performance_levels(std::span<const uint32_t> levels) {
    if (levels.size() != shader_perf_levels_.size()) {
      return false;
    }
    std::ranges::copy(levels, shader_perf_levels_.begin());
    return true;
  }

  void restore_model_realtime(uint64_t timestamp) { model_realtime_origin_ = timestamp; }

  /// @brief Return the physical SGPR allocation block size per wavefront.
  uint32_t sgpr_allocation_block_size() const { return config_.sgprs_per_wf; }

  /// @brief Test whether a physical SGPR range is contained in a wavefront's
  /// fixed simulator storage block.
  /// @details This is an isolation boundary, not the descriptor-derived
  /// architectural allocation extent recorded in `wf.sgpr_alloc().count`.
  [[nodiscard]] bool owns_sgpr_range(const Wavefront &wf, uint32_t physical_base,
                                     uint32_t physical_count) const {
    return &wf.raw_cu() == this && wf.sgpr_alloc().count != 0 &&
           RegAllocation{wf.sgpr_alloc().base, sgpr_allocation_block_size()}.contains(
               physical_base, physical_count);
  }

  /// @brief Test whether a physical VGPR range is contained in a wavefront's
  /// fixed simulator storage block.
  /// @details This is an isolation boundary, not the descriptor-derived
  /// architectural allocation extent recorded in `wf.vgpr_alloc().count`.
  [[nodiscard]] bool owns_vgpr_range(const Wavefront &wf, uint32_t physical_base,
                                     uint32_t physical_count) const {
    return &wf.raw_cu() == this && wf.vgpr_alloc().count != 0 &&
           RegAllocation{wf.vgpr_alloc().base, vgpr_allocation_block_size()}.contains(
               physical_base, physical_count);
  }

  // GFX10 VALU operands are bounded by the dispatched wave's allocation,
  // even when its reserved physical slot has room for additional registers.
  [[nodiscard]] bool valid_operand_vgpr_range(const Wavefront &wf, uint32_t base,
                                              uint32_t count) const {
    if (arch() == rocjitsu::IsaFamily::Rdna1 || arch() == rocjitsu::IsaFamily::Rdna2) {
      return wf.vgpr_alloc().contains(base, count);
    }
    return owns_vgpr_range(wf, base, count);
  }

  /// RDNA and CDNA5 suppress the complete vector-memory result outside the guest's
  /// allocated VGPR tuple, even if that tuple fits in the simulator's register slot.
  [[nodiscard]] bool owns_memory_result_range(const Wavefront &wf, uint32_t base,
                                              uint32_t count) const {
    if (arch() == rocjitsu::IsaFamily::Rdna4 || arch() == rocjitsu::IsaFamily::Rdna3 ||
        arch() == rocjitsu::IsaFamily::Rdna3_5 || arch() == rocjitsu::IsaFamily::Rdna1 ||
        arch() == rocjitsu::IsaFamily::Rdna2 || arch() == rocjitsu::IsaFamily::Cdna5) {
      return &wf.raw_cu() == this && wf.vgpr_alloc().contains(base, count);
    }
    return owns_memory_result_vgprs(wf, base, count);
  }

private:
  static bool nullify_unallocated_memory_result(Instruction &inst, const Wavefront &wf);
  VmAccessOutcome route_prepared_memory_inst(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                             uint64_t deferred_gds_sources = 0);

  /// @brief Exclusive bound on the slots a dispatch with
  /// @p scratch_wave_limit_per_se may take.
  size_t eligible_slot_limit(uint32_t scratch_wave_limit_per_se) const;

  /// @brief Whether @p slot is idle and, unless the dispatch takes
  /// shader-engine scratch IDs (@p engine_ids, from
  /// uses_shader_engine_scratch_ids()), its fixed ID is below
  /// @p scratch_wave_limit_per_se.
  bool slot_is_free_for(size_t slot, uint32_t scratch_wave_limit_per_se, bool engine_ids) const;

  /// @brief The SIMD whose register file wave slot @p slot allocates from.
  /// @details Calls wave_slot_simd() and asserts that its result indexes a
  /// kMaxVgprFileSimds-entry per-SIMD array.
  uint32_t simd_of(size_t slot) const;

  /// @brief Add the VGPRs the resident wavefronts hold in each SIMD's register
  /// file to @p used, indexed by simd_of().
  /// @param used One entry per SIMD; kMaxVgprFileSimds entries.
  void count_resident_simd_vgprs(std::span<uint32_t> used) const;

  /// @brief Whether a dispatch with @p scratch_wave_limit_per_se takes its
  /// scratch IDs from the shader engine (takes_shader_engine_scratch_ids()).
  bool uses_shader_engine_scratch_ids(uint32_t scratch_wave_limit_per_se) const {
    return scratch_wave_limit_per_se != UINT32_MAX && takes_shader_engine_scratch_ids();
  }

  /// @brief The shader-engine scratch IDs below @p bound that live
  /// wavefronts of this CU's shader engine hold, sorted and each once.
  /// @details Scans the live wavefronts of every CU of the command processor
  /// in this CU's shader engine, taking each CU's wave-state lock in turn, so
  /// it costs a pass over the engine's wave slots. Callers must hold no CU's
  /// wave-state lock: holding one would order CU locks against any thread
  /// that holds another.
  /// @pre takes_shader_engine_scratch_ids().
  std::vector<uint32_t> held_shader_engine_scratch_ids(uint32_t bound) const;

  /// @brief The shader engine's scratch IDs a new wavefront may take.
  struct ShaderEngineScratchIds {
    uint32_t free = 0;            ///< IDs below the bound that no live wavefront holds.
    std::vector<uint32_t> lowest; ///< The lowest of them, ascending, up to the count asked for.
  };

  /// @brief Count the free shader-engine scratch IDs below both
  /// @p scratch_wave_limit_per_se and the command processor's scratch waves
  /// per shader engine, and list the lowest @p lowest_count of them.
  /// @details Costs what held_shader_engine_scratch_ids() costs, with the
  /// same locking requirement.
  /// @pre takes_shader_engine_scratch_ids().
  ShaderEngineScratchIds shader_engine_scratch_ids(uint32_t scratch_wave_limit_per_se,
                                                   size_t lowest_count = 0) const;

  // RegisterAccess is the instruction-facing register boundary. These
  // ownership and SGPR access helpers validate the complete operation, fire
  // callbacks, and only then expose or modify storage.
  friend class RegisterAccess;

  /// @brief Resolve one owner for a complete physical SGPR range.
  /// @details Returns null for empty, unallocated, out-of-file, or mixed-owner
  /// ranges. CU-bound RegisterAccess uses this compatibility path; wave-bound
  /// access keeps its explicit owner instead.
  [[nodiscard]] const Wavefront *sgpr_owner_for_range(uint32_t physical_base,
                                                      uint32_t physical_count) const {
    if (physical_count == 0 || physical_base >= sgpr_file_.total_regs() ||
        physical_count > sgpr_file_.total_regs() - physical_base) {
      return nullptr;
    }
    const Wavefront *owner = sgpr_owner(physical_base);
    if (!owner || !owns_sgpr_range(*owner, physical_base, physical_count)) {
      return nullptr;
    }
    return owner;
  }

  /// @brief Resolve one owner for a complete physical VGPR range.
  /// @details Returns null for empty, unallocated, out-of-file, or mixed-owner
  /// ranges. Implemented by the concrete CU that owns the typed VGPR file.
  [[nodiscard]] virtual const Wavefront *vgpr_owner_for_range(uint32_t physical_base,
                                                              uint32_t physical_count) const = 0;

  [[nodiscard]] uint32_t read_sgpr(const Wavefront &wf, uint32_t reg_idx) const {
    if (!owns_sgpr_range(wf, reg_idx, 1)) {
      return 0;
    }
    notify_scalar_register_read(
        wf, RegisterRef{RegClass::SGPR, static_cast<uint16_t>(reg_idx - wf.sgpr_alloc().base), 1});
    return sgpr_file_[reg_idx];
  }

  void write_sgpr(const Wavefront &wf, uint32_t reg_idx, uint32_t val) {
    if (!owns_sgpr_range(wf, reg_idx, 1)) {
      return;
    }
    notify_scalar_register_write(
        wf, RegisterRef{RegClass::SGPR, static_cast<uint16_t>(reg_idx - wf.sgpr_alloc().base), 1});
    sgpr_file_[reg_idx] = val;
  }

  void write_sgpr64(const Wavefront &wf, uint32_t reg_idx, uint64_t val) {
    if (!owns_sgpr_range(wf, reg_idx, 2)) {
      return;
    }
    notify_scalar_register_write(
        wf, RegisterRef{RegClass::SGPR, static_cast<uint16_t>(reg_idx - wf.sgpr_alloc().base), 2});
    sgpr_file_[reg_idx] = static_cast<uint32_t>(val);
    sgpr_file_[reg_idx + 1] = static_cast<uint32_t>(val >> 32);
  }

  void notify_scalar_register_read(const Wavefront &wf, RegisterRef reg) const {
    if (!observes_register_access_) {
      return;
    }
    if (observes_sgpr_reads_) {
      observe_scalar_register_read(wf, reg);
    }
  }

  void notify_scalar_register_write(const Wavefront &wf, RegisterRef reg) const {
    if (!observes_register_access_) {
      return;
    }
    if (observes_scalar_register_writes_) {
      observe_scalar_register_write(wf, reg);
    }
  }

  // Keep observer-only TLS suspension out of instruction access paths when no
  // plugins are attached. These callbacks must not consume pending results.
  RJ_API_EXPORT RJ_NOINLINE void observe_scalar_register_read(const Wavefront &wf,
                                                              RegisterRef reg) const;
  RJ_API_EXPORT RJ_NOINLINE void observe_scalar_register_write(const Wavefront &wf,
                                                               RegisterRef reg) const;
  RJ_API_EXPORT RJ_NOINLINE void observe_vgpr_read(const Wavefront *wf, uint32_t reg_idx,
                                                   uint64_t lane_mask, uint8_t byte_mask) const;
  RJ_API_EXPORT RJ_NOINLINE void observe_vgpr_write(const Wavefront *wf, uint32_t reg_idx,
                                                    uint64_t lane_mask, uint8_t byte_mask) const;

public:
  /// @brief Read a scalar register from the physical SGPR file.
  /// @details VM/diagnostic compatibility accessor. It notifies the plugin
  /// group when the physical register is currently owned by a wavefront.
  /// Instruction code should use Operand or RegisterAccess so complete-range
  /// ownership and the explicit executing wave are preserved.
  /// @param reg_idx Physical register index.
  /// @returns Register value.
  uint32_t read_sgpr(uint32_t reg_idx) const {
    if (reg_idx >= sgpr_file_.total_regs()) {
      return 0;
    }
    if (observes_sgpr_reads_) {
      if (auto *wf = sgpr_owner(reg_idx)) {
        return read_sgpr(*wf, reg_idx);
      }
    }
    return sgpr_file_[reg_idx];
  }

  /// @brief Read raw SGPR storage without producing an observation callback.
  uint32_t read_sgpr_storage(uint32_t reg_idx) const {
    return reg_idx < sgpr_file_.total_regs() ? sgpr_file_[reg_idx] : 0;
  }

  /// @brief Write a scalar register in the physical SGPR file.
  /// @details Raw VM-level write used for memory completion and dispatch/runtime
  /// state setup. It deliberately does not fire an instruction callback.
  /// Instruction code must use wave-bound RegisterAccess.
  /// @param reg_idx Physical register index.
  /// @param val Value to write.
  void write_sgpr(uint32_t reg_idx, uint32_t val) {
    if (reg_idx < sgpr_file_.total_regs()) {
      sgpr_file_[reg_idx] = val;
    }
  }

  /// @brief Notify plugins that a wavefront read lanes of a physical VGPR.
  /// @details Low-level notification primitive used by RegisterAccess and the
  /// concrete CU implementation. Instruction emulators should acquire observed
  /// VGPR values through RegisterAccess rather than manually pairing raw
  /// storage access with this hook.
  void notify_vgpr_read(const Wavefront *wf, uint32_t reg_idx, uint64_t lane_mask,
                        uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const {
    if (!observes_register_access_) {
      return;
    }
    if (wf && lane_mask != 0 && owns_vgpr_range(*wf, reg_idx, 1)) {
      if (observes_vgpr_reads_) {
        observe_vgpr_read(wf, reg_idx, lane_mask, byte_mask);
      }
    }
  }

  /// @brief Notify plugins that a wavefront wrote lanes of a physical VGPR.
  /// @details Low-level notification primitive used by RegisterAccess.
  /// Raw VM/storage writes deliberately bypass this hook.
  void notify_vgpr_write(const Wavefront *wf, uint32_t reg_idx, uint64_t lane_mask,
                         uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const {
    if (!observes_register_access_) {
      return;
    }
    if (wf) {
      lane_mask &= wf->vgpr_write_mask();
    }
    if (wf && lane_mask != 0 && byte_mask != 0 && owns_vgpr_range(*wf, reg_idx, 1)) {
      if (observes_vgpr_writes_) {
        observe_vgpr_write(wf, reg_idx, lane_mask, byte_mask);
      }
    }
  }

  /// @brief Report a scalar-lane VGPR write without applying vector write masks.
  /// @details V_WRITELANE ignores EXEC and DPP destination masks, including
  /// when a Wave64 wave selects lanes 32--63.
  void notify_scalar_lane_vgpr_write(
      const Wavefront *wf, uint32_t reg_idx, uint64_t lane_mask,
      uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const {
    if (!observes_register_access_) {
      return;
    }
    if (wf && lane_mask != 0 && byte_mask != 0 && owns_vgpr_range(*wf, reg_idx, 1)) {
      if (observes_vgpr_writes_) {
        observe_vgpr_write(wf, reg_idx, lane_mask, byte_mask);
      }
    }
  }

  /// @brief Notify plugins that lanes of a physical VGPR were read.
  /// @details Resolves the owning wavefront from the physical register index.
  /// Transitional single-register compatibility path for CU internals.
  /// Instruction helpers should retain their explicit wave in RegisterAccess.
  virtual void
  notify_vgpr_read_by_reg(uint32_t reg_idx, uint64_t lane_mask,
                          uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const = 0;

  /// @brief Notify plugins that lanes of a physical VGPR were written.
  /// @details Resolves the owning wavefront from the physical register index.
  /// Transitional single-register compatibility path for CU internals.
  /// Instruction helpers should retain their explicit wave in RegisterAccess.
  virtual void
  notify_vgpr_write_by_reg(uint32_t reg_idx, uint64_t lane_mask,
                           uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const = 0;

  /// @brief Return the wavefront currently owning a physical VGPR.
  virtual const Wavefront *vgpr_owner(uint32_t reg_idx) const = 0;

  /// @brief Read a vector register lane from the physical VGPR file.
  /// @details VM/storage-level scalar lane accessor. The concrete
  /// implementation reports the read to plugins. Instruction-visible VGPR
  /// reads should still go through Operand or RegisterAccess so the read
  /// intent, lane mask, byte mask, and region lifetime remain explicit and
  /// enforceable.
  /// @param reg_idx Physical register index.
  /// @param lane Lane index within the wavefront.
  /// @returns Lane value.
  virtual uint32_t read_vgpr(uint32_t reg_idx, uint32_t lane) const = 0;

  /// @brief Write a vector register lane in the physical VGPR file.
  /// @details VM/storage-level scalar lane write. Instruction emulators should
  /// prefer Operand or RegisterAccess write APIs for instruction-visible VGPR
  /// writes. Use this directly only in VM/runtime code paths that deliberately
  /// operate on physical register storage, such as dispatch setup or memory
  /// completion.
  /// @param reg_idx Physical register index.
  /// @param lane Lane index within the wavefront.
  /// @param val Value to write.
  virtual void write_vgpr(uint32_t reg_idx, uint32_t lane, uint32_t val) = 0;

  /// @brief Return a raw pointer to one VGPR in the physical file.
  /// @details This bypasses plugin read hooks and should not be used directly
  /// by instruction emulators. It is reserved for RegisterAccess, VM storage
  /// code, serialization/checkpointing, diagnostics, and tightly controlled
  /// internals that have a separate observation contract.
  /// The returned pointer spans exactly one register's lanes, not a contiguous
  /// multi-register region. For software-lazy storage, an unmaterialized
  /// register may return shared immutable zero backing. Treat the result as an
  /// ephemeral value observation: it is not a persistent storage identity and
  /// need not observe a later write through another handle.
  /// @param base Register index in the VGPR file.
  /// @returns Const pointer to one register's raw lane data.
  const uint8_t *raw_vgpr_data(uint32_t base) const {
    assert(base < config_.num_wf_slots * vgpr_allocation_block_size());
    const auto *reg = vgpr_storage_lane_count_ == 64
                          ? reinterpret_cast<const uint8_t *>(vgpr64_.find(base))
                          : reinterpret_cast<const uint8_t *>(vgpr32_.find(base));
    if (reg) {
      assert(reg == lookup_vgpr_data(base));
      return reg;
    }
    return lookup_vgpr_data(base);
  }

  /// @brief Return a mutable raw pointer to one VGPR.
  /// @details This bypasses the instruction-facing RegisterAccess boundary.
  /// It is intended for VM storage operations such as memory completion,
  /// checkpoint restore, RegisterAccess view implementation, and other
  /// tightly controlled internals. Instruction emulators should use Operand or
  /// RegisterAccess write APIs instead. The returned pointer spans exactly one
  /// register's lanes and remains stable until the owning wave retires.
  /// @param base Register index in the VGPR file.
  /// @returns Mutable pointer to one register's raw lane data.
  uint8_t *raw_vgpr_data(uint32_t base) {
    assert(base < config_.num_wf_slots * vgpr_allocation_block_size());
    auto *reg = vgpr_storage_lane_count_ == 64 ? reinterpret_cast<uint8_t *>(vgpr64_.find(base))
                                               : reinterpret_cast<uint8_t *>(vgpr32_.find(base));
    if (reg) {
      assert(reg == lookup_vgpr_data(base));
      return reg;
    }
    return lookup_vgpr_data(base);
  }

  /// @brief Visit a logical physical-VGPR range in register order.
  /// @details Each callback span contains exactly one register's lanes. Backing
  /// storage boundaries are not observable through this interface.
  template <typename Function>
  void for_each_raw_vgpr(uint32_t base, uint32_t count, Function &&function) const {
    using FunctionType = std::remove_reference_t<Function>;
    static_assert(std::is_object_v<FunctionType>, "VGPR visitors must be callable objects");
    static_assert(std::is_invocable_v<FunctionType &, std::span<const uint32_t>>,
                  "VGPR visitor must accept a const lane span");
    for_each_raw_vgpr_impl(base, count, &function,
                           [](const void *context, std::span<const uint32_t> lanes) {
                             if constexpr (std::is_const_v<FunctionType>) {
                               (*static_cast<const FunctionType *>(context))(lanes);
                             } else {
                               (*static_cast<FunctionType *>(const_cast<void *>(context)))(lanes);
                             }
                           });
  }

  /// @brief Copy raw bytes from a logical physical-VGPR range.
  virtual void copy_raw_vgprs_to(uint32_t base, uint32_t count,
                                 std::span<std::byte> destination) const = 0;

  /// @brief Restore raw bytes into a logically zero physical-VGPR range.
  /// @details Zero source runs remain unmaterialized, so this is a full restore
  /// only when every destination byte is initially zero.
  virtual void restore_raw_vgprs_into_zeroed_storage(uint32_t base, uint32_t count,
                                                     std::span<const std::byte> source) = 0;

  /// @brief Read a VGPR lane directly from physical storage.
  /// @details This deliberately bypasses plugin observation and is reserved
  /// for VM storage operations. Instruction code receives
  /// `InstructionComputeUnitView`, which does not expose this API.
  /// @pre @p reg_idx identifies an existing physical VGPR and @p lane is less
  /// than vgpr_storage_lane_count().
  /// @see read_vgpr_storage_bounded() for reads with bounds checks.
  uint32_t read_vgpr_storage(uint32_t reg_idx, uint32_t lane) const {
    return reinterpret_cast<const uint32_t *>(raw_vgpr_data(reg_idx))[lane];
  }

  /// @brief Read physical VGPR storage without producing an observation callback.
  /// @details Suitable for debugger and VM inspection; checks physical-register
  /// and lane bounds before reading storage.
  /// @returns Lane value, or zero outside the physical register or lane bounds.
  /// @see read_vgpr_storage() for unchecked reads requiring valid indices.
  virtual uint32_t read_vgpr_storage_bounded(uint32_t reg_idx, uint32_t lane) const = 0;

  /// @brief Number of physical VGPR registers in one allocation block.
  uint32_t vgpr_allocation_block_size() const { return vgpr_allocation_block_size_; }

  /// @brief Number of physically stored lanes in each VGPR.
  uint32_t vgpr_storage_lane_count() const { return vgpr_storage_lane_count_; }
  ConstVgprStorage readable_vgpr_storage(uint32_t reg) const {
    return {reinterpret_cast<const uint32_t *>(raw_vgpr_data(reg)), vgpr_storage_lane_count_,
            host_cpu_flags()};
  }

  VgprStorage writable_vgpr_storage(const Wavefront &wf, uint32_t reg) {
    return {reinterpret_cast<uint32_t *>(raw_vgpr_data(reg)), vgpr_storage_lane_count_,
            wf.shared_vgprs().contains(reg), host_cpu_flags()};
  }

  /// @brief Raw typed view of a single VGPR as the file's @c simdojo::VectorReg.
  /// @details The abstract CU exposes the VGPR file only as a byte pointer
  /// (@c raw_vgpr_data), which erases the wavefront-size template parameter. The
  /// file actually stores @c simdojo::VectorReg<N,uint32_t>, so this recovers
  /// the typed register with the design's single localized @c reinterpret_cast.
  /// Like @c raw_vgpr_data, this bypasses plugin hooks and is for
  /// RegisterAccess/VM internals rather than instruction emulator call sites.
  /// The @c static_assert pins @c VectorReg<N> to @c N contiguous @c uint32_t
  /// (no padding / vtable) so the byte view and the typed view coincide.
  template <size_t N> simdojo::VectorReg<N, uint32_t> &raw_vgpr_reg(uint32_t base) {
    static_assert(sizeof(simdojo::VectorReg<N, uint32_t>) == N * sizeof(uint32_t),
                  "VectorReg must be layout-compatible with raw lane storage");
    return *reinterpret_cast<simdojo::VectorReg<N, uint32_t> *>(raw_vgpr_data(base));
  }
  template <size_t N> const simdojo::VectorReg<N, uint32_t> &raw_vgpr_reg(uint32_t base) const {
    static_assert(sizeof(simdojo::VectorReg<N, uint32_t>) == N * sizeof(uint32_t),
                  "VectorReg must be layout-compatible with raw lane storage");
    return *reinterpret_cast<const simdojo::VectorReg<N, uint32_t> *>(raw_vgpr_data(base));
  }

  using SgprFile = simdojo::RegisterFile<uint32_t, simdojo::RegisterFileStorage::SOFTWARE_LAZY>;

  /// @brief Return the SGPR register file for serialization and diagnostics.
  /// @returns Const reference to the SGPR register file.
  const SgprFile &sgpr_file() const { return sgpr_file_; }

  /// @brief Return the decoder (for external decode if needed).
  /// @returns Const pointer to the ISA decoder.
  const Decoder *decoder() const { return decoder_.get(); }

  /// @brief Create a decoder for the ISA a CU with @p config executes.
  /// @details For components that decode the CU's code themselves, such as a
  /// timing model looking ahead, so both decode the same target.
  static std::unique_ptr<Decoder> create_decoder(const Config &config);

  /// @brief Disassemble captured instruction bytes with this CU's target decoder.
  /// @details Call on the CU execution thread with a complete instruction encoding.
  /// Returns failure and emits a diagnostic if the encoding is empty, truncated, or undecodable.
  util::FailureOr<std::string>
  disassemble_instruction(std::span<const uint32_t> encoding, uint64_t pc,
                          util::DiagnosticEmitter diagnostic = {}) const;

  /// @brief Replace the concrete decoder in scheduler-level tests.
  /// @details Some concrete targets intentionally remain unavailable to full
  /// simulator configuration while individual instructions acquire execution
  /// support. This seam lets a production-topology test exercise fetch, decode,
  /// issue, and completion for such an instruction without weakening target
  /// capability validation. The CU must be idle when its decoder is replaced.
  void replace_decoder_for_test(std::unique_ptr<Decoder> decoder) {
    assert(decoder != nullptr);
    assert(!has_active_wfs());
    decoded_inst_cache_.clear();
    scalar_memory_storage_ = {};
    vector_memory_storage_ = {};
    direct_alu_hints_ = false;
    uses_registry_decoder_ = false;
    decoder_ = std::move(decoder);
  }

  /// @brief Return the completer port (receives dispatch requests from CP).
  /// @returns Pointer to the completer port.
  simdojo::Port *cpl_port() { return cpl_; }

  /// @brief Return the requester port (sends requests to L2).
  /// @returns Pointer to the requester port.
  simdojo::Port *req_port() { return req_; }

  /// @brief Execute an instruction on a wavefront (ISA-specific dispatch).
  ///
  /// @warning NOT thread-safe. Must be called from the CU's event-loop
  /// thread or from single-threaded test contexts only.
  /// @param inst The decoded instruction.
  /// @param wf The wavefront executing the instruction.
  /// @param failure_detail Receives the reported execution diagnostic, when available.
  /// Otherwise the pointed-to string is unchanged.
  /// @returns Failure when the instruction reports an execution error. The
  /// wavefront retains the reason for caller-owned diagnostics.
  /// Each call clears the previous error. Instruction stubs and operand failures
  /// leave the wavefront active; GWS rejection cancels its dispatch.
  util::Result execute_instruction(Instruction *inst, Wavefront &wf,
                                   std::string *failure_detail = nullptr) {
    WaveStateGuard guard(*this);
    return execute_instruction_locked(inst, wf, failure_detail);
  }

private:
  /// @brief Activate wavefront slot @p wf_id for dispatch_wf_at() or
  /// dispatch_wfs(), giving it @p shader_engine_scratch_id unchecked.
  /// @details dispatch_wfs() has already chosen free shader-engine scratch
  /// IDs; dispatch_wf_at() checks a restored one before calling this.
  /// @pre The caller holds this CU's wave-state lock.
  Wavefront *dispatch_wf_at_locked(uint32_t wf_id, uint32_t wg_id, uint64_t pc, uint32_t num_sgprs,
                                   uint32_t num_vgprs, uint32_t wave_size,
                                   std::optional<uint32_t> register_block,
                                   std::optional<uint32_t> shader_engine_scratch_id);

  [[gnu::always_inline]] util::Result execute_instruction_locked(Instruction *inst, Wavefront &wf,
                                                                 std::string *failure_detail) {
    assert(inst->execute && "instruction execution backend is not linked");
    wf.begin_instruction_execution();
    const bool drop_set_vgpr_msb = wf.consume_setreg_vgpr_msb_hazard();
    if (drop_set_vgpr_msb && inst->amdgpu_operation() == Operation::S_SET_VGPR_MSB) {
      return util::Result::success();
    }
    check_static_isa_diagnostics(*inst, wf);
    if (wf.discards_valu_result(*inst)) {
      return util::Result::success();
    }
    // A SALU instruction with a protected TTMP destination also preserves SCC.
    bool preserve_scc = false;
    if ((inst->flags() & SALU) && inst->num_dst_operands()) {
      const Operand &dst = *inst->dst_operand(0);
      if (dst.encoding_value() >= static_cast<int>(kTtmpSelectorFirst) &&
          dst.encoding_value() <= static_cast<int>(kTtmpSelectorLast) &&
          !wf.shader_can_write_ttmp()) [[unlikely]] {
        const auto reg = dst.to_register_ref();
        preserve_scc = reg && reg->cls == RegClass::TTMP;
      }
    }
    const bool saved_scc = preserve_scc && wf.read_scc();
    // The decoded instruction already selects its ISA execution callback.
    inst->execute(*inst, &wf);
    if (inst->data()) {
      if (config_.arch == rocjitsu::IsaFamily::Rdna4 ||
          config_.arch == rocjitsu::IsaFamily::Cdna5) {
        nullify_unallocated_memory_result(*inst, wf);
      } else if ((config_.arch == rocjitsu::IsaFamily::Rdna3 ||
                  config_.arch == rocjitsu::IsaFamily::Rdna3_5) &&
                 inst->is_memory_op()) {
        qualify_gfx11_memory(*inst, wf);
      } else if (config_.arch == rocjitsu::IsaFamily::Cdna4) {
        qualify_cdna4_memory_destination(*inst, wf);
      }
    }
    if (preserve_scc) [[unlikely]] {
      wf.write_scc(saved_scc);
    }
    if (failure_detail && wf.instruction_execution_error_detail()) {
      *failure_detail = wf.instruction_execution_error_detail();
    }
    return wf.instruction_execution_failed() ? util::Result::failure() : util::Result::success();
  }

protected:
  void qualify_gfx11_memory(Instruction &inst, const Wavefront &wf);

  /// @brief Defer a runtime queue exception until the wave-state lock is released.
  /// @details Instruction callbacks run under @ref wave_state_mutex_. The command
  /// processor takes its queue lock before this lock, so reporting synchronously
  /// here would invert that order against queue dispatch and destruction.
  bool defer_queue_exception(Wavefront *wave, uint32_t queue_id, uint32_t process_id,
                             uint64_t status, bool clear_debug_stop_on_success = false,
                             bool retain_failure_for_debugger = true,
                             QueueExceptionDeliveryPolicy delivery_policy =
                                 QueueExceptionDeliveryPolicy::WaitForAcknowledgment) {
    if ((!queue_fault_sink_ && !queue_exception_handler_) || status == 0) {
      return false;
    }
    pending_queue_exceptions_.push_back({queue_id, process_id, status, wave,
                                         clear_debug_stop_on_success, retain_failure_for_debugger,
                                         delivery_policy, notice_owner()});
    return true;
  }

  ComputeUnitCore(std::string name, const Config &config, GpuMemory *memory, L2Cache *l2,
                  uint32_t wf_size, uint32_t vgpr_storage_lane_count,
                  uint32_t vgpr_allocation_block_size);

  /// @brief Allocate a contiguous block of VGPRs.
  /// @param count Number of VGPRs to allocate.
  /// @returns Base index of the allocated block, or -1 on failure.
  virtual int32_t allocate_vgprs(uint32_t count) = 0;

  /// @brief Free a VGPR allocation.
  /// @param base Base index returned by allocate_vgprs().
  virtual void free_vgprs(uint32_t base) = 0;

  /// @brief Count the number of free VGPR allocation blocks.
  virtual uint32_t free_vgpr_blocks() const = 0;

  /// @brief The most SIMDs a CU's per-SIMD VGPR files may be divided among.
  /// @details wave_slot_simd() must return a SIMD below this bound.
  static constexpr uint32_t kMaxVgprFileSimds = 8;

  /// @brief VGPRs per lane in each SIMD's register file, or 0.
  /// @details A CU whose SIMDs each own a register file admits a wavefront
  /// only to a slot whose SIMD's file still has room for it. The file holds
  /// every register the wavefront allocates (VGPRs and, where the
  /// architecture unifies them, AccVGPRs):
  ///
  /// @code
  ///   slot   0   1   2   3   4   5   6   7  ...
  ///   SIMD   0   1   2   3   0   1   2   3  ...   wave_slot_simd(slot)
  ///          |               |
  ///          +-------+-------+
  ///                  v
  ///   SIMD 0 file: num_vgprs(slot 0) + num_vgprs(slot 4) + ... <= capacity
  /// @endcode
  ///
  /// The sum is each wavefront's VGPR count as dispatched, from the kernel
  /// descriptor, so it equals the file's occupancy only when every wavefront
  /// has the width the capacity is counted in and its count is already
  /// rounded up to the hardware allocation granule. Otherwise the CU admits
  /// more wavefronts than fit: on a file of 1024 VGPRs per Wave32 lane, a
  /// Wave64 wavefront of 256 VGPRs fills half the file, not a quarter, and
  /// where the granule is 16, a wavefront of 72 VGPRs holds 80. A CU model
  /// whose architecture mixes wave widths or allocates in coarser granules
  /// than the descriptor encodes should not rely on this sum.
  ///
  /// @warning A clustered dispatch places a whole cluster on the enabled CUs
  /// of one XCD, but choosing the XCDs that share a masked queue's dispatch
  /// does not consult this capacity: an XCD takes a share when the CU mask
  /// enables any of its CUs. If those CUs cannot hold a whole cluster even
  /// when idle, the dispatch faults its queue instead of waiting for room.
  ///
  /// 0, the default, admits wavefronts by wave slots and register blocks
  /// alone, each slot owning a block of the largest allocation.
  virtual uint32_t simd_vgpr_capacity() const { return 0; }

  /// @brief Whether wavefronts take scratch IDs from their shader engine.
  /// @details A dispatch whose scratch ring holds a limited number of
  /// wavefronts per shader engine (scratch_wave_limit_per_se, from
  /// COMPUTE_TMPRING_SIZE.WAVES) gives each wavefront a scratch scoreboard ID
  /// below the limit, which selects its slice of the ring. By default each CU
  /// owns a fixed range of IDs, so only the CUs whose range starts below the
  /// limit host the dispatch's wavefronts. A CU model that returns true lets
  /// a wavefront on any CU of the shader engine take the lowest ID that no
  /// live wavefront of the engine holds. Each CU still hosts at most
  /// scratch_slots_per_cu() of the dispatch's wavefronts at once.
  ///
  /// @code
  ///   limit 64, 32 scratch slots per CU    fixed (false)   shared (true)
  ///   CU 0  IDs  0..31                     hosts waves     hosts waves
  ///   CU 1  IDs 32..63                     hosts waves     hosts waves
  ///   CU 2  IDs 64..95                     none            hosts waves
  ///   ...                                  none            hosts waves
  ///   live scratch waves in the engine     <= 64           <= 64
  /// @endcode
  ///
  /// The shader engine is every CU of the command processor whose
  /// shader_engine_id() matches. Sharing takes effect only when the
  /// allocator sees every reservation of the engine: the CU must belong to a
  /// command processor (set_shader_engine_scratch_operations()), and every
  /// CU of its engine must return true. A CU without a command processor, or
  /// in an engine with a CU that keeps fixed IDs, keeps its fixed IDs too
  /// (takes_shader_engine_scratch_ids()).
  /// Dispatches without a scratch limit keep the fixed IDs either way.
  virtual bool shares_shader_engine_scratch_ids() const { return false; }

  /// @brief The SIMD whose register file wave slot @p slot allocates from.
  /// @details Consulted only while simd_vgpr_capacity() is nonzero; must be
  /// below kMaxVgprFileSimds.
  virtual uint32_t wave_slot_simd(uint32_t slot) const {
    (void)slot;
    return 0;
  }

  using RawVgprVisitor = void (*)(const void *, std::span<const uint32_t>);
  virtual void for_each_raw_vgpr_impl(uint32_t base, uint32_t count, const void *context,
                                      RawVgprVisitor visitor) const = 0;

  /// @brief Update wavefront states (WAITCNT, BARRIER, ENDING transitions).
  void update_wf_states();
  void update_waiting_wfs();
  void poll_gws_waits();
  /// @brief Whether @p wf waits at a plain workgroup barrier that every live
  /// wave of its workgroup has reached, so update_waiting_wfs() releases it.
  bool workgroup_barrier_releasable(const Wavefront &wf) const;

  /// @brief Whether issue_instruction() issued an instruction. One that issues
  /// and then fails, faults or halts the wave still issued.
  enum class IssueOutcome : uint8_t {
    /// None was fetched and decoded, or VSKIP skipped it.
    NotIssued,
    Issued,
  };
  struct InstructionVmSnapshot;
  static InstructionVmSnapshot *&instruction_snapshot_slot();

  /// @brief Fetch, decode, execute one instruction from the given wavefront.
  IssueOutcome issue_instruction(Wavefront *wf,
                                 InstructionVmSnapshot *&snapshot_slot = instruction_vm_snapshot_);
  /// @brief Try the diagnostic adjacent-MMA batch modes before ordinary issue.
  /// @brief Issue a bounded MMA window and drain it before returning to scheduling.
  void issue_async_instruction(Wavefront *wf, MmaAdmissionCache *admission, uint32_t wave_size,
                               bool has_accvgprs);
  /// @brief Convert a guest instruction execution failure into wave termination.
  void fail_wave_instruction(Wavefront &wf, std::string_view instruction, uint64_t pc,
                             InstructionExecutionError error, std::string_view failure_detail = {});
  struct NoAsyncWindow {};
  /// The async issue window, or an empty placeholder when async issue is off.
  template <bool EnableAsync>
  using MaybeAsyncWindow = std::conditional_t<EnableAsync, AsyncInstructionWindow *, NoAsyncWindow>;
  /// Storage for the async issue window, or an empty placeholder.
  template <bool EnableAsync>
  using MaybeAsyncWindowStorage =
      std::conditional_t<EnableAsync, AsyncInstructionWindowStorage *, NoAsyncWindow>;
  /// @brief Share ordinary instruction execution with the optional scoreboard adapter.
  /// @returns Whether an instruction issued, as for issue_instruction().
  /// @tparam RetainedSync The wave has a retained VM, no pending trap and no active debugger.
  template <bool EnableAsync, bool RetainedSync = false>
  IssueOutcome issue_instruction_impl(Wavefront *wf, InstructionVmSnapshot *&snapshot_slot,
                                      MaybeAsyncWindow<EnableAsync> window = {},
                                      MaybeAsyncWindowStorage<EnableAsync> storage = {});
  /// @brief Advance CU scheduling with compile-time selection of the issue adapter.
  /// @param selected_slots Slots whose running wave may issue; every slot by default.
  /// @param issued If set, receives the selected slots that issued an instruction.
  /// Only the ordinary issue path reports them.
  template <bool EnableAsync>
  bool step_impl(MmaAdmissionCache *admission = nullptr, uint32_t async_wave_size = 0,
                 bool has_accvgprs = false, uint64_t selected_slots = ~uint64_t{0},
                 uint64_t *issued = nullptr);

  /// @brief Apply any I$ invalidation a debug attach or detach published.
  /// @details Runs on this CU's own thread, which is the I$'s sole accessor.
  /// See set_debug_active() for why the transition cannot invalidate directly.
  void sync_inst_cache_debug_epoch() {
    const uint64_t epoch = inst_cache_debug_epoch_.load(std::memory_order_acquire);
    if (epoch == inst_cache_debug_epoch_seen_) {
      return;
    }
    inst_cache_.invalidate_all();
    inst_cache_debug_epoch_seen_ = epoch;
  }

  /// @brief Tick memory pipelines that retain work.
  void tick_pipelines();

  /// @brief Route a memory instruction into the appropriate pipeline.
  /// @param inst Synchronous completion preserves ownership; retry and deferred
  /// completion transfer it to the pipeline. Pre-routing rejection leaves the
  /// instruction with the issuer until it reports the failure.
  /// @param wf The issuing wavefront.
  VmAccessOutcome route_memory_inst(std::unique_ptr<Instruction> &inst, Wavefront &wf,
                                    uint64_t deferred_gds_sources = 0);
  void bind_memory_wait(MemoryWaitScoreboard &scoreboard, const Instruction &inst, Wavefront &wf);
  void track_memory_wait(Instruction &inst, Wavefront &wf, uint64_t *deferred_gds_sources);
  void lock_gds_sources(const Instruction &inst, Wavefront &wf, uint64_t sequence);

  [[nodiscard]] bool owns_memory_result_vgprs(const Wavefront &wf, uint32_t base,
                                              uint32_t count) const {
    if (!owns_vgpr_range(wf, base, count)) {
      return false;
    }
    if (arch() != rocjitsu::IsaFamily::Cdna4) {
      return true;
    }

    return wf.unified_vgpr_range_is_allocated(base - wf.vgpr_alloc().base, count);
  }
  void qualify_cdna4_memory_destination(Instruction &inst, const Wavefront &wf);

  /// @brief Tell the plugin group and the routed-memory listener what the
  ///        memory system is about to be asked for, once routing has settled.
  /// @param inst The routed instruction.
  /// @param wf The issuing wavefront.
  /// @param route_tag The pipeline tag the instruction ended up with.
  /// @param decoded_route_tag The pipeline tag before routing changed it.
  /// @param normalized_to_local Whether routing moved a uniform FLAT access to the LDS pipeline.
  /// @param pre_routing_addresses Original addresses when routing rewrote them.
  /// @param flat_local_lane_mask Requesting FLAT lanes in the LDS aperture half.
  /// @param flat_dds_lane_mask Requesting FLAT lanes in the DDS aperture half.
  /// @param subscriptions Which routed-memory hooks are observed for this wave.
  void report_routed_memory(const Instruction &inst, Wavefront &wf, uint8_t route_tag,
                            uint8_t decoded_route_tag, bool normalized_to_local,
                            std::span<const uint64_t> pre_routing_addresses,
                            uint64_t flat_local_lane_mask, uint64_t flat_dds_lane_mask,
                            ExecutionPluginGroup::MemoryRoutingSubscriptions subscriptions);
  void report_routed_traffic(const Instruction &inst, Wavefront &wf, const RoutedMemoryIssue &issue,
                             uint8_t decoded_route_tag,
                             std::span<const uint64_t> pre_routing_addresses,
                             ExecutionPluginGroup::MemoryRoutingSubscriptions subscriptions);

  /// @brief Fire the on_idle callback if registered.
  void notify_idle() {
    if (on_idle_) {
      on_idle_();
    }
  }

  void notify_pool_ready() {
    if (on_pool_ready_) {
      on_pool_ready_();
    }
  }

  /// @brief Materialize an ISA-specific wavefront when dispatch first uses a slot.
  /// @param wf_id Configured slot index, retained across halt and reuse.
  /// @returns Wavefront owned by the CU for the rest of its lifetime.
  virtual std::unique_ptr<Wavefront> create_wavefront(uint32_t wf_id) = 0;

  Config config_;
  ArithmeticExecution arithmetic_;
  matrix_coexecution::SharedPool *async_pool_ = nullptr;
  GpuMemory *memory_;
  uint32_t wf_size_ = 0;
  uint32_t vgpr_storage_lane_count_ = 0;
  simdojo::MaterializedRegisters<simdojo::VectorReg<64, uint32_t>> vgpr64_;
  simdojo::MaterializedRegisters<simdojo::VectorReg<32, uint32_t>> vgpr32_;
  virtual const uint8_t *lookup_vgpr_data(uint32_t base) const = 0;
  virtual uint8_t *lookup_vgpr_data(uint32_t base) = 0;
  uint32_t vgpr_allocation_block_size_ = 0;
  uint32_t shader_engine_id_ = 0;
  uint32_t shader_engine_cu_index_ = 0;
  uint32_t scratch_slots_per_cu_ = 1;
  uint32_t cus_per_shader_array_ = 0;
  uint32_t shader_engine_cu_count_ = 0;
  uint32_t shader_array_cu_id_ = 0;
  uint32_t scratch_scoreboard_base_ = 0;
  bool sram_ecc_ = false;
  const bool setreg_vgpr_msb_fixup_ = false;
  bool direct_alu_hints_ = false;
  bool uses_registry_decoder_ = true;
  std::unique_ptr<Decoder> decoder_;
  SgprFile sgpr_file_{"sgpr"};
  /// Null slots are idle; materialized waves persist across dispatches.
  std::vector<std::unique_ptr<Wavefront>> wfs_;
  /// Marks a slot whose wavefront holds no shader-engine scratch ID.
  static constexpr uint32_t kNoShaderEngineScratchId = UINT32_MAX;
  /// Per slot, the shader-engine scratch ID its wavefront took, or
  /// kNoShaderEngineScratchId; meaningful only while the slot is live.
  std::vector<uint32_t> shader_engine_scratch_ids_;
  /// One past the highest active slot. Wavefront state transitions maintain this
  /// under @ref wave_state_mutex_, including checkpoint placement and slot reuse.
  /// Waits and debugger stops remain active; only HALTED slots leave the range.
  uint32_t active_slot_limit_ = 0;
  /// Resident waves outside RUNNING and HALTED, under the same lock as active_slot_limit_.
  uint32_t waiting_wfs_ = 0;
  friend class ::rocjitsu::config::Gfx10CheckpointScheduler;
  friend class Wavefront;
  // Low/high halves count active/runnable waves. Publish both in one update
  // so a pause or retirement cannot expose half of an activity transition.
  std::atomic<uint64_t> wave_activity_{0};
  /// @brief Hold the wave-state lock, then notify the CP once it is released.
  /// @details The CP takes hw_queue_mutex_ and then this lock when it dispatches
  /// (handle_doorbell -> dispatch_workgroups -> dispatch_wf), so anything running
  /// under this lock must not reach back into the CP and take hw_queue_mutex_ --
  /// a wave hitting s_endpgm on the engine thread would otherwise close an AB-BA
  /// cycle against a concurrent dispatch or DESTROY_QUEUE. release_wf() therefore
  /// queues its notifications instead of sending them, and the outermost guard
  /// delivers them here, after the lock is dropped. Each thread delivers the
  /// notifications it queued (see notice_owner()). A guard released while its
  /// thread is already delivering this CU's notifications leaves the new ones to
  /// that delivery loop.
  class WaveStateGuard {
  public:
    explicit WaveStateGuard(ComputeUnitCore &cu) : cu_(cu), lock_(cu.wave_state_mutex_) {
      ++cu_.wave_state_depth_;
    }
    WaveStateGuard(const WaveStateGuard &) = delete;
    WaveStateGuard &operator=(const WaveStateGuard &) = delete;
    ~WaveStateGuard() {
      // Inspect while locked. A later producer holds its own outer guard and
      // will flush its notifications; an ordinary instruction has none to send.
      // Stops are published even inside a flush, as only their thread may.
      if (--cu_.wave_state_depth_ == 0 &&
          (!cu_.pending_debug_stops_.empty() || ((cu_.has_pending_execution_notifications() ||
                                                  cu_.notification_flush_hook_for_testing_) &&
                                                 !cu_.flushing_on_this_thread()))) [[unlikely]] {
        unlock_and_flush();
      }
    }

  private:
    RJ_NOINLINE void unlock_and_flush() {
      // Taken while locked, so a guard another thread drops before the flush
      // below cannot publish this thread's stops under locks it holds.
      std::vector<PendingDebugStop> debug_stops;
      debug_stops.swap(cu_.pending_debug_stops_);
      // A flush already running on this thread delivers what is queued meanwhile.
      const bool nested = cu_.flushing_on_this_thread();
      auto hook = nested ? std::function<void()>{}
                         : std::exchange(cu_.notification_flush_hook_for_testing_, {});
      const std::thread::id self = std::this_thread::get_id();
      if (!nested) {
        cu_.flushing_threads_.push_back(self);
      }
      lock_.unlock();
      struct EndFlush {
        ComputeUnitCore &cu;
        std::thread::id self;
        bool nested;
        ~EndFlush() {
          if (!nested) {
            std::lock_guard<std::recursive_mutex> lock(cu.wave_state_mutex_);
            std::erase(cu.flushing_threads_, self);
          }
        }
      } end_flush{cu_, self, nested};
      if (hook) {
        hook();
      }
      // Marking this thread as flushing keeps a guard dropped while publishing
      // from delivering what was queued with the stops ahead of a rollback.
      if (!debug_stops.empty()) {
        cu_.publish_debug_stops(debug_stops);
      }
      if (!nested) {
        cu_.flush_execution_notifications();
      }
    }

    ComputeUnitCore &cu_;
    std::unique_lock<std::recursive_mutex> lock_;
  };

  /// @brief Send the command-processor notifications this thread queued under the
  /// wave-state lock, and those queued outside any WaveStateGuard.
  /// @details Sends queue faults first and loops until none are left, so a fault's
  /// dispatch abort can still turn a completion of the same step into a withdrawal.
  /// Only then sends withdrawals, completions and the capacity event.
  /// @warning Must be called with that lock released; it takes hw_queue_mutex_.
  void flush_execution_notifications();

  /// @brief The thread to deliver a notification queued now.
  /// @details The thread holding a WaveStateGuard, which flushes once it releases
  /// the guard, or no thread, letting any flush send it, when queued without one.
  /// Call under @ref wave_state_mutex_.
  std::thread::id notice_owner() const {
    return wave_state_depth_ > 0 ? std::this_thread::get_id() : std::thread::id{};
  }

  /// @brief Whether this thread is sending this CU's queued notifications.
  /// @details Call under @ref wave_state_mutex_.
  bool flushing_on_this_thread() const {
    return std::ranges::find(flushing_threads_, std::this_thread::get_id()) !=
           flushing_threads_.end();
  }

#ifndef NDEBUG
  /// @brief Asserts that a @ref with_wave_state_locked_unflushed callback queued nothing.
  class UnflushedLockCheck {
  public:
    explicit UnflushedLockCheck(const ComputeUnitCore &cu)
        : cu_(cu), queued_(cu.pending_notification_counts()) {}
    UnflushedLockCheck(const UnflushedLockCheck &) = delete;
    UnflushedLockCheck &operator=(const UnflushedLockCheck &) = delete;
    ~UnflushedLockCheck() {
      const auto queued = cu_.pending_notification_counts();
      for (size_t i = 0; i < queued.size(); ++i) {
        assert(queued[i] <= queued_[i] &&
               "with_wave_state_locked_unflushed must not queue notifications or stops");
      }
    }

  private:
    const ComputeUnitCore &cu_;
    std::array<size_t, 7> queued_;
  };
#endif

  /// @brief Sizes of the queues a WaveStateGuard delivers, debugger stops first.
  /// @details Inspected under @ref wave_state_mutex_.
  std::array<size_t, 7> pending_notification_counts() const {
    return {pending_debug_stops_.size(),
            pending_dispatch_failures_.size(),
            pending_execution_failures_.size(),
            pending_queue_exceptions_.size(),
            pending_wg_completions_.size(),
            pending_wg_withdrawals_.size(),
            pending_capacity_change_ ? size_t{1} : size_t{0}};
  }

  /// @brief Report the step a rolled-back stop had kept from completing.
  /// @details Called under the wave-state lock, as the step loop reports it.
  void complete_suppressed_single_step(Wavefront &wave);

  /// @brief Whether command-processor notifications are pending.
  /// @details Inspected under @ref wave_state_mutex_.
  bool has_pending_execution_notifications() const {
    return !pending_dispatch_failures_.empty() || !pending_queue_exceptions_.empty() ||
           !pending_wg_completions_.empty() || !pending_wg_withdrawals_.empty() ||
           pending_capacity_change_ || !pending_execution_failures_.empty();
  }

  struct PendingQueueException {
    uint32_t queue_id;
    uint32_t process_id;
    uint64_t status;
    Wavefront *wave;
    bool clear_debug_stop_on_success;
    bool retain_failure_for_debugger;
    QueueExceptionDeliveryPolicy delivery_policy;
    /// The thread to deliver it; see notice_owner().
    std::thread::id owner;
  };

  bool enter_trap_handler(Wavefront &wave, uint32_t trap_id);
  void deliver_memory_trap(Wavefront &wave);
  /// @brief Retire the wave's memory-wait obligations at a taken trap entry.
  /// @details Callers check instruction_execution_failed() afterwards.
  void retire_trap_entry_waits(Wavefront &wave);
  bool deliver_rdna_alu_trap(Wavefront &wave, const TrapHandlerConfig &config);
  void enter_trap_handler(Wavefront &wave, const TrapHandlerConfig &config, uint32_t trap_id,
                          uint64_t saved_pc);
  /// @brief Offer an architectural data fault to its owner, otherwise cancel it.
  /// @param issue_pc Original instruction PC, before advancing to the resume PC.
  void handle_memory_access_failure(Wavefront &wf, VmAccessOutcome outcome, uint64_t issue_pc);
  /// @brief Cancel a terminal VM failure and notify the CP without offering it again.
  /// @details A failure that no VM fault reporter covered also aborts the queue:
  /// the CP cancellation does not wake the dispatch's waiter, and ROCr acts on a
  /// memory-violation status only after a VM fault event.
  /// @param issue_pc PC of the failing instruction, for the diagnostic.
  /// @param unreported Static cause of a failure known to have no VM fault
  ///        event, or null to decide from the outcome and the wave's binding.
  void handle_terminal_vm_fault(Wavefront &wf, VmAccessOutcome outcome, uint64_t issue_pc,
                                const char *unreported = nullptr);
  /// @brief Fault a dispatch for an exhausted GWS inactivity budget or a barrier before INIT.
  void fail_gws_wait(Wavefront &wf, const char *reason);

  /// @brief End the functional quantum when only a held wave's launch can make progress.
  /// @details Yields when a resident wave is in PRE_LAUNCH and every other one
  /// that is not paused waits at a barrier or on GWS. Call under the wave-state lock.
  void yield_until_held_wave_launch();

  /// @brief Cancel a fatal decode or execution failure without successful completion.
  /// @param exception_claimed The illegal-instruction handler already owns notification;
  /// do not also publish a queue-abort exception.
  void handle_instruction_failure(Wavefront &wf, const std::string &failure,
                                  bool exception_claimed = false);

  mutable std::recursive_mutex wave_state_mutex_;
  /// @brief Recursion depth of WaveStateGuard on the thread holding the mutex.
  /// @details Only ever touched under @ref wave_state_mutex_, so the value
  /// belongs to whichever thread currently owns it.
  unsigned wave_state_depth_ = 0;
  /// @brief Threads inside unlock_and_flush() for this CU, under @ref wave_state_mutex_.
  std::vector<std::thread::id> flushing_threads_;
  struct PendingWorkgroupNotice {
    RetiredWorkgroup workgroup;
    /// The thread to deliver it; see notice_owner().
    std::thread::id owner;
  };
  /// @brief Workgroups that finished while the wave-state lock was held.
  /// @details Drained by @ref flush_execution_notifications once the lock is dropped.
  std::vector<PendingWorkgroupNotice> pending_wg_completions_;
  /// @brief Placed workgroups a dispatch abort freed while the lock was held.
  /// @details Drained into workgroup_withdrawn() by @ref flush_execution_notifications.
  /// A completion turned into a withdrawal keeps its owner.
  std::vector<PendingWorkgroupNotice> pending_wg_withdrawals_;
  bool pending_capacity_change_ = false;
  struct PendingDispatchFailure {
    uint32_t queue_id = 0;
    uint32_t process_id = 0;
    uint32_t dispatch_id = 0;
    /// Empty for an instruction failure; a value preserves VM-fault reporting.
    std::optional<VmAccessOutcome> vm_outcome;
    /// The thread to deliver it; see notice_owner().
    std::thread::id owner;
  };
  /// @brief Dispatch failures deferred until the wave-state lock is dropped.
  /// @details Drained before workgroup completions so the CP marks failed
  /// dispatches and queues before a completion can publish success.
  std::vector<PendingDispatchFailure> pending_dispatch_failures_;
  struct PendingExecutionFailure {
    uint32_t queue_id;
    uint32_t process_id;
    std::string reason;
    /// The thread to deliver it; see notice_owner().
    std::thread::id owner;
  };
  std::vector<PendingExecutionFailure> pending_execution_failures_;
  /// @brief Publish stops this thread claimed, ahead of its other notifications.
  /// @details Called with the wave-state lock released, while this thread is
  /// marked as flushing this CU. Debugger stops go first: they were published
  /// inline, ahead of anything else the same instruction queued, before
  /// publication moved out from under the lock. A rejected stop's runtime
  /// exception is queued for this thread, so its flush delivers it before the
  /// completions queued with the stops.
  void publish_debug_stops(std::span<const PendingDebugStop> stops);
  /// @brief Runtime queue exceptions raised while the wave-state lock was held.
  /// @details Drained before workgroup completions so an error cannot race a
  /// successful completion from a later instruction.
  std::vector<PendingQueueException> pending_queue_exceptions_;
  /// @brief Debugger stops claimed while the wave-state lock was held.
  /// @details Taken by the outermost WaveStateGuard of the claiming thread
  /// before it unlocks, and published ahead of the other notifications.
  std::vector<PendingDebugStop> pending_debug_stops_;
  std::function<void()> notification_flush_hook_for_testing_;
  std::unique_ptr<WavefrontScheduler> scheduler_ = std::make_unique<OldestFirstScheduler>();
  uint64_t cycle_counter_ = 0;
  uint64_t model_realtime_origin_ = 0;

  L2Cache *l2_;
  L1ScalarCache l1_scalar_;
  L1VectorCache l1_vector_;
  InstructionCache inst_cache_;
  /// Used for clocked issue, direct steps and quanta that don't borrow a worker cache.
  DecodedInstructionCache decoded_inst_cache_;
  /// Locality hints only. Dispatch assigns the entry PC before the VMID,
  /// and a CU can have resident waves from more than one kernel.
  std::atomic<uint64_t> last_entry_pc_{0};
  std::atomic<uint32_t> last_vmid_{0};
  /// Retain one synchronous scalar and one vector payload across static decodes.
  Instruction::RetiredStorage scalar_memory_storage_;
  Instruction::RetiredStorage vector_memory_storage_;
  /// @brief Debug attach/detach transitions seen by set_debug_active().
  std::atomic<uint64_t> inst_cache_debug_epoch_{0};
  /// @brief The epoch this CU's thread has already invalidated the I$ for.
  uint64_t inst_cache_debug_epoch_seen_ = 0;
  /// @brief Dispatch whose launch invalidation the I$ has already taken.
  /// @details Held as 64 bits so the initial value is outside the 32-bit
  /// dispatch-ID space and the first dispatch, including ID 0, still
  /// invalidates.
  uint64_t inst_cache_dispatch_id_ = ~uint64_t{0};
  Lds lds_;
  ImmediateClusterLdsMulticastEngine default_cluster_lds_multicast_engine_;
  ClusterLdsMulticastEngine *cluster_lds_multicast_engine_ = &default_cluster_lds_multicast_engine_;
  uint32_t next_lds_alloc_ = 0; ///< Next free LDS offset for per-WG allocation.
  std::unordered_set<uint64_t> lds_pinned_clusters_;
  ComputeStatistics statistics_;
  ScalarMemPipeline scalar_mem_pipeline_;
  GlobalMemPipeline global_mem_pipeline_;
  LocalMemPipeline local_mem_pipeline_;
  TensorDmaPipeline tensor_dma_pipeline_;
  std::function<void()> on_idle_;       ///< Callback invoked when CU becomes idle.
  std::function<void()> on_pool_ready_; ///< Callback that wakes the CP-owned pool driver.
  /// Callback told of the waves each barrier releases; see set_on_barrier_resolved().
  std::function<void(std::span<Wavefront *>)> on_barrier_resolved_;
  TrapHandlerResolver trap_handler_resolver_;
  TrapAddressUpdater trap_address_updater_;
  DoorbellResolver doorbell_resolver_;
  SendmsgHandler sendmsg_handler_;
  bool external_trap_resolver_ = false;
  bool external_trap_updater_ = false;
  bool external_sendmsg_handler_ = false;
  ShaderTraceHandler shader_trace_handler_;
  std::array<uint32_t, 16> shader_perf_levels_{};
  // A GFX10 clause reserves only its own issue type while another wave can
  // continue issuing instructions of every other type.
  std::array<Wavefront *, 6> clause_owners_{};
  bool can_issue_clause_member(Wavefront &wave, const Instruction &inst, uint32_t encoding);
  ShaderExportHandler shader_export_handler_;
  QueueExceptionHandler queue_exception_handler_;
  TrapCompletionHandler trap_completion_handler_;
  SingleStepHandler single_step_handler_;
  WatchpointHandler watchpoint_handler_;
  IllegalInstHandler illegal_inst_handler_;
  ExecutionFailureHandler execution_failure_handler_;
  MemoryViolationHandler memory_violation_handler_;
  ApertureViolationHandler aperture_violation_handler_;
  AluExceptionHandler alu_exception_handler_;
  WaveReservationHandler wave_reservation_handler_;
  std::atomic<bool> debug_active_{false};
  RetirementHandler retire_;
  simdojo::Event *capacity_event_ = nullptr;
  bool dispatch_worker_owned_ = false;
  const QueueFaultSink *queue_fault_sink_ = nullptr;
  const DebugStopHandler *debug_stop_handler_ = nullptr;
  const ClusterOperations *cluster_ = nullptr;
  /// See set_shader_engine_scratch_operations().
  const ShaderEngineScratchOperations *shader_engine_scratch_ = nullptr;
  std::optional<uint32_t> physical_xcc_id_;
  GpuVm *gpu_vm_ = nullptr;

  /// @brief Instruction-fetch access retained for one run of issue: a CU's
  /// functional quantum or clocked issue cycle.
  /// @details CU, VM and address-space identity prevent reuse across nested dispatches.
  struct InstructionVmSnapshot {
    ComputeUnitCore *compute_unit = nullptr;
    WorkerDecodeCacheScope *worker_cache = nullptr;
    GpuVm *owner = nullptr;
    AddressSpaceHandle address_space{};
    uint32_t vmid = 0;
    std::optional<GpuVmAccess> access{};
  };
  /// The fetch scope owns the snapshot and releases its VM references
  /// before the quantum or issue cycle returns.
  static constinit thread_local InstructionVmSnapshot *instruction_vm_snapshot_;
  /// @brief Restore the enclosing fetch scope after a quantum or nested issue.
  /// @details A null scope prevents nested memory requests from borrowing fetch access.
  class ScopedInstructionVmSnapshot {
  public:
    ScopedInstructionVmSnapshot(InstructionVmSnapshot *&slot, InstructionVmSnapshot *snapshot)
        : slot_(slot), previous_(std::exchange(slot, snapshot)) {}
    ScopedInstructionVmSnapshot(const ScopedInstructionVmSnapshot &) = delete;
    ScopedInstructionVmSnapshot &operator=(const ScopedInstructionVmSnapshot &) = delete;
    ~ScopedInstructionVmSnapshot() { slot_ = previous_; }

  private:
    InstructionVmSnapshot *&slot_;
    InstructionVmSnapshot *previous_;
  };
  /// @brief Batch fetches for one functional quantum or clocked issue cycle.
  class InstructionFetchScope {
  public:
    explicit InstructionFetchScope(ComputeUnitCore &cu)
        : snapshot_{.compute_unit = &cu}, scope_(instruction_vm_snapshot_, &snapshot_) {}
    ~InstructionFetchScope();
    /// Functional workers can reuse decodes across CUs running the same kernel.
    void borrow_worker_cache();

  private:
    const GpuVmAccessBatchGuard vm_access_batch_;
    mutable InstructionVmSnapshot snapshot_;
    ScopedInstructionVmSnapshot scope_;
  };

  std::unordered_map<uint64_t, uint32_t> active_wgs_;

  struct BarrierCounter {
    uint32_t member_count = 0;
    uint32_t signal_count = 0;
    /// The current round. Advances when a round completes and on
    /// S_BARRIER_INIT, which discards the signals counted so far.
    uint64_t generation = 0;
  };
  struct WorkgroupBarriers {
    uint32_t allocated_count = 0;
    std::array<BarrierCounter, kMaxNamedBarriers + 1> named{};
    std::array<BarrierCounter, 2> workgroup{};
  };
  /// Complete the current round of `barrier`, advance its generation and
  /// report the round.
  void finish_barrier_round(BarrierCounter &barrier, uint32_t dispatch_id, uint32_t wg_id,
                            uint8_t completion_bit, uint32_t named_barrier_id = 0);
  std::unordered_map<uint64_t, WorkgroupBarriers> barrier_wgs_;

  /// @brief CU-private fallback GWS store, used when no shared store is injected.
  /// @details GWS state is device-global in hardware (see GwsDevice), so in
  /// production every CU that can run a dispatch shares one injected store (via
  /// set_gws_device). A standalone CU with no injected store falls back to this
  /// embedded instance, so single-CU use needs no wiring. GwsDevice is a friend
  /// so local polling can update this CU's parked waves under its wave lock.
  GwsDevice default_gws_device_;
  /// @brief Pins an injected shared store so it outlives this CU (see
  /// set_gws_device); null while the CU uses its private fallback.
  std::shared_ptr<GwsDevice> gws_device_owner_;
  /// @brief Active GWS store for this CU: the injected shared store when one is
  /// wired, otherwise &default_gws_device_. Never null.
  GwsDevice *gws_device_ = &default_gws_device_;

  uint64_t shared_aperture_base_ = 0;
  uint64_t shared_aperture_limit_ = 0;
  uint64_t private_aperture_base_ = 0;
  uint64_t private_aperture_limit_ = 0;
  bool flat_pointer32_ = false;
  mutable std::mutex vmid_aperture_mutex_;
  std::array<std::optional<ShaderApertures>, 16> vmid_apertures_{};
  // Wave launches using the CU defaults can skip looking through empty banks.
  // Writers publish presence under the mutex. Bank contents still require it.
  std::atomic<bool> guest_apertures_programmed_{false};
  std::atomic<bool> unresolved_aperture_reported_{false};

  std::shared_ptr<ExecutionPluginGroup> plugin_group_ = ExecutionPluginGroup::empty_group();
  bool observes_before_execute_instruction_ = false;
  bool observes_after_execute_instruction_ = false;
  uint64_t after_execute_instruction_flags_ = 0;
  bool observes_async_instruction_issued_ = false;
  bool observes_memory_instruction_routing_ = false;
  bool observes_vgpr_reads_ = false;
  bool observes_vgpr_writes_ = false;
  bool observes_sgpr_reads_ = false;
  bool observes_scalar_register_writes_ = false;
  bool pool_driven_ = false;
  bool has_memory_routing_observers_ = false;
  bool observes_register_access_ = false;
  RoutedMemoryListener *routed_memory_listener_ = nullptr;
  uint64_t memory_wait_diagnostic_count_ = 0;
  // Written only when decoding or executing fails and cleared once reported,
  // so the issue loop does not construct and destroy them per instruction.
  util::StringDiagnostic decode_error_;
  std::string execution_failure_detail_;
  std::vector<waitcheck_detail::ClassifiedEvent> memory_wait_classification_;
  uint64_t xcnt_diagnostic_count_ = 0;
  // Reports come only from the CU issuing thread; helpers must not report.
  std::atomic<uint64_t> isa_diagnostic_count_{0};

  /// @brief Resolve the owner of a physical SGPR from its allocation block.
  /// @details Power-of-two block sizes use a shift on the instruction read path;
  /// other target configurations retain exact division semantics.
  Wavefront *sgpr_owner(uint32_t reg_idx) const {
    const uint32_t block = sgpr_block_shift_ != kVariableSgprBlockShift
                               ? reg_idx >> sgpr_block_shift_
                               : reg_idx / config_.sgprs_per_wf;
    const auto &allocation = sgpr_block_owners_[block];
    return reg_idx < allocation.end ? allocation.owner : nullptr;
  }

  static constexpr uint32_t kVariableSgprBlockShift = std::numeric_limits<uint32_t>::max();
  struct SgprBlockOwner {
    Wavefront *owner = nullptr;
    uint32_t end = 0;
  };
  /// Reverse lookup: SGPR allocation block -> owning wavefront for instruction
  /// observation. One entry per hardware wave slot replaces one pointer per
  /// physical SGPR, while end preserves the physical allocation-block boundary.
  std::vector<SgprBlockOwner> sgpr_block_owners_;
  uint32_t sgpr_block_shift_ = kVariableSgprBlockShift;
  /// Record or clear the owner of one VGPR allocation block.
  /// @param base Allocation-block-aligned physical VGPR base.
  /// @param wf Owning wavefront, or nullptr when the block is freed.
  virtual void set_vgpr_block_owner(uint32_t base, Wavefront *wf) = 0;

  /// @brief Reserve the specified VGPR block when restoring physical register placement.
  virtual int32_t allocate_vgprs_at(uint32_t count, uint32_t block) = 0;
  simdojo::Port *cpl_ = nullptr; ///< Completer port: dispatch activation from CP.
  simdojo::Port *req_ = nullptr; ///< Requester port: L2 cache request (structural).
  uint64_t step_count_ = 0;
  bool functional_yield_requested_ = false;
  bool gws_wait_yield_requested_ = false;
  bool gws_progress_batch_active_ = false;
  // Peer CUs observe the quantum batch; local waiters need progress next step,
  // before that batch is published. The no-waiter fast path drops only local
  // step history, leaving any accumulated peer progress for the quantum flush.
  std::vector<uint32_t> gws_progress_processes_;
  std::vector<uint32_t> gws_step_progress_processes_;

  [[gnu::always_inline]] void record_gws_instruction_progress(uint32_t process_id) {
    if (gws_device_->any_parked()) [[unlikely]] {
      record_parked_gws_progress(process_id);
    }
  }

  RJ_NOINLINE void record_parked_gws_progress(uint32_t process_id) {
    if (std::ranges::find(gws_progress_processes_, process_id) == gws_progress_processes_.end()) {
      gws_progress_processes_.push_back(process_id);
    }
    if (std::ranges::find(gws_step_progress_processes_, process_id) ==
        gws_step_progress_processes_.end()) {
      gws_step_progress_processes_.push_back(process_id);
    }
  }

  void publish_gws_instruction_progress() {
    for (uint32_t process_id : gws_progress_processes_) {
      gws_device_->note_instruction_progress(process_id);
    }
    gws_progress_processes_.clear();
  }

  friend class InstructionComputeUnitView;
  friend class GwsDevice; // Shared GWS store polls only this CU's waiters.
  friend class ::rocjitsu::test::ComputeUnitTestAccess;
  friend class ::rocjitsu::test::KfdCuAtomicTestAccess;
};

// Keep LDS selection available to self-contained execution plugin modules.
inline Lds &Wavefront::lds() { return lds_ ? *lds_ : cu_.lds(); }
inline const Lds &Wavefront::lds() const { return lds_ ? *lds_ : cu_.lds(); }

template <GpuIsa Isa>
util::FailureOr<std::string>
IsaWavefront<Isa>::disassemble_instruction(std::span<const uint32_t> encoding, uint64_t pc,
                                           util::DiagnosticEmitter diagnostic) const {
  return this->cu_.disassemble_instruction(encoding, pc, diagnostic);
}

inline InstructionCache &InstructionComputeUnitView::instruction_cache() {
  return raw_cu().instruction_cache();
}
inline L1ScalarCache &InstructionComputeUnitView::l1_scalar() { return raw_cu().l1_scalar(); }
inline L1VectorCache &InstructionComputeUnitView::l1_vector() { return raw_cu().l1_vector(); }
inline L2Cache *InstructionComputeUnitView::l2() const { return raw_cu().l2(); }
inline Lds &InstructionComputeUnitView::lds() { return raw_cu().lds(); }
inline bool InstructionComputeUnitView::sram_ecc() const { return raw_cu().sram_ecc(); }
inline bool InstructionComputeUnitView::setreg_vgpr_msb_fixup() const {
  return raw_cu().setreg_vgpr_msb_fixup();
}
inline rocjitsu::IsaFamily InstructionComputeUnitView::arch() const { return raw_cu().arch(); }
inline uint64_t InstructionComputeUnitView::host_cpu_flags() const {
  return raw_cu().host_cpu_flags();
}

inline uint64_t InstructionComputeUnitView::arithmetic_flags() const {
  return raw_cu().arithmetic_flags();
}
inline ImageAddressConfig InstructionComputeUnitView::image_address_config() const {
  return raw_cu().image_address_config();
}
inline bool InstructionComputeUnitView::observes_register_access() const {
  return raw_cu().observes_register_access();
}
inline bool InstructionComputeUnitView::debug_active() const { return raw_cu().debug_active(); }
inline uint32_t InstructionComputeUnitView::cus_per_shader_array() const {
  return raw_cu().cus_per_shader_array();
}
inline uint32_t InstructionComputeUnitView::shader_array_id() const {
  auto &cu = raw_cu();
  return cu.cus_per_shader_array_ ? cu.shader_engine_cu_index_ / cu.cus_per_shader_array_ : 0;
}
inline uint32_t InstructionComputeUnitView::shader_array_cu_id() const {
  return raw_cu().shader_array_cu_id();
}
inline uint32_t InstructionComputeUnitView::shader_engine_id() const {
  return raw_cu().shader_engine_id();
}
inline uint32_t InstructionComputeUnitView::shader_engine_cu_count() const {
  return raw_cu().shader_engine_cu_count();
}
inline std::optional<uint32_t> InstructionComputeUnitView::xcc_id() const {
  return raw_cu().xcc_id();
}
inline uint32_t InstructionComputeUnitView::wf_size() const { return raw_cu().wf_size(); }
inline uint32_t InstructionComputeUnitView::sgprs_per_wf() const {
  return raw_cu().config().sgprs_per_wf;
}
inline uint32_t InstructionComputeUnitView::vgpr_allocation_block_size() const {
  return raw_cu().vgpr_allocation_block_size();
}
inline std::string InstructionComputeUnitView::full_path() const { return raw_cu().full_path(); }
inline simdojo::ComponentID InstructionComputeUnitView::id() const { return raw_cu().id(); }
inline simdojo::SimulationEngine *InstructionComputeUnitView::engine() const {
  return raw_cu().engine();
}
inline std::pair<uint64_t, uint64_t> InstructionComputeUnitView::trap_addresses() const {
  const auto &resolve = raw_cu().trap_handler_resolver_;
  const auto config = resolve ? resolve(raw_wavefront()) : std::nullopt;
  return config ? std::pair{config->tba, config->tma} : std::pair<uint64_t, uint64_t>{};
}
inline uint64_t InstructionComputeUnitView::cycle_count() const { return raw_cu().cycle_count(); }
inline void InstructionComputeUnitView::request_functional_yield() {
  raw_cu().request_functional_yield();
}
inline uint64_t InstructionComputeUnitView::shader_cycles() const {
  return raw_cu().cycle_counter_;
}

inline void
InstructionComputeUnitView::wake_sleeping_workgroup(const Wavefront &issuer,
                                                    std::optional<int32_t> named_barrier) {
  raw_cu().wake_sleeping_workgroup(issuer, named_barrier);
}

inline void InstructionComputeUnitView::notify_trap_complete(Wavefront &wf) {
  raw_cu().notify_trap_complete(wf);
}
inline void InstructionComputeUnitView::defer_debug_stop(const PendingDebugStop &stop) {
  raw_cu().defer_debug_stop(stop);
}
inline bool InstructionComputeUnitView::observes_tensor_dma_memory_access() const {
  return raw_cu().plugin_group().observes_tensor_dma_memory_access(raw_wavefront());
}
inline void InstructionComputeUnitView::report_tensor_dma_memory_access(
    const TensorDmaMemoryAccessObservation &access) {
  raw_cu().plugin_group().onAmdgpuTensorDmaMemoryAccess(access, raw_wavefront());
}
inline bool InstructionComputeUnitView::observes_tensor_dma_issue() const {
  return raw_cu().plugin_group().observes_tensor_dma_issue(raw_wavefront());
}
inline void
InstructionComputeUnitView::report_tensor_dma_issue(const TensorDmaIssueObservation &issue) {
  raw_cu().plugin_group().onAmdgpuTensorDmaIssued(issue, raw_wavefront());
}
inline bool InstructionComputeUnitView::observes_lds_barrier_arrival() const {
  return raw_cu().plugin_group().observes_lds_barrier_arrival(raw_wavefront());
}
inline void InstructionComputeUnitView::report_lds_barrier_arrival(
    const LdsBarrierArrivalObservation &arrival) {
  raw_cu().plugin_group().onAmdgpuLdsBarrierArrived(arrival, raw_wavefront());
}

/// @brief Execution-mode-aware compute unit shell.
///
/// @details Adds event-driven activation on top of ComputeUnitCore.
///
/// In FUNCTIONAL mode, execute_quantum() runs up to kFunctionalQuantum
/// instructions, then yields to the simulation event loop. This
/// interleaving ensures forward progress when wavefronts on different
/// CUs synchronize via global memory (e.g., spin-locks, semaphores).
///
/// A model may refine the shell by deriving from it, such as a clocked CU that
/// adds its own pipeline. IsaExecComputeUnit then completes the derived class
/// with the ISA-specific parts; see create_compute_unit().
///
/// @tparam Mode Execution mode (FUNCTIONAL or CLOCKED).
template <simdojo::ExecMode Mode> class ExecComputeUnit : public ComputeUnitCore {
public:
  /// The execution mode this shell drives.
  static constexpr simdojo::ExecMode kExecMode = Mode;

  using ComputeUnitCore::ComputeUnitCore;

  /// @brief Execute work up to the quantum limit, then yield.
  bool execute_quantum() override {
    // A CP continuation event owns pool-driven execution. If the policy changed
    // while a CU tick was already queued, retire that stale driver here.
    if (this->pool_driven()) {
      executing_ = false;
      return false;
    }
    if constexpr (Mode == simdojo::ExecMode::FUNCTIONAL) {
      last_quantum_delay_ = this->run_quantum().next_tick_delay();
    } else {
      /// @todo: Support CLOCKED pipeline cycle.
    }
    if (is_idle()) {
      notify_idle();
      if (is_idle()) {
        executing_ = false;
        return false;
      }
    }
    return true;
  }

  void schedule_work() override {
    // Never wake an idle CU. The CP nudges the CU through the cp->cu.cpl port,
    // gated on has_active_wfs() when sent, but that port carries link latency, so a
    // nudge can arrive a tick after the last wavefront has halted and freed itself.
    // Waking the CU then would run an empty tick with no wave to issue — pure waste.
    // Work is scheduled only when there is work to do.
    //
    // When simulation is running, executing_ and tick_event_ are engine-thread
    // only: dispatch_wf(), the cpl_ handler, and the CP all run on this CU's owning
    // partition. VM creation may also call this after engine attachment but before
    // any simulation worker starts, when it has exclusive access to the queues. A
    // cross-partition call during execution would be an executing_ data race plus
    // an unsynchronized event-queue push.
    //
    // Runnable, not merely active: a wave the debugger has stopped is still
    // resident on this CU, so scheduling work for it would spin the engine
    // against a wave that cannot retire an instruction until the debugger
    // resumes it.
    if (!this->engine()) {
      return;
    }
    if (this->pool_driven()) {
      this->notify_pool_ready();
      return;
    }
    auto now = this->engine()->context(this->partition_id()).current_tick();
    schedule_work_at(now + 1);
  }

  void schedule_work_at(simdojo::Tick tick) override {
    if (this->pool_driven() || executing_ || !this->engine() || !this->has_runnable_wfs()) {
      return;
    }
    executing_ = true;
    schedule_next_tick(tick);
  }

  simdojo::Tick suspend_scheduled_work() override {
    const simdojo::Tick tick = scheduled_tick_;
    scheduled_tick_ = simdojo::kMaxTick;
    ++driver_generation_;
    executing_ = false;
    return tick;
  }

  void schedule_work_async() override {
    if (this->engine()) {
      this->engine()->schedule_event_now(&resume_event_);
    }
  }

private:
  void schedule_next_tick(simdojo::Tick tick) {
    scheduled_tick_ = tick;
    const uintptr_t generation = ++driver_generation_;
    this->schedule_event(&tick_event_, tick,
                         std::make_unique<simdojo::Message>(simdojo::MessageHeader{}, generation));
  }

  // Reschedule by the number of quantum loop iterations taken, not a fixed
  // kFunctionalQuantum: a wavefront that requests a yield after k<kFunctionalQuantum
  // iterations (e.g. s_sleep, vendor-dep retry) resumes at now+k so a peer
  // component's published state is observed promptly rather than leaping a full
  // quantum ahead. Note this counts loop iterations, not instructions issued —
  // step() advances even when every wave is WAITCNT/BARRIER-stalled — so a fully
  // stalled CU still advances by the full quantum. A GWS-only yield explicitly
  // retains that normal polling interval. max(1,...) keeps the event
  // strictly in the future so re-entries never collapse onto one tick.
  simdojo::Event tick_event_{this, simdojo::EventType::TIMER_CALLBACK,
                             [this](simdojo::Tick now, simdojo::Message *message) {
                               if (!message || message->payload() != driver_generation_) {
                                 return;
                               }
                               scheduled_tick_ = simdojo::kMaxTick;
                               if (execute_quantum()) {
                                 schedule_next_tick(now +
                                                    std::max<uint64_t>(1, last_quantum_delay_));
                               }
                             }};
  // Cross-thread debugger resumes first enter this event. Its handler runs on
  // the CU/CP partition and wakes whichever driver currently owns execution.
  simdojo::Event resume_event_{this, simdojo::EventType::TIMER_CALLBACK,
                               [this](simdojo::Tick, simdojo::Message *) {
                                 if (this->pool_driven()) {
                                   this->notify_pool_ready();
                                 } else {
                                   schedule_work();
                                 }
                               }};
  uint64_t last_quantum_delay_ = 0;
  simdojo::Tick scheduled_tick_ = simdojo::kMaxTick;
  uintptr_t driver_generation_ = 0;
  bool executing_ = false;
};

/// @brief ISA-parameterized compute unit owning the typed VGPR register file.
///
/// @details The physical VGPR element uses the architecture's maximum lane
/// count, avoiding unreachable upper-half storage on Wave32-only targets.
/// Materializes wavefront slots as IsaWavefront<Isa> instances on first dispatch.
///
/// The ISA parts complete an execution shell, @p BaseComputeUnit. That is ExecComputeUnit
/// itself, or a class derived from it that refines the shell, so a model's CU
/// class sits between the shell and the ISA in one hierarchy:
///
/// @code
///   ComputeUnitCore
///     +-- ExecComputeUnit<Mode>
///           +-- BaseComputeUnit (optional: a model's CU, e.g. a clocked pipeline)
///                 +-- IsaExecComputeUnit<Mode, Isa, BaseComputeUnit>
/// @endcode
///
/// The ISA parts override the register-file and wavefront-creation virtuals
/// (allocate_vgprs(), read_vgpr(), create_wavefront(), and the like), so
/// @p BaseComputeUnit must not override them: its versions would never run.
///
/// @tparam Mode Execution mode (FUNCTIONAL or CLOCKED).
/// @tparam Isa ISA traits struct satisfying the GpuIsa concept.
/// @tparam BaseComputeUnit ExecComputeUnit<Mode>, or a class derived from it.
template <simdojo::ExecMode Mode, GpuIsa Isa, typename BaseComputeUnit = ExecComputeUnit<Mode>>
class IsaExecComputeUnit : public BaseComputeUnit {
  static_assert(std::is_base_of_v<ExecComputeUnit<Mode>, BaseComputeUnit>,
                "an ISA compute unit completes an ExecComputeUnit of its mode");

public:
  static constexpr bool supports_async_execution =
      Mode == simdojo::ExecMode::FUNCTIONAL && HasAsyncMma<Isa>;

  static_assert(Isa::WF_SIZE_MAX <= 64, "AMDGPU VGPR storage supports at most Wave64");
  using Vgpr = simdojo::VectorReg<Isa::WF_SIZE_MAX, uint32_t>;
  static constexpr uint32_t MAX_ACCVGPR_PHYSICAL_LIMIT =
      Isa::MAX_ACC_VGPRS_PER_WF == 0 ? 0 : ACC_VGPR_OFFSET + Isa::MAX_ACC_VGPRS_PER_WF;
  static constexpr uint32_t MAX_VGPRS_PER_BLOCK =
      std::max(Isa::MAX_ADDRESSABLE_VGPRS_PER_WF, MAX_ACCVGPR_PHYSICAL_LIMIT);
  static constexpr size_t MAX_VGPR_FILE_REGISTERS =
      static_cast<size_t>(Isa::MAX_WF_SLOTS) * MAX_VGPRS_PER_BLOCK;
  static constexpr uint32_t
  effective_vgpr_allocation_block_size(const ComputeUnitCore::Config &config) {
    return std::max(config.vgprs_per_wf, MAX_ACCVGPR_PHYSICAL_LIMIT);
  }
  using VgprFile = simdojo::RegisterFile<Vgpr, simdojo::RegisterFileStorage::SOFTWARE_LAZY,
                                         MAX_VGPR_FILE_REGISTERS>;

  /// @brief Construct an ISA-parameterized compute unit.
  /// @details Internal ISA-specific extensions supply validated configuration;
  /// use ComputeUnitCore::create() for input validation.
  /// @param name Human-readable name (e.g., "cu0").
  /// @param config CU configuration parameters.
  /// @param memory Shared GPU memory (not owned).
  /// @param l2 Shared L2 cache (not owned).
  /// @param base_args Arguments for @p BaseComputeUnit's own state.
  ///                  @p BaseComputeUnit's constructor takes them first,
  ///                  then ExecComputeUnit's.
  template <typename... BaseArgs>
  IsaExecComputeUnit(std::string name, const ComputeUnitCore::Config &config, GpuMemory *memory,
                     L2Cache *l2, BaseArgs &&...base_args)
      : BaseComputeUnit(std::forward<BaseArgs>(base_args)..., std::move(name), config, memory, l2,
                        Isa::WF_SIZE, Isa::WF_SIZE_MAX,
                        effective_vgpr_allocation_block_size(config)) {
    static_assert(!HasAccVgpr<Isa> || Isa::MAX_VGPRS_PER_WF == ACC_VGPR_OFFSET,
                  "AccVGPR allocation base must match execution-side addressing");
    const uint32_t vgprs_per_block = this->vgpr_allocation_block_size();
    vgpr_file_.init(config.num_wf_slots * vgprs_per_block, vgprs_per_block);
    if constexpr (Isa::WF_SIZE_MAX == 64) {
      this->vgpr64_ = vgpr_file_.materialized_registers();
    } else {
      this->vgpr32_ = vgpr_file_.materialized_registers();
    }
    this->sram_ecc_ = Isa::SRAM_ECC;
  }

  /// @returns Lane value from the VGPR file.
  uint32_t read_vgpr(uint32_t reg_idx, uint32_t lane) const override {
    if (reg_idx >= vgpr_file_.total_regs() || lane >= Isa::WF_SIZE_MAX) {
      return 0;
    }
    notify_vgpr_read_by_reg(reg_idx, uint64_t{1} << lane);
    return vgpr_file_[reg_idx][lane];
  }

  uint32_t read_vgpr_storage_bounded(uint32_t reg_idx, uint32_t lane) const override {
    if (reg_idx >= vgpr_file_.total_regs() || lane >= Isa::WF_SIZE_MAX) {
      return 0;
    }
    return vgpr_file_[reg_idx][lane];
  }

  void notify_vgpr_read_by_reg(
      uint32_t reg_idx, uint64_t lane_mask,
      uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const override {
    if (!this->observes_vgpr_reads_) {
      return;
    }
    if (auto *wf = vgpr_owner(reg_idx)) {
      this->notify_vgpr_read(wf, reg_idx, lane_mask, byte_mask);
    }
  }

  void notify_vgpr_write_by_reg(
      uint32_t reg_idx, uint64_t lane_mask,
      uint8_t byte_mask = rocjitsu::ExecutionPlugin::kFullByteMask) const override {
    if (!this->observes_vgpr_writes_) {
      return;
    }
    if (auto *wf = vgpr_owner(reg_idx)) {
      this->notify_vgpr_write(wf, reg_idx, lane_mask, byte_mask);
    }
  }

  const Wavefront *vgpr_owner(uint32_t reg_idx) const override {
    const uint32_t vgprs_per_block = this->vgpr_allocation_block_size();
    if (vgprs_per_block == 0) {
      return nullptr;
    }
    const size_t block = reg_idx / vgprs_per_block;
    return block < ComputeUnitCore::num_wf_slots() ? vgpr_block_owners_[block] : nullptr;
  }

private:
  const Wavefront *vgpr_owner_for_range(uint32_t physical_base,
                                        uint32_t physical_count) const override {
    if (physical_count == 0 || physical_base >= vgpr_file_.total_regs() ||
        physical_count > vgpr_file_.total_regs() - physical_base) {
      return nullptr;
    }
    const Wavefront *owner = vgpr_owner(physical_base);
    return owner && this->owns_vgpr_range(*owner, physical_base, physical_count) ? owner : nullptr;
  }

public:
  void set_vgpr_block_owner(uint32_t base, Wavefront *wf) override {
    const uint32_t vgprs_per_block = this->vgpr_allocation_block_size();
    assert(vgprs_per_block != 0 && base % vgprs_per_block == 0);
    const size_t block = base / vgprs_per_block;
    assert(block < ComputeUnitCore::num_wf_slots());
    vgpr_block_owners_[block] = wf;
  }

  /// @brief Write a value to the VGPR file.
  void write_vgpr(uint32_t reg_idx, uint32_t lane, uint32_t val) override {
    if (reg_idx >= vgpr_file_.total_regs() || lane >= Isa::WF_SIZE_MAX) {
      return;
    }
    auto &reg = vgpr_file_[reg_idx];
    reg[lane] = val;
    if constexpr (Isa::WF_SIZE_MAX == 64) {
      if (this->arch() == IsaFamily::Rdna1 || this->arch() == IsaFamily::Rdna2) {
        const Wavefront *wf = vgpr_owner(reg_idx);
        if (wf && wf->shared_vgprs().contains(reg_idx)) {
          reg[lane ^ 32] = val;
        }
      }
    }
  }

private:
  const uint8_t *lookup_vgpr_data(uint32_t base) const override {
    return reinterpret_cast<const uint8_t *>(&vgpr_file_[base]);
  }

  uint8_t *lookup_vgpr_data(uint32_t base) override {
    return reinterpret_cast<uint8_t *>(&vgpr_file_[base]);
  }

public:
  void copy_raw_vgprs_to(uint32_t base, uint32_t count,
                         std::span<std::byte> destination) const override {
    vgpr_file_.copy_to(base, count, destination);
  }

  void restore_raw_vgprs_into_zeroed_storage(uint32_t base, uint32_t count,
                                             std::span<const std::byte> source) override {
    vgpr_file_.copy_nonzero_from(base, count, source);
  }

  /// @brief Return the VGPR register file (typed, only on concrete CU).
  /// @returns Const reference to the VGPR register file.
  const VgprFile &vgpr_file() const { return vgpr_file_; }

  /// @brief Return a mutable reference to the VGPR register file.
  /// @returns Mutable reference to the VGPR register file.
  VgprFile &vgpr_file() { return vgpr_file_; }

protected:
  std::unique_ptr<Wavefront> create_wavefront(uint32_t wf_id) override {
    return std::make_unique<IsaWavefront<Isa>>(*this, wf_id);
  }

  /// @returns Base index of the allocated VGPR block, or -1 on failure.
  int32_t allocate_vgprs(uint32_t count) override { return vgpr_file_.allocate(count); }

  int32_t allocate_vgprs_at(uint32_t count, uint32_t block) override {
    return vgpr_file_.allocate(count, block);
  }

  /// @brief Return allocated VGPRs to the free pool.
  void free_vgprs(uint32_t base) override {
    vgpr_file_.free(base);
    set_vgpr_block_owner(base, nullptr);
  }

  uint32_t free_vgpr_blocks() const override { return vgpr_file_.free_block_count(); }

  void for_each_raw_vgpr_impl(uint32_t base, uint32_t count, const void *context,
                              ComputeUnitCore::RawVgprVisitor visitor) const override {
    static_assert(sizeof(Vgpr) == Isa::WF_SIZE_MAX * sizeof(uint32_t),
                  "VectorReg must be layout-compatible with raw lane storage");
    vgpr_file_.for_each(base, count, [&](const Vgpr &reg) {
      visitor(context,
              {reinterpret_cast<const uint32_t *>(&reg), static_cast<size_t>(Isa::WF_SIZE_MAX)});
    });
  }

private:
  VgprFile vgpr_file_{"vgpr"};
  /// One owner per register-file allocation block. Every VGPR in a block has
  /// the same owner, so a per-register reverse map would duplicate each pointer
  /// by the allocation block's register count. The array is sized by wave slots
  /// because the register file currently contains exactly one allocation block per slot.
  std::array<Wavefront *, Isa::MAX_WF_SLOTS> vgpr_block_owners_{};
};

} // namespace amdgpu
} // namespace rocjitsu
