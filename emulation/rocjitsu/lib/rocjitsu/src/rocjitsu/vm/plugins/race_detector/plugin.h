// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"

#include "rocjitsu/isa/instruction_snapshot.h"
#include "rocjitsu/vm/plugins/kernel_dispatch_info.h"
#include "rocjitsu/vm/plugins/race_detector/core/event_registry.h"
#include "rocjitsu/vm/plugins/race_detector/core/global_history.h"
#include "rocjitsu/vm/plugins/race_detector/core/interval_set.h"
#include "rocjitsu/vm/plugins/race_detector/core/race_detector.h"
#include "rocjitsu/vm/plugins/race_detector/core/types.h"
#include "rocjitsu/vm/plugins/race_detector/core/wave_race_state.h"
#include "rocjitsu/vm/plugins/register_hazard_observation.h"
#include "rocjitsu/vm/plugins/workgroup_trace.h"

#include <atomic>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocjitsu::plugins::race_detector {

struct MarkedInstruction {
  InstructionSnapshot instruction;
  int wave;
  int lane; // -1 for no lane: a scalar access or a tensor DMA transfer.
  std::optional<uint32_t> workgroup = std::nullopt;
};

/// Retains the last N pushed values. Elements are never default-constructed.
template <typename T, size_t N> class RingBuffer {
public:
  void push(const T &val) {
    if (data_.size() < N) {
      data_.push_back(val);
    } else {
      data_[head_] = val;
    }
    head_ = (head_ + 1) % N;
  }

  /// Element i in insertion order; 0 is the oldest retained element.
  /// Entries start at index 0 while filling; once full, head_ is the oldest entry.
  const T &operator[](size_t i) const { return data_[data_.size() < N ? i : (head_ + i) % N]; }
  size_t size() const { return data_.size(); }

private:
  std::vector<T> data_;
  size_t head_ = 0;
};

/// @brief Return the memory instruction recorded as the exact conflict.
/// Returns failure if the detector no longer holds the conflicting event.
util::FailureOr<MarkedInstruction> findConflict(const RaceViolation &, RaceDetector &);

inline constexpr size_t kTraceHistorySize = 256;
/// Default instruction context before formatTrace elides the middle of a report.
inline constexpr size_t kDefaultTraceContext = 128;

/// Instruction context for another wave's conflict when the reporting wave never
/// ran the conflicting instruction.
inline constexpr size_t kOtherWaveTraceContext = 16;

/// @brief Format the reporting wave's trace in execution order.
/// @details Mark the first matching same-wave conflict and the last matching
/// current access by PC and encoding. Identical
/// producer executions are not distinguished. A conflict from another wave, or
/// one no longer retained, is printed separately before the trace. For another
/// wave's conflict, the trace starts at the reporting wave's latest execution of
/// the same instruction, or shows the last min(kOtherWaveTraceContext, context_instructions)
/// instructions when it has none. Longer spans keep their beginning and end,
/// plus synchronization and control-flow instructions. Context counts executed
/// instructions before consecutive identical unmarked s_nops are compacted.
/// Disassemble only printed rows. Returns failure when `disassemble` fails.
/// The callback must not throw.
/// A nonzero `code_base` prints each PC relative to the code object's load
/// address, matching the addresses llvm-objdump shows for that code object.
/// @pre A same-wave conflict must not follow the current access in the trace.
/// @pre context_instructions is between 2 and kTraceHistorySize, inclusive.
util::FailureOr<std::string> formatTrace(
    const RingBuffer<InstructionSnapshot, kTraceHistorySize> &trace,
    const std::function<util::FailureOr<std::string>(const InstructionSnapshot &)> &disassemble,
    std::optional<MarkedInstruction> conflict, MarkedInstruction access,
    size_t context_instructions = kDefaultTraceContext, uint64_t code_base = 0);

/// @brief Format `pc`, followed by its code object address when `code_base` is
/// known, for example "0x7f00000a3cc (code object 0xa3cc)".
std::string formatCodePc(uint64_t pc, uint64_t code_base);

/// @brief Describe a violation: the hazard direction, the current access at
/// `access_pc`, the conflicting event, and that event's completion and
/// synchronization observed by the detector, with counter names for `arch`.
/// PCs include their code object address when `code_base` is nonzero.
/// Returns failure with a diagnostic for unavailable or retired events, unknown
/// memory operations, or an architecture without a wait-counter model.
util::FailureOr<std::string> formatRaceDescription(const RaceViolation &violation,
                                                   const EventRegistry &events, uint64_t access_pc,
                                                   rocjitsu::IsaFamily arch,
                                                   util::DiagnosticEmitter diagnostic = {},
                                                   uint64_t code_base = 0);

struct RaceWavefrontState : WavefrontState {
  /// The wave's most recently issued instructions, oldest first. Each entry owns
  /// a copy of its encoding, so reports can disassemble it after the code is
  /// rewritten or unmapped.
  RingBuffer<InstructionSnapshot, kTraceHistorySize> trace;
  // Aliases this wave's state while owning the whole workgroup detector. Peers
  // keep an ended wave's history alive until the last wave releases it.
  std::shared_ptr<WaveRaceState> race_state;
  struct LdsOperandRead {
    uint32_t address;
    uint32_t bytes;
    uint32_t lane;
  };
  std::vector<LdsOperandRead> lds_operand_reads;

  /// The event of the tensor transfer the wave is executing, until the
  /// transfer's barrier arrival, if it has one, attaches its cell to it.
  EventId tensor_transfer;

  struct MixedLdsAccess {
    struct Lane {
      int address;
      int lane;
      int bytes;
      uint8_t atomic_bytes;
    };
    /// The FLAT instruction whose LDS lanes are pending.
    const Instruction *instruction = nullptr;
    EventId event;
    MemoryOrderClass order;
    bool reads;
    bool writes;
    /// The access is a load, so it acquires the completed phases of the LDS
    /// barrier cells it reads.
    bool acquires_barrier_cells = false;
    std::vector<Lane> lanes;
    IntervalSet intervals;
    /// For the LDS flush check: the pending store or atomic, the first flush
    /// its wave issued after that access, and the flush's instruction, which
    /// identifies the flush if its issue is cancelled.
    std::optional<InstructionSnapshot> flush_writer;
    EventId flush_after;
    const Instruction *flush_after_instruction = nullptr;
  };
  std::optional<MixedLdsAccess> mixed_lds;

  // An inline image query takes a counter position only after execution succeeds.
  std::optional<amdgpu::WaitCounterType> image_query_counter;

  /// Register hazards of the instruction the wave is executing, one report per
  /// access direction. Reads and writes can alternate, as in v_swaprel_b32,
  /// and an image instruction's data or feedback is checked after it executes.
  std::vector<amdgpu::RegisterHazardObservation> register_reads;
  std::vector<amdgpu::RegisterHazardObservation> register_writes;
};

class RaceDetectorPlugin : public ExecutionPlugin,
                           public AmdgpuDispatchCancellationObserver,
                           public AmdgpuTrapEntryObserver,
                           public AmdgpuImplicitMemoryWaitObserver,
                           public AmdgpuRegisterHazardObserver,
                           public AmdgpuImageFeedbackObserver,
                           public AmdgpuRoutedMemoryIssueObserver,
                           public AmdgpuMixedFlatLdsObserver,
                           public AmdgpuMemoryCancellationObserver,
                           public AmdgpuNamedBarrierThresholdObserver {
public:
  RaceDetectorPlugin();
  /// @param config_json Plugin JSON with an optional integer trace_context in
  ///        [2, kTraceHistorySize] and booleans lds_waw and lds_flush (both default
  ///        to false). Checking for missing flushes on loads into LDS requires both.
  ///        A positive global_max_records enables bounded gfx1250 global checking.
  ///        trace selects a dispatch and workgroup, with optional event filters.
  ///        Null or empty uses the defaults.
  /// Returns failure with a diagnostic for malformed configuration.
  util::Result initialize(const char *config_json, util::DiagnosticEmitter diagnostic = {});
  ~RaceDetectorPlugin() override;

  bool observes_sgpr_reads() const override { return false; }
  bool observes_vgpr_reads() const override { return false; }
  bool observes_vgpr_writes() const override { return false; }
  bool observes_scalar_register_writes() const override { return false; }
  uint64_t after_execute_instruction_flags() const override { return WAITCNT | SOFTWARE_TRAP; }
  bool observes_tensor_dma_issue() const override { return true; }
  bool observes_lds_barrier_arrival() const override { return true; }
  /// Skip waves without race state, including slots between a halt and the
  /// next workgroup dispatch, when other plugins may read their registers.
  bool observes_hot_hooks_for_wavefront(const amdgpu::Wavefront *wf) const override;

  void onAmdgpuDispatchPacketProcessed(const KernelDispatchInfo &info) override;
  void onAmdgpuDispatchExecutionEnd(uint32_t dispatch_id) override;
  void onAmdgpuDispatchCancelled(uint32_t dispatch_id) override;
  void onAmdgpuWorkgroupCompleted(uint32_t dispatch_id, uint32_t wg_id) override;

  void onAmdgpuWorkgroupDispatched(uint32_t dispatch_id, uint32_t wg_id,
                                   uint32_t physical_vgpr_count, uint32_t physical_sgpr_count,
                                   std::span<amdgpu::Wavefront *> wavefronts) override;

  void onAmdgpuWavefrontHalted(amdgpu::Wavefront &wf) override;

  void onAmdgpuWavefrontCancelled(amdgpu::Wavefront &wf) override;

  void onAmdgpuRegisterHazard(const amdgpu::RegisterHazardObservation &hazard,
                              const amdgpu::Wavefront &wf) override;
  void onAmdgpuImageFeedbackQualified(const Instruction &inst, amdgpu::Wavefront &wf) override;
  void onAmdgpuMixedFlatLdsAccess(const Instruction &inst, amdgpu::Wavefront &wf) override;
  void onAmdgpuMemoryAccessCancelled(const Instruction &inst, amdgpu::Wavefront &wf) override;
  void onAmdgpuRoutedMemoryIssue(const amdgpu::RoutedMemoryIssue &access, const Instruction &inst,
                                 amdgpu::Wavefront &wf) override;

  bool observes_lds_direct_reads() const override { return true; }
  void onAmdgpuLdsDirectRead(const amdgpu::Wavefront &wf, uint32_t address, uint32_t bytes,
                             uint32_t lane) override;

  /// Register an issued tensor DMA instruction's LDS side as an event on TENSORCNT.
  void onAmdgpuTensorDmaIssued(const amdgpu::TensorDmaIssueObservation &issue,
                               const amdgpu::Wavefront &wf) override;
  void onAmdgpuLdsBarrierArrived(const amdgpu::LdsBarrierArrivalObservation &arrival,
                                 const amdgpu::Wavefront &wf) override;

  void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const Instruction &inst,
                                        amdgpu::Wavefront &wf) override;

  void onAmdgpuAfterExecuteInstruction(uint64_t pc, const Instruction &inst,
                                       amdgpu::Wavefront &wf) override;

  void onAmdgpuTrapEntered(amdgpu::Wavefront &wf) override;
  void onAmdgpuImplicitMemoryWait(amdgpu::Wavefront &wf, const amdgpu::WaitFields &fields) override;

  void onAmdgpuNamedBarrierThreshold(const amdgpu::Wavefront &wf, uint32_t id,
                                     NamedBarrierThresholdChange change) override;
  void onAmdgpuBarrierSignaled(const amdgpu::Wavefront &wf, const BarrierRound &round) override;
  void onAmdgpuBarrierStateRead(const amdgpu::Wavefront &wf, const BarrierRound &round) override;

  void onAmdgpuBarrierRoundCompleted(std::span<amdgpu::Wavefront *> notified,
                                     std::span<amdgpu::Wavefront *> armed,
                                     const BarrierRound &round) override;

  void onAmdgpuBarrierWaitPassed(const amdgpu::Wavefront &wf, const BarrierRound &round) override;

  std::string getSummary() const;

private:
  size_t trace_context_ = kDefaultTraceContext;
  bool initialization_failed_ = false;
  bool lds_waw_ = false;
  uint32_t global_max_records_ = 0;
  uint64_t global_overflows_ = 0;
  enum TraceEvent : uint8_t { TraceLds = 1, TraceWait = 2, TraceBarrier = 4, TraceInstruction = 8 };
  static constexpr uint8_t kDefaultTraceEvents = TraceLds | TraceWait | TraceBarrier;
  std::optional<TraceWorkgroup> workgroup_trace_;
  uint8_t trace_events_ = kDefaultTraceEvents;

  bool traces(const amdgpu::Wavefront &wf) const {
    return workgroup_trace_ && workgroup_trace_->matches(wf);
  }
  bool traces(const amdgpu::Wavefront &wf, TraceEvent event) const {
    return (trace_events_ & event) && traces(wf);
  }
  void writeLdsTrace(const amdgpu::Wavefront &wf, WaveId wave, const Instruction &inst,
                     std::string_view access, const IntervalSet &intervals);

  /// A register report is made once per instruction and access direction.
  struct RegisterSite {
    uint64_t consumer_pc;
    bool write;

    auto operator<=>(const RegisterSite &) const = default;
  };

  struct DispatchReports {
    std::string kernel_name{kUnknownKernelIdentity};
    std::string kernel_symbol{kUnknownKernelIdentity};
    std::set<uint64_t> lds_pcs;
    std::shared_ptr<GlobalHistory> global_history;
    bool global_nv_skipped = false;
    std::set<std::tuple<uint64_t, uint64_t, std::string_view>> global_sites;
    std::set<RegisterSite> register_sites;
    /// (copy PC, writer PC) of reported MISSING_FLUSH blocks.
    std::set<std::pair<uint64_t, uint64_t>> missing_flush_sites;
    /// The kernel's entry address, or 0 when unknown.
    uint64_t entry_pc = 0;
  };

  RaceWavefrontState *get_state(const amdgpu::Wavefront &wf) {
    return static_cast<RaceWavefrontState *>(wf.plugin_state(slot_index()));
  }
  RaceWavefrontState *get_state(const amdgpu::Wavefront *wf) {
    return wf ? get_state(*wf) : nullptr;
  }
  /// The wave's race state, or nullptr for a wave this plugin does not track.
  /// For hooks that are not filtered by observes_hot_hooks_for_wavefront().
  WaveRaceState *tracked_race_state(const amdgpu::Wavefront &wf) {
    return wf.has_plugin_state(slot_index()) ? get_state(wf)->race_state.get() : nullptr;
  }
  void release_wave_state(amdgpu::Wavefront &wf) { wf.clear_plugin_state(slot_index()); }
  /// Report and clear the register hazards collected in `pending`.
  void flushRegisterHazards(const amdgpu::Wavefront &wf,
                            std::vector<amdgpu::RegisterHazardObservation> &pending);

  void commitGlobalIssue(const amdgpu::Wavefront &wf, RaceWavefrontState &state);
  void reportGlobalConflict(const amdgpu::Wavefront &wf, const RaceWavefrontState &state,
                            const GlobalConflict &conflict);

  // The caller holds report_mutex_ while emitting a record and updating the totals.
  void writeReport(uint32_t dispatch, const DispatchReports &reports, std::string_view space,
                   bool write, int index, int wave, int lane, Dim3d workgroup,
                   std::string_view conflict, std::string_view fields, std::string_view details);
  mutable std::mutex report_mutex_;
  std::unordered_map<uint32_t, DispatchReports> dispatch_reports_;
  // The CP drains queued cluster completions before workgroup completions.
  // Keep a halted member's counted release through that interval. All access
  // is under the plugin group's infrequent-callback lock.
  struct DrainingMember {
    uint32_t cluster_base;
    std::shared_ptr<WaveRaceState> last_wave;
  };
  std::map<std::pair<uint32_t, uint32_t>, DrainingMember> draining_members_;
  uint64_t reports_emitted_ = 0;
  uint64_t observations_suppressed_ = 0;

  /// Check gfx1250 copies for a missing LDS flush; set by the "lds_flush" option.
  bool lds_flush_ = false;
  /// Set once a workgroup enables the check; only CDNA 5 workgroups do.
  std::atomic<bool> lds_flush_checked_ = false;
  uint64_t missing_flush_reports_ = 0;
  /// Report the earlier writes that need a flush before `instruction`, a copy of `bytes`.
  void check_lds_flush(const amdgpu::Wavefront &wf, const InstructionSnapshot &instruction,
                       const IntervalSet &bytes);
};

} // namespace rocjitsu::plugins::race_detector
