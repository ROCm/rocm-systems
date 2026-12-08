////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2025, Advanced Micro Devices, Inc. All rights reserved.
//
// Developed by:
//
//                 AMD Research and AMD HSA Software Development
//
//                 Advanced Micro Devices, Inc.
//
//                 www.amd.com
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to
// deal with the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
//  - Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimers.
//  - Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimers in
//    the documentation and/or other materials provided with the distribution.
//  - Neither the names of Advanced Micro Devices, Inc,
//    nor the names of its contributors may be used to endorse or promote
//    products derived from this Software without specific prior written
//    permission.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR
// OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
// ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS WITH THE SOFTWARE.
//
////////////////////////////////////////////////////////////////////////////////

#ifndef HSA_RUNTIME_CORE_INC_AMD_BLIT_SDMA_H_
#define HSA_RUNTIME_CORE_INC_AMD_BLIT_SDMA_H_

#include <mutex>
#include <stdint.h>
#include <initializer_list>
#include <utility>
#include <vector>

#include "core/inc/amd_gpu_agent.h"
#include "core/inc/blit.h"
#include "core/inc/runtime.h"
#include "core/inc/signal.h"
#include "core/util/utils.h"

namespace rocr {
namespace AMD {

class BlitSdmaBase : public core::Blit {
 public:
  static const size_t kQueueSize;
  static const size_t kCopyPacketSize;
  static const size_t kMaxSingleCopySize;
  static const size_t kMaxSingleFillSize;
  virtual bool isSDMA() const override { return true; }

  /// @brief True if SDMA on this ISA has the linear swap copy packet (gfx94x and gfx125+).
  /// Used by BlitSdma::Init and HSA_AMD_AGENT_INFO_MEMORY_COPY_PROPERTIES.
  static bool IsaSupportsSwap(int32_t major, int32_t minor) {
    return (major == 9 && minor >= 4) || (major == 12 && minor >= 5);
  }

  /// @brief True if SDMA on this ISA has the linear wait/signal-indirect copy packet (gfx125+).
  /// Used by BlitSdma::Init and HSA_AMD_AGENT_INFO_MEMORY_COPY_PROPERTIES.
  static bool IsaSupportsIndirectCopy(int32_t major, int32_t minor) {
    return major == 12 && minor >= 5;
  }

  virtual hsa_status_t Initialize(const core::Agent& agent, bool use_xgmi,
                                  size_t linear_copy_size_override, int rec_engine) = 0;
  virtual hsa_status_t SubmitCopyRectCommand(const hsa_amd_memory_copy_rect_ptr_t* srcs,
                                             const hsa_amd_memory_copy_rect_ptr_t* dsts,
                                             const hsa_dim3_t* ranges, uint16_t num_rects,
                                             std::vector<core::Signal*>& dep_signals,
                                             core::Signal& out_signal) = 0;

  virtual hsa_status_t SubmitCommand(const void* cmds, size_t cmd_size, uint64_t size,
                                     const std::vector<core::Signal*>& dep_signals,
                                     core::Signal& out_signal, std::vector<core::Signal*>& gang_signals) = 0;

  virtual hsa_status_t SubmitLinearCopyBroadcastCommand(
      const std::vector<void*>& dsts, const void* src, size_t size,
      std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal) = 0;

  /// @brief Multicast (one source, N destinations) linear copy.  Only valid
  /// when MulticastSupported() is true.  When @p profiling_enabled, the plain
  /// multicast packet is submitted through the classic prologue/copy/epilogue
  /// path so start/end timestamps are collected.  Otherwise it fuses the GCR
  /// invalidate prologue, poll+copy+signal, and the GCR writeback + mailbox
  /// epilogue into a single ring reservation: dep_signals[0] folds into the
  /// first chunk's packet WAIT, only the final chunk's inline SIGNAL
  /// decrements out_signal (a single decrement, no host pre-load of the
  /// count), and any remaining dep_signals are emitted as poll commands.
  virtual hsa_status_t SubmitLinearCopyMulticastCommand(
      const std::vector<void*>& dsts, const void* src, size_t size,
      std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      bool profiling_enabled) = 0;

  virtual bool BroadcastSupported() const = 0;
  virtual bool MulticastSupported() const = 0;
  virtual bool PlatformAtomicSupport() const = 0;
  virtual bool IsGfx125Plus() const = 0;

  /// @brief True when a wait on (value, mask) fits one poll packet on this engine.
  bool MemoryWaitEncodable(uint64_t value, uint64_t mask) const {
    if (IsGfx125Plus()) return true;
    bool low_only, high_only;
    ClassifyMemoryWaitDword(value, mask, &low_only, &high_only);
    return low_only || high_only;
  }

 protected:
  /// @brief Shared with MemoryWaitEncodable so the POLL_REGMEM one-dword rule cannot drift:
  /// without the GFX12.5 64-bit poll, the masked compare must fit entirely in one 32-bit half.
  static void ClassifyMemoryWaitDword(uint64_t value, uint64_t mask, bool* low_only,
                                      bool* high_only) {
    *low_only = (mask >> 32) == 0 && (value >> 32) == 0;
    *high_only = static_cast<uint32_t>(mask) == 0 && static_cast<uint32_t>(value) == 0;
  }

 public:
  /// @brief Largest destination count the multicast packet can describe.  Its
  /// num_of_destination field is 10 bits holding (count - 1), so 1024 is the
  /// most that encodes without truncating the field and corrupting the packet.
  /// This is a property of the packet, not of the agent: a broadcast with more
  /// destinations is routed to fan-out instead, so it does not lower what
  /// HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS reports.
  static constexpr size_t kMaxMulticastDsts = 1u << 10;  // 1024

  /// @brief Maximum byte count a single linear copy packet can describe
  /// (the 30-bit count field, ~1 GiB).  Larger copies are split into multiple
  /// chunked packets; both the plain (BuildCopyCommand) and fused WaitSignal
  /// WaitSignal builders chunk internally. The indirect WaitSignal packet is the lone
  /// exception - it has no offset field, so callers must reject indirect copies
  /// larger than this limit.
  virtual size_t MaxSingleLinearCopySize() const = 0;

  /// @brief Single-doorbell WaitSignal copy for gfx125+ single copies.
  /// Emits [GCR invalidate when useGCR] + dep polls + N WaitSignal copy
  /// packets + [GCR writeback when useGCR] + [mailbox fence + trap when
  /// out_signal has a mailbox], all in one ring reservation.
  /// On the unprofiled path only the first copy packet carries an inline
  /// WAIT and only the last an inline SIGNAL, giving out_signal a single
  /// decrement.
  /// When profiling is enabled, every dependency is polled before the start
  /// SDMA timestamp, the end timestamp follows the copy packets, the packets
  /// carry no inline WAIT or SIGNAL, and out_signal completes after the end
  /// timestamp via an atomic decrement, or a 64-bit fence write when platform
  /// atomics are unavailable.
  virtual hsa_status_t SubmitLinearCopyBodyWaitSignal(
      void* dst, const void* src, size_t size,
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      bool fused_notify = true) = 0;

  /// @brief Unified prologue: dep polls, HDP flush, start timestamp, GCR
  /// invalidate, and prologue_signal decrement — emitted conditionally based on
  /// @p fused_bodies and the internal profiling_enabled() state.
  ///   WaitSignal + !profiling: only GCR invalidate + prologue_signal dec
  ///     (bodies WAIT on deps themselves).
  ///   Classic packets or profiling: dep polls + HDP flush +
  ///     [start timestamp] + GCR + dec.
  /// A size check queues nothing and reports, through @p reserve_bytes, the
  /// largest reservation the submission can take: every dependency polled.
  virtual hsa_status_t SubmitPrologue(
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      core::Signal& prologue_signal,
      bool fused_bodies, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) = 0;

  /// @brief Unified epilogue: drain the engine groups, GCR writeback, end
  /// timestamp (if profiling), a single decrement of @p out_signal, mailbox +
  /// trap interrupt.
  /// @param rendezvous_signals  Signals the engine groups complete on; each is
  ///   polled for 0. With platform atomics this is one shared counter owned by
  ///   the fan-out operation and initialised to the group count; without them
  ///   it is one signal per group, each fenced to 0 by its group. It is never
  ///   the caller's completion signal: that signal may be shared with other
  ///   operations of the same batch, so the epilogue only decrements it, once.
  /// A size check queues nothing and reports, through @p reserve_bytes, the
  /// largest reservation the submission can take.
  /// @return HSA_STATUS_ERROR_INVALID_ARGUMENT if rendezvous_signals is empty.
  virtual hsa_status_t SubmitEpilogue(
      core::Signal& out_signal,
      const std::vector<core::Signal*>& rendezvous_signals, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) = 0;

  /// @brief True when the fused coordinator must emit a trailing epilogue
  /// section after its body packets - a cache writeback, a profiling end
  /// timestamp, or a completion interrupt. The fan-out operation allocates an
  /// internal rendezvous signal whenever an epilogue exists, because the
  /// epilogue has to wait for the bodies without observing the caller's
  /// completion signal.
  virtual bool FanOutEpilogueRequired(const core::Signal& out_signal) const = 0;

  /// @brief Single-doorbell fused submission for the coordinator engine: packs
  /// prologue (if needed) + body entries + epilogue into one ring reservation.
  /// Saves 1-2 doorbells vs separate Submit{Prologue,Bodies,Epilogue} calls when
  /// the coordinator engine also carries body entries.
  /// @return HSA_STATUS_ERROR_INVALID_ARGUMENT without 64-bit platform atomics.
  ///   The body packets signal with a 64-bit atomic sub, and the ops of a batch
  ///   share out_signal, so a fence cannot complete it: it would overwrite the
  ///   other ops' decrements.
  /// @param prologue_signal  If non-null, prologue logic fires this signal after
  ///   dep handling; other engines' bodies can poll on it.
  /// @param rendezvous_signal  If non-null, an epilogue is emitted: it waits for
  ///   the other engine groups on this signal and then decrements @p out_signal
  ///   exactly once. The coordinator's own body packets never signal it, so the
  ///   coordinator never waits on its own contribution. Null only when the
  ///   coordinator is the sole engine group and no epilogue is required, in
  ///   which case the final body packet's decrement of @p out_signal is already
  ///   the single permitted touch.
  /// @param rendezvous_count  Number of engine groups that decrement
  ///   @p rendezvous_signal, that is, the groups on engines other than the
  ///   coordinator's. Zero means the epilogue emits no poll at all, because the
  ///   coordinator's body packets already precede it in ring order.
  /// @param body_deps  Dependencies for the body WaitSignal packets on this ring.
  ///   When prologue is on the same ring, these are satisfied in-order (the wait
  ///   resolves immediately), but are still encoded for packet correctness.
  /// @param size_check_only  Only report whether the submission fits the ring; queue nothing.
  /// @param reserve_bytes  If non-null on a size check, receives the ring bytes it would reserve.
  virtual hsa_status_t SubmitFusedCoordinator(
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      core::Signal* prologue_signal,
      core::Signal* rendezvous_signal,
      uint32_t rendezvous_count,
      hsa_amd_memory_copy_op_type_t op,
      const std::vector<void*>& dsts,
      const std::vector<const void*>& srcs,
      const std::vector<size_t>& sizes_a,
      const std::vector<size_t>& sizes_b,
      bool indirect_src, bool indirect_dst,
      const std::vector<core::Signal*>& body_deps, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) = 0;

  /// @brief Unified body submission: one ring reservation (one doorbell) for all
  /// entries in an engine group.  Dispatches internally to copy / swap / indirect
  /// packet builders based on @p op. The first packet waits on dep_signals[0],
  /// the final packet decrements out_signal, and middle packets carry neither
  /// WAIT nor SIGNAL; dep_signals[1..] are leading 64b polls.
  ///
  /// @p out_signal is the completion target of this engine group alone. The
  /// fan-out operation passes its internal rendezvous signal here whenever more
  /// than the one decrement is needed, so that a completion signal shared with
  /// other operations of the same batch is never used as a group counter.
  ///
  /// Entries are gathered directly from the caller's master @p dst_list /
  /// @p src_list / @p size_list arrays via @p indices, avoiding per-engine
  /// temporary copies at the call site.
  /// @param indices  Master-list indices of the entries this engine handles.
  /// @param dep_signals  Dependency signals. On the fused (gfx125+) path this may
  ///   be empty. On the classic (non-gfx125+) path it must be non-empty:
  ///   dep_signals[0] is the prologue signal polled before the copies; returns
  ///   HSA_STATUS_ERROR_INVALID_ARGUMENT if empty on the classic path.
  /// @param body_signal  When non-null (!platform_atomic_support_ classic path),
  ///   the body fences this signal to 0 on completion instead of atomic-
  ///   decrementing out_signal.  Caller allocates one per engine group.
  /// @param dst_size_list  Optional per-entry dst-side swap sizes (null = symmetric).
  /// @param size_check_only  Only report whether the submission fits the ring; queue nothing.
  /// @param reserve_bytes  If non-null on a size check, receives the ring bytes it would reserve.
  virtual hsa_status_t SubmitBodies(
      hsa_amd_memory_copy_op_type_t op,
      void* const* dst_list,
      const void* const* src_list,
      const size_t* size_list,
      const std::vector<uint32_t>& indices,
      bool indirect_src, bool indirect_dst,
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      core::Signal* body_signal = nullptr,
      const size_t* dst_size_list = nullptr, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) = 0;

  /// @brief Poll user memory until (*addr & mask) <function> value holds, after
  /// @p dep_signals; decrements @p out_signal when satisfied.
  virtual hsa_status_t SubmitMemoryWait(void* addr, uint32_t function, uint64_t value,
                                        uint64_t mask,
                                        const std::vector<core::Signal*>& dep_signals,
                                        core::Signal& out_signal) = 0;

  /// @brief 64-bit write/add/sub of @p data to user memory after @p dep_signals;
  /// decrements @p out_signal when done. SIGNAL_NONE skips the memory update.
  /// When profiling, @p ts_src's start timestamp becomes @p out_signal's.
  /// A non-null @p reserve_bytes takes an upper bound of its ring reservation
  /// instead, and nothing is submitted.
  virtual hsa_status_t SubmitMemorySignal(void* addr, uint32_t operation, uint64_t data,
                                          const std::vector<core::Signal*>& dep_signals,
                                          core::Signal& out_signal,
                                          core::Signal* ts_src = nullptr,
                                          uint64_t* reserve_bytes = nullptr) = 0;

  /// @brief Upper bound of the ring bytes SubmitCommand reserves for @p cmd_size
  /// bytes of commands after @p num_dep_signals dependencies.
  virtual uint64_t CommandReserveBound(size_t cmd_size, size_t num_dep_signals,
                                       const core::Signal& out_signal,
                                       size_t num_gang_signals = 0) = 0;

  /// @brief Wait, linear copy and signal in one submission after @p dep_signals;
  /// decrements @p out_signal when done. Function/operation 0 skips that step.
  virtual hsa_status_t SubmitLinearCopyWaitSignal(
      void* dst, const void* src, size_t size, void* wait_addr, uint32_t wait_function,
      uint64_t wait_value, uint64_t wait_mask, void* signal_addr, uint32_t signal_operation,
      uint64_t signal_data, std::vector<core::Signal*>& dep_signals, core::Signal& out_signal) = 0;

  /// @brief False where SDMA polls are emulated on the host, or for signals
  /// without 64-bit platform atomics.
  virtual bool MemoryWaitSignalSupported(bool has_signal) const = 0;

  virtual bool SwapSupported() const = 0;
  virtual bool NativeAsymmetricSwapSupported() const = 0;

  /// @brief Operand alignment of the native swap packet this engine emits.
  /// gfx125+ swaps are always built by BuildWaitSignalSwapCommand (the fused
  /// and per-engine wait/signal paths), whose packet needs 32 bytes whatever
  /// the blit's scope support; earlier swap-capable engines use the legacy
  /// 64-byte packet from BuildSwapCopyCommand.
  virtual size_t SwapAlignment() const = 0;
  virtual bool IndirectCopySupported() const = 0;
  virtual bool UsesGCR() const = 0;
};

/// @brief SDMA ring space one batch copy call may take while it carries
/// dependencies. Engaged on the calling thread for the call's duration;
/// every SDMA ring reservation of the call is charged against it.
class SdmaRingBudget {
 public:
  explicit SdmaRingBudget(bool engaged);
  ~SdmaRingBudget();
  SdmaRingBudget(const SdmaRingBudget&) = delete;
  SdmaRingBudget& operator=(const SdmaRingBudget&) = delete;

  /// @brief The budget engaged on the calling thread, or nullptr.
  static SdmaRingBudget* Current();

  /// @brief Charges one reservation of @p bytes on @p ring. Returns false and
  /// charges nothing if the reservation could wait on this call's own POLL.
  bool Charge(const BlitSdmaBase* ring, uint64_t bytes) noexcept;

  /// @brief Charges every reservation of one op before any is taken, so a
  /// refused op queues nothing. Those reservations then draw on this charge.
  bool Admit(const std::vector<std::pair<const BlitSdmaBase*, uint64_t>>& reservations) noexcept;

  /// @brief Returns the admitted bytes an op's reservations did not draw.
  void Settle() noexcept;

  /// @brief Charges reservations a later step of the call takes on @p ring, so
  /// every reservation before that step is checked with them counted.
  bool Hold(const BlitSdmaBase* ring, std::initializer_list<uint64_t> reservations) noexcept;

  /// @brief While @p on, reservations draw on the bytes Hold charged.
  void DrawHeld(bool on) noexcept { draw_held_ = on; }

  /// @brief Returns the held bytes on @p ring that no reservation drew.
  void ReleaseHeld(const BlitSdmaBase* ring) noexcept;

 private:
  struct Ring {
    const BlitSdmaBase* ring;
    uint64_t sum;      // Bytes charged, prepaid included.
    uint64_t max;      // Largest single reservation.
    uint64_t count;    // Reservations charged.
    uint64_t prepaid;  // Admitted bytes not yet drawn.
    uint64_t held;     // Held bytes not yet drawn.
  };
  static bool Fits(const Ring& r);

  SdmaRingBudget* prev_;
  bool engaged_;
  bool draw_held_ = false;
  std::vector<Ring> rings_;
};

template <bool useGCR, bool scopeFields> class BlitSdma : public BlitSdmaBase {
 public:
  BlitSdma();

  virtual ~BlitSdma() override;

  /// @brief Initialize a User Mode SDMA Queue object. Input parameters specify
  /// properties of queue being created.
  ///
  /// @param agent Pointer to the agent that will execute the PM4 commands.
  ///
  /// @return hsa_status_t
  virtual hsa_status_t Initialize(const core::Agent& agent, bool use_xgmi,
                                  size_t linear_copy_size_override, int rec_eng) override;

  /// @brief Marks the queue object as invalid and uncouples its link with
  /// the underlying compute device's control block. Use of queue object
  /// once it has been release is illegal and any behavior is indeterminate
  ///
  /// @note: The call will block until all packets have executed.
  ///
  /// @return hsa_status_t
  virtual hsa_status_t Destroy() override;

  /// @brief Submit a linear copy command to the queue buffer.
  ///
  /// @param dst Memory address of the copy destination.
  /// @param src Memory address of the copy source.
  /// @param size Size of the data to be copied.
  virtual hsa_status_t SubmitLinearCopyCommand(void* dst, const void* src,
                                               size_t size) override;

  /// @brief Submit a linear copy command to the the underlying compute device's
  /// control block. The call is non blocking. The memory transfer will start
  /// after all dependent signals are satisfied. After the transfer is
  /// completed, the out signal will be decremented.
  ///
  /// @param dst Memory address of the copy destination.
  /// @param src Memory address of the copy source.
  /// @param size Size of the data to be copied.
  /// @param dep_signals Arrays of dependent signal.
  /// @param out_signal Output signal.
  /// @param gang_signals Array of gang signals.
  virtual hsa_status_t SubmitLinearCopyCommand(
      void* dst, const void* src, size_t size,
      std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal, std::vector<core::Signal*>& gang_signals) override;

  virtual hsa_status_t SubmitCopyRectCommand(const hsa_amd_memory_copy_rect_ptr_t* srcs,
                                             const hsa_amd_memory_copy_rect_ptr_t* dsts,
                                             const hsa_dim3_t* ranges, uint16_t num_rects,
                                             std::vector<core::Signal*>& dep_signals,
                                             core::Signal& out_signal) override;

  /// @brief Submit a broadcast linear copy command. Copies from a single source
  /// to multiple destinations using SDMA broadcast packets (2 dsts per packet).
  /// If the destination count is odd, the last destination uses a regular
  /// linear copy packet. Large transfers are broken into size-chunked packets.
  ///
  /// @param dsts Vector of destination memory addresses.
  /// @param src Memory address of the copy source.
  /// @param size Size of the data to be copied to each destination.
  /// @param dep_signals Arrays of dependent signal.
  /// @param out_signal Output signal.
  hsa_status_t SubmitLinearCopyBroadcastCommand(
      const std::vector<void*>& dsts, const void* src, size_t size,
      std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal) override;

  hsa_status_t SubmitLinearCopyMulticastCommand(
      const std::vector<void*>& dsts, const void* src, size_t size,
      std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      bool profiling_enabled) override;

  /// @brief Submit a linear fill command to the queue buffer
  ///
  /// @param ptr Memory address of the fill destination.
  /// @param value Value to be set.
  /// @param count Number of uint32_t element to be set to the value.
  virtual hsa_status_t SubmitLinearFillCommand(void* ptr, uint32_t value,
                                               size_t count) override;

  virtual hsa_status_t EnableProfiling(bool enable) override;

  virtual uint64_t PendingBytes() override;
  virtual bool Idle() override;
  virtual void GangLeader(bool gang_leader) override { gang_leader_ = gang_leader; }
  virtual bool GangLeader() const override { return gang_leader_; }
  bool BroadcastSupported() const override { return broadcast_supported_; }
  bool MulticastSupported() const override { return multicast_supported_; }
  bool PlatformAtomicSupport() const override { return platform_atomic_support_; }
  bool IsGfx125Plus() const override { return is_gfx125plus_; }
  size_t MaxSingleLinearCopySize() const override {
    return max_single_linear_copy_size_ ? max_single_linear_copy_size_ : kMaxSingleCopySize;
  }

  hsa_status_t SubmitLinearCopyBodyWaitSignal(
      void* dst, const void* src, size_t size,
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      bool fused_notify = true) override;

  hsa_status_t SubmitPrologue(
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      core::Signal& prologue_signal,
      bool fused_bodies, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) override;

  hsa_status_t SubmitEpilogue(
      core::Signal& out_signal,
      const std::vector<core::Signal*>& rendezvous_signals, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) override;

  bool FanOutEpilogueRequired(const core::Signal& out_signal) const override;

  hsa_status_t SubmitFusedCoordinator(
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      core::Signal* prologue_signal,
      core::Signal* rendezvous_signal,
      uint32_t rendezvous_count,
      hsa_amd_memory_copy_op_type_t op,
      const std::vector<void*>& dsts,
      const std::vector<const void*>& srcs,
      const std::vector<size_t>& sizes_a,
      const std::vector<size_t>& sizes_b,
      bool indirect_src, bool indirect_dst,
      const std::vector<core::Signal*>& body_deps, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) override;

  hsa_status_t SubmitBodies(
      hsa_amd_memory_copy_op_type_t op,
      void* const* dst_list,
      const void* const* src_list,
      const size_t* size_list,
      const std::vector<uint32_t>& indices,
      bool indirect_src, bool indirect_dst,
      const std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal,
      core::Signal* body_signal = nullptr,
      const size_t* dst_size_list = nullptr, bool size_check_only = false,
      uint64_t* reserve_bytes = nullptr) override;

  hsa_status_t SubmitMemoryWait(void* addr, uint32_t function, uint64_t value, uint64_t mask,
                                const std::vector<core::Signal*>& dep_signals,
                                core::Signal& out_signal) override;

  hsa_status_t SubmitMemorySignal(void* addr, uint32_t operation, uint64_t data,
                                  const std::vector<core::Signal*>& dep_signals,
                                  core::Signal& out_signal, core::Signal* ts_src = nullptr,
                                  uint64_t* reserve_bytes = nullptr) override;

  uint64_t CommandReserveBound(size_t cmd_size, size_t num_dep_signals,
                               const core::Signal& out_signal,
                               size_t num_gang_signals = 0) override;

  hsa_status_t SubmitLinearCopyWaitSignal(void* dst, const void* src, size_t size, void* wait_addr,
                                          uint32_t wait_function, uint64_t wait_value,
                                          uint64_t wait_mask, void* signal_addr,
                                          uint32_t signal_operation, uint64_t signal_data,
                                          std::vector<core::Signal*>& dep_signals,
                                          core::Signal& out_signal) override;

  bool MemoryWaitSignalSupported(bool has_signal) const override {
    return !sw_poll_workaround_ && (!has_signal || platform_atomic_support_);
  }

  bool SwapSupported() const override { return swap_supported_; }
  bool NativeAsymmetricSwapSupported() const override { return false; }
  size_t SwapAlignment() const override;
  bool IndirectCopySupported() const override { return indirect_copy_supported_; }
  bool UsesGCR() const override { return useGCR; }

 private:
  /// @brief Acquires the address into queue buffer where a new command
  /// packet of specified size could be written. The address that is
  /// returned is guaranteed to be unique even in a multi-threaded access
  /// scenario. This function is guaranteed to return a pointer for writing
  /// data into the queue buffer.
  ///
  /// @param cmd_size Command packet size in bytes.
  ///
  /// @param curr_index (output) Index to pass to ReleaseWriteAddress.
  ///
  /// @return pointer into the queue buffer where a PM4 packet of specified size
  /// could be written. NULL if input size is greater than the size of queue
  /// buffer.

  char* AcquireWriteAddress(uint32_t cmd_size, uint64_t& curr_index);

  void UpdateWriteAndDoorbellRegister(uint64_t curr_index, uint64_t new_index);

  /// @brief Updates the Write Register of compute device to the end of
  /// SDMA packet written into queue buffer. The update to Write Register
  /// will be safe under multi-threaded usage scenario. Furthermore, updates
  /// to Write Register are blocking until all prior updates are completed
  /// i.e. if two threads T1 & T2 were to call release, then updates by T2
  /// will block until T1 has completed its update (assumes T1 acquired the
  /// write address first).
  ///
  /// @param curr_index Index passed back from AcquireWriteAddress.
  ///
  /// @param cmd_size Command packet size in bytes.
  void ReleaseWriteAddress(uint64_t curr_index, uint32_t cmd_size);

  /// @brief Writes NO-OP words into queue buffer in case writing a command
  /// causes the queue buffer to wrap.
  ///
  /// @param curr_index Index to begin padding from.
  void PadRingToEnd(uint64_t curr_index);

  uint32_t WrapIntoRing(uint64_t index);
  bool CanWriteUpto(uint64_t upto_index);

  /// @brief Build fence command
  void BuildFenceCommand(char* fence_command_addr, uint32_t* fence,
                         uint32_t fence_value);

  /// @brief Build Hdp Flush command
  void BuildHdpFlushCommand(char* cmd_addr);

  void BuildCopyCommand(char* cmd_addr, uint32_t num_copy_command, void* dst,
                        const void* src, size_t size);

  void BuildBroadcastCopyCommand(char* cmd_addr, uint32_t num_copy_command,
                                 void* dst1, void* dst2, const void* src, size_t size);

  void BuildMulticastCopyCommand(char* cmd_addr, uint32_t num_copy_command,
                                 const std::vector<void*>& dsts, const void* src, size_t size);

  void BuildMulticastWaitSignalCopyCommand(
      char* cmd_addr, uint32_t num_copy_command,
      const std::vector<void*>& dsts, const void* src, size_t size,
      const core::Signal* wait_signal, core::Signal* signal_signal,
      bool boundary_wait_signal);

  void BuildSwapCopyCommand(char* cmd_addr, uint32_t num_copy_command,
                            void* addr_a, void* addr_b, size_t size);

  void BuildCopyRectCommand(const std::function<void*(size_t)>& append,
                            const hsa_pitched_ptr_t* dst, const hsa_dim3_t* dst_offset,
                            const hsa_pitched_ptr_t* src, const hsa_dim3_t* src_offset,
                            const hsa_dim3_t* range);

  void BuildFillCommand(char* cmd_addr, uint32_t num_fill_command, void* ptr, uint32_t value,
                        size_t count);

  void BuildPollCommand(char* cmd_addr, void* addr, uint32_t reference, uint32_t mask = 0xffffffff,
                        uint32_t func = 0x3);

  void BuildPoll64bCommand(char* cmd_addr, void* addr, uint64_t reference,
                           uint64_t mask = UINT64_MAX, uint32_t func = 0x3);

  void BuildFence64bCommand(char* cmd_addr, void* fence_addr, uint64_t fence_value);

  void BuildWaitSignalCopyCommand(char* cmd_addr, uint32_t num_copy_command,
                                  void* dst, const void* src, size_t size,
                                  const core::Signal* wait_signal,
                                  core::Signal* signal_signal,
                                  bool boundary_wait_signal);

  void BuildWaitSignalSwapCommand(char* cmd_addr, uint32_t num_copy_command,
                                  void* addr_a, void* addr_b,
                                  size_t size_a, size_t size_b,
                                  const core::Signal* wait_signal,
                                  core::Signal* signal_signal);

  void BuildWaitSignalIndirectCopyCommand(
      char* cmd_addr,
      void* dst, const void* src, size_t size,
      bool indirect_src, bool indirect_dst,
      const core::Signal* wait_signal,
      core::Signal* signal_signal);

  void BuildAtomicDecrementCommand(char* cmd_addr, void* addr);

  void BuildAtomicCommand(char* cmd_addr, void* addr, uint32_t operation, uint64_t data);

  // User-memory wait/signal packets; *cmd_size is 0 for ALWAYS/NONE.
  hsa_status_t BuildMemoryWaitCommand(char* cmd_addr, void* addr, uint32_t function, uint64_t value,
                                      uint64_t mask, size_t* cmd_size);
  hsa_status_t BuildMemorySignalCommand(char* cmd_addr, void* addr, uint32_t operation,
                                        uint64_t data, size_t* cmd_size);

  void BuildGetGlobalTimestampCommand(char* cmd_addr, void* write_address);

  void BuildTrapCommand(char* cmd_addr, uint32_t event_id);

  void BuildGCRCommand(char* cmd_addr, bool invalidate);

  hsa_status_t SubmitCommand(const void* cmds, size_t cmd_size, uint64_t size,
                             const std::vector<core::Signal*>& dep_signals,
                             core::Signal& out_signal,
                             std::vector<core::Signal*>& gang_signals) override;

  hsa_status_t SubmitBlockingCommand(const void* cmds, size_t cmd_size, uint64_t size);

  // Agent object owning the SDMA engine.
  GpuAgent* agent_;

  /// Base address of the Queue buffer at construction time.
  char* queue_start_addr_;

  // Pending bytes tracking
  // bytes_written_ is indexed with wrapped command queue indices (which are in bytes).
  // The data_ index corresponding to a command queue index is the first uint64_t index which begins
  // in the packet area.  All packets have a header & at least one address so must be larger than 12
  // bytes, thus this index always exists.
  std::mutex reservation_lock_;
  uint64_t bytes_queued_;
  class {
   public:
    // Indexed by wrapped command queue indices (offsets).
    uint64_t& operator[](uint32_t index) { return data_[convert(index)]; }

    void resize(size_t size) { data_.resize(convert(size)); }

    void fill(uint32_t start, uint32_t stop, uint64_t value) {
      for (uint32_t i = convert(start); i < convert(stop); i++) {
        data_[i] = value;
      }
    }

   private:
    uint32_t convert(uint32_t index) { return (index + sizeof(uint64_t) - 1) / sizeof(uint64_t); }

    std::vector<uint64_t> data_;
  } bytes_written_;

  // Internal signals for blocking APIs
  core::unique_signal_ptr signals_[2];
  std::mutex lock_;
  bool parity_;

  /// Queue resource descriptor for doorbell, read
  /// and write indices
  HsaQueueResource queue_resource_;

  // Monotonic ring indices, in bytes, tracking written and submitted commands.
  uint64_t cached_reserve_index_;
  uint64_t cached_commit_index_;


  static const uint32_t swap_copy_command_size_;

  static const uint32_t fill_command_size_;

  static const uint32_t fence_command_size_;

  static const uint32_t poll_command_size_;

  static const uint32_t flush_command_size_;

  static const uint32_t atomic_command_size_;

  static const uint32_t timestamp_command_size_;

  static const uint32_t trap_command_size_;

  static const uint32_t fence_64b_command_size_;

  static const uint32_t poll_64b_command_size_;

  uint32_t gcr_command_size();
  uint32_t linear_copy_command_size();
  uint32_t broadcast_copy_command_size();

  // Max copy size of a single linear copy command packet.
  size_t max_single_linear_copy_size_;

  /// Max total copy size supported by the queue.
  size_t max_total_linear_copy_size_;

  /// Max count of uint32_t of a single fill command packet.
  size_t max_single_fill_size_;

  /// Max total fill count supported by the queue.
  size_t max_total_fill_size_;

  /// True if platform atomic is supported.
  bool platform_atomic_support_;

  /// True if sDMA supports HDP flush
  bool hdp_flush_support_;

  /// True if SDMA blit is gang leader
  bool gang_leader_;

  /// True if SDMA blit is ganged
  bool is_ganged_;

  /// Minimum submission size in bytes.
  size_t min_submission_size_;

  /// Cached at init to avoid pointer chasing in the hot path.
  bool needs_kmt_doorbell_;
  bool sdma_wait_idle_;
  bool is_dxg_;
  bool enable_sdma_hdp_flush_;
  bool sw_poll_workaround_;

  /// Bytes libhsakmt appends to the ring on every doorbell for its progress-fence
  /// epilogue (Windows/DXG native SDMA user queue); every reservation must include them.
  /// 0 on all other paths. See HsaNodeProperties::NativeSDMAEpilogueBytes.
  uint32_t sdma_epilogue_bytes_;

  volatile uint64_t* queue_wptr_;
  volatile uint64_t* queue_rptr_;
  volatile uint64_t* queue_doorbell_;

  /// True if SDMA supports broadcast linear copy (one src -> two dst).
  bool broadcast_supported_;

  /// True if SDMA supports multicast linear copy (one src -> N dst), gfx125+.
  bool multicast_supported_;

  /// True for gfx125+ (major=12 minor>=5): multicast, wait/signal packets, 64b poll/fence.
  bool is_gfx125plus_;

  /// True if SDMA supports linear swap copy (gfx94x and gfx125+).
  bool swap_supported_;

  /// True if SDMA supports the linear wait/signal-indirect copy packet (gfx125+).
  bool indirect_copy_supported_;
};


typedef BlitSdma<false, false> BlitSdmaV4;

// SDMA is connected to gL2.
typedef BlitSdma<true, false> BlitSdmaV5;

// SDMA ops are done by DACC Backend so LINEAR_COPY and CONSTANT_FILL ops are
// not cached in GL2, so GCR cache invalidate/writeback packets are not needed
// (useGCR=false); the per-packet scope fields (scopeFields=true) handle
// coherency instead.
// SDMA ops support NPD field (no prior dependency)
// SDMA OSS v7.1
typedef BlitSdma<false, true> BlitSdmaV6;

}  // namespace amd
}  // namespace rocr

#endif  // header guard
