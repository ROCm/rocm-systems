////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2020, Advanced Micro Devices, Inc. All rights reserved.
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

#ifndef HSA_RUNTIME_CORE_INC_AMD_BLIT_KERNEL_H_
#define HSA_RUNTIME_CORE_INC_AMD_BLIT_KERNEL_H_

#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <vector>
#include <atomic>
#include <cstddef>
#include <stdint.h>

#include "core/inc/blit.h"
#include "core/inc/signal.h"

namespace rocr {
namespace AMD {
class BlitKernel;

/// @brief Reserves, before any is written, every blit queue packet a batch copy call with
/// dependencies writes on a queue that carries one of its dependency barriers. Those barriers
/// stop the queue until the caller releases them after return, so later packets of the call
/// must not wait for room behind them.
class BlitQueueBudget {
 public:
  explicit BlitQueueBudget(bool engaged);
  /// Fills reserved slots no submission took with no-op packets, so the queue never stalls.
  ~BlitQueueBudget();
  BlitQueueBudget(const BlitQueueBudget&) = delete;
  BlitQueueBudget& operator=(const BlitQueueBudget&) = delete;

  /// @brief The budget engaged on the calling thread, or nullptr.
  static BlitQueueBudget* Current();

  /// @brief Records one op's @p num_packet packets, @p num_kernarg of them dispatches, that
  /// @p blit will write. @p gated is ignored unless @p fallback; every other op of a gated
  /// call is reserved. @p fallback marks an op whose own submission always writes unreserved
  /// regardless of this call's outcome here (a host-waited copy, which never takes a batch
  /// call's reserved slots);
  /// Reserve() refuses a queue that mixes this with a gated op instead of reserving it, because
  /// Reserve() always runs before that op submits, so its own write would land physically after
  /// an unwritten reservation on the same queue and can never catch up to release it.
  hsa_status_t Plan(BlitKernel* blit, uint64_t num_packet, uint32_t num_kernarg, uint64_t bytes,
                    bool gated, bool fallback = false);

  /// @brief Has Reserve host-wait on @p deps once the call is known to fit, before it reserves.
  void WaitBeforeReserve(const std::vector<core::Signal*>* deps) { wait_deps_ = deps; }

  /// @brief True if this call will reserve slots on @p queue.
  bool Gates(const hsa_queue_t* queue) const;

  /// @brief Reserves the planned packets of each queue holding a gated one. Never waits for ring
  /// room: a queue's packets from more than one op exceeding one reservation, or any gated queue
  /// lacking room right now, fails the whole call and reserves nothing.
  hsa_status_t Reserve();

  enum class TakeResult {
    kUnreserved,  ///< The queue has no reservation; write the packets unreserved.
    kTaken,       ///< @p index and @p kernarg_first hold the reserved slots.
    kMismatch     ///< The plan missed this submission; fail it rather than wait for room.
  };

  /// @brief Hands @p blit the next @p num_packet reserved slots on its queue and @p num_kernarg
  /// kernarg slots.
  TakeResult Take(BlitKernel* blit, uint64_t num_packet, uint32_t num_kernarg, uint64_t* index,
                  uint32_t* kernarg_first);

  /// @brief Take on the calling thread's engaged budget; kUnreserved when none is engaged.
  static TakeResult TakeFrom(BlitKernel* blit, uint64_t num_packet, uint32_t num_kernarg,
                             uint64_t* index, uint32_t* kernarg_first);

  /// @brief Suspends the engaged budget for a submission the host waits on before returning.
  class Pause {
   public:
    Pause();
    ~Pause();
    Pause(const Pause&) = delete;
    Pause& operator=(const Pause&) = delete;

   private:
    BlitQueueBudget* saved_;
  };

 private:
  struct Participant {
    BlitKernel* blit;
    uint32_t kernargs;
    uint64_t bytes;
    uint32_t kernarg_first;
    uint32_t kernargs_taken;
  };

  struct Queue {
    const hsa_queue_t* queue;
    std::vector<Participant> participants;
    uint64_t packets;
    uint32_t ops;
    bool gated;
    bool reserved;
    bool failed;
    uint64_t start;
    uint64_t cursor;
    bool fallback;
  };

  /// Writes no-op packets into the queue's untaken reserved slots and releases them.
  static void Seal(Queue& queue) noexcept;

  BlitQueueBudget* prev_;
  bool engaged_;
  const std::vector<core::Signal*>* wait_deps_ = nullptr;
  std::vector<Queue> queues_;
};

/// @brief Marks one API call that can submit more than once, such as a batch copy call with
/// several ops, or one op served by a copy followed by a completion barrier. While it is open on
/// the calling thread, a kernel-blit reservation may fail on a stalled ring only until some part
/// of the call has been submitted. After that, every later reservation of the call waits for room
/// for as long as it takes, as it did before the bound existed, because failing then would leave
/// the submitted part running against the caller's buffers while the completion signal never
/// reaches 0. A scope opened inside another scope joins the outermost one.
class BlitCallScope {
 public:
  BlitCallScope();
  ~BlitCallScope();
  BlitCallScope(const BlitCallScope&) = delete;
  BlitCallScope& operator=(const BlitCallScope&) = delete;

  /// @brief True when a scope is open on the calling thread and part of its call is submitted.
  static bool Submitted();

  /// @brief Records that part of the open call is submitted. Does nothing without an open scope.
  static void MarkSubmitted();

 private:
  bool outermost_;
};

class BlitKernel : public core::Blit {
 public:
  explicit BlitKernel(core::Queue* queue);
  virtual ~BlitKernel() override;

  /// @brief Initialize a blit kernel object.
  ///
  /// @param agent Pointer to the agent that will execute the AQL packets.
  ///
  /// @return hsa_status_t
  hsa_status_t Initialize(const core::Agent& agent);

  /// @brief Marks the blit kernel object as invalid and uncouples its link with
  /// the underlying AQL kernel queue. Use of the blit object
  /// once it has been release is illegal and any behavior is indeterminate
  ///
  /// @note: The call will block until all AQL packets have been executed.
  ///
  /// @return hsa_status_t
  virtual hsa_status_t Destroy() override;

  /// @brief Submit an AQL packet to perform vector copy. The call is blocking
  /// until the command execution is finished.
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

  /// @brief Submit an AQL packet to perform memory fill. The call is blocking
  /// until the command execution is finished.
  ///
  /// @param ptr Memory address of the fill destination.
  /// @param value Value to be set.
  /// @param count Number of uint32_t element to be set to the value.
  virtual hsa_status_t SubmitLinearFillCommand(void* ptr, uint32_t value,
                                               size_t count) override;

  virtual hsa_status_t EnableProfiling(bool enable) override;

  virtual uint64_t PendingBytes() override;

  virtual void GangLeader(bool gang_leader) override {}
  virtual bool GangLeader() const override { return false; }

  /// @brief The compute-shader blit is the swap fallback wherever the matching
  /// shader is built for the agent's ISA. Initialize() registers a kernel only
  /// when its shader exists, so presence is the capability.
  bool SupportsSwapCopyCommand() const override {
    return kernels_.count(KernelType::SwapCopy) != 0;
  }

  /// @brief Submit a batch of swap copy commands. Entries and oversized
  /// entries are split across dispatches; all of them share @p out_signal.
  virtual hsa_status_t SubmitSwapCopyCommand(
      uint32_t num_entries, void* const* addr_a_list, void* const* addr_b_list,
      const size_t* size_list, std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal) override;

  /// Keep the base class' single-pair convenience overload visible; declaring
  /// the N-entry override above would otherwise hide it for callers holding a
  /// BlitKernel rather than a core::Blit.
  using core::Blit::SubmitSwapCopyCommand;

  /// @brief Submit a broadcast copy. Destinations past what one dispatch can
  /// drive are split across further dispatches, all sharing @p out_signal.
  virtual hsa_status_t SubmitBroadcastCopyCommand(
      const void* src, void* const* dst_list, uint32_t num_destinations,
      size_t size, std::vector<core::Signal*>& dep_signals,
      core::Signal& out_signal) override;

  /// @brief Decrement @p out_signal on the GPU via a dependency-free BARRIER_AND,
  /// avoiding a host read-modify-write that could race a concurrent GPU decrement.
  virtual hsa_status_t SubmitCompletionBarrier(core::Signal& out_signal) override;

  hsa_status_t PlanLinearCopyCommand(size_t num_dep_signals, size_t size) override;

  hsa_status_t PlanSwapCopyCommand(uint32_t num_entries, void* const* addr_a_list,
                                   void* const* addr_b_list, const size_t* size_list,
                                   size_t num_dep_signals, const core::Signal& out_signal) override;

  hsa_status_t PlanBroadcastCopyCommand(const void* src, void* const* dst_list,
                                       uint32_t num_destinations, size_t size,
                                       size_t num_dep_signals) override;

  hsa_status_t PlanCompletionBarrier() override;

  const uint16_t kInvalidPacketHeader = HSA_PACKET_TYPE_INVALID;

  /// Work-items per workgroup in a blit dispatch, and the bytes one work-item
  /// exchanges in the swap shader's vectorized phase.
  static constexpr uint32_t kBlitWorkgroupSize = 64;
  static constexpr uint32_t kSwapBytesPerWorkitem = 16;

  /// Bytes one work-item moves per vectorized-loop iteration in the
  /// broadcast shader (see blit_broadcastCopy.s's stride constant).
  static constexpr uint32_t kBroadcastBytesPerWorkitem = 16;

  /// Workgroups per CU the linear copy kernel saturates at; broadcast reuses
  /// the same density when splitting a destination across several
  /// workgroups. See SubmitLinearCopyCommand.
  static constexpr uint32_t kBlitWorkgroupsPerCU = 4;

  /// Largest broadcast destination count this path accepts, pinned to the
  /// width of hsa_amd_memory_copy_op_t::num_entries.
  static constexpr uint32_t kMaxBroadcastDestinations =
      std::numeric_limits<decltype(hsa_amd_memory_copy_op_t::num_entries)>::max();

  /// Destinations one broadcast dispatch drives: the capacity of one destination-list ring slot,
  /// and the dispatch's grid bound divided by the parts-per-destination split below.
  static constexpr uint32_t kMaxBroadcastDstPerDispatch = 1024;

  /// Bytes one broadcast dispatch writes to each destination, rounded down
  /// to a 16-byte multiple to keep every chunk boundary phase-consistent.
  /// Larger transfers split across dispatches rather than being refused.
  static constexpr size_t kMaxBroadcastBytesPerDispatch = size_t(UINT32_MAX) & ~size_t(15);

  /// Smallest byte range one broadcast part may shrink to: one vectorized-loop iteration.
  static constexpr uint32_t kMinBroadcastChunkBytes =
      kBlitWorkgroupSize * kBroadcastBytesPerWorkitem;

  /// Bytes one swap dispatch exchanges, rounded down to a 16-byte chunk and
  /// leaving room for the tail and workgroup-rounded work-items.
  static constexpr size_t kMaxSwapBytesPerDispatch =
      (size_t(UINT32_MAX) - size_t(kSwapBytesPerWorkitem) *
                                (kBlitWorkgroupSize + kSwapBytesPerWorkitem - 1)) &
      ~size_t(kSwapBytesPerWorkitem - 1);

  /// Largest flat work-item index the cap above can produce, after the two
  /// phases are summed and the grid is rounded up to a whole workgroup.
  static constexpr size_t kMaxSwapGridSize =
      ((kMaxSwapBytesPerDispatch / kSwapBytesPerWorkitem + kSwapBytesPerWorkitem - 1 +
        kBlitWorkgroupSize - 1) /
       kBlitWorkgroupSize) *
      kBlitWorkgroupSize;

  static_assert((kMaxSwapGridSize - 1) * uint64_t(kSwapBytesPerWorkitem) <= uint64_t(UINT32_MAX),
                "swap shader indexes bytes with a 32-bit global_id * chunk product");

 private:
  friend class BlitQueueBudget;

  /// Caps a reservation to half the ring, since other traffic shares it. See
  /// MaxReservationPackets.
  static constexpr uint32_t kReservationRingDivisor = 2;

  /// Packet layout of one swap submission; see ShapeSwapCopy.
  struct SwapShape {
    uint64_t dispatches;
    uint64_t bytes;
    uint32_t barriers;
    /// Dispatches complete into a private counter and a trailing barrier completes the op.
    bool counter;
    uint64_t packets;
  };

  /// Validates a swap submission and computes its layout; Plan and Submit share it.
  hsa_status_t ShapeSwapCopy(uint32_t num_entries, void* const* addr_a_list,
                             void* const* addr_b_list, const size_t* size_list,
                             size_t num_dep_signals, const core::Signal& out_signal,
                             SwapShape* shape) const;

  /// Packet layout of one broadcast submission; see ShapeBroadcastCopy.
  struct BroadcastShape {
    uint64_t dispatches;    ///< dst_groups * size_slices
    uint64_t size_slices;   ///< Byte slices per destination group.
    uint64_t bytes;         ///< size * num_destinations, saturated.
    uint32_t barriers;
    /// Dispatches complete into a private counter and a trailing barrier completes the op.
    bool counter;
    uint64_t packets;
  };

  /// Validates a broadcast submission and computes its layout; Plan and Submit share it.
  hsa_status_t ShapeBroadcastCopy(const void* src, void* const* dst_list,
                                 uint32_t num_destinations, size_t size,
                                 size_t num_dep_signals, BroadcastShape* shape) const;

  /// Writes @p count no-op barrier packets from @p index on; the caller rings the doorbell.
  void WriteNoOpBarriers(uint64_t index, uint64_t count);

  /// Capacity of one kernarg payload ring slot. Sized by the largest
  /// consumer: a broadcast destination list of kMaxBroadcastDstPerDispatch
  /// addresses. A multiple of 16 for the ring allocation's alignment.
  static constexpr size_t kKernargPayloadBytesPerSlot =
      size_t(kMaxBroadcastDstPerDispatch) * sizeof(uint64_t);
  static_assert(kKernargPayloadBytesPerSlot % 16 == 0,
                "a payload slot must preserve the ring's 16-byte alignment");

  union KernelArgs {
    struct __ALIGNED__(16) {
      uint64_t phase1_src_start;
      uint64_t phase1_dst_start;
      uint64_t phase2_src_start;
      uint64_t phase2_dst_start;
      uint64_t phase3_src_start;
      uint64_t phase3_dst_start;
      uint64_t phase4_src_start;
      uint64_t phase4_dst_start;
      uint64_t phase4_src_end;
      uint64_t phase4_dst_end;
      uint32_t num_workitems;
    } copy_aligned;

    struct __ALIGNED__(16) {
      uint64_t phase1_src_start;
      uint64_t phase1_dst_start;
      uint64_t phase2_src_start;
      uint64_t phase2_dst_start;
      uint64_t phase2_src_end;
      uint64_t phase2_dst_end;
      uint32_t num_workitems;
    } copy_misaligned;

    struct __ALIGNED__(16) {
      uint64_t phase1_dst_start;
      uint64_t phase2_dst_start;
      uint64_t phase2_dst_end;
      uint32_t fill_value;
      uint32_t num_workitems;
    } fill;

    struct __ALIGNED__(16) {
      uint64_t src_addr;          // Source buffer address
      uint64_t dst_list_addr;     // GPU-accessible array of destination addresses
      uint32_t num_destinations;  // Destinations this dispatch drives
      uint32_t copy_size;         // Bytes written to each destination
      uint32_t log2_parts;        // Workgroups per destination is 1 << log2_parts
    } broadcast;

    struct __ALIGNED__(16) {
      uint64_t addr_a;     // First buffer address
      uint64_t addr_b;     // Second buffer address
      uint32_t swap_size;  // Size to swap in bytes
    } swap;
  };
  static_assert(offsetof(KernelArgs, swap.addr_b) == 0x8 &&
                offsetof(KernelArgs, swap.swap_size) == 0x10, "blit_swapCopy.s offsets");
  static_assert(offsetof(KernelArgs, broadcast.copy_size) == 0x14 &&
                offsetof(KernelArgs, broadcast.log2_parts) == 0x18, "blit_broadcastCopy.s offsets");

  // Index after which bytes will have been written.
  struct BytesWritten {
    uint64_t index;
    uint64_t bytes;
  };

  /// True when the ring can hold num_packet packets at once; a reservation
  /// that fails this is rejected rather than waited on.
  bool ReservationFits(uint32_t num_packet) const;

  /// Most segment markers one kernarg claim can add to its reservation.
  static constexpr uint32_t kMaxKernargMarkersPerClaim = 1;

  /// Kernarg slots taken by one claim, and the segment-entry marker it armed.
  struct KernargClaim {
    uint32_t first = 0;
    uint32_t markers = 0;
    uint32_t segment = 0;
  };

  /// Like AcquireWriteIndex, but returns false instead of waiting when the ring lacks room.
  bool TryAcquireWriteIndex(uint32_t num_packet, uint64_t* write_index);

  /// Acquire a slot for a submission BlitQueueBudget did not reserve. Waits until the ring has
  /// room, but never while holding reservation_lock_: BlitQueueBudget::Reserve() takes that same
  /// lock blockingly for its first queue, and must never be blocked behind a wait for ring room
  /// (a dependency-gated call is documented to never wait for room). Must only be called for a
  /// reservation that satisfies ReservationFits. Returns with @p lock held, exactly as if the
  /// caller had locked it before the successful attempt: RecordBlitHistory needs call order to
  /// match write-index order across concurrent callers on this BlitKernel, which a lock dropped
  /// between the CAS and the caller's own bookkeeping would not guarantee.
  /// With @p num_kernarg != 0 it also claims those kernarg slots into @p claim, and the
  /// returned range is num_packet + claim->markers long, the markers first.
  /// With @p bounded, returns false, with @p lock not held and @p write_index unset, once the
  /// ring has made no progress at all (its read index has not moved) for the configured ring-wait
  /// timeout: an already-queued dependency-gated barrier on this same ring can hold that room
  /// closed indefinitely, and the caller must then fail the submission instead of waiting for
  /// room that may never open. On some GPUs the read index is not published per packet (as
  /// measured, every 8 packets on GFX12.5, which also leaves a trailing partial step unpublished
  /// while the queue is idle), so a ring times out when its published read index does not move
  /// within the timeout; ordinary backpressure on a draining ring does not.
  /// Without @p bounded it waits as long as it takes and always returns true; a caller that has
  /// already published part of one submission must pass false, because it can no longer fail
  /// without leaving that part running with no completion. Inside a BlitCallScope whose call has
  /// already submitted something, it waits the same way whatever @p bounded says.
  bool AcquireWriteIndexUnreserved(uint32_t num_packet, std::unique_lock<std::mutex>* lock,
                                   uint64_t* write_index, uint32_t num_kernarg = 0,
                                   KernargClaim* claim = nullptr, bool bounded = true);

  /// Update the queue doorbell register with ::write_index. This
  /// function also serializes concurrent doorbell update to ensure that the
  /// packet processor doesn't get invalid packet.
  void ReleaseWriteIndex(uint64_t write_index, uint32_t num_packet);

  void PopulateQueue(uint64_t index, uint64_t code_handle, void* args,
                     uint32_t grid_size_x, hsa_signal_t completion_signal);

  /// Emit BARRIER_AND packets gating the following dispatch on @p dep_signals,
  /// starting at @p barrier_start_index. @p completion_signal rides the last
  /// barrier packet; pass a zero handle when a dispatch carries it instead.
  void SubmitDependentSignalBarriers(uint64_t barrier_start_index,
                                     std::vector<core::Signal*>& dep_signals,
                                     hsa_signal_t completion_signal = {0});

  /// Complete a zero-byte copy. Still honors @p dep_signals: @p out_signal is
  /// only released once they have fired.
  hsa_status_t SubmitEmptyCopyCommand(std::vector<core::Signal*>& dep_signals,
                                      core::Signal& out_signal);

  /// Largest reservation, in packets, a splittable submission may take; at
  /// most half the ring, since other queue traffic shares it. Never zero.
  uint32_t MaxReservationPackets() const;

  /// Lazily allocate the kernarg payload ring and return it in @p ring. A
  /// slot's reuse bound holds only while ClaimAsyncKernelArgs runs inside the
  /// same reservation_lock_ section as the matching AcquireWriteIndex.
  hsa_status_t EnsureKernargPayloadRing(void*& ring);

  /// Payload block belonging to kernarg slot @p index, at least
  /// kKernargPayloadBytesPerSlot bytes and 16-byte aligned. @p ring must come
  /// from a successful EnsureKernargPayloadRing.
  static void* KernargPayload(void* ring, uint32_t index) {
    return static_cast<uint8_t*>(ring) + size_t(index) * kKernargPayloadBytesPerSlot;
  }

  /// Dispatch packets that still fit after @p num_barrier_packet barrier
  /// packets, bounded by MaxReservationPackets. Never zero.
  uint32_t MaxDispatchesPerReservation(uint32_t num_barrier_packet) const;

  /// Under reservation_lock_: segment-entry markers a claim of @p count kernarg
  /// slots made now needs. A claim never exceeds one segment, so 0 or 1.
  uint32_t KernargMarkersFor(uint32_t count) const;

  /// Under reservation_lock_, before reserving packets: if a claim of @p count slots
  /// enters a segment, waits for that segment's prior lap to retire.
  void WaitForKernargSegment(uint32_t count);

  /// Under reservation_lock_: segment a claim made now would enter, if it enters one.
  uint32_t KernargEntrySegment() const;

  /// Under reservation_lock_, after WaitForKernargSegment and once the claim's packets
  /// (markers first) are reserved: takes @p count consecutive kernarg slots and arms
  /// the entered segment's epoch.
  void ClaimAsyncKernelArgs(uint32_t count, KernargClaim* claim);

  /// Publishes the marker @p claim armed, if any, at *write_index_inout and
  /// advances it past the marker.
  void PublishKernargClaimMarkers(const KernargClaim& claim, uint64_t* write_index_inout);

  /// Writes one barrier-bit, no-dep marker packet at write_index on queue_,
  /// completing into completion_signal.
  void PublishBarrierMarker(hsa_signal_t completion_signal, uint64_t write_index);

  /// Arguments for dispatch @p offset of a claim that started at @p first;
  /// @p index receives the ring slot.
  KernelArgs* AsyncKernelArgAt(uint32_t first, uint32_t offset, uint32_t& index);

  void RecordBlitHistory(uint64_t size, uint64_t index);

  /// AQL code object and size for each kernel.
  enum class KernelType {
    CopyAligned,
    CopyMisaligned,
    Fill,
    SwapCopy,
    BroadcastCopy,
  };

  struct KernelCode {
    void* code_buf_;
    size_t code_buf_size_;
  };

  std::map<KernelType, KernelCode> kernels_;

  const core::Agent* agent_;

  /// AQL queue for submitting the vector copy kernel.
  core::Queue* queue_;
  uint32_t queue_bitmask_;

  /// Kernel argument buffer, kKernargSegments_ segments of
  /// kernarg_segment_size_ slots, indexed by (kernarg_seq_ & kernarg_async_mask_).
  KernelArgs* kernarg_async_;
  uint32_t kernarg_async_mask_;

  /// Segments the kernarg ring is split into. Must stay >= 3: a segment's
  /// entry waits on epoch[(segment+2) % kKernargSegments_], not epoch[segment].
  static constexpr uint32_t kKernargSegments_ = 4;
  static_assert(kKernargSegments_ >= 3, "epoch look-back needs 3+ segments");

  /// Slots per kernarg-ring segment; equals the AQL queue size, a power of two.
  uint32_t kernarg_segment_size_;

  /// Dispatches reserved by this object; selects the kernarg slot. Per object,
  /// not the queue write index, since other writers share the AQL queue.
  uint64_t kernarg_seq_;

  /// One barrier-bit marker signal per segment; completion_signal of a no-dep
  /// barrier-AND packet published on entering that segment, proving every
  /// dispatch from that segment's prior lap has retired.
  std::vector<hsa_signal_t> kernarg_segment_epoch_;

  /// Variable-length payload ring, indexed in lockstep with the kernarg ring
  /// so a slot is recycled on the same bound kernarg slots are.
  /// NULL until the first operation that needs a payload.
  std::atomic<void*> kernarg_payload_;
  std::mutex kernarg_payload_lock_;

  /// Completion signal for every kernel dispatched.
  hsa_signal_t completion_signal_;

  /// Bytes moved by commands < index.
  /// Any record's byte value may be inexact by the size of concurrently issued operations.
  std::vector<BytesWritten> bytes_written_;

  /// Total bytes written by all commands issued.
  uint64_t bytes_queued_;

  /// Index where most recent blit operation queued.
  uint64_t last_queued_;

  /// Orders command indices and bytes_queued_ updates
  std::mutex reservation_lock_;

  /// Search resume index
  std::atomic<uint64_t> pending_search_index_;

  /// Lock to synchronize access to kernarg_ and completion_signal_
  std::mutex lock_;

  /// Private counting signal for a multi-dispatch swap/broadcast submission
  /// (see MakeInternalDispatchCounter); barrier_index gates reclaim on the
  /// queue read index, since value==0 alone races the trailing barrier's read.
  struct InternalCounter {
    core::Signal* signal;
    uint64_t barrier_index;
  };
  std::mutex internal_counters_lock_;
  std::vector<InternalCounter> internal_counters_;

  /// Allocate a private counting signal for a multi-dispatch submission.
  /// Returns nullptr on allocation failure.
  core::Signal* MakeInternalDispatchCounter(uint64_t total_dispatches);

  /// Takes ownership of @p counter before any packet using it is written, and is the only step
  /// that can fail; on failure ownership stays with the caller.
  bool RegisterInternalDispatchCounter(core::unique_signal_ptr& counter);

  /// Unregisters and destroys @p counter after a submission failed before any packet that
  /// references it was published.
  void DropInternalDispatchCounter(core::Signal* counter);

  /// Records the index of @p counter's trailing barrier once it is queued, so it can be reclaimed.
  void SetInternalCounterBarrier(const core::Signal* counter, uint64_t barrier_index);

  /// Reclaim counters whose trailing barrier has retired and value is zero.
  void ReclaimRetiredInternalCounters();

  /// Number of CUs on the underlying agent.
  int num_cus_;
};
}  // namespace amd
}  // namespace rocr

#endif  // header guard
