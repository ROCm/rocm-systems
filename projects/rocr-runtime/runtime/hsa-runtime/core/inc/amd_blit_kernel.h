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
#include <stdint.h>

#include "core/inc/blit.h"

namespace rocr {
namespace AMD {
/// @brief Blit queue packets one batch copy call queues behind its own dependency barriers. Those
/// barriers stop the queue until the caller releases them after return, so they must fit together.
class BlitQueueBudget {
 public:
  explicit BlitQueueBudget(bool engaged);
  ~BlitQueueBudget();
  BlitQueueBudget(const BlitQueueBudget&) = delete;
  BlitQueueBudget& operator=(const BlitQueueBudget&) = delete;

  /// @brief The budget engaged on the calling thread, or nullptr.
  static BlitQueueBudget* Current();

  /// @brief Admits one op of @p num_packet packets on @p queue. A queue starts counting at its first
  /// gated op, which is always admitted; later ops are refused past @p max_packet.
  bool Admit(const hsa_queue_t* queue, uint64_t num_packet, bool gated,
             uint64_t max_packet) noexcept;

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
  struct Queue {
    const hsa_queue_t* queue;
    uint64_t packets;
  };

  BlitQueueBudget* prev_;
  bool engaged_;
  std::vector<Queue> queues_;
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

  const uint16_t kInvalidPacketHeader = HSA_PACKET_TYPE_INVALID;

  /// Work-items per workgroup in a blit dispatch, and the bytes one work-item
  /// exchanges in the swap shader's vectorized phase.
  static constexpr uint32_t kBlitWorkgroupSize = 64;
  static constexpr uint32_t kSwapBytesPerWorkitem = 16;

  /// Largest broadcast destination count this path accepts, pinned to the
  /// width of hsa_amd_memory_copy_op_t::num_entries.
  static constexpr uint32_t kMaxBroadcastDestinations =
      std::numeric_limits<decltype(hsa_amd_memory_copy_op_t::num_entries)>::max();

  /// Destinations one broadcast dispatch drives, and so the capacity of one
  /// slot of the destination-list ring. The shader keys its destination off
  /// workgroup_id_x, so this also bounds the grid of a single dispatch.
  static constexpr uint32_t kMaxBroadcastDstPerDispatch = 1024;

  /// Bytes one broadcast dispatch writes to each destination, rounded down
  /// to a 16-byte multiple to keep every chunk boundary phase-consistent.
  /// Larger transfers split across dispatches rather than being refused.
  static constexpr size_t kMaxBroadcastBytesPerDispatch = size_t(UINT32_MAX) & ~size_t(15);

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
  /// Caps a reservation to half the ring, since other traffic shares it. See
  /// MaxReservationPackets.
  static constexpr uint32_t kReservationRingDivisor = 2;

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
    } broadcast;

    struct __ALIGNED__(16) {
      uint64_t addr_a;     // First buffer address
      uint64_t addr_b;     // Second buffer address
      uint32_t swap_size;  // Size to swap in bytes
    } swap;
  };

  // Index after which bytes will have been written.
  struct BytesWritten {
    uint64_t index;
    uint64_t bytes;
  };

  /// True when the ring can hold num_packet packets at once; a reservation
  /// that fails this is rejected rather than waited on.
  bool ReservationFits(uint32_t num_packet) const;

  /// Reserve a slot in the queue buffer. The call will wait until the queue
  /// buffer has a room. Must only be called for a reservation that satisfies
  /// ReservationFits.
  uint64_t AcquireWriteIndex(uint32_t num_packet);

  /// Admits @p num_packet packets of one op to the engaged BlitQueueBudget, if any.
  bool AdmitToBatchCall(uint64_t num_packet, bool gated) const;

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

  /// Claim @p count consecutive kernarg ring slots, returning the first's
  /// counter value. Call only while holding reservation_lock_.
  uint32_t ClaimAsyncKernelArgs(uint32_t count);

  /// Arguments for dispatch @p offset of a ClaimAsyncKernelArgs claim that
  /// started at @p first; @p index receives the ring slot.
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

  /// Pointer to the kernel argument buffer.
  KernelArgs* kernarg_async_;
  uint32_t kernarg_async_mask_;
  volatile uint32_t kernarg_async_counter_;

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
  /// Returns nullptr on allocation failure (nothrow allocation).
  core::Signal* MakeInternalDispatchCounter(uint64_t total_dispatches);

  /// Record a counter's trailing barrier index so it can later be reclaimed.
  /// Call once per counter, after the barrier that depends on it has been
  /// queued.
  void RegisterInternalDispatchCounter(core::Signal* counter, uint64_t barrier_index);

  /// Reclaim counters whose trailing barrier has retired and value is zero.
  void ReclaimRetiredInternalCounters();

  /// Number of CUs on the underlying agent.
  int num_cus_;
};
}  // namespace amd
}  // namespace rocr

#endif  // header guard
