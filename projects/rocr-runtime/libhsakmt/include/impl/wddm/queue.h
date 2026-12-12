////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2020, Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once

#include <atomic>
#include <cinttypes>
#include <condition_variable>
#include <iostream>
#include <queue>
#include <utility>
#include "impl/wddm/types.h"
#include "impl/wddm/device.h"
#include "impl/wddm/gpu_memory.h"
#include "hsa-runtime/inc/hsa_ext_amd.h"
#include "hsa-runtime/inc/amd_hsa_queue.h"
#include "hsa-runtime/inc/amd_hsa_signal.h"
#include "impl/wddm/cmd_util.h"
#include "util/atomic_helpers.h"

namespace wsl {
namespace thunk {

class Queue;
class WDDMDevice;

class WDDMQueue {
public:
  WDDMQueue(WDDMDevice *device,
            uint64_t cmdbuf_addr,
            uint32_t cmdbuf_size,
            uint32_t engine,
            bool use_hws = true) :
            device(device),
            context(0),
            queue(0),
            syncobj(0),
            sync_addr(nullptr),
            cmdbuf(0),
            cmdbuf_addr(cmdbuf_addr),
            cmdbuf_size(cmdbuf_size),
            queue_engine(engine),
            use_hws(use_hws),
            prio(Wkmi::kNormal) {}

  virtual ~WDDMQueue() { }

  virtual hsa_status_t Init(void) { return HSA_STATUS_SUCCESS; }
  virtual hsa_status_t Fini(void) { return HSA_STATUS_SUCCESS; }
  virtual void RingDoorbell(uint64_t value) { }
  virtual void* GetHsaQueueAddr(void) const { return reinterpret_cast<void*>(GetCmdbufAddr()); }

  // amd_queue_t backing memory; only ComputeQueue has one, SDMAQueue returns nullptr.
  virtual GpuMemory* GetAmdQueueMemory(void) const { return nullptr; }

  //!< True only for a native WDDM SDMA user queue (overridden by SDMAQueue).
  virtual bool IsNativeSdma(void) const { return false; }

  hsa_status_t SwsInit(void);
  hsa_status_t SwsFini(void);
  hsa_status_t SwsSubmit(uint64_t command_addr,
                         uint64_t command_size,
                         uint64_t fence_value);

  hsa_status_t HwsInit(void);
  hsa_status_t HwsFini(void);
  hsa_status_t HwsSubmit(uint64_t command_addr,
                         uint64_t command_size,
                         uint64_t fence_value);
  hsa_status_t SetPriority(hsa_amd_queue_priority_t priority);
  hsa_status_t SetCuMask(uint32_t cu_mask_count, const uint32_t* queue_cu_mask);

  uint64_t *GetSyncAddr(void) const { return sync_addr; }
  uint64_t GetCmdbufAddr(void) const { return cmdbuf_addr; }

  Wkmi::SchedLevel ConvertSchedLevel(hsa_amd_queue_priority_t prio) const {
    switch (prio) {
    case HSA_AMD_QUEUE_PRIORITY_LOW:
      return Wkmi::kLow;
    case HSA_AMD_QUEUE_PRIORITY_HIGH:
      return Wkmi::kHigh;
    case HSA_AMD_QUEUE_PRIORITY_NORMAL:
    default:
      return Wkmi::kNormal;
    }
  }

  WDDMDevice *device;

  D3DKMT_HANDLE context;
  D3DKMT_HANDLE queue;

  D3DKMT_HANDLE syncobj;
  uint64_t *sync_addr;

  GpuMemoryHandle cmdbuf;
  uint64_t cmdbuf_addr;
  uint32_t cmdbuf_size;

  GpuMemoryHandle queue_mem;
  uint64_t queue_addr;

  uint32_t queue_engine;

  bool use_hws;
  Wkmi::SchedLevel prio;

  std::atomic<uint64_t>* ring_wptr = nullptr;
  std::atomic<uint64_t>* ring_rptr = nullptr;

  uint32_t aql_doorbell_offset_ = 0; //!< Doorbell offset for this AQL queue

  bool needs_cwsr_ = true;                        //!< false for SDMA queues (mirrors Linux handle_concrete_asic() SDMA early-return)
  GpuMemoryHandle cwsr_mem_ = nullptr;           //!< CWSR (Context Wave Save/Restore) memory allocation
  D3DKMT_HANDLE cwsr_mem_handle_ = 0;           //!< KMT allocation handle of CWSR region (passed as CwsrMemHandle)
  volatile int64_t* error_reason_ = nullptr;     //!< ErrorReason payload ptr (QueueResource::ErrorReason)
  HSAuint32 error_event_id_ = 0;                 //!< ErrorEventId from HsaEvent::EventId (0 if no event)

  //!< GPU VA of the HwQueue progress fence, from CreateHwQueue. 0 when not native SDMA.
  uint64_t hwqueue_progress_fence_va_ = 0;
  //!< HwQueue progress fence id. Per the KMD spec the UMD increments it by 1 per submit.
  //!< SDMA user queue only -- other queue types use different fence mechanisms.
  uint64_t hwqueue_fence_id_ = 0;
};

class ComputeQueue : public WDDMQueue {
public:
  ComputeQueue(WDDMDevice *device,
               void *ring,
               uint64_t ring_size,
               std::atomic<uint64_t> *ring_wptr,
               std::atomic<uint64_t> *ring_rptr,
               volatile int64_t *error_addr,
               uint32_t cmdbuf_size,
               uint32_t engine,
               bool use_hws = true,
               HSAuint32 event_id = 0);

  ~ComputeQueue();

  virtual hsa_status_t Init(void);
  virtual hsa_status_t Fini(void);
  virtual hsa_status_t Submit(void);

  void* GetRing(void) const { return ring; }
  uint64_t GetRingSize(void) const { return ring_size; }
  std::atomic<uint64_t>* GetRingWptr(void) const { return ring_wptr; }
  std::atomic<uint64_t>* GetRingRptr(void) const { return ring_rptr; }

  uint64_t GetAqlWriteIndex(void) const { return cmdbuf_aql_frame_write_index; }
  uint32_t GetAqlFrameSize(void) const { return cmdbuf_aql_frame_size; }
  void* GetHsaQueueAddr(void) const { return ring; }

  bool IsInvalidPacket(void) const {
    uint16_t *packet = (uint16_t *)((char *)ring +
                       (cmdbuf_aql_frame_write_index % ring_size) * 64);
    // Acquire-load to pair with the producer's release publication, consistent
    // with SwitchAql2PM4(); a plain read races a burst commit's not-yet-published slot.
    uint16_t header = rocr::atomic::Load(packet, std::memory_order_acquire);
    return ((header >> HSA_PACKET_HEADER_TYPE) & ((1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1))
           == HSA_PACKET_TYPE_INVALID;
  }

  hsa_status_t Process(void);
  uint64_t * GetDoorbellPtr() const { return doorbell_ptr_; }
  void RingDoorbell(uint64_t value);
  GpuMemory* GetAmdQueueMemory() const override { return amd_queue_memory_; }

 private:
  hsa_status_t KernelDispatchAqlToPm4(char *cpu, hsa_kernel_dispatch_packet_t *packet);
  hsa_status_t BarrierGenericAqlToPm4(char *cpu, hsa_barrier_and_packet_t *packet, bool is_or = false);

  uint64_t CalcDispatchGroups(hsa_kernel_dispatch_packet_t *packet);
  uint64_t CalcDispatchWavesPerGroup(hsa_kernel_dispatch_packet_t *packet, bool wave32);

  struct amd_aql_pm4_ib {
      uint16_t header;
      uint16_t ven_hdr;
      uint32_t ib_jump_cmd[4];
      uint32_t dw_cnt_remain;
      uint32_t reserved[8];
      hsa_signal_t completion_signal;
  };
  hsa_status_t VendorSpecificAqlToPm4(char *cpu, amd_aql_pm4_ib *packet);
  hsa_status_t SwitchAql2PM4(void);

  hsa_status_t PreSubmit(void);
  hsa_status_t EndSubmit(void);

#if defined(__linux__)
  void SubmitIrqBarrier(void);
  bool SubmitIrqBarrierPacket(uint64_t completion_signal);
#endif

  void *ring; //!< AQL queue, allocated in ROCR and points to the AQL packets
  uint64_t ring_size;

  // ib_start_addr is the current ib start address
  uint64_t ib_start_addr;

  // ib_size is the current ib size.
  uint64_t ib_size;

  // This queue's submission ordinal: the number of PM4 frames it has submitted,
  // which is also the fence value the most recent submission signals and, once
  // the GPU reaches it, the value *sync_addr holds. It counts submissions
  // rather than AQL packets, because one submission owns one physical frame
  // however many merged packets that frame ended up holding. See
  // impl/wddm/cmdbuf_frame_ring.h for the reuse invariant it indexes.
  uint64_t sync_point;

  uint64_t cmdbuf_aql_frame_write_index;
  uint32_t cmdbuf_aql_frame_size;

  std::vector<uint64_t*> pending_signals_;
  bool platform_atomic_support_;
  bool needs_barrier;
  bool ready_to_submit;

  CmdUtil cmd_util;

private:
  bool EnableProfiling() {
    return AMD_HSA_BITS_GET(amd_queue_rocr_->queue_properties, AMD_QUEUE_PROPERTIES_ENABLE_PROFILING);
  }
  void HandleError(hsa_status_t status);
  bool UpdateScratch(uint32_t private_segment_size, bool wave32);

  // Replaced scratch buffers, still referenced by dispatches the GPU has not
  // retired. Each entry is {buffer, the sync_point it must outlive}. Stays a
  // few entries deep: UpdateScratch() only grows, so replacements are rare.
  // force=true skips the fence check; teardown only.
  void ReclaimRetiredScratch(bool force = false);
  std::vector<std::pair<GpuMemoryHandle, uint64_t>> retired_scratch_;

  uint32_t UpdateIndexStride(uint32_t srd, bool wave32);

  void *ScratchBase() { return scratch_base_; }

  void AppendCmdbufSratchBaseOffset(int offset) {
      scratch_base_offset_array_.push_back(offset);
  }

  bool RelocateCmdbufScratchBase(uint64_t addr);

  uint32_t ScratchSizePerWave() { return scratch_size_per_wave_; }
  uint64_t GetKernelObjAddr(uint64_t addr) const;
  void InitScratchSRD();
  GpuMemory* amd_queue_memory_;     //!< Memory object associated with amd_queue_t structure from ROCr
  amd_queue_v2_t *amd_queue_rocr_;  //!< AQL queue, allocated in rocr and pointing to the header
  uint64_t amd_queue_size_rocr_;    //!< Size of the AQL queue allocated in ROCR, including header
  GpuMemoryHandle doorbell_mem_;
  uint64_t *doorbell_ptr_;          //!< amd_signal_t::hardware_doorbell_ptr exposed to ROCr
#if defined(__linux__)
  static constexpr size_t kIrqBarrierSignalOffset = 64;  //!< amd_signal_t needs 64B alignment
  //!< Right after the signal; the CP writes the 32-bit event id here
  static constexpr size_t kIrqBarrierMailboxOffset =
      (kIrqBarrierSignalOffset + sizeof(amd_signal_t) + alignof(uint64_t) - 1) &
      ~(alignof(uint64_t) - 1);
  static constexpr uint32_t kIrqBarrierEventId = 0xffffffff;
  amd_signal_t *irq_barrier_signal_ = nullptr;  //!< In the doorbell page; native AQL only
#endif
  std::thread aql_to_pm4_thread_;
  std::thread fault_monitor_thread_;
  std::atomic<bool> thread_stop_;
  std::mutex thread_cond_lock_;
  std::condition_variable thread_cond_;
  static void AqlToPm4Thread(ComputeQueue *queue);
  static void FaultMonitorThread(ComputeQueue *queue);

  uint64_t scratch_waves_;
  uint64_t dispatch_waves_;
  uint64_t scratch_size_per_wave_;
  uint64_t scratch_size_;
  uint64_t total_scratch_size_;
  void *scratch_base_;
  uint32_t scratch_mem_alignment_size_;
  GpuMemoryHandle scratch_mem_;

  std::vector<int> scratch_base_offset_array_;
  bool native_aql_ = false;  //!< Queue submits AQL packets directly without PM4 translation
};

class SDMAQueue : public WDDMQueue {
public:
  SDMAQueue(WDDMDevice *device,
            void *ring,
            uint64_t cmdbuf_size,
            uint32_t engine,
            bool use_hws = true);

  virtual ~SDMAQueue();

  hsa_status_t Init(void);
  hsa_status_t Fini(void);
  hsa_status_t Submit(void);

  int PreparePacket(uint32_t offset, uint64_t size);

  void WaitQueue(void) {
    device->CpuWait(&syncobj, &rptr_next, 1, false);
  }

  uint64_t * GetRingWptr(void) { return &wptr_next_; }

  //!< Byte-valued ring read pointer for HsaQueueResource::Queue_read_ptr. Native SDMA user
  //!< queue: the KMD reports it into amd_queue_t::read_dispatch_id, in the AmdQueueT page this
  //!< queue allocated. Legacy SWS uses GetSyncAddr(), where the UMD writes the byte count.
  uint64_t * GetRingRptr(void) {
    if (native_sdma_ && amd_queue_memory_ != nullptr &&
        amd_queue_memory_->CpuAddress() != nullptr) {
      volatile uint64_t* rptr =
          &reinterpret_cast<amd_queue_t*>(amd_queue_memory_->CpuAddress())->read_dispatch_id;
      return const_cast<uint64_t*>(rptr);
    }
    return WDDMQueue::GetSyncAddr();
  }
  uint64_t * GetDoorbellPtr() { return &doorbell_; }
  void RingDoorbell(uint64_t value);

  //!< Writes the progress-fence epilogue into the tail of [start, end) and submits it through
  //!< the WDDM HwQueue.
  bool SubmitNative(uint64_t start, uint64_t end);
  void* GetHsaQueueAddr(void) const { return reinterpret_cast<void*>(GetCmdbufAddr()); }

  //!< True when this queue submits via the native WDDM SDMA HwQueue path, not the SWS thread.
  bool IsNativeSdma(void) const { return native_sdma_; }

  //!< Bytes appended per native-SDMA doorbell: one FENCE packet carrying the progress fence.
  //!< Also the headroom the producer must reserve, via HsaNodeProperties::NativeSDMAEpilogueBytes.
  static constexpr uint32_t kHwQueueEpilogueBytes = 8 * 4;

  //!< amd_queue_t the KMD reports read_dispatch_id (rptr) into; required for an SDMA-AQL
  //!< queue. nullptr on the legacy path.
  GpuMemory* GetAmdQueueMemory(void) const { return amd_queue_memory_; }

private:
  static constexpr uint64_t kMaxWaitTimeoutTicks = 5000000000ULL;

  GpuMemory* amd_queue_memory_ = nullptr;
  bool native_sdma_ = false;

  //!< If true, dependency POLL_REGMEM packets are left in the ring for the SDMA engine to
  //!< execute; if false(default), they are emulated on SdmaThread. Only used in the native path.
  bool gpu_poll_ = false;

  uint64_t wptr_next_;
  uint64_t wptr_pre_;
  uint64_t rptr_next;
  uint64_t doorbell_;
  std::vector<std::pair<uint64_t, uint64_t>> wptr_queue_;
  uint64_t ib_size;
  uint64_t ib_start_addr;

  std::thread thread_;
  bool thread_stop_;
  std::mutex thread_cond_lock_;
  std::condition_variable thread_cond_;
  static void SdmaThread(SDMAQueue *queue);

  //!< Used for lock-free synchronization with worker thread.
  std::atomic<uint32_t> thread_pending_{0};

  //!< True when [start, end) starts with a dependency POLL_REGMEM packet.
  bool ContainPollPacket(uint64_t start, uint64_t end);

  struct SDMA_PKT_POLL_REGMEM {
    union {
      struct {
        unsigned int op : 8;
        unsigned int sub_op : 8;
        unsigned int reserved_0 : 10;
        unsigned int hdp_flush : 1;
        unsigned int reserved_1 : 1;
        unsigned int func : 3;
        unsigned int mem_poll : 1;
      };
      unsigned int DW_0_DATA;
    } HEADER_UNION;

    union {
      struct {
        unsigned int addr_31_0 : 32;
      };
      unsigned int DW_1_DATA;
    } ADDR_LO_UNION;

    union {
      struct {
        unsigned int addr_63_32 : 32;
      };
      unsigned int DW_2_DATA;
    } ADDR_HI_UNION;

    union {
      struct {
        unsigned int value : 32;
      };
      unsigned int DW_3_DATA;
    } VALUE_UNION;

    union {
      struct {
        unsigned int mask : 32;
      };
      unsigned int DW_4_DATA;
    } MASK_UNION;

    union {
      struct {
        unsigned int interval : 16;
        unsigned int retry_count : 12;
        unsigned int reserved_0 : 4;
      };
      unsigned int DW_5_DATA;
    } DW5_UNION;
  };
  const unsigned int SDMA_OP_POLL_REGMEM = 8;
  bool IsPollPacket(SDMA_PKT_POLL_REGMEM* pkt) {
    return pkt->HEADER_UNION.op == SDMA_OP_POLL_REGMEM &&
          pkt->HEADER_UNION.mem_poll == 1 &&
          pkt->HEADER_UNION.func == 3;
  }
  uint32_t WrapIntoRocrRing(uint64_t idx) { return (idx & (cmdbuf_size - 1)); }
};

} // namespace thunk
} // namespace wsl
