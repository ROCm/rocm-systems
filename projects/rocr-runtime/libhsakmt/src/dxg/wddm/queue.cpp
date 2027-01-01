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

#include <algorithm>
#include <cstring>
#include <cinttypes>
#include <cstddef>
#include <atomic>

#include "util/atomic_helpers.h"
#include "impl/wddm/cmdbuf_frame_ring.h"
#include "impl/wddm/queue.h"
#include "impl/registers.h"

#include "hsa-runtime/inc/hsa.h"
#include "hsa-runtime/inc/hsa_ven_amd_loader.h"

extern hsa_signal_value_t hsakmt_hsa_signal_load_relaxed(hsa_signal_t signal);
extern hsa_signal_value_t hsakmt_hsa_signal_wait_relaxed(hsa_signal_t signal,
                                                         hsa_signal_condition_t condition,
                                                         hsa_signal_value_t compare_value,
                                                         uint64_t timeout_hint,
                                                         hsa_wait_state_t wait_state_hint);
extern void hsakmt_hsa_signal_store_screlease(hsa_signal_t hsa_signal, hsa_signal_value_t value);
extern hsa_status_t hsakmt_hsa_ven_amd_loader_query_host_address(const void* device_address,
                                                                 const void** host_address);
extern wsl::thunk::GpuMemory* GetGpuMemoryFromAddress(void* memory_address);

namespace wsl {
namespace thunk {

// Format value in a VENDOR_SPECIFIC AQL packet's ven_hdr identifying a PM4
// indirect-buffer packet (amd_aql_pm4_ib). A VENDOR_SPECIFIC slot is only fully
// published once ven_hdr holds this; until then the body is still being written.
static constexpr uint16_t AMD_AQL_FORMAT_PM4_IB = 0x1;

// Read a queue's monitored-fence value. The KMD writes this location from
// outside the program, but it is typed as a plain uint64_t, so a bare
// dereference is a value the compiler may cache. Both spins below - whether a
// frame may be reused, whether the GPU has drained - need an actual load,
// ordered like every other read of memory the GPU publishes here.
//
// sync_addr is the KMD's read-only CPU mapping of the fence value, so
// whatever reads it must never write: an atomic read-modify-write here
// raises 0xC0000005. That is a property of the mapping rather than of
// this function, so it rules out a fetch-or or compare-exchange too.
static inline uint64_t LoadSyncValue(const uint64_t* sync_addr) {
  return rocr::atomic::Load(sync_addr, std::memory_order_acquire);
}

static constexpr uint32_t kPoisonFenceHiDword = 0xFFFFFFFFu;

static inline bool IsFencePoisoned(const uint64_t* sync_addr) {
  return sync_addr && (LoadSyncValue(sync_addr) >> 32) == kPoisonFenceHiDword;
}

hsa_status_t WDDMQueue::SwsInit(void) {
  if (!device->CreateSyncobj(&syncobj, &sync_addr)) return HSA_STATUS_ERROR;

  if (device->AllocUserQueueMemFromUMD()) {
    GpuMemory* gpu_mem = nullptr;
    GpuMemoryCreateInfo create_info{};

    create_info.domain = Wkmi::kUserQueue;
    create_info.size = device->GetSwsQueueSize();
    // GetComputeEngine returns schedId instead of engine flag
    create_info.engine_flag = device->GetComputeEngine();

    auto code = device->CreateGpuMemory(create_info, &gpu_mem);
    if (code != ErrorCode::Success) {
      device->DestroySyncobj(syncobj);
      syncobj = 0;
      return HSA_STATUS_ERROR;
    }

    queue_mem = gpu_mem->GetGpuMemoryHandle();
    queue = gpu_mem->GetAllocationHandle(0);
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t WDDMQueue::SwsFini(void) {
  if (device->AllocUserQueueMemFromUMD()) {
    auto gpu_mem = GpuMemory::Convert(queue_mem);
    delete gpu_mem;
  }

  if (syncobj) {
    device->DestroySyncobj(syncobj);
    syncobj = 0;
  }

  return HSA_STATUS_SUCCESS;
}

hsa_status_t WDDMQueue::SwsSubmit(uint64_t command_addr, uint64_t command_size,
                                  uint64_t fence_value) {
  if (!device->SubmitToSwQueue(this, command_addr, command_size, fence_value))
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t WDDMQueue::HwsInit(void) {
  if (!device->CreateHwQueue(this)) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t WDDMQueue::HwsFini(void) {
  if (!device->DestroyHwQueue(this)) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t WDDMQueue::HwsSubmit(uint64_t command_addr, uint64_t command_size,
                                  uint64_t fence_value) {
  if (!device->SubmitToHwQueue(this, command_addr, command_size, fence_value))
    return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t WDDMQueue::SetPriority(hsa_amd_queue_priority_t priority) {
  if (!use_hws) return HSA_STATUS_SUCCESS;

  Wkmi::SchedLevel new_prio = ConvertSchedLevel(priority);
  if (prio == new_prio) return HSA_STATUS_SUCCESS;

  pr_debug("set prio %d -> %d\n", prio, new_prio);
  device->DestroyHwQueue(this);

  prio = new_prio;
  return HwsInit();
}

// ================================================================================================
hsa_status_t WDDMQueue::SetCuMask(uint32_t cu_mask_count, const uint32_t* queue_cu_mask) {
  if ((aql_doorbell_offset_ == 0) ||
      device->SetCuMask(aql_doorbell_offset_, cu_mask_count, queue_cu_mask)) {
    return HSA_STATUS_SUCCESS;
  } else {
    return HSA_STATUS_ERROR;
  }
}

// ================================================================================================
void ComputeQueue::HandleError(hsa_status_t status) {
  hsa_signal_t sig = amd_queue_rocr_->queue_inactive_signal;
  hsa_signal_value_t val = -1;

  struct queue_error_t {
    uint32_t code;
    hsa_status_t status;
  };
  static const queue_error_t QueueErrors[] = {
      {2, HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS},
      {4, HSA_STATUS_ERROR_INVALID_ALLOCATION},
      {8, HSA_STATUS_ERROR_INVALID_CODE_OBJECT},
      //{16, HSA_STATUS_ERROR_INVALID_ARGUMENT},
      {32, HSA_STATUS_ERROR_INVALID_PACKET_FORMAT},
      {64, HSA_STATUS_ERROR_INVALID_ARGUMENT},
      //{128, HSA_STATUS_ERROR_OUT_OF_REGISTERS},
      {0x20000000, static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION)},
      {0x40000000, static_cast<hsa_status_t>(HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION)},
      {0x80000000, HSA_STATUS_ERROR_EXCEPTION},
  };
  for (std::size_t i = 0; i < sizeof(QueueErrors) / sizeof(QueueErrors[0]); ++i) {
    if (QueueErrors[i].status == status) {
      val = QueueErrors[i].code;
      pr_err("error %d, sig_val %" PRId64 "\n", status, val);
      break;
    }
  }

  // Trigger ROCr's DynamicQueueEventsHandler → callbackQueue(); it decodes this bitmask back.
  if (sig.handle) {
    hsakmt_hsa_signal_store_screlease(sig, val);
  }
}

void ComputeQueue::FaultMonitorThread(ComputeQueue* queue) {
  constexpr int kStallTimeoutMs = 30000;
  // Bound how long a stall with a healthy fence is tolerated: 10 * 30s = 5 minutes.
  constexpr int kMaxStallWindows = 10;
  uint64_t last_rptr = 0;
  uint64_t last_fence = 0;
  int stall_windows = 0;
  auto last_progress = std::chrono::steady_clock::now();

  while (!queue->thread_stop_) {
    // Check both rptr and GPU fence since rptr stalls during CpuWait.
    uint64_t current_rptr = queue->ring_rptr->load(std::memory_order_relaxed);
    uint64_t current_wptr = queue->ring_wptr->load(std::memory_order_relaxed);
    uint64_t current_fence = queue->sync_addr ? LoadSyncValue(queue->sync_addr) : 0;

    if (IsFencePoisoned(queue->sync_addr)) {
      if (queue->thread_stop_.exchange(true)) return;
      pr_err("GPU memory fault detected: monitored fence poisoned (0x%" PRIx64
             ") rptr=%" PRIu64 " wptr=%" PRIu64 "\n",
             current_fence, current_rptr, current_wptr);
      queue->HandleError(static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION));
      return;
    }

    // Time-based stall detection is only a heuristic; gate it on the wait-timeout policy.
    if (!dxg_runtime->disable_wait_timeout_) {
      if (current_rptr != last_rptr || current_fence != last_fence) {
        last_rptr = current_rptr;
        last_fence = current_fence;
        stall_windows = 0;
        last_progress = std::chrono::steady_clock::now();
      } else if (current_wptr > current_rptr) {
        auto stall_duration = std::chrono::steady_clock::now() - last_progress;
        if (stall_duration > std::chrono::milliseconds(kStallTimeoutMs)) {
          // A real reset has already aborted above on the poisoned fence, so a stalled
          // rptr alone is not a fault: re-arm the window.
          if (++stall_windows >= kMaxStallWindows) {
            if (queue->thread_stop_.exchange(true)) return;
            pr_err("GPU hang timeout: rptr=%" PRIu64 " wptr=%" PRIu64 " fence=%" PRIu64
                   " made no progress for %dms with a healthy fence - aborting queue\n",
                   current_rptr, current_wptr, current_fence,
                   kStallTimeoutMs * kMaxStallWindows);
            // Not a memory fault: no fence was ever poisoned, so report a hang rather
            // than sending the application looking for an aperture violation.
            queue->HandleError(HSA_STATUS_ERROR_EXCEPTION);
            return;
          }
          last_progress = std::chrono::steady_clock::now();
          pr_debug("queue blocked on dependency for %dms, fence healthy (0x%" PRIx64
                   ") - window %d/%d, continuing to monitor\n",
                   kStallTimeoutMs, current_fence, stall_windows, kMaxStallWindows);
        }
      }
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
}

void ComputeQueue::AqlToPm4Thread(ComputeQueue* queue) {
  // When the next slot is still INVALID, spin for it only for kSpinWindow after this thread last
  // made progress (moved its own read position), then wait on thread_cond_. The slot is either
  // the free slot after the packets the GPU is still running (wptr > rptr until they retire,
  // which can take as long as the kernels do) or one a producer reserved but has not published
  // yet. A host producer publishes the header before it rings the doorbell, and RingDoorbell()
  // notifies thread_cond_, so the wait below wakes at once for it; only device enqueue relies on
  // the poll interval. Spinning here for up to 2 s kept a core busy for as long as the GPU was
  // (ROCm/librocdxg#86).
  std::chrono::steady_clock::time_point start_time;
#ifdef _WIN32
  // ROCr on native Windows (thunk_loader_win.cpp) is deliberately left with the 2 s window:
  // there wait_for() cannot sleep less than a timer tick (1 ms, up to ~16 ms at the default timer
  // resolution), which device enqueue would pay while the GPU is busy. It yields while it spins
  // past kYieldAfter, so other threads get the core.
  constexpr std::chrono::microseconds kSpinWindow(2000000);
  constexpr std::chrono::microseconds kYieldAfter(50);
#else
  constexpr std::chrono::microseconds kSpinWindow(50);
#endif
  // Device enqueue bumps the write index from the GPU and rings a software doorbell that is a
  // plain memory write, so nothing notifies us; poll instead of waiting forever. Back off while
  // nothing moves so an idle queue does not wake up thousands of times per second. While the
  // GPU still has work (wptr > rptr) a running kernel may enqueue more, so keep the interval
  // short then; the long interval is only for an idle queue.
  constexpr std::chrono::microseconds kPollMin(50);
#ifdef _WIN32
  // Native Windows keeps its 2 ms cap while busy: wait_for() rounds a shorter interval up to the
  // timer tick anyway.
  constexpr std::chrono::microseconds kPollMaxBusy(2000);
#else
  constexpr std::chrono::microseconds kPollMaxBusy(200);
#endif
  constexpr std::chrono::microseconds kPollMax(2000);
  auto poll_interval = kPollMin;
  uint64_t current_position = queue->GetAqlWriteIndex();
  bool sleep = false;
  // Last reported {wptr, rptr, gpu fence} so the idle log only fires on real progress.
  uint64_t last_wait_state[3] = {~0ull, ~0ull, ~0ull};
  start_time = std::chrono::steady_clock::now();

  while (true) {
    if (queue->thread_stop_) break;

    // Outside the valid-packet gate below, so an idle queue still drains the
    // retire list once its fence completes.
    queue->ReclaimRetiredScratch();

#ifdef _WIN32
    bool yield_on_spin = false;
#endif
    if (!queue->IsInvalidPacket()) {
      hsa_status_t status = queue->Process();
      if (status != HSA_STATUS_SUCCESS) {
        pr_err("process compute queue fail status = %08x\n", status);
        // Process() already reports poison faults under a thread_stop_ one-shot guard; only
        // report here if it has not already claimed the teardown (e.g. non-poison errors).
        if (!queue->thread_stop_.exchange(true)) queue->HandleError(status);
        break;
      }
      sleep = false;
    } else {
      if (current_position == queue->GetAqlWriteIndex()) {
        const auto now = std::chrono::steady_clock::now();
        if (now - start_time > kSpinWindow) sleep = true;
#ifdef _WIN32
        else if (now - start_time > kYieldAfter) yield_on_spin = true;
#endif
      } else {
        start_time = std::chrono::steady_clock::now();
        current_position = queue->GetAqlWriteIndex();
        sleep = false;
      }
    }

    if ((queue->GetRingWptr()->load() > queue->GetRingRptr()->load()) && !sleep) {
#ifdef _WIN32
      if (yield_on_spin) std::this_thread::yield();
#endif
      continue;
    }

    std::unique_lock<std::mutex> lock(queue->thread_cond_lock_);
    // CPU wait for valid packet
    if (queue->GetRingWptr()->load() <= queue->GetRingRptr()->load() ||
        (sleep && queue->IsInvalidPacket())) {
      if (queue->thread_stop_) break;
      // sync_addr stays NULL until Init(), which runs after this thread is spawned.
      const uint64_t state[3] = {queue->GetRingWptr()->load(), queue->GetRingRptr()->load(),
                                 queue->sync_addr ? *queue->sync_addr : 0};
      if (memcmp(state, last_wait_state, sizeof(state))) {
        pr_debug("wait %p wptr=%" PRIx64 " rptr=%" PRIx64 " fence=%" PRIx64 "\n", queue->ring,
                 state[0], state[1], state[2]);
        memcpy(last_wait_state, state, sizeof(state));
        poll_interval = kPollMin;
      } else {
        poll_interval = std::min(poll_interval * 2, state[0] > state[1] ? kPollMaxBusy : kPollMax);
      }
      // Submission still wakes us through notify_one; only thread_stop_ can be delayed by up
      // to one interval, which the destructor absorbs.
      queue->thread_cond_.wait_for(lock, poll_interval);
    }
  }

  pr_debug("aql to pm4 thread %p exit\n", queue->ring);
}

ComputeQueue::ComputeQueue(WDDMDevice* device, void* ring, uint64_t ring_size,
                           std::atomic<uint64_t>* _ring_wptr, std::atomic<uint64_t>* _ring_rptr,
                           volatile int64_t* error_addr, uint32_t cmdbuf_size, uint32_t engine,
                           bool use_hws, HSAuint32 event_id)
    : WDDMQueue(
          device, (use_hws && device->IsAqlSupported()) ? reinterpret_cast<uintptr_t>(ring) : 0,
          (use_hws && device->IsAqlSupported()) ? ring_size * 64 : cmdbuf_size, engine, use_hws),
      ring(ring),
      ring_size(ring_size),
      ib_start_addr(0),
      ib_size(0),
      sync_point(0),
      cmdbuf_aql_frame_write_index(0),
      cmdbuf_aql_frame_size(0),
      needs_barrier(true),
      ready_to_submit(false),
      platform_atomic_support_(false),
      thread_stop_(false),
      scratch_waves_(device->MaxScratchSlotsPerCu() * device->ComputeUnitCount()),
      scratch_size_per_wave_(0),
      scratch_size_(0),
      scratch_base_(nullptr) {
  ring_wptr = _ring_wptr;
  ring_rptr = _ring_rptr;
  // Null on WSL: ROCr sets it only under supports_exception_debugging, and nothing writes it.
  error_reason_ = error_addr;
  error_event_id_ = event_id;
  amd_queue_rocr_ = (amd_queue_v2_t*)((char*)ring_rptr - offsetof(amd_queue_t, read_dispatch_id));
  amd_queue_memory_ = GetGpuMemoryFromAddress(amd_queue_rocr_);
  native_aql_ = use_hws && device->IsAqlSupported();
  bool ret = device->CreateQueue(this, !native_aql_ ? reinterpret_cast<uint64_t>(_ring_rptr) : 0);
  assert(ret);

  // Device-side enqueue rings this doorbell with a plain store from the shader, so the address
  // must be GPU mapped or the store faults. Nothing ever reads the value back: the host rings
  // through hsaKmtQueueRingDoorbell and submission tracks amd_queue_rocr_->write_dispatch_id.
  GpuMemoryCreateInfo create_info{};
  create_info.size = dxg_runtime->page_size;
  create_info.domain = Wkmi::kSystem;
  GpuMemory* doorbell_mem = nullptr;
  auto code = device->CreateGpuMemory(create_info, &doorbell_mem);
  assert(code == ErrorCode::Success);
  doorbell_mem_ = doorbell_mem->GetGpuMemoryHandle();
  doorbell_ptr_ = reinterpret_cast<uint64_t*>(doorbell_mem->GpuAddress());
  *doorbell_ptr_ = 0;

#if defined(__linux__)
  static_assert(sizeof(*doorbell_ptr_) <= kIrqBarrierSignalOffset &&
                    kIrqBarrierSignalOffset % alignof(amd_signal_t) == 0 &&
                    kIrqBarrierMailboxOffset + sizeof(uint32_t) <= 4096,
                "doorbell, IRQ barrier signal and mailbox must not overlap within one 4K page");
  assert(kIrqBarrierMailboxOffset + sizeof(uint32_t) <= dxg_runtime->page_size);
  if (native_aql_) {
    // The doorbell uses only its first 8 bytes, so the barrier signal and its mailbox share its page.
    char* page = reinterpret_cast<char*>(doorbell_ptr_);
    irq_barrier_signal_ = reinterpret_cast<amd_signal_t*>(page + kIrqBarrierSignalOffset);
    memset(irq_barrier_signal_, 0, sizeof(*irq_barrier_signal_));
    irq_barrier_signal_->kind = AMD_SIGNAL_KIND_USER;
    // Agreed with the KMD: an all-ones event id only reports the fence, and the mailbox must be a
    // valid GPU VA owned by the UMD rather than one from the event-registration escape.
    irq_barrier_signal_->event_mailbox_ptr = reinterpret_cast<uint64_t>(page + kIrqBarrierMailboxOffset);
    irq_barrier_signal_->event_id = kIrqBarrierEventId;
  }
#endif

  // Native AQL submission bypasses the PM4 translation thread.
  if (!native_aql_) {
    aql_to_pm4_thread_ = std::thread(AqlToPm4Thread, this);
  }
  // trigger thread when no interrupts are available
  if (error_event_id_ == 0) {
    fault_monitor_thread_ = std::thread(FaultMonitorThread, this);
  }

  if (device->Major() >= 11)
    scratch_mem_alignment_size_ = 256;
  else
    scratch_mem_alignment_size_ = 1024;
}

ComputeQueue::~ComputeQueue() {
  thread_stop_ = true;

  if (!native_aql_) {
    thread_cond_lock_.lock();
    thread_cond_lock_.unlock();
    thread_cond_.notify_one();
    aql_to_pm4_thread_.join();
  }

  if (fault_monitor_thread_.joinable()) {
    fault_monitor_thread_.join();
  }

  device->DestroyQueue(this);

  // Only safe after DestroyQueue(): joining the threads above stops submission,
  // not execution, and in-flight frames still carry these bases in their PM4.
  ReclaimRetiredScratch(true);

  if (scratch_base_) {
    auto scratch_gpu_mem = GpuMemory::Convert(scratch_mem_);
    delete scratch_gpu_mem;
  }

  auto doorbell_gpu_mem = GpuMemory::Convert(doorbell_mem_);
  delete doorbell_gpu_mem;
}

void ComputeQueue::InitScratchSRD() {
  // Populate scratch resource descriptor
  SQ_BUF_RSRC_WORD0 srd0;

  uintptr_t scratch_base = uintptr_t(scratch_base_);
  srd0.bits.BASE_ADDRESS = scratch_base;

  uint32_t srd1_u32;

  if (device->Major() < 11) {
    SQ_BUF_RSRC_WORD1 srd1;

    srd1.bits.BASE_ADDRESS_HI = scratch_base >> 32;
    srd1.bits.STRIDE = 0;
    srd1.bits.CACHE_SWIZZLE = 0;
    srd1.bits.SWIZZLE_ENABLE = 1;

    srd1_u32 = srd1.u32All;
  } else {
    SQ_BUF_RSRC_WORD1_GFX11 srd1;

    srd1.bits.BASE_ADDRESS_HI = scratch_base >> 32;
    srd1.bits.STRIDE = 0;
    srd1.bits.SWIZZLE_ENABLE = 1;

    srd1_u32 = srd1.u32All;
  }

  SQ_BUF_RSRC_WORD2 srd2;

  srd2.bits.NUM_RECORDS = scratch_size_;

  uint32_t srd3_u32;

  if (device->Major() < 10) {
    SQ_BUF_RSRC_WORD3 srd3;

    srd3.bits.DST_SEL_X = SQ_SEL_X;
    srd3.bits.DST_SEL_Y = SQ_SEL_Y;
    srd3.bits.DST_SEL_Z = SQ_SEL_Z;
    srd3.bits.DST_SEL_W = SQ_SEL_W;
    srd3.bits.NUM_FORMAT = BUF_NUM_FORMAT_UINT;
    srd3.bits.DATA_FORMAT = BUF_DATA_FORMAT_32;
    srd3.bits.ELEMENT_SIZE = 1;  // 4
    srd3.bits.INDEX_STRIDE = 3;  // 64
    srd3.bits.ADD_TID_ENABLE = 1;
    srd3.bits.ATC__CI__VI = 0;
    srd3.bits.HASH_ENABLE = 0;
    srd3.bits.HEAP = 0;
    srd3.bits.MTYPE__CI__VI = 0;
    srd3.bits.TYPE = SQ_RSRC_BUF;

    srd3_u32 = srd3.u32All;
  } else if (device->Major() == 10) {
    SQ_BUF_RSRC_WORD3_GFX10 srd3;

    srd3.bits.DST_SEL_X = SQ_SEL_X;
    srd3.bits.DST_SEL_Y = SQ_SEL_Y;
    srd3.bits.DST_SEL_Z = SQ_SEL_Z;
    srd3.bits.DST_SEL_W = SQ_SEL_W;
    srd3.bits.FORMAT = BUF_FORMAT_32_UINT;
    srd3.bits.RESERVED1 = 0;
    srd3.bits.INDEX_STRIDE = 0;  // filled in by CP
    srd3.bits.ADD_TID_ENABLE = 1;
    srd3.bits.RESOURCE_LEVEL = 1;
    srd3.bits.RESERVED2 = 0;
    srd3.bits.OOB_SELECT = 2;  // no bounds check in swizzle mode
    srd3.bits.TYPE = SQ_RSRC_BUF;

    srd3_u32 = srd3.u32All;
  } else if (device->Major() == 11) {
    SQ_BUF_RSRC_WORD3_GFX11 srd3;

    srd3.bits.DST_SEL_X = SQ_SEL_X;
    srd3.bits.DST_SEL_Y = SQ_SEL_Y;
    srd3.bits.DST_SEL_Z = SQ_SEL_Z;
    srd3.bits.DST_SEL_W = SQ_SEL_W;
    srd3.bits.FORMAT = BUF_FORMAT_32_UINT;
    srd3.bits.RESERVED1 = 0;
    srd3.bits.INDEX_STRIDE = 0;  // filled in by CP
    srd3.bits.ADD_TID_ENABLE = 1;
    srd3.bits.RESERVED2 = 0;
    srd3.bits.OOB_SELECT = 2;  // no bounds check in swizzle mode
    srd3.bits.TYPE = SQ_RSRC_BUF;

    srd3_u32 = srd3.u32All;
  } else {
    SQ_BUF_RSRC_WORD3_GFX12 srd3;
    srd3.bits.DST_SEL_X = SQ_SEL_X;
    srd3.bits.DST_SEL_Y = SQ_SEL_Y;
    srd3.bits.DST_SEL_Z = SQ_SEL_Z;
    srd3.bits.DST_SEL_W = SQ_SEL_W;
    srd3.bits.FORMAT = BUF_FORMAT_32_UINT;
    srd3.bits.RESERVED1 = 0;
    srd3.bits.INDEX_STRIDE = 0;  // filled in by CP
    srd3.bits.ADD_TID_ENABLE = 1;
    srd3.bits.WRITE_COMPRESS_ENABLE = 0;
    srd3.bits.COMPRESSION_EN = 0;
    srd3.bits.COMPRESSION_ACCESS_MODE = 0;
    srd3.bits.OOB_SELECT = 2;  // no bounds check in swizzle mode
    srd3.bits.TYPE = SQ_RSRC_BUF;

    srd3_u32 = srd3.u32All;
  }

  // Update Queue's Scratch descriptor's property
  amd_queue_rocr_->scratch_resource_descriptor[0] = srd0.u32All;
  amd_queue_rocr_->scratch_resource_descriptor[1] = srd1_u32;
  amd_queue_rocr_->scratch_resource_descriptor[2] = srd2.u32All;
  amd_queue_rocr_->scratch_resource_descriptor[3] = srd3_u32;

  // Populate flat scratch parameters in amd_queue_rocr_.
  amd_queue_rocr_->scratch_backing_memory_location = scratch_base;

  // For backwards compatibility this field records the per-lane scratch
  // for a 64 lane wavefront. If scratch was allocated for 32 lane waves
  // then the effective size for a 64 lane wave is halved.
  amd_queue_rocr_->scratch_wave64_lane_byte_size = scratch_size_per_wave_ / 64;

  if (device->Major() < 11) {
    COMPUTE_TMPRING_SIZE tmpring_size;
    tmpring_size.bits.WAVESIZE = scratch_size_per_wave_ / 1024;
    tmpring_size.bits.WAVES = scratch_waves_;

    amd_queue_rocr_->compute_tmpring_size = tmpring_size.u32All;
  } else if (device->Major() == 11) {
    COMPUTE_TMPRING_SIZE_GFX11 tmpring_size;
    tmpring_size.bits.WAVESIZE = scratch_size_per_wave_ >> 8;
    tmpring_size.bits.WAVES = scratch_waves_ / device->NumShaderEngine();

    amd_queue_rocr_->compute_tmpring_size = tmpring_size.u32All;
  } else {
    COMPUTE_TMPRING_SIZE_GFX12 tmpring_size = {};
    tmpring_size.bits.WAVESIZE = scratch_size_per_wave_ >> 8;
    tmpring_size.bits.WAVES = scratch_waves_ / device->NumShaderEngine();

    amd_queue_rocr_->compute_tmpring_size = tmpring_size.u32All;
  }

  return;
}

// Free scratch buffers the GPU has retired. force=true releases everything without
// reading the fence, for teardown after DestroyQueue() has invalidated its mapping.
void ComputeQueue::ReclaimRetiredScratch(bool force) {
  if (retired_scratch_.empty()) return;

  // A poisoned fence reads as ~0 and so releases everything: the context is reset.
  const uint64_t completed = (!force && sync_addr) ? LoadSyncValue(sync_addr) : 0;

  size_t keep = 0;
  for (size_t i = 0; i < retired_scratch_.size(); ++i) {
    if (!force && completed < retired_scratch_[i].second) {
      retired_scratch_[keep++] = retired_scratch_[i];
      continue;
    }
    if (auto *mem = GpuMemory::Convert(retired_scratch_[i].first)) delete mem;
  }
  retired_scratch_.resize(keep);
}

bool ComputeQueue::UpdateScratch(uint32_t private_segment_size, bool wave32) {
  ReclaimRetiredScratch();

  const uint32_t wavefront = wave32 ? 32 : 64;
  const uint32_t alignment = 1024 / wavefront;
  private_segment_size = rocr::AlignUp(private_segment_size, alignment);

  uint64_t scratch_size_per_wave = private_segment_size * wavefront;
  uint64_t scratch_size = scratch_size_per_wave * scratch_waves_;

  if (scratch_size > UINT32_MAX) {
    pr_err("scratch_size overflow!\n");
    HandleError(HSA_STATUS_ERROR_INVALID_ARGUMENT);
    return false;
  }

  if (scratch_size_ >= scratch_size)
    return true;

  pr_debug("need realloc scratch buffer, size %" PRIx64 " -> %" PRIx64 "\n",
           scratch_size_, scratch_size);

  GpuMemoryCreateInfo create_info{};
  create_info.size = scratch_size;
  create_info.domain = Wkmi::kLocal;
  GpuMemory *gpu_mem = nullptr;
  auto code = device->CreateGpuMemory(create_info, &gpu_mem);
  if (code != ErrorCode::Success)
    return false;

  if (scratch_base_) {
    // Not freed here: frames already submitted still carry this base in their PM4,
    // so unmapping it now faults. Released once the fence reaches sync_point.
    retired_scratch_.emplace_back(scratch_mem_, sync_point);
  }

  scratch_size_per_wave_ = scratch_size_per_wave;
  scratch_size_ = scratch_size;
  scratch_base_ = reinterpret_cast<void *>(gpu_mem->GpuAddress());
  scratch_mem_ = gpu_mem->GetGpuMemoryHandle();

  InitScratchSRD();
  return true;
}


bool ComputeQueue::RelocateCmdbufScratchBase(uint64_t addr) {
  if (scratch_base_offset_array_.empty()) return true;

  for (size_t i = 0; i < scratch_base_offset_array_.size(); i++) {
    uint32_t* p_compute_user_data =
        reinterpret_cast<uint32_t*>(addr + scratch_base_offset_array_[i]);
    if (device->Major() >= 11) {
      p_compute_user_data[0] = Ptr48Low32(scratch_base_);
      p_compute_user_data[1] = Ptr48High8(scratch_base_);
    } else {
      p_compute_user_data[0] = PtrLow32(scratch_base_);
      p_compute_user_data[1] = (p_compute_user_data[1] & 0xffff0000) | PtrHigh32(scratch_base_);
    }
  }
  scratch_base_offset_array_.clear();

  return true;
}

uint32_t ComputeQueue::UpdateIndexStride(uint32_t srd, bool wave32) {
  assert(device->Major() < 13);

  if (device->Major() == 10) {
    SQ_BUF_RSRC_WORD3_GFX10 srd3;

    srd3.u32All = srd;
    srd3.bits.INDEX_STRIDE = wave32 ? 2 : 3;

    return srd3.u32All;
  } else if (device->Major() == 11) {
    SQ_BUF_RSRC_WORD3_GFX11 srd3;

    srd3.u32All = srd;
    srd3.bits.INDEX_STRIDE = wave32 ? 2 : 3;

    return srd3.u32All;
  } else if (device->Major() == 12) {
    SQ_BUF_RSRC_WORD3_GFX12 srd3;

    srd3.u32All = srd;
    srd3.bits.INDEX_STRIDE = wave32 ? 2 : 3;

    return srd3.u32All;
  }

  return srd;
}

uint64_t ComputeQueue::GetKernelObjAddr(uint64_t addr) const {
  /* convert dev_addr to host_addr */
  auto code = get_gpu_mem((void*)addr);
  if (code && code->IsBlitKernelObject()) {
    return code->GpuAddress();
  }

  uint64_t host_addr = 0;
  auto ret = hsakmt_hsa_ven_amd_loader_query_host_address(
      reinterpret_cast<const void*>(addr), reinterpret_cast<const void**>(&host_addr));
  if (ret == HSA_STATUS_SUCCESS) {
    return host_addr;
  }
  pr_err("failed to query host address for kernel object %p, ret=%d\n", (void*)addr, ret);
  return 0;
}

void ComputeQueue::RingDoorbell(uint64_t value) {
  if (!native_aql_) {
    thread_cond_lock_.lock();
    thread_cond_lock_.unlock();
    pr_debug("compute queue notify %p wptr=%" PRIx64 " rptr=%" PRIx64 "\n", ring, GetRingWptr()->load(),
             GetRingRptr()->load());
    thread_cond_.notify_one();
  } else {
    pr_debug("compute queue notify %p value=%" PRIx64 "\n", ring, value);
    constexpr uint32_t kSizeOfAqlPacket = 64;
    auto aql_addr = reinterpret_cast<uintptr_t>(reinterpret_cast<char*>(ring) +
                                                (value % ring_size) * kSizeOfAqlPacket);
    if (!device->SubmitToAqlQueue(this, aql_addr, kSizeOfAqlPacket, value)) {
      pr_err("AQL doorbell failed, wptr=%" PRIx64 "\n", value);
      assert(!"Doorbell failed!");
    }
  }
}

hsa_status_t ComputeQueue::Init(void) {
  if (use_hws) {
    pr_rocr_info("Scheduler: Microsoft Hardware Scheduler (HWS)\n");
  } else {
    pr_rocr_info("Scheduler: AMD proprietary\n");
  }

  if (native_aql_)
    pr_rocr_info("Submission type: AQL packet\n");
  else
    pr_rocr_info("Submission type: PM4 packet (AQL->PM4 translation)\n");

  hsa_status_t ret = use_hws ? HwsInit() : SwsInit();
  if (ret) {
    return ret;
  }

  ib_start_addr = cmdbuf_addr;
  cmdbuf_aql_frame_size = device->GetAqlFrameSize();
  platform_atomic_support_ = device->SupportPlatformAtomic();

  return ret;
}

hsa_status_t ComputeQueue::Fini(void) {
#if defined(__linux__)
  if (native_aql_) {
    // KMD advances the HwQueue progress fence only on an EOP interrupt, and DestroyHwQueue
    // waits for that fence, so end with a barrier whose completion signal raises one.
    SubmitIrqBarrier();
    return HwsFini();
  }
#endif
  return use_hws ? HwsFini() : SwsFini();
}

#if defined(__linux__)
void ComputeQueue::SubmitIrqBarrier(void) {
  amd_signal_t* signal = irq_barrier_signal_;
  if (signal == nullptr) return;

  rocr::atomic::Store(&signal->value, int64_t{1}, std::memory_order_release);
  if (!SubmitIrqBarrierPacket(reinterpret_cast<uint64_t>(signal))) return;

  constexpr auto kSpinTime = std::chrono::microseconds(100);
  constexpr auto kTimeout = std::chrono::milliseconds(6000);
  constexpr auto kMaxSleep = std::chrono::milliseconds(1);
  const auto start = std::chrono::steady_clock::now();
  const auto spin_end = start + kSpinTime;
  const auto deadline = start + kTimeout;
  std::chrono::microseconds sleep_time(100);
  while (rocr::atomic::Load(&signal->value, std::memory_order_acquire) != 0) {
    const auto now = std::chrono::steady_clock::now();
    if (now < spin_end) continue;
    if (now >= deadline) {
      pr_err("IRQ barrier timed out, wptr=%" PRIx64 " rptr=%" PRIx64 "\n",
             ring_wptr->load(), ring_rptr->load());
      break;
    }
    std::this_thread::sleep_for(sleep_time);
    sleep_time = std::min<std::chrono::microseconds>(sleep_time * 2, kMaxSleep);
  }
}

bool ComputeQueue::SubmitIrqBarrierPacket(uint64_t completion_signal) {
  uint64_t index = ring_wptr->load(std::memory_order_acquire);
  if ((index - ring_rptr->load(std::memory_order_acquire)) >= ring_size) {
    pr_err("no ring slot for IRQ barrier, wptr=%" PRIx64 "\n", index);
    return false;
  }
  if (!ring_wptr->compare_exchange_strong(index, index + 1, std::memory_order_acq_rel)) {
    pr_err("ring wptr moved during queue destroy, wptr=%" PRIx64 "\n", index);
    return false;
  }

  auto* packet = reinterpret_cast<hsa_barrier_and_packet_t*>(
      static_cast<char*>(ring) + (index % ring_size) * sizeof(hsa_barrier_and_packet_t));
  // Leave the header for last so the CP never sees a half-written packet.
  memset(reinterpret_cast<char*>(packet) + sizeof(uint32_t), 0,
         sizeof(*packet) - sizeof(uint32_t));
  packet->completion_signal.handle = completion_signal;

  const uint32_t header =
      (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (1 << HSA_PACKET_HEADER_BARRIER) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  rocr::atomic::Store(reinterpret_cast<uint32_t*>(packet), header, std::memory_order_release);

  RingDoorbell(index);
  return true;
}
#endif

hsa_status_t ComputeQueue::PreSubmit(void) {
  if (!device->WaitPagingFence(this)) return HSA_STATUS_ERROR;

  RelocateCmdbufScratchBase(ib_start_addr);

  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::EndSubmit(void) {
  // The submission just issued is this queue's next ordinal, and the fence
  // value it signals. Point the ib at the frame the one after it will write.
  sync_point = CmdbufFrameRing::NextFenceValue(sync_point);

  ib_start_addr = cmdbuf_addr +
      CmdbufFrameRing::NextFrameIndex(sync_point, device->GetAqlFrameNum()) * cmdbuf_aql_frame_size;
  ib_size = 0;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::Submit(void) {
  hsa_status_t ret = PreSubmit();
  if (ret) return HSA_STATUS_ERROR;

  // The same value EndSubmit() latches into sync_point below, so the frame just
  // written and the fence value that retires it cannot drift apart.
  const uint64_t fence_value = CmdbufFrameRing::NextFenceValue(sync_point);

  pr_debug("submit %p ib=%" PRIx64 " size=%" PRIx64 " wi=%" PRIx64 " fence=%" PRIx64 "\n", ring,
           (uint64_t)ib_start_addr, (uint64_t)ib_size, cmdbuf_aql_frame_write_index, fence_value);

  ret = use_hws ? HwsSubmit(ib_start_addr, ib_size, fence_value)
                : SwsSubmit(ib_start_addr, ib_size, fence_value);
  if (ret) return HSA_STATUS_ERROR;

  ret = EndSubmit();
  if (ret) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::KernelDispatchAqlToPm4(char* cpu, hsa_kernel_dispatch_packet_t* packet) {
  pr_debug(
      "queue %p kernel dispatch head=%x setup=%x wx=%x wy=%x wz=%x "
      "gx=%x gy=%x gz=%x ps=%x gs=%x ko=%" PRIx64 " ka=%p cs=%" PRIx64 "\n",
      ring, packet->header, packet->setup, packet->workgroup_size_x, packet->workgroup_size_y,
      packet->workgroup_size_z, packet->grid_size_x, packet->grid_size_y, packet->grid_size_z,
      packet->private_segment_size, packet->group_segment_size, packet->kernel_object,
      packet->kernarg_address, packet->completion_signal.handle);

  if (packet->workgroup_size_x > 1024 || packet->workgroup_size_y > 1024 ||
      packet->workgroup_size_z > 1024)
    return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  int major = device->Major();
  uint32_t i = ib_size;

  const amd_kernel_code_t* kernel_object =
      (const amd_kernel_code_t*)GetKernelObjAddr(packet->kernel_object);
  if (kernel_object == NULL) {
    return HSA_STATUS_ERROR_INVALID_CODE_OBJECT;
  }

  void* entry = (void*)(packet->kernel_object + kernel_object->kernel_code_entry_byte_offset);
  assert((size_t)entry % AMD_ISA_ALIGN_BYTES == 0);

  pr_debug("kernel object property=%x entry=%p lds=%x+%x\n", kernel_object->kernel_code_properties,
           entry, kernel_object->workgroup_group_segment_byte_size, packet->group_segment_size);

  if (packet->setup == 0 || packet->setup > 3) return HSA_STATUS_ERROR_INCOMPATIBLE_ARGUMENTS;
  if (packet->group_segment_size > device->LdsSize()) return HSA_STATUS_ERROR_INVALID_ALLOCATION;

  uint32_t lds_blks = device->LdsBlocks(packet);
  if (lds_blks > 128) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

  const bool wave32 = AMD_HSA_BITS_GET(kernel_object->kernel_code_properties,
                                       AMD_KERNEL_CODE_PROPERTIES_ENABLE_WAVEFRONT_SIZE32);

  assert(packet->private_segment_size >= kernel_object->workitem_private_segment_byte_size);
  if (!UpdateScratch(packet->private_segment_size, wave32))
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;

  amd_signal_t* signal = (amd_signal_t*)packet->completion_signal.handle;

  // Record start timestamp when enabling profiling
  if (signal && EnableProfiling()) i += cmd_util.BuildCopyData(&signal->start_ts, cpu + i);

  // Build a barrier packet if it is requested
  const bool is_barrier_packet = (packet->header >> HSA_PACKET_HEADER_BARRIER) & 0x1;
  if (is_barrier_packet && needs_barrier) i += cmd_util.BuildBarrier(cpu + i);

  // flush cache
  i += cmd_util.BuildAcquireMem(major, cpu + i);

  if (major >= 11) {
    AppendCmdbufSratchBaseOffset(i + offsetof(struct SetScratchTemplate, scratch_lo));

    i += cmd_util.BuildScratch(ScratchBase(), cpu + i);
    i += cmd_util.BuildComputeShaderParams(cpu + i);
  }

  struct DispatchInfo info;
  info.major = major;
  info.pPacket = packet;
  info.pEntry = entry;
  info.pKernelObject = kernel_object;
  info.ldsBlks = lds_blks;
  // Must be ROCr's queue header: it is what the QUEUE_PTR SGPR exposes to the kernel, and
  // device-side enqueue requires host and kernel to share the same header.
  info.pAmdQueue = amd_queue_rocr_;
  info.wave32 = wave32;
  info.srd = UpdateIndexStride(info.pAmdQueue->scratch_resource_descriptor[3], wave32);
  info.pScratchBase = ScratchBase();
  info.scratchSizePerWave = ScratchSizePerWave();
  memset(info.scratchBaseOffset, 0, sizeof(info.scratchBaseOffset));
  info.offsetCnt = 0;
  info.packetIndex = (reinterpret_cast<uint64_t>(packet) -
                      reinterpret_cast<uint64_t>(amd_queue_rocr_->hsa_queue.base_address)) /
      64;

  size_t size;
  size = cmd_util.BuildDispatch(&info, cpu + i);
  for (int j = 0; j < info.offsetCnt; j++)
    AppendCmdbufSratchBaseOffset(i + info.scratchBaseOffset[j]);
  i += size;

  needs_barrier = (packet->completion_signal.handle == 0);

  if (signal) {
    // wait cs done
    i += cmd_util.BuildBarrier(cpu + i);

    // Record end timestamp when enabling profiling
    if (EnableProfiling()) i += cmd_util.BuildCopyData(&signal->end_ts, cpu + i);

    // flush cache
    i += cmd_util.BuildAcquireMem(major, cpu + i);

    assert(signal->kind == AMD_SIGNAL_KIND_USER);
    uint64_t* signal_addr = (uint64_t*)&signal->value;
    pr_debug("signal value=%" PRIx64 "\n", signal->value);

    if (platform_atomic_support_)
      i += cmd_util.BuildAtomicMem(signal_addr, TC_OP_ATOMIC_ADD_RTN_64, cpu + i,
                                   cache_policy__mec_atomic_mem__bypass, -1);
    else
      pending_signals_.push_back(signal_addr);
  }

  // The ring_rptr is used to record pm4 queue rptr value,
  // dispatch readptr position, this is used to share rptr with
  // aql queue.
  if (platform_atomic_support_)
    i += cmd_util.BuildAtomicMem((uint64_t*)ring_rptr, TC_OP_ATOMIC_ADD_RTN_64, cpu + i);
  else
    i += cmd_util.BuildWriteData64Command(cpu + i, (uint64_t*)ring_rptr,
                                          cmdbuf_aql_frame_write_index + 1);

  // This packet was written at ib_size, not at the frame base: SwitchAql2PM4() merges a
  // run of consecutive dispatches into one frame, which is exactly what
  // cmdbuf_aql_merge_limit_ bounds, so the frame has to be measured cumulatively. Testing
  // this packet alone would never notice the run itself outgrowing the frame.
  if (i > cmdbuf_aql_frame_size) {
    pr_err("PM4 command buffer overflow in KernelDispatch: used %" PRIu64
           " bytes at offset %" PRIu64 ", limit %u bytes\n",
           i - ib_size, ib_size, cmdbuf_aql_frame_size);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  ib_size = i;
  cmdbuf_aql_frame_write_index++;
  packet->header = HSA_PACKET_TYPE_INVALID;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::BarrierGenericAqlToPm4(char* cpu, hsa_barrier_and_packet_t* packet,
                                                  bool is_or) {
  pr_debug("queue %p %s head=%x dep %" PRIx64 " %" PRIx64 " %" PRIx64 " %" PRIx64 " %" PRIx64
           " cs=%" PRIx64 "\n",
           ring, is_or ? "or" : "and", packet->header, packet->dep_signal[0].handle,
           packet->dep_signal[1].handle, packet->dep_signal[2].handle, packet->dep_signal[3].handle,
           packet->dep_signal[4].handle, packet->completion_signal.handle);
  // fix me: can we use gpu packet?
  if (is_or) {
    bool unsignaled = true;
    hsa_signal_t sig[5];
    int n = 0;
    for (int i = 0; i < 5; i++) {
      if (packet->dep_signal[i].handle) sig[n++] = packet->dep_signal[i];
    }

    while (n) {
      for (int i = 0; i < n; i++) {
        if (!hsakmt_hsa_signal_load_relaxed(sig[i])) {
          unsignaled = false;
          break;
        }
      }
      if (!unsignaled) break;

      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
  } else {
    for (int i = 0; i < 5; i++) {
      if (!packet->dep_signal[i].handle) continue;

      hsa_signal_value_t value = hsakmt_hsa_signal_wait_relaxed(
          packet->dep_signal[i], HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
      assert(value == 0);
    }
  }

  int major = device->Major();
  uint32_t i = ib_size;

  if (packet->completion_signal.handle != 0) {
    amd_signal_t* signal = (amd_signal_t*)packet->completion_signal.handle;
    assert(signal->kind == AMD_SIGNAL_KIND_USER);
    uint64_t* signal_addr = (uint64_t*)&signal->value;
    pr_debug("signal value=%" PRIx64 "\n", signal->value);

    // Record start timestamp when enabling profiling
    if (EnableProfiling()) i += cmd_util.BuildCopyData(&signal->start_ts, cpu + i);

    if (needs_barrier) i += cmd_util.BuildBarrier(cpu + i);

    needs_barrier = false;

    // Record end timestamp when enabling profiling
    if (EnableProfiling()) i += cmd_util.BuildCopyData(&signal->end_ts, cpu + i);

    // flush cache
    i += cmd_util.BuildAcquireMem(major, cpu + i);

    if (platform_atomic_support_)
      i += cmd_util.BuildAtomicMem(signal_addr, TC_OP_ATOMIC_ADD_RTN_64, cpu + i,
                                   cache_policy__mec_atomic_mem__bypass, -1);
    else
      pending_signals_.push_back(signal_addr);
  }

  // The ring_rptr is used to record pm4 queue rptr value,
  // dispatch readptr position, this is used to share rptr with
  // aql queue.
  if (platform_atomic_support_)
    i += cmd_util.BuildAtomicMem((uint64_t*)ring_rptr, TC_OP_ATOMIC_ADD_RTN_64, cpu + i);
  else
    i += cmd_util.BuildWriteData64Command(cpu + i, (uint64_t*)ring_rptr,
                                          cmdbuf_aql_frame_write_index + 1);

  // Cumulative for the same reason as in KernelDispatchAqlToPm4(): a barrier terminates a
  // merge run rather than starting one, so it is appended to whatever the run before it
  // already put in this frame.
  if (i > cmdbuf_aql_frame_size) {
    pr_err("PM4 command buffer overflow in BarrierGeneric: used %" PRIu64
           " bytes at offset %" PRIu64 ", limit %u bytes\n",
           i - ib_size, ib_size, cmdbuf_aql_frame_size);
    return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
  }

  ib_size = i;
  cmdbuf_aql_frame_write_index++;
  packet->header = HSA_PACKET_TYPE_INVALID;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::VendorSpecificAqlToPm4(char* cpu, amd_aql_pm4_ib* packet) {
  assert(packet->ven_hdr == AMD_AQL_FORMAT_PM4_IB);

  uint8_t op = (packet->ib_jump_cmd[0] >> PM4_OPCODE_SHIFT) & 0xff;
  assert(op == IT_INDIRECT_BUFFER);
  uint32_t* pm4_addr =
      reinterpret_cast<uint32_t*>((static_cast<uint64_t>(packet->ib_jump_cmd[2]) << 32) |
                                  (static_cast<uint64_t>(packet->ib_jump_cmd[1]) & ~3ull));
  uint32_t pm4_size = packet->ib_jump_cmd[3] & 0xfffff;
  size_t required_size = platform_atomic_support_ ? sizeof(AtomicTemplate)
                                                  : sizeof(WriteDataTemplate);
  bool process_packet = dxg_runtime->vendor_packet_process;

  if (process_packet) {
    required_size += static_cast<size_t>(pm4_size) * sizeof(uint32_t);

    if (packet->completion_signal.handle != 0) {
      required_size += sizeof(BarrierTemplate);
      required_size += device->Major() == 9 ? sizeof(gfx9::AcquireMemTemplate)
                                            : sizeof(gfx10::AcquireMemTemplate);

      if (EnableProfiling()) required_size += 2 * sizeof(PM4MEC_COPY_DATA);
      if (platform_atomic_support_) required_size += sizeof(AtomicTemplate);
    }
  }

  // The IB is inlined at ib_size, not at the frame base: SwitchAql2PM4() defers
  // submission to merge consecutive dispatches, so earlier packets may already
  // own part of this frame and only the remainder is available here.
  if (ib_size + required_size > cmdbuf_aql_frame_size) {
    pr_err("PM4 command buffer overflow in VendorSpecific: required %zu bytes at offset %" PRIu64
           ", limit %u bytes\n",
           required_size, ib_size, cmdbuf_aql_frame_size);
    // Oversized vendor IB: drop the PM4 payload but still retire the AQL
    // packet and signal completion, matching the existing
    // vendor_packet_process=off skip contract below (no queue hang).
    process_packet = false;
  }

  pr_debug("queue %p %s VENDOR_SPECIFIC pkt pm4_addr %p pm4_size %#x cs=%" PRIx64 "\n", ring,
           process_packet ? "process" : "skip", pm4_addr, pm4_size,
           packet->completion_signal.handle);
  for (int i = 0; i < pm4_size; i++) {
    pr_debug("pm4_addr[%d]=%#x\n", i, pm4_addr[i]);
  }

  uint32_t i = ib_size;

  if (process_packet) {
    int major = device->Major();
    memcpy(cpu + i, pm4_addr, pm4_size * sizeof(uint32_t));
    i += pm4_size * sizeof(uint32_t);

    if (packet->completion_signal.handle != 0) {
      amd_signal_t* signal = (amd_signal_t*)packet->completion_signal.handle;
      assert(signal->kind == AMD_SIGNAL_KIND_USER);
      uint64_t* signal_addr = (uint64_t*)&signal->value;
      pr_debug("signal value=%" PRIx64 "\n", signal->value);

      // Record start timestamp when enabling profiling
      if (EnableProfiling()) i += cmd_util.BuildCopyData(&signal->start_ts, cpu + i);

      // if (needs_barrier)
      i += cmd_util.BuildBarrier(cpu + i);

      // needs_barrier = false;

      // Record end timestamp when enabling profiling
      if (EnableProfiling()) i += cmd_util.BuildCopyData(&signal->end_ts, cpu + i);

      // flush cache
      i += cmd_util.BuildAcquireMem(major, cpu + i);

      if (platform_atomic_support_)
        i += cmd_util.BuildAtomicMem(signal_addr, TC_OP_ATOMIC_ADD_RTN_64, cpu + i,
                                     cache_policy__mec_atomic_mem__bypass, -1);
      else
        pending_signals_.push_back(signal_addr);
    }
  } else {
    if (packet->completion_signal.handle != 0) {
      hsakmt_hsa_signal_store_screlease(packet->completion_signal, 0);
    }
  }

  // The ring_rptr is used to record pm4 queue rptr value,
  // dispatch readptr position, this is used to share rptr with
  // aql queue.
  if (platform_atomic_support_)
    i += cmd_util.BuildAtomicMem((uint64_t*)ring_rptr, TC_OP_ATOMIC_ADD_RTN_64, cpu + i);
  else
    i += cmd_util.BuildWriteData64Command(cpu + i, (uint64_t*)ring_rptr,
                                          cmdbuf_aql_frame_write_index + 1);

  // Safety net: required_size above must stay in lockstep with the Build*
  // calls emitted in this function. Catch drift in debug builds if a new
  // Build* call is added without a matching required_size term.
  assert(i <= cmdbuf_aql_frame_size);

  ib_size = i;
  cmdbuf_aql_frame_write_index++;
  // Clear ven_hdr on consume so a recycled slot can't transiently read a stale
  // PM4-IB format before the next producer republishes its body.
  packet->ven_hdr = 0;
  packet->header = HSA_PACKET_TYPE_INVALID;
  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::SwitchAql2PM4(void) {
  uint16_t* packet = (uint16_t*)((char*)ring + (cmdbuf_aql_frame_write_index % ring_size) * 64);
  // Acquire-load the header to pair with the producer's release publication so
  // the packet body is fully visible before we read it; a plain read races the
  // producer's burst commit (it bumps the write index before the slot body is
  // visible) and yields a half-published packet.
  uint16_t header =
      (rocr::atomic::Load(packet, std::memory_order_acquire) >> HSA_PACKET_HEADER_TYPE);
  header &= (1 << HSA_PACKET_HEADER_WIDTH_TYPE) - 1;
  hsa_kernel_dispatch_packet_t* aql_packet = (hsa_kernel_dispatch_packet_t*)packet;
  hsa_status_t ret;

  // A failing translation helper leaves the packet unretired: the write index is
  // not advanced and the header is still valid, so dropping its status would let
  // Process() re-read the same slot forever instead of surfacing the failure.
  switch (header) {
    case HSA_PACKET_TYPE_KERNEL_DISPATCH:
      ret = KernelDispatchAqlToPm4((char*)ib_start_addr, aql_packet);
      if (ret != HSA_STATUS_SUCCESS) return ret;

      // Stop merging packages util below conditions are met:
      // 1) The kernel with completion signal;
      // 2) The merged packets would no longer fit in the current cmdbuf frame
      // 3) The HW queue is empty now, submit the packet right now.
      // 4) The AQL queue is empty now, submit the packet right now.
      // sync_point is 0 until the first submission, when the HW queue is trivially empty.
      if (!(aql_packet->completion_signal.handle) &&
          (cmdbuf_aql_frame_write_index % device->GetAqlMergeLimit()) && sync_point &&
          (LoadSyncValue(sync_addr) != sync_point) &&
          (cmdbuf_aql_frame_write_index != GetRingWptr()->load()))
        return HSA_STATUS_SUCCESS;

      break;
    case HSA_PACKET_TYPE_BARRIER_AND:
      ret = BarrierGenericAqlToPm4((char*)ib_start_addr, (hsa_barrier_and_packet_t*)aql_packet);
      if (ret != HSA_STATUS_SUCCESS) return ret;
      break;
    case HSA_PACKET_TYPE_BARRIER_OR:
      ret =
          BarrierGenericAqlToPm4((char*)ib_start_addr, (hsa_barrier_and_packet_t*)aql_packet, true);
      if (ret != HSA_STATUS_SUCCESS) return ret;
      break;
    case HSA_PACKET_TYPE_VENDOR_SPECIFIC:
      // A burst commit makes the producer bump the write index before the new
      // slot's body is fully visible: the header can already read VENDOR_SPECIFIC
      // (type 0, which passes the INVALID gate) while ven_hdr still holds the slot's
      // stale value. Treat that as not-yet-published and retry next iteration,
      // exactly like an INVALID packet.
      if (((amd_aql_pm4_ib*)aql_packet)->ven_hdr != AMD_AQL_FORMAT_PM4_IB)
        return HSA_STATUS_SUCCESS;
      ret = VendorSpecificAqlToPm4((char*)ib_start_addr, (amd_aql_pm4_ib*)aql_packet);
      if (ret != HSA_STATUS_SUCCESS) return ret;
      break;
    case HSA_PACKET_TYPE_INVALID:
      // When packets are submitted out of order, the format field of current AQL packet
      // may not have been updated yet and is still INVALID. Return HSA_STATUS_SUCCESS and
      // do not process AQL packets before the packet format field is updated.
      assert(false &&
             "Should not reach here, HSA_PACKET_TYPE_INVALID has been filtered in upper layer");
      return HSA_STATUS_SUCCESS;
    default:
      return HSA_STATUS_ERROR_INVALID_PACKET_FORMAT;
  }

  ready_to_submit = true;

  return HSA_STATUS_SUCCESS;
}

hsa_status_t ComputeQueue::Process(void) {
  const uint32_t frame_num = device->GetAqlFrameNum();

  while (cmdbuf_aql_frame_write_index < ring_wptr->load() && !IsInvalidPacket()) {
    pr_debug("process %p wptr=%" PRIx64 " rptr=%" PRIx64 "\n", ring, ring_wptr->load(),
             ring_rptr->load());

    hsa_status_t ret;

    // Frame reuse gate. The frame SwitchAql2PM4() is about to write was last
    // written by the submission that many ordinals back, and that submission
    // signals its own ordinal as a fence value only once every AQL packet
    // merged into it has retired. Waiting for exactly that value is what makes
    // "the GPU is finished with this frame" decidable.
    //
    // Only sync_point is read, so this is a no-op for the remaining packets of
    // a merge run: the run's frame was gated when its first packet claimed it,
    // and re-evaluating here can never name a value this queue has not
    // submitted yet.
    uint64_t reuse_fence = CmdbufFrameRing::NextFrameReuseFence(sync_point, frame_num);
    if (IsFencePoisoned(sync_addr)) {
      pending_signals_.clear();
      if (!thread_stop_.exchange(true))
        HandleError(static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION));
      return static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION);
    }
    if (LoadSyncValue(sync_addr) < reuse_fence) {
      if (!device->CpuWait(&syncobj, &reuse_fence, 1, false)) return HSA_STATUS_ERROR;
      if (IsFencePoisoned(sync_addr)) {
        pending_signals_.clear();
        if (!thread_stop_.exchange(true))
          HandleError(static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION));
        return static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION);
      }
    }

    ret = SwitchAql2PM4();
    if (ret != HSA_STATUS_SUCCESS) return ret;

    if (!ready_to_submit) continue;

    ret = Submit();
    if (ret != HSA_STATUS_SUCCESS) {
      pending_signals_.clear();
      return ret;
    }

    // CPU wait for GPU fence, then decrement all pending completion signals.
    // Without platform atomics the GPU cannot decrement signals itself, so the
    // AqlToPm4Thread does it on the CPU once the submission has retired.
    if (!platform_atomic_support_ && !pending_signals_.empty()) {
      if (IsFencePoisoned(sync_addr)) {
        pending_signals_.clear();
        if (!thread_stop_.exchange(true))
          HandleError(static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION));
        return static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION);
      }
      if (LoadSyncValue(sync_addr) < sync_point) {
        if (!device->CpuWait(&syncobj, &sync_point, 1, false)) {
          pr_err("GPU fence wait failed (sync_addr=%" PRIu64 " expected=%" PRIu64 ")\n",
                 LoadSyncValue(sync_addr), sync_point);
          pending_signals_.clear();
          return HSA_STATUS_ERROR;
        }
        if (IsFencePoisoned(sync_addr)) {
          pending_signals_.clear();
          if (!thread_stop_.exchange(true))
            HandleError(static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION));
          return static_cast<hsa_status_t>(HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION);
        }
      }
      for (uint64_t* addr : pending_signals_)
        rocr::atomic::Decrement(addr);
      pending_signals_.clear();
    }

    ready_to_submit = false;

    pr_debug("done %p wptr=%" PRIx64 " rptr=%" PRIx64 "\n", ring, ring_wptr->load(),
             ring_rptr->load());
  }

  return HSA_STATUS_SUCCESS;
}

void SDMAQueue::SdmaThread(SDMAQueue* queue) {
  while (true) {
    decltype(queue->wptr_queue_) pendings;
    {
      std::unique_lock<std::mutex> lock(queue->thread_cond_lock_);
      while (queue->wptr_queue_.empty() && !queue->thread_stop_) queue->thread_cond_.wait(lock);

      if (queue->thread_stop_) break;

      pendings.swap(queue->wptr_queue_);
    }

    for (const auto [start, end] : pendings) {
      pr_debug("wptr %" PRIx64 " %" PRIx64 "\n", start, end);

      SDMA_PKT_POLL_REGMEM* poll_pkt = reinterpret_cast<SDMA_PKT_POLL_REGMEM*>(
          queue->cmdbuf_addr + queue->WrapIntoRocrRing(start));
      SDMA_PKT_POLL_REGMEM* poll_next_pkt = poll_pkt + 1;
      while (queue->IsPollPacket(poll_pkt)) {
        uint64_t poll_addr =
            poll_pkt->ADDR_LO_UNION.addr_31_0 | (uint64_t)poll_pkt->ADDR_HI_UNION.addr_63_32 << 32;

        uint64_t poll_val = poll_pkt->VALUE_UNION.value;
        uint32_t skip = 1;

        if (queue->IsPollPacket(poll_next_pkt)) {
          uint64_t poll_next_addr = poll_next_pkt->ADDR_LO_UNION.addr_31_0 |
              (uint64_t)poll_next_pkt->ADDR_HI_UNION.addr_63_32 << 32;

          if (poll_next_addr + sizeof(uint32_t) == poll_addr) {
            poll_addr = poll_next_addr;
            poll_val =
                poll_next_pkt->VALUE_UNION.value | (uint64_t)poll_pkt->VALUE_UNION.value << 32;
            skip = 2;
          }
        }

        amd_signal_t* signal = (amd_signal_t*)((char*)poll_addr - offsetof(amd_signal_t, value));
        uint64_t signal_handle = reinterpret_cast<uint64_t>(signal);
        pr_debug("poll signal %#" PRIx64 " addr %#" PRIx64 " val %" PRId64 "\n", signal_handle, poll_addr, poll_val);
        hsa_signal_t hsa_signal = {signal_handle};
        // HACK: We use WAIT_STATE_ACTIVE because SDMA occasionally misses
        // interrupts. Reason is still unknown.
        hsa_signal_value_t value = hsakmt_hsa_signal_wait_relaxed(
            hsa_signal, HSA_SIGNAL_CONDITION_EQ, poll_val, kMaxWaitTimeoutTicks, HSA_WAIT_STATE_ACTIVE);
        if (value != poll_val) {
          pr_err("poll signal %llu != %llu, stalled for more than %llu ticks?\n", value, poll_val, kMaxWaitTimeoutTicks);
        }

        memset(poll_pkt, 0, skip * sizeof(*poll_pkt));
        poll_pkt += skip;
        poll_next_pkt += skip;
      }
      if (queue->native_sdma_) {
        // Native WDDM HwQueue: the ring is the command stream, so there is no IB to prepare.
        if (!queue->SubmitNative(start, end)) {
          pr_err("native SDMA submit failed for span %" PRIx64 "-%" PRIx64 "\n", start, end);
        }
        // Released once this span is submitted -- also on failure
        queue->thread_pending_.fetch_sub(1, std::memory_order_release);
      } else {
        queue->PreparePacket(queue->WrapIntoRocrRing(start), end - start);
        std::atomic_thread_fence(std::memory_order_release);
        queue->Submit();
      }
    }
  }
  pr_debug("sdma thread exit\n");
}

SDMAQueue::SDMAQueue(WDDMDevice* device, void* ring, uint64_t cmdbuf_size, uint32_t engine,
                     bool use_hws)
    : WDDMQueue(device, reinterpret_cast<uint64_t>(ring), cmdbuf_size, engine, use_hws),
      wptr_next_(0),
      wptr_pre_(0),
      rptr_next(0),
      thread_stop_(false),
      ib_size(0),
      ib_start_addr(0) {
  needs_cwsr_ = false;
  native_sdma_ = use_hws && device->IsSdmaSupported();
  gpu_poll_ = dxg_runtime->sdma_gpu_poll_;

  // kmd_support is HWSInfo2Flags.SupportHsaSdmaQueue, logged separately from the decision so
  // "the KMD cannot do this" is distinguishable from "HWS is off".
  pr_rocr_info("SDMA user queue: kmd_support=%d hws=%d -> %s, dependency polls: %s\n",
               (int)device->IsSdmaSupported(), (int)use_hws,
               native_sdma_ ? "native user queue (WDDM HwQueue submit)"
                            : "legacy SWS translation thread",
               (native_sdma_ && gpu_poll_) ? "SDMA engine" : "host thread");

  // The SDMA-AQL user queue needs an AmdQueueT allocation for its read_dispatch_id (rptr)
  // report and ROCr provides none, so allocate a page BEFORE CreateQueue (which runs
  // CreateHwQueue). Without it CreateHwQueue fails with STATUS_UNSUCCESSFUL.
  if (native_sdma_) {
    GpuMemoryCreateInfo create_info{};
    create_info.size = dxg_runtime->page_size;
    create_info.domain = Wkmi::kSystem;
    // Queue-object allocation so wkmi sets AllocRequest3Flags.AmdQueueT; without that flag
    // the KMD rejects the SDMA-AQL HwQueue with "AmdQueueT flag not set".
    create_info.mem_flags = Wkmi::kQueueObject;
    GpuMemory* gpu_mem = nullptr;
    auto code = device->CreateGpuMemory(create_info, &gpu_mem);
    if (code != ErrorCode::Success) {
      pr_err("SDMA user queue: AmdQueueT page allocation failed, code=%d, size=%" PRIu64 "\n",
             static_cast<int>(code), static_cast<uint64_t>(create_info.size));
      return;
    }
    amd_queue_memory_ = gpu_mem;

    // Zero the page: read_dispatch_id here is the ring read offset (GetRingRptr), and a
    // garbage initial value would break the producer's free-space math before the first update.
    if (gpu_mem != nullptr && gpu_mem->CpuAddress() != nullptr)
      std::memset(gpu_mem->CpuAddress(), 0, create_info.size);
  }

  bool ret = device->CreateQueue(this);
  if (!ret) {
    if (amd_queue_memory_) {
      delete amd_queue_memory_;
      amd_queue_memory_ = nullptr;
    }
    pr_err("SDMA queue creation failed: engine=%u, hws=%d, path=%s\n", engine, (int)use_hws,
           native_sdma_ ? "native user queue" : "legacy SWS translation thread");
    return;
  }

  if (!native_sdma_ || !gpu_poll_) thread_ = std::thread(SdmaThread, this);
}

SDMAQueue::~SDMAQueue() {
  if (thread_.joinable()) {
    thread_cond_lock_.lock();
    thread_stop_ = true;
    thread_cond_lock_.unlock();
    thread_cond_.notify_one();
    thread_.join();
  }

  device->DestroyQueue(this);

  if (amd_queue_memory_) {
    delete amd_queue_memory_;
    amd_queue_memory_ = nullptr;
  }
}

// One Navi4+ SDMA FENCE_CONDITIONAL_INTERRUPT packet (8 dwords) at dst: the HW writes
// FENCE_DATA to FENCE_ADDR, then raises the queue's fence interrupt when
// FENCE_DATA >= *FENCE_REF_ADDR, so the KMD's existing WDDM fence-reporting path advances the
// OS fence. INTERRUPT_CONTEXT is the doorbell offset the KMD uses to identify the queue.
// Pre-Navi4 needs a separate TRAP packet.
//
// ref_va is fence_va, so the comparison is against the value just written and the interrupt
// always fires.
static size_t SdmaFenceCondIntPacket(void* dst, uint64_t fence_va, uint64_t fence_val,
                                     uint64_t ref_va, uint32_t interrupt_context) {
  // SDMA_PKT_FENCE_CONDITIONAL_INTERRUPT in drivers\drivers\ubm\gfx12\gfx12_sdma_pkt_struct.h
  uint32_t* dw = reinterpret_cast<uint32_t*>(dst);
  dw[0] = 0x80000105u;                             // op=5, sub_op=1, ddw=1 (sys=0)
  dw[1] = static_cast<uint32_t>(fence_va);         // FENCE_ADDR lo
  dw[2] = static_cast<uint32_t>(fence_va >> 32);   // FENCE_ADDR hi
  dw[3] = static_cast<uint32_t>(fence_val);        // FENCE_DATA lo
  dw[4] = static_cast<uint32_t>(fence_val >> 32);  // FENCE_DATA hi
  dw[5] = static_cast<uint32_t>(ref_va);           // FENCE_REF_ADDR lo
  dw[6] = static_cast<uint32_t>(ref_va >> 32);     // FENCE_REF_ADDR hi
  dw[7] = interrupt_context;                       // INTERRUPT_CONTEXT (doorbell offset)
  return 32;
}

// Writes the progress-fence epilogue into the headroom the producer reserved at the tail of
// [start, end) and submits the span through the WDDM HwQueue.
bool SDMAQueue::SubmitNative(uint64_t start, uint64_t end) {
  // Residency barrier, same as the legacy Submit() path: a queued paging operation must finish
  // before the engine touches those pages.
  if (!device->WaitPagingFence(this)) {
    pr_err("paging fence wait failed, wptr=%" PRIx64 "\n", end);
    return false;
  }

  // The producer reserved kHwQueueEpilogueBytes of trailing headroom and `end` is already
  // past it, so fill [end-epilogue, end) and submit `end` UNCHANGED. Advancing the wptr
  // here would drift the producer's write index and corrupt the ring.
  const uint32_t epilogue = kHwQueueEpilogueBytes;
  const uint64_t ring_size = cmdbuf_size;
  char* ring_base = reinterpret_cast<char*>(cmdbuf_addr);
  const uint64_t fence_va = hwqueue_progress_fence_va_;

  // Per the KMD spec the UMD increments this by 1 per submit, and the same id goes into both
  // the FENCE packet and the submit DDI. It is not a ring read pointer -- that is reported
  // separately into amd_queue_t::read_dispatch_id (GetRingRptr).
  const uint64_t fence_id = ++hwqueue_fence_id_;

  // Both producers reserve packets+epilogue as one contiguous span, so it cannot straddle the
  // ring end and needs no NOP padding here.
  assert(end >= epilogue && "SDMA submit smaller than reserved epilogue");
  const size_t base = static_cast<size_t>((end - epilogue) % ring_size);
  assert(base + epilogue <= ring_size && "reserved SDMA epilogue straddles ring end");
  char* ep = ring_base + base;
  size_t n = 0;
  n += SdmaFenceCondIntPacket(ep + n, fence_va, fence_id, fence_va, aql_doorbell_offset_);

  std::atomic_thread_fence(std::memory_order_release);

  if (!device->SubmitToSdmaHwQueue(this, end)) {
    pr_err("SDMA doorbell failed, wptr=%" PRIx64 " fence=%" PRIx64 "\n", end, fence_id);
    assert(!"SDMA doorbell failed!");
    return false;
  }

  return true;
}

bool SDMAQueue::ContainPollPacket(uint64_t start, uint64_t end) {
  if (end - start < sizeof(SDMA_PKT_POLL_REGMEM)) return false;
  return IsPollPacket(
      reinterpret_cast<SDMA_PKT_POLL_REGMEM*>(cmdbuf_addr + WrapIntoRocrRing(start)));
}

void SDMAQueue::RingDoorbell(uint64_t /*value*/) {
  pr_debug("sdma ringdoorbell %#" PRIx64 " %#" PRIx64 "\n", wptr_pre_, wptr_next_);
  // The synchronization with worker thread is lock-free when SDMA user queue enabled.
  if (native_sdma_ && thread_pending_.load(std::memory_order_acquire) == 0 &&
      (gpu_poll_ || !ContainPollPacket(wptr_pre_, wptr_next_))) {
    const uint64_t start = wptr_pre_;
    const uint64_t end = wptr_next_;
    wptr_pre_ = wptr_next_;
    if (!SubmitNative(start, end)) {
      pr_err("native SDMA submit failed for span %" PRIx64 "-%" PRIx64 " (doorbell path)\n",
             start, end);
    }
    return;
  }

  {
    std::lock_guard<std::mutex> lock(thread_cond_lock_);
    wptr_queue_.emplace_back(wptr_pre_, wptr_next_);
    // Counted before the notify so the thread can never drain and decrement below the value
    // this enqueue contributed. Gated to match SdmaThread's decrement: the legacy path neither
    // counts nor reads this, so leaving it ungated would grow it without bound.
    if (native_sdma_) thread_pending_.fetch_add(1, std::memory_order_relaxed);
    thread_cond_.notify_one();
  }
  wptr_pre_ = wptr_next_;
}

hsa_status_t SDMAQueue::Init(void) {
  // Zero the ring before HwsInit. For the SWS path the order doesn't matter.
  std::memset((char*)cmdbuf_addr, 0, cmdbuf_size);

  hsa_status_t ret = use_hws ? HwsInit() : SwsInit();
  return ret;
}

hsa_status_t SDMAQueue::Fini(void) { return use_hws ? HwsFini() : SwsFini(); }

int SDMAQueue::PreparePacket(uint32_t offset, uint64_t size) {
  ib_start_addr = cmdbuf_addr + offset;
  ib_size = size;
  rptr_next += ib_size;

  return STATUS_SUCCESS;
}

hsa_status_t SDMAQueue::Submit(void) {
  if (!device->WaitPagingFence(this)) return HSA_STATUS_ERROR;

  int ret = use_hws ? HwsSubmit(ib_start_addr, ib_size, rptr_next)
                    : SwsSubmit(ib_start_addr, ib_size, rptr_next);
  if (ret) return HSA_STATUS_ERROR;

  return HSA_STATUS_SUCCESS;
}

}  // namespace thunk
}  // namespace wsl
