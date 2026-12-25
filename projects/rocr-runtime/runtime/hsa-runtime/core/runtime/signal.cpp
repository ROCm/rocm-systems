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

#ifndef HSA_RUNTME_CORE_SIGNAL_CPP_
#define HSA_RUNTME_CORE_SIGNAL_CPP_

#include "core/inc/signal.h"

#include <algorithm>
#include <atomic>
#include <numeric>
#include <vector>

#include "core/util/timer.h"
#include "core/inc/default_signal.h"
#include "core/inc/interrupt_signal.h"
#include "core/inc/runtime.h"
#include "core/util/logging.h"
#if defined(_WIN32)
#include "malloc.h"
#endif

namespace rocr {
namespace core {

namespace {
// Bytes needed for the event_age array passed to hsaKmtWaitOnMultipleEvents_Ext:
// one uint64_t per unique event. Shared by the allocation and the memset so the
// two cannot disagree.
inline constexpr std::size_t WaitEventAgeBytes(uint32_t unique_evts) {
  return static_cast<std::size_t>(unique_evts) * sizeof(uint64_t);
}
static_assert(WaitEventAgeBytes(100) == 800,
              "event_age buffer must reserve one uint64_t per unique signal");
}  // namespace

std::mutex Signal::ipcLock_;
std::map<decltype(hsa_signal_t::handle), Signal*> Signal::ipcMap_;

void SharedSignalPool_t::clear() {
  ifdebug {
    size_t capacity = 0;
    for (auto& block : block_list_) capacity += block.second;
    if (capacity != free_list_.size())
      debug_print("Warning: Resource leak detected by SharedSignalPool, %zd Signals leaked.\n",
                  capacity - free_list_.size());
  }

  for (auto& block : block_list_) free_()(block.first);
  block_list_.clear();
  free_list_.clear();
}

SharedSignal* SharedSignalPool_t::alloc() {
  std::lock_guard<HybridMutex> lock(lock_);
  if (free_list_.empty()) {
    SharedSignal* block = reinterpret_cast<SharedSignal*>(
        allocate_()(block_size_ * sizeof(SharedSignal), __alignof(SharedSignal), core::MemoryRegion::AllocateNonPaged, 0));
    if (block == nullptr) {
      block_size_ = minblock_;
      block = reinterpret_cast<SharedSignal*>(
          allocate_()(block_size_ * sizeof(SharedSignal), __alignof(SharedSignal), core::MemoryRegion::AllocateNonPaged, 0));
      if (block == nullptr) throw std::bad_alloc();
    }

    MAKE_NAMED_SCOPE_GUARD(throwGuard, [&]() { free_()(block); });
    block_list_.push_back(std::make_pair(block, block_size_));
    throwGuard.Dismiss();


    for (int i = 0; i < block_size_; i++) {
      free_list_.push_back(&block[i]);
    }

    block_size_ *= 2;
  }

  SharedSignal* ret = free_list_.back();
  new (ret) SharedSignal();
  free_list_.pop_back();

  LogTrace(rocr::LOG_POOL, "SharedSignalPool::alloc: ptr=%p pool_size=%zu", (void*)ret,
               free_list_.size());

  return ret;
}

void SharedSignalPool_t::free(SharedSignal* ptr) {
  if (ptr == nullptr) return;

  ptr->~SharedSignal();
  std::lock_guard<HybridMutex> lock(lock_);

  ifdebug {
    bool valid = false;
    for (auto& block : block_list_) {
      if ((block.first <= ptr) &&
          (uintptr_t(ptr) < uintptr_t(block.first) + block.second * sizeof(SharedSignal))) {
        valid = true;
        break;
      }
    }
    assert(valid && "Object does not belong to pool.");
  }

  free_list_.push_back(ptr);

  LogTrace(rocr::LOG_POOL, "SharedSignalPool::free: ptr=%p pool_size=%zu", (void*)ptr,
               free_list_.size());
}

LocalSignal::LocalSignal(hsa_signal_value_t initial_value, bool exportable) {
  ROCR_TRACE_ENTER(rocr::LOG_SIGNAL, "initial=%lld exportable=%d", (long long)initial_value,
                   exportable ? 1 : 0);
  shared_signal_ =
      local_signal_
          .emplace(exportable ? nullptr : core::Runtime::runtime_singleton_->GetSharedSignalPool(),
                   exportable ? core::MemoryRegion::AllocateIPC : 0)
          .shared_object();
  shared_signal_->amd_signal.value = initial_value;
  LogVerbose(rocr::LOG_SIGNAL, "EXIT LocalSignal() -> signal=%p",
             (void*)&shared_signal_->amd_signal);
}

LocalSignal::LocalSignal(hsa_signal_value_t initial_value, SignalBatch* batch,
                         SharedSignal* slot)
    : batch_(batch), shared_signal_(slot) {
  ROCR_TRACE_ENTER(rocr::LOG_SIGNAL, "initial=%lld batch=%p slot=%p", (long long)initial_value,
                   (void*)batch, (void*)slot);
  batch_->AcquireSlot();
  shared_signal_->amd_signal.value = initial_value;
  LogVerbose(rocr::LOG_SIGNAL, "EXIT LocalSignal() -> signal=%p",
             (void*)&shared_signal_->amd_signal);
}

LocalSignal::~LocalSignal() {
  if (batch_ != nullptr) batch_->ReleaseSlot(shared_signal_);
}

void Signal::registerIpc() {
  std::lock_guard<std::mutex> lock(ipcLock_);
  auto handle = Convert(this);
  assert(ipcMap_.find(handle.handle) == ipcMap_.end() &&
         "Can't register the same IPC signal twice.");
  ipcMap_[handle.handle] = this;

  LogDebug(rocr::LOG_SIGNAL | rocr::LOG_IPC, "Signal::registerIpc: handle=0x%llx",
               (unsigned long long)handle.handle);
}

bool Signal::deregisterIpc() {
  std::lock_guard<std::mutex> lock(ipcLock_);
  if (refcount_ != 0) return false;
  auto handle = Convert(this);
  const auto& it = ipcMap_.find(handle.handle);
  assert(it != ipcMap_.end() && "Deregister on non-IPC signal.");
  ipcMap_.erase(it);

  LogDebug(rocr::LOG_SIGNAL | rocr::LOG_IPC, "Signal::deregisterIpc: handle=0x%llx",
               (unsigned long long)handle.handle);

  return true;
}

Signal* Signal::lookupIpc(hsa_signal_t signal) {
  std::lock_guard<std::mutex> lock(ipcLock_);
  const auto& it = ipcMap_.find(signal.handle);
  if (it == ipcMap_.end()) return nullptr;
  return it->second;
}

Signal* Signal::duplicateIpc(hsa_signal_t signal) {
  std::lock_guard<std::mutex> lock(ipcLock_);
  const auto& it = ipcMap_.find(signal.handle);
  if (it == ipcMap_.end()) return nullptr;
  it->second->refcount_++;
  it->second->Retain();
  return it->second;
}

void Signal::Release() {
  if (--retained_ != 0) return;
  if (!isIPC())
    doDestroySignal();
  else if (deregisterIpc())
    doDestroySignal();
}

Signal::~Signal() {
  signal_.kind = AMD_SIGNAL_KIND_INVALID;
  if (refcount_ == 1 && isIPC()) {
    refcount_ = 0;
    deregisterIpc();
  }
}

uint32_t Signal::WaitMultiple(uint32_t signal_count, const hsa_signal_t* hsa_signals,
                              const hsa_signal_condition_t* conds, const hsa_signal_value_t* values,
                              uint64_t timeout, hsa_wait_state_t wait_hint,
                              std::vector<hsa_signal_value_t>& satisfying_values,
                              bool wait_on_all, bool wake_async_monitor) {
  hsa_signal_handle* signals =
      reinterpret_cast<hsa_signal_handle*>(const_cast<hsa_signal_t*>(hsa_signals));

  for (uint32_t i = 0; i < signal_count; i++) signals[i]->Retain();

  MAKE_SCOPE_GUARD([&]() {
    for (uint32_t i = 0; i < signal_count; i++) signals[i]->Release();
  });

  uint32_t prior = 0;
  for (uint32_t i = 0; i < signal_count; i++) prior = Max(prior, signals[i]->waiting_++);

  MAKE_SCOPE_GUARD([&]() {
    for (uint32_t i = 0; i < signal_count; i++) signals[i]->waiting_--;
  });

  if (!core::Runtime::runtime_singleton_->KfdVersion().supports_event_age)
      // Allow only the first waiter to sleep. Without event age tracking,
      // race condition can cause some threads to sleep without wakeup since missing interrupt.
      if (prior != 0) wait_hint = HSA_WAIT_STATE_ACTIVE;

  // Ensure that all signals in the list can be slept on.
  if (wait_hint != HSA_WAIT_STATE_ACTIVE) {
    for (uint32_t i = 0; i < signal_count; i++) {
      if (signals[i]->EopEvent() == NULL) {
        wait_hint = HSA_WAIT_STATE_ACTIVE;
        break;
      }
    }
  }

  const uint32_t small_size = 10;
  HsaEvent* short_evts[small_size];
  HsaEvent** evts = NULL;
  uint32_t unique_evts = 0;
  if (wait_hint != HSA_WAIT_STATE_ACTIVE) {
    if (signal_count > small_size)
      evts = new HsaEvent* [signal_count];
    else
      evts = short_evts;
    for (uint32_t i = 0; i < signal_count; i++)
      evts[i] = signals[i]->EopEvent();
    std::sort(evts, evts + signal_count);
    HsaEvent** end = std::unique(evts, evts + signal_count);
    unique_evts = uint32_t(end - evts);
  }
  MAKE_SCOPE_GUARD([&]() {
    if (signal_count > small_size) delete[] evts;
  });
#if defined(__linux__) || defined(__FreeBSD__)
  uint64_t event_age[unique_evts];
#else
  auto event_age = reinterpret_cast<uint64_t*>(_alloca(WaitEventAgeBytes(unique_evts)));
#endif
  memset(event_age, 0, WaitEventAgeBytes(unique_evts));
  if (core::Runtime::runtime_singleton_->KfdVersion().supports_event_age)
    for (uint32_t i = 0; i < unique_evts; i++)
      event_age[i] = 1;

  int64_t value;

  timer::fast_clock::time_point start_time = timer::fast_clock::now();

  // Set a polling timeout value
  const timer::fast_clock::duration kMaxElapsed = std::chrono::microseconds(200);

  // Convert timeout value into the fast_clock domain
  const timer::fast_clock::duration fast_timeout = timer::GetFastTimeout(timeout);

  std::vector<uint32_t> unmet_condition_ids(signal_count);
  std::iota(unmet_condition_ids.begin(), unmet_condition_ids.end(), 0);

  while (true) {
    // Cannot mwaitx - polling multiple signals
    for (auto it = unmet_condition_ids.begin(); it != unmet_condition_ids.end();) {
      auto i = *it;
      bool condition_met = false;
      if (!signals[i]->IsValid())
        return uint32_t(-1);

      value =
          atomic::Load(&signals[i]->signal_.value, std::memory_order_relaxed);

      switch (conds[i]) {
        case HSA_SIGNAL_CONDITION_EQ: {
          condition_met = (value == values[i]);
          break;
        }
        case HSA_SIGNAL_CONDITION_NE: {
          condition_met = (value != values[i]);
          break;
        }
        case HSA_SIGNAL_CONDITION_GTE: {
          condition_met = (value >= values[i]);
          break;
        }
        case HSA_SIGNAL_CONDITION_LT: {
          condition_met = (value < values[i]);
          break;
        }
        default:
          return uint32_t(-1);
      }
      if (condition_met) {
        it = unmet_condition_ids.erase(it);
        if (!wait_on_all) {
          // wait-any callers only need satisfying_values[0] per WaitMultiple()'s contract.
          satisfying_values[0] = value;
          return i;
        }
        satisfying_values[i] = value;
        if (unmet_condition_ids.empty())
          return 0;
      } else {
        ++it;
      }
    }

    timer::fast_clock::time_point time = timer::fast_clock::now();
    if (time - start_time > fast_timeout) {
      return uint32_t(-1);
    }

    if (wait_hint == HSA_WAIT_STATE_ACTIVE) {
      continue;
    }

    if (time - start_time < kMaxElapsed) {
    //  os::uSleep(20);
      continue;
    }

    uint32_t wait_ms;
    auto time_remaining = fast_timeout - (time - start_time);
    uint64_t ct=timer::duration_cast<std::chrono::milliseconds>(
      time_remaining).count();
    wait_ms = (ct>0xFFFFFFFEu) ? 0xFFFFFFFEu : ct;
    HSAKMT_CALL(hsaKmtWaitOnMultipleEvents_Ext(evts, unique_evts, wait_on_all, wait_ms, event_age));

    // As in InterruptSignal::WaitRelaxed(), this wait may have taken the notification the
    // async event monitor is parked on.
    if (wake_async_monitor && !core::Runtime::runtime_singleton_->KfdVersion().supports_event_age) {
      for (uint32_t i = 0; i < signal_count; i++) {
        if (signals[i]->waiting_ > 1) {
          core::Runtime::runtime_singleton_->WakeAsyncSignalMonitor();
          break;
        }
      }
    }
  }
}

/*
 * Special handler to wait listen for exceptions from underlying driver.
 */
uint32_t Signal::WaitAnyExceptions(uint32_t signal_count, const hsa_signal_t* hsa_signals,
                         const hsa_signal_condition_t* conds, const hsa_signal_value_t* values,
                         hsa_signal_value_t* satisfying_value) {

  uint32_t wait_ms = uint32_t(-1);
  hsa_signal_handle* signals =
      reinterpret_cast<hsa_signal_handle*>(const_cast<hsa_signal_t*>(hsa_signals));

  for (uint32_t i = 0; i < signal_count; i++) signals[i]->Retain();

  MAKE_SCOPE_GUARD([&]() {
    for (uint32_t i = 0; i < signal_count; i++) signals[i]->Release();
  });

  uint32_t prior = 0;
  for (uint32_t i = 0; i < signal_count; i++) prior = Max(prior, signals[i]->waiting_++);


  MAKE_SCOPE_GUARD([&]() {
    for (uint32_t i = 0; i < signal_count; i++) signals[i]->waiting_--;
  });

  if (!core::Runtime::runtime_singleton_->KfdVersion().supports_event_age)
      // Allow only the first waiter to sleep. Without event age tracking,
      // race condition can cause some threads to sleep without wakeup since missing interrupt.
      if (prior != 0) wait_ms = 0;

  HsaEvent** evts = new HsaEvent* [signal_count];
  MAKE_SCOPE_GUARD([&]() { delete[] evts; });

  uint32_t unique_evts = 0;

  for (uint32_t i = 0; i < signal_count; i++) {
    assert(signals[i]->EopEvent() != NULL);
    evts[i] = signals[i]->EopEvent();
  }

  std::sort(evts, evts + signal_count);
  HsaEvent** end = std::unique(evts, evts + signal_count);
  unique_evts = uint32_t(end - evts);
#if defined(__linux__) || defined(__FreeBSD__)
  uint64_t event_age[unique_evts];
#else
  auto event_age = reinterpret_cast<uint64_t*>(_alloca(WaitEventAgeBytes(unique_evts)));
#endif
  memset(event_age, 0, WaitEventAgeBytes(unique_evts));
  if (core::Runtime::runtime_singleton_->KfdVersion().supports_event_age)
    for (uint32_t i = 0; i < unique_evts; i++)
      event_age[i] = 1;

  int64_t value;

  bool condition_met = false;
  while (true) {
    // Cannot mwaitx - polling multiple signals

    for (uint32_t i = 0; i < signal_count; i++) {
      if (!signals[i]->IsValid())
        return uint32_t(-1);

      const HSA_EVENTTYPE event_type = signals[i]->EopEvent()->EventData.EventType;
      if (event_type == HSA_EVENTTYPE_MEMORY) {
        const HsaMemoryAccessFault& fault =
            signals[i]->EopEvent()->EventData.EventData.MemoryAccessFault;
        if (fault.Flags == HSA_EVENTID_MEMORY_FATAL_PROCESS) return i;
      } else if (event_type == HSA_EVENTTYPE_HW_EXCEPTION) {
        const HsaHwException& exception =
            signals[i]->EopEvent()->EventData.EventData.HwException;
        if (exception.MemoryLost) return i;
      }

      value = atomic::Load(&signals[i]->signal_.value, std::memory_order_relaxed);

      switch (conds[i]) {
        case HSA_SIGNAL_CONDITION_EQ: {
          condition_met = (value == values[i]);
          break;
        }
        case HSA_SIGNAL_CONDITION_NE: {
          condition_met = (value != values[i]);
          break;
        }
        case HSA_SIGNAL_CONDITION_GTE: {
          condition_met = (value >= values[i]);
          break;
        }
        case HSA_SIGNAL_CONDITION_LT: {
          condition_met = (value < values[i]);
          break;
        }
        default: {
          return uint32_t(-1);
        }
      }
      if (condition_met) {
        if (satisfying_value != NULL) *satisfying_value = value;
        // Some other signal in the list satisfied condition
        return i;
      }
    }

    HSAKMT_CALL(hsaKmtWaitOnMultipleEvents_Ext(evts, unique_evts, false, wait_ms, event_age));
  } //while
}

SignalGroup::SignalGroup(uint32_t num_signals, const hsa_signal_t* hsa_signals)
    : count(num_signals) {
  if (count != 0) {
    signals = new hsa_signal_t[count];
  } else {
    signals = NULL;
  }
  if (signals == NULL) return;
  for (uint32_t i = 0; i < count; i++) signals[i] = hsa_signals[i];
}

void FlushDeviceStores(volatile int64_t* stored, int64_t value) {
  store_fence();
  *stored = value;
  memory_fence();
  (void)*stored;
}

int64_t Signal::UpdateValueWithoutRmw(ValueOp op, int64_t operand, int64_t expected) {
  int64_t previous = 0;
  int64_t next = operand;
  if (op != ValueOp::kStore) {
    previous = atomic::Load(&signal_.value, std::memory_order_acquire);
    switch (op) {
      case ValueOp::kAnd:
        next = previous & operand;
        break;
      case ValueOp::kOr:
        next = previous | operand;
        break;
      case ValueOp::kXor:
        next = previous ^ operand;
        break;
      case ValueOp::kAdd:
        next = previous + operand;
        break;
      case ValueOp::kSub:
        next = previous - operand;
        break;
      case ValueOp::kCas:
        if (previous != expected) return previous;
        break;
      case ValueOp::kStore:
      case ValueOp::kExchange:
        break;
    }
  }
  atomic::Store(&signal_.value, next, std::memory_order_release);
  FlushDeviceStores(&signal_.value, next);
  return previous;
}

hsa_status_t SignalBatch::Create(uint32_t count, const hsa_signal_value_t* initial_values,
                                 bool use_interrupt, const MemoryRegion* region,
                                 const std::vector<hsa_agent_t>& access_agents,
                                 bool host_access_via_hdp, bool host_access_across_link,
                                 bool host_caches_arena, bool uncached, SignalBatch** batch,
                                 hsa_signal_t* signals) {
  const size_t arena_bytes = size_t(count) * sizeof(SharedSignal);

  // An arena of up to 2 MiB is a page run of a shared block (AllocateSignalArena), which is always
  // non-paged and uncached; NonPaged and Uncached here only apply to a larger arena, which gets an
  // allocation of its own
  void* arena = nullptr;
  hsa_status_t status = Runtime::runtime_singleton_->AllocateMemory(
      region, arena_bytes,
      MemoryRegion::AllocateNonPaged | (uncached ? MemoryRegion::AllocateUncached : 0) |
          MemoryRegion::AllocateSignalArena,
      &arena);
  if (status != HSA_STATUS_SUCCESS) return status;
  MAKE_NAMED_SCOPE_GUARD(arenaGuard, [&]() { Runtime::runtime_singleton_->FreeMemory(arena); });

  if (!access_agents.empty()) {
    status = Runtime::runtime_singleton_->AllowAccess(uint32_t(access_agents.size()),
                                                      access_agents.data(), arena);
    if (status != HSA_STATUS_SUCCESS) return status;
  }
  assert(IsMultipleOf(arena, alignof(SharedSignal)) && "Pool allocations are page aligned.");
  memset(arena, 0, arena_bytes);

  SignalBatch* new_batch = new SignalBatch(arena, count, host_access_via_hdp,
                                           host_access_across_link, host_caches_arena);
  arenaGuard.Dismiss();
  if (host_access_across_link) {
    new_batch->shadow_members_.reset(new std::atomic<Signal*>[count]());
    new_batch->RegisterShadow();
  }

  uint32_t num_created = 0;
  MAKE_NAMED_SCOPE_GUARD(batchGuard, [&]() {
    for (uint32_t slot_index = 0; slot_index < num_created; slot_index++)
      Signal::Convert(signals[slot_index])->DestroySignal();
    new_batch->ReleaseHandle();
  });
  for (uint32_t slot_index = 0; slot_index < count; slot_index++) {
    SharedSignal* slot = new_batch->Slot(slot_index);
    new (slot) SharedSignal();

    Signal* member;
    if (use_interrupt)
      member = new InterruptSignal(initial_values[slot_index], new_batch, slot);
    else
      member = new DefaultSignal(initial_values[slot_index], new_batch, slot);

    signals[slot_index] = Signal::Convert(member);
    if (new_batch->shadow_members_ != nullptr)
      new_batch->shadow_members_[slot_index].store(member, std::memory_order_relaxed);
    num_created++;
  }
  batchGuard.Dismiss();
  if (host_access_via_hdp)
    FlushDeviceStores(&new_batch->Slot(count - 1)->amd_signal.value, initial_values[count - 1]);

  *batch = new_batch;
  return HSA_STATUS_SUCCESS;
}

void SignalBatch::ReleaseHandle() {
  if (destroyed_.exchange(true)) return;
  DropReference();
}

void SignalBatch::ReleaseSlot(SharedSignal* slot) {
  if (shadow_members_ != nullptr)
    shadow_members_[slot - Slot(0)].store(nullptr, std::memory_order_release);
  slot->~SharedSignal();
  DropReference();
}

void SignalBatch::DropReference() {
  if (--references_ == 0) delete this;
}

SignalBatch::~SignalBatch() {
  if (shadow_members_ != nullptr) UnregisterShadow();
  Runtime::runtime_singleton_->FreeMemory(arena_);
}

namespace {
/// Maps each page of a shadowed arena to its batch: a three-level radix tree on the page
/// number, as in tcmalloc's PageMap. Arenas are page aligned and own their pages, so a page
/// belongs to at most one batch. Readers never lock; nodes are created on first use and never
/// freed, so a walk can always complete.
constexpr uint32_t kShadowPageShift = 12;
constexpr uint32_t kShadowLevelBits = 12;
constexpr uintptr_t kShadowLevelEntries = uintptr_t(1) << kShadowLevelBits;
constexpr uint32_t kShadowPageNumberBits = 3 * kShadowLevelBits;

struct ShadowLeaf {
  std::atomic<SignalBatch*> batches[kShadowLevelEntries];
};

struct ShadowMid {
  std::atomic<ShadowLeaf*> leaves[kShadowLevelEntries];
};

std::mutex shadow_page_lock;
std::atomic<ShadowMid*> shadow_page_root[kShadowLevelEntries];

/// Returns nullptr when @p page_number is beyond the map, or when its leaf does not exist and
/// @p create is false. Creating requires shadow_page_lock.
std::atomic<SignalBatch*>* ShadowPageEntry(uintptr_t page_number, bool create) {
  if ((page_number >> kShadowPageNumberBits) != 0) return nullptr;
  std::atomic<ShadowMid*>& root_entry = shadow_page_root[page_number >> (2 * kShadowLevelBits)];
  ShadowMid* mid = root_entry.load(std::memory_order_acquire);
  if (mid == nullptr) {
    if (!create) return nullptr;
    mid = new ShadowMid();
    root_entry.store(mid, std::memory_order_release);
  }
  std::atomic<ShadowLeaf*>& mid_entry =
      mid->leaves[(page_number >> kShadowLevelBits) & (kShadowLevelEntries - 1)];
  ShadowLeaf* leaf = mid_entry.load(std::memory_order_acquire);
  if (leaf == nullptr) {
    if (!create) return nullptr;
    leaf = new ShadowLeaf();
    mid_entry.store(leaf, std::memory_order_release);
  }
  return &leaf->batches[page_number & (kShadowLevelEntries - 1)];
}
}  // namespace

std::atomic<uint32_t> SignalBatch::num_shadowed_arenas_{0};

void SignalBatch::RegisterShadow() {
  const uintptr_t arena_begin = reinterpret_cast<uintptr_t>(arena_);
  const uintptr_t first_page = arena_begin >> kShadowPageShift;
  const uintptr_t last_page =
      (arena_begin + size_t(count_) * sizeof(SharedSignal) - 1) >> kShadowPageShift;
  std::lock_guard<std::mutex> lock(shadow_page_lock);
  if ((last_page >> kShadowPageNumberBits) != 0) {
    shadow_members_.reset();
    return;
  }
  for (uintptr_t page_number = first_page; page_number <= last_page; page_number++)
    ShadowPageEntry(page_number, true)->store(this, std::memory_order_release);
  num_shadowed_arenas_.fetch_add(1, std::memory_order_relaxed);
}

void SignalBatch::UnregisterShadow() {
  const uintptr_t arena_begin = reinterpret_cast<uintptr_t>(arena_);
  const uintptr_t first_page = arena_begin >> kShadowPageShift;
  const uintptr_t last_page =
      (arena_begin + size_t(count_) * sizeof(SharedSignal) - 1) >> kShadowPageShift;
  std::lock_guard<std::mutex> lock(shadow_page_lock);
  for (uintptr_t page_number = first_page; page_number <= last_page; page_number++)
    ShadowPageEntry(page_number, false)->store(nullptr, std::memory_order_release);
  num_shadowed_arenas_.fetch_sub(1, std::memory_order_relaxed);
}

bool SignalBatch::FindShadowedMember(uint64_t handle, Signal** member) {
  const uintptr_t address = static_cast<uintptr_t>(handle);
  const std::atomic<SignalBatch*>* page_entry = ShadowPageEntry(address >> kShadowPageShift, false);
  if (page_entry == nullptr) return false;
  const SignalBatch* owner = page_entry->load(std::memory_order_acquire);
  if (owner == nullptr) return false;

  // owner outlives every live member: each member holds a batch reference until it is destroyed,
  // and a handle must not be used concurrently with or after its destruction.
  const uintptr_t slot_offset = address - reinterpret_cast<uintptr_t>(owner->arena_);
  const uintptr_t slot_index = slot_offset / sizeof(SharedSignal);
  if ((slot_offset % sizeof(SharedSignal) != offsetof(SharedSignal, amd_signal)) ||
      (slot_index >= owner->count_))
    return false;
  *member = owner->shadow_members_[slot_index].load(std::memory_order_acquire);
  return true;
}

}  // namespace core
}  // namespace rocr

#endif  // header guard
