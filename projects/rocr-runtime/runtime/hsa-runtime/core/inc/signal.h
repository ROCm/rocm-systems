////////////////////////////////////////////////////////////////////////////////
//
// The University of Illinois/NCSA
// Open Source License (NCSA)
//
// Copyright (c) 2014-2024, Advanced Micro Devices, Inc. All rights reserved.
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

// HSA runtime C++ interface file.

#ifndef HSA_RUNTME_CORE_INC_SIGNAL_H_
#define HSA_RUNTME_CORE_INC_SIGNAL_H_

#include <atomic>
#include <map>
#include <functional>
#include <memory>
#include <optional>
#include <vector>
#include <utility>
#include <mutex>

#include "hsakmt/hsakmt.h"

#include "core/common/shared.h"

#include "core/inc/checked.h"
#include "core/inc/exceptions.h"

#include "core/util/utils.h"
#include "core/util/locks.h"
#include "core/util/timer.h"

#include "inc/amd_hsa_signal.h"
#include "inc/hsa_ext_amd.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

#if defined(__i386__) || defined(__x86_64__)
#include <mwaitxintrin.h>
#ifndef MWAITX_ECX_TIMER_ENABLE
#define MWAITX_ECX_TIMER_ENABLE 0x2  // BIT(1)
#endif
#endif

// Allow hsa_signal_t to be keys in STL structures.
namespace std {
template <> struct less<hsa_signal_t> {
  __forceinline bool operator()(const hsa_signal_t& x, const hsa_signal_t& y) const {
    return x.handle < y.handle;
  }
  typedef hsa_signal_t first_argument_type;
  typedef hsa_signal_t second_argument_type;
  typedef bool result_type;
};
}

namespace rocr {
namespace timer {
inline timer::fast_clock::duration GetFastTimeout(uint64_t timeout) {
  uint64_t hsa_freq = 0;
  HSA::hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &hsa_freq);
  if (hsa_freq == 0) {
    if (timeout == UINT64_MAX) {
      return timer::fast_clock::duration::max();
    }
    return timer::duration_from_seconds<timer::fast_clock::duration>(0);
  }
  return timer::duration_from_seconds<timer::fast_clock::duration>(
      double(timeout) / double(hsa_freq));
}

inline void CheckAbortTimeout(const timer::fast_clock::time_point& start_time,
                            uint32_t signal_abort_timeout) {
  if (signal_abort_timeout) {
    const timer::fast_clock::duration abort_timeout =
        std::chrono::seconds(signal_abort_timeout);
    if (timer::fast_clock::now() - start_time > abort_timeout) {
      throw AMD::hsa_exception(HSA_STATUS_ERROR_FATAL,
                             "Signal wait abort timeout.\n");
    }
  }
}

inline void DoMwaitx(int64_t* addr, int64_t val_on_last_check, uint32_t timeout, bool timer_enable) {
#if defined(__i386__) || defined(__x86_64__)
  _mm_monitorx(addr, 0, 0);
  if (atomic::Load(addr, std::memory_order_relaxed) != val_on_last_check) {
    return;
  }
  // args are extensions (ecx), hints (eax), clock (ebx)
  _mm_mwaitx(timer_enable ? MWAITX_ECX_TIMER_ENABLE : 0, 0, timeout);
#endif
}
} // namespace timer

inline bool CheckSignalCondition(int64_t value, hsa_signal_condition_t condition,
                               hsa_signal_value_t compare_value) {
  switch (condition) {
    case HSA_SIGNAL_CONDITION_EQ:
      return value == compare_value;
    case HSA_SIGNAL_CONDITION_NE:
      return value != compare_value;
    case HSA_SIGNAL_CONDITION_GTE:
      return value >= compare_value;
    case HSA_SIGNAL_CONDITION_LT:
      return value < compare_value;
    default:
      return false;
  }
}

namespace core {
// The same globals as in runtime.h, which includes this header and so can't be included here
extern bool g_use_mwaitx;
extern bool g_use_clflushopt;

class Agent;
class Signal;

/// @brief ABI and object conversion struct for signals.  May be shared between processes.
struct SharedSignal {
  amd_signal_t amd_signal;
  uint64_t reserved0;
  Signal* core_signal;
  Check<0x71FCCA6A3D5D5276, true> id;
  uint8_t reserved[40];

  SharedSignal() : reserved0(0), reserved{} {
    memset(&amd_signal, 0, sizeof(amd_signal));
    amd_signal.kind = AMD_SIGNAL_KIND_INVALID;
    core_signal = nullptr;
  }

  bool IsValid() const { return (Convert(this).handle != 0) && id.IsValid(); }

  bool IsIPC() const { return core_signal == nullptr; }

  void GetSdmaTsAddresses(uint64_t*& start, uint64_t*& end) {
    start = &amd_signal.start_ts;
    end = &amd_signal.end_ts;
  }

  // Zero means "not captured" to TranslateTime, so clear before the copy engine writes.
  void CopyPrep() {
    amd_signal.start_ts = 0;
    amd_signal.end_ts = 0;
  }

  void GetRawTs(uint64_t& start, uint64_t& end) const {
#if defined(__x86_64__) || defined(_M_X64)
    // start_ts and end_ts fill one aligned 16-byte chunk, which a single load reads in one round
    // trip when the signal is in device memory; two loads would cost two
    static_assert(offsetof(amd_signal_t, start_ts) % 16 == 0 &&
                      offsetof(amd_signal_t, end_ts) == offsetof(amd_signal_t, start_ts) + 8,
                  "start_ts and end_ts must fill one aligned 16-byte chunk");
    // The load faults on a misaligned address. The signal allocators align to SharedSignal.
    static_assert(alignof(amd_signal_t) >= 16 && offsetof(SharedSignal, amd_signal) % 16 == 0,
                  "amd_signal must be 16-byte aligned in every SharedSignal");
    const __m128i timestamps =
        _mm_load_si128(reinterpret_cast<const __m128i*>(&amd_signal.start_ts));
    start = _mm_cvtsi128_si64(timestamps);
    end = _mm_cvtsi128_si64(_mm_unpackhi_epi64(timestamps, timestamps));
#else
    start = amd_signal.start_ts;
    end = amd_signal.end_ts;
#endif
  }

  static __forceinline SharedSignal* Convert(hsa_signal_t signal) {
    SharedSignal* ret = reinterpret_cast<SharedSignal*>(static_cast<uintptr_t>(signal.handle) -
                                                        offsetof(SharedSignal, amd_signal));
    return ret;
  }

  static __forceinline hsa_signal_t Convert(const SharedSignal* signal) {
    assert(signal != nullptr && "Conversion on null Signal object.");
    const uint64_t handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&signal->amd_signal));
    const hsa_signal_t signal_handle = {handle};
    return signal_handle;
  }
};
static_assert(std::is_standard_layout<SharedSignal>::value,
              "SharedSignal must remain standard layout for IPC use.");
static_assert(std::is_trivially_destructible<SharedSignal>::value,
              "SharedSignal must not be modified on delete for IPC use.");
static_assert(sizeof(SharedSignal) == 128,
              "Bad SharedSignal size.");
static_assert(offsetof(SharedSignal, core_signal) == 0x48 && offsetof(SharedSignal, id) == 0x50,
              "core_signal and id must not move: IPC peers on other runtime versions read them.");


#define SIGNAL_PREALLOC_BLOCKS 512 //16K Signals

/// @brief Pool class for SharedSignal suitable for use with Shared.
class SharedSignalPool_t : private BaseShared {
 public:
  SharedSignalPool_t() : block_size_(SIGNAL_PREALLOC_BLOCKS * minblock_) {}
  ~SharedSignalPool_t() { clear(); }

  SharedSignal* alloc();
  void free(SharedSignal* ptr);
  void clear();

 private:
  static const size_t minblock_ = 4096 / sizeof(SharedSignal);
  HybridMutex lock_;
  std::vector<SharedSignal*> free_list_;
  std::vector<std::pair<void*, size_t>> block_list_;
  size_t block_size_;
};

class MemoryRegion;

/// @brief Makes prior host stores to device memory visible to agents. Re-stores
/// @p value, which the host already wrote to @p stored, and reads it back; the read
/// completes only after every earlier store has passed through HDP. Passing the value
/// in saves reading it across the bus first.
void FlushDeviceStores(volatile int64_t* stored, int64_t value);

/// @brief Signals created together in one contiguous arena from a memory pool.
/// Slots are never recycled. The arena is freed once the batch handle and every
/// member have been destroyed, in any order.
class SignalBatch {
 public:
  /// @p access_agents are granted access to the arena; empty when @p region is
  /// already mapped for every agent. @p host_access_across_link states that the host reaches the
  /// arena uncached across PCIe or XGMI; the batch then keeps a host-side copy of each member's
  /// Signal*, since reading it from the slot would cost link round trips. @p host_caches_arena
  /// states that the host maps the arena write-back (coherent XGMI). @p uncached allocates the
  /// arena so that no GPU cache holds its lines.
  static hsa_status_t Create(uint32_t count, const hsa_signal_value_t* initial_values,
                             bool use_interrupt, const MemoryRegion* region,
                             const std::vector<hsa_agent_t>& access_agents,
                             bool host_access_via_hdp, bool host_access_across_link,
                             bool host_caches_arena, bool uncached, SignalBatch** batch,
                             hsa_signal_t* signals);

  static __forceinline hsa_amd_signal_batch_t Convert(SignalBatch* batch) {
    const hsa_amd_signal_batch_t handle = {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(batch))};
    return handle;
  }

  static __forceinline SignalBatch* Convert(hsa_amd_signal_batch_t handle) {
    return reinterpret_cast<SignalBatch*>(static_cast<uintptr_t>(handle.handle));
  }

  bool IsValid() const { return id_.IsValid() && !destroyed_; }

  bool host_access_via_hdp() const { return host_access_via_hdp_; }

  /// @brief The arena is in device memory the host reaches across PCIe or XGMI, uncached.
  bool host_access_across_link() const { return host_access_across_link_; }

  /// @brief The host maps the arena write-back, so a host read leaves the line in the CPU cache.
  bool host_caches_arena() const { return host_caches_arena_; }

  /// @brief The GPU whose memory holds the arena, or nullptr for system memory.
  const Agent* value_owner() const { return value_owner_; }

  /// @brief Releases the batch handle. Members stay valid until each is destroyed.
  void ReleaseHandle();

  /// @brief Called by a member's LocalSignal on construction and destruction.
  void AcquireSlot() { references_++; }
  void ReleaseSlot(SharedSignal* slot);

  static __forceinline bool AnyHostShadowed() {
    return num_shadowed_arenas_.load(std::memory_order_relaxed) != 0;
  }

  /// @brief Resolves @p handle from host memory when it names a slot of an arena in device
  /// memory, which the host reaches across PCIe or XGMI, so reading the slot's id and
  /// core_signal would cost a round trip each. Returns false when @p handle is in no such arena;
  /// otherwise sets @p member, to nullptr when the member has been destroyed.
  static bool FindShadowedMember(uint64_t handle, Signal** member);

 private:
  SignalBatch(void* arena, uint32_t count, bool host_access_via_hdp, bool host_access_across_link,
              bool host_caches_arena, const Agent* value_owner)
      : arena_(arena),
        count_(count),
        host_access_via_hdp_(host_access_via_hdp),
        host_access_across_link_(host_access_across_link),
        host_caches_arena_(host_caches_arena),
        value_owner_(value_owner),
        references_(1),
        destroyed_(false) {}
  ~SignalBatch();

  SharedSignal* Slot(uint32_t slot_index) const {
    return static_cast<SharedSignal*>(arena_) + slot_index;
  }

  void DropReference();

  void RegisterShadow();
  void UnregisterShadow();

  static std::atomic<uint32_t> num_shadowed_arenas_;

  Check<0x5B1A7C3E9D2F4861> id_;
  void* const arena_;
  const uint32_t count_;
  const bool host_access_via_hdp_;
  const bool host_access_across_link_;
  const bool host_caches_arena_;
  const Agent* const value_owner_;

  /// Host copy of each slot's core_signal, cleared when the member is destroyed. Only
  /// allocated when host_access_across_link_.
  std::unique_ptr<std::atomic<Signal*>[]> shadow_members_;

  /// One for the batch handle plus one per live member object.
  std::atomic<uint32_t> references_;
  std::atomic<bool> destroyed_;

  DISALLOW_COPY_AND_ASSIGN(SignalBatch);
};

class LocalSignal {
 public:
  // Temporary, for legacy tools lib support.
  explicit LocalSignal(hsa_signal_value_t initial_value) {
    shared_signal_ = local_signal_.emplace().shared_object();
    shared_signal_->amd_signal.value = initial_value;
  }
  LocalSignal(hsa_signal_value_t initial_value, bool exportable);

  /// @brief Wraps a constructed slot owned by @p batch, which reclaims it when
  /// this object is destroyed.
  LocalSignal(hsa_signal_value_t initial_value, SignalBatch* batch, SharedSignal* slot);

  ~LocalSignal();

  SharedSignal* signal() const { return shared_signal_; }

 private:
  std::optional<Shared<SharedSignal, SharedSignalPool_t>> local_signal_;
  SignalBatch* batch_ = nullptr;
  SharedSignal* shared_signal_;
};

/// @brief An abstract base class which helps implement the public hsa_signal_t
/// type (an opaque handle) and its associated APIs. At its core, signal uses
/// a 32 or 64 bit value. This value can be waitied on or signaled atomically
/// using specified memory ordering semantics.
class Signal {
 public:
  /// @brief Constructor Links and publishes the signal interface object.
  explicit Signal(SharedSignal* abi_block, bool enableIPC = false)
      : signal_(abi_block->amd_signal), async_copy_agent_(NULL), refcount_(1) {
    assert(abi_block != nullptr && "Signal abi_block must not be NULL");

    waiting_ = 0;
    retained_ = 1;

    if (enableIPC) {
      abi_block->core_signal = nullptr;
      registerIpc();
    } else {
      abi_block->core_signal = this;
    }
  }

  /// @brief Interface to discard a signal handle (hsa_signal_t)
  /// Decrements signal ref count and invokes doDestroySignal() when
  /// Signal is no longer in use.
  void DestroySignal() {
    // If handle is now invalid wake any retained sleepers.
    if (--refcount_ == 0) CasRelaxed(0, 0);
    // Release signal, last release will destroy the object.
    Release();
  }

  /// @brief Converts from this interface class to the public
  /// hsa_signal_t type - an opaque handle.
  static __forceinline hsa_signal_t Convert(Signal* signal) {
    assert(signal != nullptr && "Conversion on null Signal object.");
    const uint64_t handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&signal->signal_));
    const hsa_signal_t signal_handle = {handle};
    return signal_handle;
  }

  /// @brief Converts from this interface class to the public
  /// hsa_signal_t type - an opaque handle.
  static __forceinline const hsa_signal_t Convert(const Signal* signal) {
    assert(signal != nullptr && "Conversion on null Signal object.");
    const uint64_t handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&signal->signal_));
    const hsa_signal_t signal_handle = {handle};
    return signal_handle;
  }

  /// @brief Converts from public hsa_signal_t type (an opaque handle) to
  /// this interface class object.
  static __forceinline Signal* Convert(hsa_signal_t signal) {
    if (signal.handle == 0) throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_ARGUMENT, "");
    Signal* member;
    if (SignalBatch::AnyHostShadowed() && SignalBatch::FindShadowedMember(signal.handle, &member)) {
      if (member == nullptr)
        throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_SIGNAL, "Signal handle is invalid.");
      return member;
    }
    SharedSignal* shared = SharedSignal::Convert(signal);
    if (!shared->IsValid())
      throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_SIGNAL, "Signal handle is invalid.");
    if (shared->IsIPC()) {
      Signal* ret = lookupIpc(signal);
      if (ret == nullptr)
        throw AMD::hsa_exception(HSA_STATUS_ERROR_INVALID_SIGNAL, "Signal handle is invalid.");
      return ret;
    } else {
      return shared->core_signal;
    }
  }

  /// @brief Non-throwing handle check for APIs that skip invalid signals.
  static bool IsValidHandle(hsa_signal_t signal) {
    if (signal.handle == 0) return false;
    Signal* member;
    if (SignalBatch::AnyHostShadowed() && SignalBatch::FindShadowedMember(signal.handle, &member))
      return member != nullptr;
    return SharedSignal::Convert(signal)->IsValid();
  }

  static Signal* DuplicateHandle(hsa_signal_t signal) {
    if (signal.handle == 0) return nullptr;
    SharedSignal* shared = SharedSignal::Convert(signal);

    if (!shared->IsIPC()) {
      if (!shared->IsValid()) return nullptr;
      shared->core_signal->refcount_++;
      shared->core_signal->Retain();
      return shared->core_signal;
    }

    // IPC signals may only be duplicated while holding the ipcMap lock.
    return duplicateIpc(signal);
  }

  bool IsValid() const { return refcount_ != 0; }

  bool __forceinline isIPC() const { return SharedSignal::Convert(Convert(this))->IsIPC(); }

  // Below are various methods corresponding to the APIs, which load/store the
  // signal value or modify the existing signal value automically and with
  // specified memory ordering semantics.
  virtual hsa_signal_value_t LoadRelaxed() = 0;
  virtual hsa_signal_value_t LoadAcquire() = 0;

  virtual void StoreRelaxed(hsa_signal_value_t value) = 0;
  virtual void StoreRelease(hsa_signal_value_t value) = 0;

  /// @brief Store with release semantics and notify the driver even when no
  /// waiter is registered. Use on paths that must break a wait which may be
  /// about to start; SetEvent() alone can skip the notification.
  virtual void StoreReleaseAndNotify(hsa_signal_value_t value) { StoreRelease(value); }

  virtual hsa_signal_value_t WaitRelaxed(hsa_signal_condition_t condition,
                                         hsa_signal_value_t compare_value,
                                         uint64_t timeout,
                                         hsa_wait_state_t wait_hint) = 0;
  virtual hsa_signal_value_t WaitAcquire(hsa_signal_condition_t condition,
                                         hsa_signal_value_t compare_value,
                                         uint64_t timeout,
                                         hsa_wait_state_t wait_hint) = 0;

  virtual void AndRelaxed(hsa_signal_value_t value) = 0;
  virtual void AndAcquire(hsa_signal_value_t value) = 0;
  virtual void AndRelease(hsa_signal_value_t value) = 0;
  virtual void AndAcqRel(hsa_signal_value_t value) = 0;

  virtual void OrRelaxed(hsa_signal_value_t value) = 0;
  virtual void OrAcquire(hsa_signal_value_t value) = 0;
  virtual void OrRelease(hsa_signal_value_t value) = 0;
  virtual void OrAcqRel(hsa_signal_value_t value) = 0;

  virtual void XorRelaxed(hsa_signal_value_t value) = 0;
  virtual void XorAcquire(hsa_signal_value_t value) = 0;
  virtual void XorRelease(hsa_signal_value_t value) = 0;
  virtual void XorAcqRel(hsa_signal_value_t value) = 0;

  virtual void AddRelaxed(hsa_signal_value_t value) = 0;
  virtual void AddAcquire(hsa_signal_value_t value) = 0;
  virtual void AddRelease(hsa_signal_value_t value) = 0;
  virtual void AddAcqRel(hsa_signal_value_t value) = 0;

  virtual void SubRelaxed(hsa_signal_value_t value) = 0;
  virtual void SubAcquire(hsa_signal_value_t value) = 0;
  virtual void SubRelease(hsa_signal_value_t value) = 0;
  virtual void SubAcqRel(hsa_signal_value_t value) = 0;

  virtual hsa_signal_value_t ExchRelaxed(hsa_signal_value_t value) = 0;
  virtual hsa_signal_value_t ExchAcquire(hsa_signal_value_t value) = 0;
  virtual hsa_signal_value_t ExchRelease(hsa_signal_value_t value) = 0;
  virtual hsa_signal_value_t ExchAcqRel(hsa_signal_value_t value) = 0;

  virtual hsa_signal_value_t CasRelaxed(hsa_signal_value_t expected,
                                        hsa_signal_value_t value) = 0;
  virtual hsa_signal_value_t CasAcquire(hsa_signal_value_t expected,
                                        hsa_signal_value_t value) = 0;
  virtual hsa_signal_value_t CasRelease(hsa_signal_value_t expected,
                                        hsa_signal_value_t value) = 0;
  virtual hsa_signal_value_t CasAcqRel(hsa_signal_value_t expected,
                                       hsa_signal_value_t value) = 0;

  //-------------------------
  // implementation specific
  //-------------------------
  typedef void* rtti_t;

  /// @brief Returns the address of the value.
  virtual hsa_signal_value_t* ValueLocation() const = 0;

  /// @brief Applies only to InterrupEvent type, returns the event used to.
  /// Returns NULL for DefaultEvent Type.
  virtual HsaEvent* EopEvent() = 0;

  /// @brief Waits until multiple signals in the list satisfy their conditions
  /// or a timeout is reached.
  /// @param signal_count Number of hsa_signals in the list.
  /// @param hsa_signals Pointer to array of HSA signals.
  /// @param conds Pointer to array of signal conditions.
  /// @param values Pointer to array of signal values.
  /// @param timeout Timeout hint value.
  /// @param wait_hint Hint about wait state.
  /// @param satisfying_values Vector of satisfying values. If \p wait_on_all
  /// is false (then we are waiting on any signal in the list) this will contain
  /// only the first satisfying value.
  /// @param wait_on_all Wait on all signals in the list to satisfy their
  /// conditions if true, else wait on any signal in the list to satisfy its
  /// condition.
  /// @param wake_async_monitor Ask the async event monitor to rescan when this wait
  /// may have taken its notification. False for the monitor's own waits.
  /// @return Return the index of the first signal in the list that satisfies
  /// its condition or -1 on a timeout. Note that if \p wait_on_all is true,
  /// then all signals in the list satisfy their conditions, thus the index will
  /// always be 0.
  static uint32_t WaitMultiple(uint32_t signal_count, const hsa_signal_t* hsa_signals,
                               const hsa_signal_condition_t* conds,
                               const hsa_signal_value_t* values, uint64_t timeout,
                               hsa_wait_state_t wait_hint,
                               std::vector<hsa_signal_value_t>& satisfying_values,
                               bool wait_on_all, bool wake_async_monitor = true);

  /// @brief Dedicated funtion to wait on signals that are not of type HSA_EVENTTYPE_SIGNAL
  /// these events can only be received by calling the underlying driver (i.e via the hsaKmtWaitOnMultipleEvents_Ext
  /// function call). We still need to have 1 signal of type HSA_EVENT_TYPE_SIGNAL attached to the list of signals
  /// to be able to force hsaKmtWaitOnMultipleEvents_Ext to return.
  /// @param signal_count Number of hsa_signals
  /// @param hsa_signals Pointer to array of signals. All signals should have a valid EopEvent()
  /// @param conds list of conditions
  /// @param values list of values
  /// @param satisfying_value value to be satisfied
  /// @return index of signal that satisfies condition
  static uint32_t WaitAnyExceptions(uint32_t signal_count, const hsa_signal_t* hsa_signals,
                         const hsa_signal_condition_t* conds, const hsa_signal_value_t* values,
                         hsa_signal_value_t* satisfying_value);

  __forceinline bool IsType(rtti_t id) { return _IsA(id); }

  /// @brief Prevents the signal from being destroyed until the matching Release().
  void Retain() { retained_++; }
  void Release();

  /// @brief Checks if anything besides the handle (async handler, waiter) holds the signal.
  bool IsRetained() const { return retained_ > 1; }

  /// @brief Checks if signal is currently in use by a wait API.
  bool InWaiting() const { return waiting_ != 0; }

  /// @brief Increments the waiting indicator.
  void WaitingInc() { waiting_++; }

  /// @brief Decrements the waiting indicator.
  void WaitingDec() { waiting_--; }

  // Prep for copy profiling.  Store copy agent and ready API block.
  __forceinline void async_copy_agent(core::Agent* agent) {
    async_copy_agent_ = agent;
    core::SharedSignal::Convert(Convert(this))->CopyPrep();
    if (host_access_via_hdp_)
      FlushDeviceStores(reinterpret_cast<volatile int64_t*>(&signal_.end_ts), 0);
  }

  __forceinline core::Agent* async_copy_agent() { return async_copy_agent_; }

  /// @brief The GPU whose memory holds the value, or nullptr when it is in system memory.
  const core::Agent* value_owner() const { return value_owner_; }

  void GetSdmaTsAddresses(uint64_t*& start, uint64_t*& end) {
    core::SharedSignal::Convert(Convert(this))->GetSdmaTsAddresses(start, end);
  }

  void GetRawTs(uint64_t& start, uint64_t& end) {
    core::SharedSignal::Convert(Convert(this))->GetRawTs(start, end);
  }

  /// @brief Structure which defines key signal elements like type and value.
  /// Address of this struct is used as a value for the opaque handle of type
  /// hsa_signal_t provided to the public API.
  amd_signal_t& signal_;

 protected:
  virtual ~Signal();

  /// @brief Overrideable deletion function
  virtual void doDestroySignal() { delete this; }

  /// @brief Simple RTTI type checking helper
  /// Returns true if the object can be converted to the query type via
  /// static_cast.
  /// Do not use directly.  Use IsType in the desired derived type instead.
  virtual bool _IsA(rtti_t id) const = 0;

  /// @variable Indicates number of runtime threads waiting on this signal.
  /// Value of zero means no waits.
  std::atomic<uint32_t> waiting_;

  /// @variable Pointer to agent used to perform an async copy.
  core::Agent* async_copy_agent_;

  enum class ValueOp { kStore, kAnd, kOr, kXor, kAdd, kSub, kExchange, kCas };

  /// @brief Applies @p op to the value from the host and returns the prior value
  /// (unspecified for kStore). A value reached through HDP is read, modified and
  /// written back instead, which requires that no agent updates it concurrently.
  __forceinline int64_t UpdateValue(ValueOp op, int64_t operand, std::memory_order order,
                                    int64_t expected = 0) {
    if (host_access_via_hdp_) return UpdateValueWithoutRmw(op, operand, expected);
    switch (op) {
      case ValueOp::kStore:
        atomic::Store(&signal_.value, operand, order);
        return 0;
      case ValueOp::kAnd:
        return atomic::And(&signal_.value, operand, order);
      case ValueOp::kOr:
        return atomic::Or(&signal_.value, operand, order);
      case ValueOp::kXor:
        return atomic::Xor(&signal_.value, operand, order);
      case ValueOp::kAdd:
        return atomic::Add(&signal_.value, operand, order);
      case ValueOp::kSub:
        return atomic::Sub(&signal_.value, operand, order);
      case ValueOp::kExchange:
        return atomic::Exchange(&signal_.value, operand, order);
      case ValueOp::kCas:
        return atomic::Cas(&signal_.value, operand, expected, order);
    }
    return 0;
  }

  /// @brief Loads the value from the host, then evicts its line where the host caches it.
  __forceinline int64_t LoadValue(std::memory_order order) {
    const int64_t value = atomic::Load(&signal_.value, order);
    if (evict_after_host_load_) {
      cacheline_evict(const_cast<int64_t*>(&signal_.value), g_use_clflushopt);
    }
    return value;
  }

  /// @variable The value is in device memory the host reaches through HDP: host
  /// atomics don't reach it and host stores need a flush. Cached so host operations
  /// never read the signal's properties across the bus.
  bool host_access_via_hdp_ = false;

  /// @variable The host caches the value, so MONITORX sees an agent's store to it. A value in
  /// device memory the host reaches across a link is uncached: the agent's store never reaches
  /// the monitor, and MWAITX would sleep out its whole timeout.
  bool host_can_monitor_ = true;

  /// @variable The host caches the value's line in device memory across a coherent link. A
  /// copy a host load leaves in the CPU cache delays the agent that next updates the value and
  /// every agent waiting on it, by microseconds, so loads evict it.
  bool evict_after_host_load_ = false;

  /// @variable The GPU whose memory holds the value; nullptr for system memory.
  const core::Agent* value_owner_ = nullptr;

  /// @brief One pause of a polling wait on the value. Where the host can monitor the value,
  /// MWAITX returns once it changes from @p value_on_last_check or after @p timeout MWAITX
  /// timer clocks. Otherwise each poll is a read across the link, and the pause only yields
  /// the core to its SMT sibling.
  __forceinline void WaitForValueChange(int64_t value_on_last_check, uint32_t timeout) {
    if (!g_use_mwaitx) return;
    if (host_can_monitor_) {
      timer::DoMwaitx(const_cast<int64_t*>(&signal_.value), value_on_last_check, timeout, true);
    } else {
      cpu_relax();
    }
  }

 private:
  static std::mutex ipcLock_;
  static std::map<decltype(hsa_signal_t::handle), Signal*> ipcMap_;

  static Signal* lookupIpc(hsa_signal_t signal);
  static Signal* duplicateIpc(hsa_signal_t signal);

  int64_t UpdateValueWithoutRmw(ValueOp op, int64_t operand, int64_t expected);

  /// @variable Ref count of this signal's handle (see IPC APIs)
  std::atomic<uint32_t> refcount_;

  /// @variable Count of handle references and Retain() calls for this handle (see IPC APIs)
  std::atomic<uint32_t> retained_;

  void registerIpc();
  bool deregisterIpc();

  DISALLOW_COPY_AND_ASSIGN(Signal);
};

/// @brief Handle signal operations which are not for use on doorbells.
class DoorbellSignal : public Signal {
 public:
  using Signal::Signal;

  /// @brief This operation is illegal
  hsa_signal_value_t LoadRelaxed() final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t LoadAcquire() final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t WaitRelaxed(hsa_signal_condition_t condition, hsa_signal_value_t compare_value,
                                 uint64_t timeout, hsa_wait_state_t wait_hint) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t WaitAcquire(hsa_signal_condition_t condition, hsa_signal_value_t compare_value,
                                 uint64_t timeout, hsa_wait_state_t wait_hint) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  void AndRelaxed(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AndAcquire(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AndRelease(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AndAcqRel(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void OrRelaxed(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void OrAcquire(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void OrRelease(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void OrAcqRel(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void XorRelaxed(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void XorAcquire(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void XorRelease(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void XorAcqRel(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AddRelaxed(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AddAcquire(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AddRelease(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void AddAcqRel(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void SubRelaxed(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void SubAcquire(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void SubRelease(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  void SubAcqRel(hsa_signal_value_t value) final override { assert(false); }

  /// @brief This operation is illegal
  hsa_signal_value_t ExchRelaxed(hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t ExchAcquire(hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t ExchRelease(hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t ExchAcqRel(hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t CasRelaxed(hsa_signal_value_t expected,
                                hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t CasAcquire(hsa_signal_value_t expected,
                                hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t CasRelease(hsa_signal_value_t expected,
                                hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t CasAcqRel(hsa_signal_value_t expected,
                               hsa_signal_value_t value) final override {
    assert(false);
    return 0;
  }

  /// @brief This operation is illegal
  hsa_signal_value_t* ValueLocation() const final override {
    assert(false);
    return NULL;
  }

  /// @brief This operation is illegal
  HsaEvent* EopEvent() final override {
    assert(false);
    return NULL;
  }

 protected:
  /// @brief Disallow destroying doorbell apart from its queue.
  void doDestroySignal() final override { assert(false); }
};

struct hsa_signal_handle {
  hsa_signal_t signal;

  hsa_signal_handle() {}
  hsa_signal_handle(hsa_signal_t Signal) { signal = Signal; }
  operator hsa_signal_t() { return signal; }
  Signal* operator->() { return core::Signal::Convert(signal); }
};
static_assert(
    sizeof(hsa_signal_handle) == sizeof(hsa_signal_t),
    "hsa_signal_handle and hsa_signal_t must have identical binary layout.");
static_assert(
    sizeof(hsa_signal_handle[2]) == sizeof(hsa_signal_t[2]),
    "hsa_signal_handle and hsa_signal_t must have identical binary layout.");

class SignalGroup : public Checked<0xBD35DDDD578F091> {
 public:
  static __forceinline hsa_signal_group_t Convert(SignalGroup* group) {
    const hsa_signal_group_t handle = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(group))};
    return handle;
  }
  static __forceinline SignalGroup* Convert(hsa_signal_group_t group) {
    return reinterpret_cast<SignalGroup*>(static_cast<uintptr_t>(group.handle));
  }

  SignalGroup(uint32_t num_signals, const hsa_signal_t* signals);
  ~SignalGroup() { delete[] signals; }

  bool IsValid() const {
    if (CheckedType::IsValid() && signals != NULL) return true;
    return false;
  }

  const hsa_signal_t* List() const { return signals; }
  uint32_t Count() const { return count; }

 private:
  hsa_signal_t* signals;
  const uint32_t count;
  DISALLOW_COPY_AND_ASSIGN(SignalGroup);
};

class SignalDeleter {
 public:
  void operator()(Signal* ptr) { ptr->DestroySignal(); }
};
using unique_signal_ptr = ::std::unique_ptr<core::Signal, SignalDeleter>;

}  // namespace core
}  // namespace rocr
#endif  // header guard
