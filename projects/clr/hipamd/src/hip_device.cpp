/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>
#include <hip/hip_deprecated.h>
#include <hip/amd_detail/hip_storage.h>

#include "hip_internal.hpp"
#include "hip_executionctx.hpp"
#include "hip_mempool_impl.hpp"
#include "hip_platform.hpp"

namespace hip {

// ================================================================================================
hip::Stream* Device::NullStream(bool wait) {
  if (null_stream_ == nullptr) {
    std::scoped_lock lock(lock_);
    if (null_stream_ == nullptr) {
      null_stream_ = new Stream(this, Stream::Priority::Normal, 0, true);
      // Stream creation may fail in ROCclr, in which case vdev is null.
      if (null_stream_->vdev() == nullptr) {
        Stream::Destroy(null_stream_);
        null_stream_ = nullptr;
      }
    }
  }
  if (null_stream_ == nullptr) {
    LogError("Cannot create new Stream object");
    return nullptr;
  }
  if (wait) {
    // Wait for all active streams before executing commands on the default stream
    WaitActiveStreams(null_stream_);
  }
  return null_stream_;
}

// ================================================================================================
bool Device::Create() {
  // Create default memory pool
  default_mem_pool_ = new MemoryPool(this);
  if (default_mem_pool_ == nullptr) {
    return false;
  }

  // Create graph memory pool
  graph_mem_pool_ = new MemoryPool(this, nullptr, true);
  if (graph_mem_pool_ == nullptr) {
    return false;
  }

  if (!HIP_MEM_POOL_USE_VM) {
    // Without VM support, set max threshold so the pool never releases memory automatically.
    uint64_t max_size = std::numeric_limits<uint64_t>::max();
    [[maybe_unused]] const auto err =
        graph_mem_pool_->SetAttribute(hipMemPoolAttrReleaseThreshold, &max_size);
    assert(err == hipSuccess);
  }

  current_mem_pool_ = default_mem_pool_;

  // Create managed memory pool
  const hipMemPoolProps props = {.allocType = hipMemAllocationTypeManaged,
                                 .handleTypes = hipMemHandleTypeNone,
                                 .location = {.type = hipMemLocationTypeDevice,
                                              .id = deviceId_}};
  default_managed_mem_pool_ = new MemoryPool(this, &props);
  if (default_managed_mem_pool_ == nullptr) {
    return false;
  }
  current_managed_mem_pool_ = default_managed_mem_pool_;

  return true;
}

// ================================================================================================
bool Device::IsMemoryPoolValid(MemoryPool* pool) {
  std::scoped_lock lock(lock_);
  return mem_pools_.count(pool) != 0;
}

// ================================================================================================
void Device::AddMemoryPool(MemoryPool* pool) {
  std::scoped_lock lock(lock_);
  mem_pools_.insert(pool);
}

// ================================================================================================
void Device::RemoveMemoryPool(MemoryPool* pool) {
  std::scoped_lock lock(lock_);
  mem_pools_.erase(pool);
}

// ================================================================================================
bool Device::FreeMemory(amd::Memory* memory, Stream* stream, Event* event, bool skip_event) {
  std::scoped_lock lock(lock_);
  for (auto* pool : mem_pools_) {
    if (pool->FreeMemory(memory, stream, event, skip_event)) {
      return true;
    }
  }
  return false;
}

// ================================================================================================
void Device::ReleaseFreedMemory() {
  std::scoped_lock lock(lock_);
  for (auto* pool : mem_pools_) {
    pool->ReleaseFreedMemory();
  }
}

// ================================================================================================
void Device::RemoveStreamFromPools(Stream* stream) {
  std::scoped_lock lock(lock_);
  for (auto* pool : mem_pools_) {
    pool->RemoveStream(stream);
  }
}

// ================================================================================================
void Device::AddSafeStream(Stream* event_stream, Stream* wait_stream) {
  std::scoped_lock lock(lock_);
  for (auto* pool : mem_pools_) {
    pool->AddSafeStream(event_stream, wait_stream);
  }
}

// ================================================================================================
void Device::Reset() {
  // Free any deferred IPC-event signals before tearing the device down.
  DrainDeferredIpcSignals();
  // Release any streams whose destruction was deferred by hipStreamDestroy.
  // Their queued work must finish before the device is reset, so this waits.
  DrainAllDeferredStreamDestroys();
  {
    std::scoped_lock lock(lock_);
    auto pools_to_delete = std::exchange(mem_pools_, {});
    for (auto* pool : pools_to_delete) {
      pool->ReleaseAllMemory();
      delete pool;
    }
  }
  flags_ = hipDeviceScheduleSpin;
  devices()[0]->UpdateGroupMemCarveout(-1);
  destroyAllStreams();

  // Clear hostcall allocations to avoid ~Device() accessing freed Memory objects later.
  auto* dev = devices()[0];
  dev->ClearHostcallMemories();
  amd::MemObjMap::Purge(dev);
  Create();
}

// ================================================================================================
void Device::WaitActiveStreams(hip::Stream* blocking_stream, bool wait_null_stream) {
  amd::Command::EventWaitList eventWaitList(0);
  bool submitMarker = false;
  std::vector<amd::CommandQueue*> activeQueues;
  void* wait_signal = nullptr;

  auto waitForStream = [&](hip::Stream* stream) {
    if (amd::Command* command = stream->getLastQueuedCommand(true)) {
      amd::Event& event = command->event();
      // Check the HW status of the ROCclr event only when the command isn't known complete: a
      // signal in device memory takes a read across the bus, and the last command of an idle
      // stream stays queued, so every launch checks it again.
      // Note: not all ROCclr modes support HW status
      bool ready = (command->status() == CL_COMPLETE);
      if (!ready) {
        ready = stream->device().IsHwEventReady(event);
      }
      // Cache maintenance, not ordering: never skipped by the blocking tracker.
      submitMarker |= stream->vdev()->isFenceDirty();
      if (!ready) {
        command->notifyCmdQueue();
        if (wait_null_stream) {
          // The HW signal the marker below would wait on (as in IsHwEventReady).
          void* signal =
              (event.NotifyEvent() != nullptr) ? event.NotifyEvent()->HwEvent() : event.HwEvent();
          if (blocking_stream->IsBlockedOn(signal)) {
            // This stream already waits on the same signal; skip the redundant marker.
            command->release();
            return;
          }
          wait_signal = signal;
        }
        eventWaitList.push_back(command);
      } else {
        command->release();
      }
    }
  };

  if (wait_null_stream) {
    if (null_stream_) {
      ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_WAIT, "Waiting on nullstream %p", null_stream_);
      waitForStream(null_stream_);
    }
  } else {
    // Wait on the active streams of this device, not blocking_stream->device().
    // blocking_stream is only where the barrier gets enqueued and it can be on a
    // different device. (e.g. hipMemcpyPeer is the cross-device caller waiting on peer
    // device while enqueuing the barrier on the current device's null stream).
    activeQueues = devices()[0]->getActiveQueues();
    for (const auto& queue : activeQueues) {
      auto* active_stream = static_cast<hip::Stream*>(queue);
      // Only wait on blocking (non-nonblocking) streams other than the current one
      if ((active_stream->Flags() & hipStreamNonBlocking) == 0 &&
          active_stream != blocking_stream) {
        ClPrint(amd::LOG_DETAIL_DEBUG, amd::LOG_WAIT, "Waiting on active stream %p", active_stream);
        waitForStream(active_stream);
      }
    }
  }

  if (!eventWaitList.empty() || submitMarker) {
    auto* marker = new amd::Marker(*blocking_stream, kMarkerDisableFlush, eventWaitList);
    marker->enqueue();
    marker->release();
  }

  // Publish only once the marker is queued, so a racing launch can't skip ahead of it
  if (wait_signal != nullptr) {
    blocking_stream->SetBlockedOn(wait_signal);
  }

  // Release all active commands; safe after the marker was enqueued
  for (const auto& cmd : eventWaitList) {
    cmd->release();
  }

  // Release active queue references now that the marker has been fully enqueued
  // and no longer needs to access the queues via eventWaitList commands
  for (const auto& q : activeQueues) {
    q->release();
  }
}

// ================================================================================================
void Device::AddStream(Stream* stream) {
  std::unique_lock lock(streamSetLock_);
  streamSet_.insert(stream);
}

// ================================================================================================
void Device::RemoveStream(Stream* stream) {
  std::unique_lock lock(streamSetLock_);
  streamSet_.erase(stream);
}

// ================================================================================================
bool Device::StreamExists(const Stream* stream) {
  std::shared_lock lock(streamSetLock_);
  return streamSet_.count(const_cast<Stream*>(stream)) != 0;
}

// ================================================================================================
void Device::destroyAllStreams() {
  std::vector<Stream*> toBeDeleted;
  {
    std::shared_lock lock(streamSetLock_);
    toBeDeleted.reserve(streamSet_.size());
    for (auto* stream : streamSet_) {
      if (!stream->Null()) {
        toBeDeleted.push_back(stream);
      }
    }
  }
  for (auto* stream : toBeDeleted) {
    hip::Stream::Destroy(stream);
  }
  hip::tls.stream_per_thread_obj_.Clear();
}

// ================================================================================================
void Device::SyncAllStreams(bool cpu_wait, bool wait_blocking_streams_only) {
  // Streams whose destruction was deferred by hipStreamDestroy are unregistered
  // from the stream set, so the scans below do not see them. Take a retained
  // snapshot of the reaper list so they are covered by this sync. The snapshot
  // references are released at the end; ownership of each list entry (its
  // creation reference) stays with the reaper, which releases it on a later
  // drain (or Device::Reset does at teardown).
  std::vector<Stream*> deferred;
  {
    std::scoped_lock lock(deferredStreamDestroyLock_);
    deferred.reserve(deferredStreamDestroys_.size());
    for (Stream* stream : deferredStreamDestroys_) {
      deferred.push_back(stream);
      stream->retain();
    }
  }

  // Make a local copy to avoid stalls for GPU finish with multiple threads
  std::vector<hip::Stream*> streams;
  {
    streams.reserve(streamSet_.size() + deferred.size());
    std::shared_lock lock(streamSetLock_);
    if (wait_blocking_streams_only) {
      auto* null_stream = GetNullStream();
      for (auto* stream : streamSet_) {
        if (stream != null_stream && (stream->Flags() & hipStreamNonBlocking) == 0) {
          streams.push_back(stream);
          stream->retain();
        }
      }
      // Add null stream to the end so that wait happens after all blocking streams.
      if (null_stream != nullptr) {
        streams.push_back(null_stream);
        null_stream->retain();
      }
      // Legacy default-stream ordering also covers deferred blocking streams:
      // work queued on a blocking stream before hipStreamDestroy returned must
      // be complete before the null stream's implicit sync point.
      for (Stream* stream : deferred) {
        if ((stream->Flags() & hipStreamNonBlocking) == 0) {
          streams.push_back(stream);
          stream->retain();
        }
      }
    } else {
      for (auto* stream : streamSet_) {
        streams.push_back(stream);
        stream->retain();
      }
      // Device-wide sync: wait for the deferred streams' queued work too, so
      // hipDeviceSynchronize() does not return before it.
      for (Stream* stream : deferred) {
        streams.push_back(stream);
        stream->retain();
      }
    }
  }
  // Take the busy streams' tails before waiting for any of them. Finishing the streams one by one
  // would also wait for what other threads submit to the later streams meanwhile: about the sum
  // of the streams' busy times instead of the longest one.
  // 1. Split the streams. One with nothing pending at this check is finished right away; finish()
  // reads its last command again, so it also waits for work another thread queued after the check.
  // A busy one is kept in its order
  std::vector<hip::Stream*> busy;
  busy.reserve(streams.size());
  for (auto* stream : streams) {
    amd::Command* last = stream->getLastQueuedCommand(true);
    const bool pending = (last != nullptr) && (last->status() != CL_COMPLETE);
    if (last != nullptr) {
      last->release();
    }
    if (pending) {
      busy.push_back(stream);
    } else {
      stream->finish(cpu_wait);
      stream->release();
    }
  }
  // 2. Take every busy stream's tail, then wait for each. With direct dispatch, a tail marker with
  // CPU wait would wait for the GPU in enqueue() and delay the next streams' tails, so it is only
  // submitted here (defer_cpu_wait); the first WaitFinish() on it (normally this thread's) waits
  // and completes its batch. This keeps the CPU wait for every tail: a marker without it is
  // completed by the async handler after a GPU interrupt, which is later. Without direct dispatch
  // enqueue() doesn't wait (the queue's worker thread runs the marker), and SubmitFinish() ignores
  // defer_cpu_wait. With one busy stream this behaves as finish()
  struct Tail {
    amd::Command* command;
    bool cpu_wait;
  };
  std::vector<Tail> tails;
  tails.reserve(busy.size());
  for (auto* stream : busy) {
    // cpu_wait is kept per stream, as finish() does: SubmitFinish() may force it on for this
    // stream (DEBUG_HIP_BLOCK_SYNC), and WaitFinish() must get the same value
    Tail tail{nullptr, cpu_wait};
    tail.command = stream->SubmitFinish(tail.cpu_wait, /*defer_cpu_wait=*/true);
    tails.push_back(tail);
  }
  for (size_t i = 0; i < busy.size(); ++i) {
    if (tails[i].command != nullptr) {
      busy[i]->WaitFinish(tails[i].command, tails[i].cpu_wait);
    }
    busy[i]->release();
  }
  // Drop the snapshot references taken above. Each deferred stream's creation
  // reference is still held by the reaper list, so this cannot free a parked
  // stream; the reaper releases it once its queued work has drained.
  for (Stream* stream : deferred) {
    stream->release();
  }
  // Release freed memory for all memory pools on the device
  ReleaseFreedMemory();
  // All of this device's work has been waited on, so the deferred IPC signals' barriers are
  // complete; freeing them here won't block.
  DrainDeferredIpcSignals();
}

// ================================================================================================
hipError_t Device::GetAndClearBlockingStreamsAsyncError() {
  hipError_t async_error = hipSuccess;
  bool saw_null_stream = false;

  auto update_async_error = [&async_error](hip::Stream* stream) {
    // Always drain each stream's error so a later one isn't stranded because an
    // earlier stream in this scan already reported one.
    hipError_t err = stream->GetAndClearAsyncError();
    if (async_error == hipSuccess) {
      async_error = err;
    }
  };

  std::shared_lock lock(streamSetLock_);
  auto* null_stream = GetNullStream();
  for (auto* stream : streamSet_) {
    if (stream == null_stream) {
      saw_null_stream = true;
    }
    if (stream == null_stream || (stream->Flags() & hipStreamNonBlocking) == 0) {
      update_async_error(stream);
    }
  }
  if (null_stream != nullptr && !saw_null_stream) {
    update_async_error(null_stream);
  }
  return async_error;
}

// ================================================================================================
void Device::CleanupDeferredIpcSignal(const DeferredIpcSignal& item) {
  if (item.signal != nullptr) {
    // Only armed signals (event != null) have an in-flight barrier to wait on; waiting on a
    // never-recorded signal (still at its initial value) would hang forever.
    if (item.event != nullptr) {
      item.signal->Wait(1, amd::device::Signal::Condition::Lt, UINT64_MAX);
    }
    delete item.signal;
  }
  if (item.event != nullptr) {
    item.event->release();
  }
}

// ================================================================================================
void Device::EnqueueDeferredIpcSignal(amd::device::Signal* signal, amd::Event* event) {
  std::vector<DeferredIpcSignal> overflow;
  {
    std::scoped_lock lock(deferredIpcLock_);
    // The queue is bounded by kDeferredIpcDrainThreshold; reserve up front (the buffer is
    // moved out on each drain/overflow swap, so reserve again whenever it is empty) to avoid
    // repeated reallocations as events are destroyed between drains.
    if (deferredIpcSignals_.empty()) {
      deferredIpcSignals_.reserve(kDeferredIpcDrainThreshold);
    }
    deferredIpcSignals_.push_back({signal, event});
    if (deferredIpcSignals_.size() >= kDeferredIpcDrainThreshold) {
      overflow.swap(deferredIpcSignals_);  // bounded: drain inline on overflow
    }
  }
  for (const auto& item : overflow) {
    CleanupDeferredIpcSignal(item);
  }
}

// ================================================================================================
void Device::DrainDeferredIpcSignals() {
  std::vector<DeferredIpcSignal> pending;
  {
    std::scoped_lock lock(deferredIpcLock_);
    pending.swap(deferredIpcSignals_);
  }
  for (const auto& item : pending) {
    CleanupDeferredIpcSignal(item);
  }
}

// ================================================================================================
// Parks an unregistered stream on this device's pending-destroy reaper. Called
// from Stream::DestroyDeferred (API thread); the stream's creation reference
// is transferred to the reaper, which performs the final release once the
// queued work has drained.
void Device::EnqueueDeferredStreamDestroy(Stream* stream) {
  std::scoped_lock lock(deferredStreamDestroyLock_);
  deferredStreamDestroys_.push_back(stream);
}

// ================================================================================================
// Non-blocking reaper pass: release every parked stream whose last queued
// command has reached a terminal status (CL_COMPLETE, or a negative error
// code, which setStatus() also treats as final). Streams whose work is still
// running are moved to a keep list and left for a later drain, so this never
// waits on the GPU.
void Device::DrainDeferredStreamDestroys() {
  std::vector<Stream*> pending;
  {
    std::scoped_lock lock(deferredStreamDestroyLock_);
    pending.swap(deferredStreamDestroys_);
  }

  std::vector<Stream*> keep;
  for (Stream* stream : pending) {
    amd::Command* last = stream->getLastQueuedCommand(/*retain=*/true);
    const bool complete = (last == nullptr) || (last->status() <= CL_COMPLETE);
    if (last != nullptr) {
      last->release();
    }
    if (complete) {
      // Queued work has drained: drop the creation reference. terminate()
      // runs here, on this (API) thread, which is safe.
      stream->release();
    } else {
      keep.push_back(stream);
    }
  }

  if (!keep.empty()) {
    std::scoped_lock lock(deferredStreamDestroyLock_);
    // Re-park incomplete streams ahead of anything enqueued during this pass.
    deferredStreamDestroys_.insert(deferredStreamDestroys_.begin(), keep.begin(), keep.end());
  }
}

// ================================================================================================
// Blocking reaper pass used at teardown and by device-wide synchronization:
// release every parked stream, waiting for each one's queued work to finish
// first. Called when the device or the runtime is going away, so no stream
// can outlive its owner.
void Device::DrainAllDeferredStreamDestroys() {
  std::vector<Stream*> pending;
  {
    std::scoped_lock lock(deferredStreamDestroyLock_);
    pending.swap(deferredStreamDestroys_);
  }
  for (Stream* stream : pending) {
    // finish() waits for the stream's queued work and releases the queue's
    // bookkeeping; the subsequent release() then runs terminate() cleanly.
    stream->finish(/*cpu_wait=*/true);
    stream->release();
  }
}

// ================================================================================================
bool Device::StreamCaptureBlocking() {
  std::shared_lock lock(streamSetLock_);
  for (auto* stream : streamSet_) {
    if (stream->GetCaptureStatus() == hipStreamCaptureStatusActive &&
        (stream->Flags() & hipStreamNonBlocking) == 0) {
      return true;
    }
  }
  return false;
}

// ================================================================================================
hipError_t Device::EnablePeerAccess(int peerDeviceId) {
  std::scoped_lock lock(lock_);
  if (std::find(userEnabledPeers_.begin(), userEnabledPeers_.end(), peerDeviceId)
      != userEnabledPeers_.end()) {
    return hipErrorPeerAccessAlreadyEnabled;
  }
  userEnabledPeers_.push_back(peerDeviceId);
  return hipSuccess;
}

// ================================================================================================
hipError_t Device::DisablePeerAccess(int peerDeviceId) {
  std::scoped_lock lock(lock_);
  auto it = std::find(userEnabledPeers_.begin(), userEnabledPeers_.end(), peerDeviceId);
  if (it == userEnabledPeers_.end()) {
    return hipErrorPeerAccessNotEnabled;
  }
  userEnabledPeers_.erase(it);
  return hipSuccess;
}

// ================================================================================================
bool Device::GetActiveStatus() {
  if (!isActive_.load(std::memory_order_acquire)) {
    std::shared_lock lock(streamSetLock_);
    for (const auto* stream : streamSet_) {
      if (stream->GetQueueStatus()) {
        isActive_.store(true, std::memory_order_release);
        break;
      }
    }
  }
  return isActive_.load(std::memory_order_relaxed);
}

// ================================================================================================
void Device::registerResource(uint32_t resId, uint32_t familyId, uint32_t startCU) {
  std::lock_guard<std::mutex> lk(resourceFamilyMapLock_);
  resourceFamilyMap_[resId] = {familyId, startCU};
}

const ResourceMeta* Device::lookupResource(uint32_t resId) {
  std::lock_guard<std::mutex> lk(resourceFamilyMapLock_);
  auto it = resourceFamilyMap_.find(resId);
  return (it != resourceFamilyMap_.end()) ? &it->second : nullptr;
}

Device::~Device() {
  // Free any IPC signals still queued for deferred cleanup (e.g. events destroyed without a
  // subsequent device sync) so they don't leak when the device goes away.
  DrainDeferredIpcSignals();
  // Release any streams whose destruction was deferred by hipStreamDestroy,
  // waiting for their queued work, so they don't outlive the device.
  DrainAllDeferredStreamDestroys();

  if ((IS_LINUX || !DEBUG_HIP_MEM_POOL_VMHEAP) && (default_mem_pool_ != nullptr)) {
    default_mem_pool_->release();
  }

  registeredGraphicsResources_.clear();
  mappedGraphicsResources_.clear();

  if (graph_mem_pool_ != nullptr) {
    graph_mem_pool_->release();
  }

  if (default_managed_mem_pool_ != nullptr) {
    default_managed_mem_pool_->release();
  }

  delete primaryExecCtx_;
  primaryExecCtx_ = nullptr;

  if (null_stream_ != nullptr) {
    hip::Stream::Destroy(null_stream_);
  }
}

// ================================================================================================
void ihipDestroyDevice() {
  for (auto deviceHandle : g_devices) {
    delete deviceHandle;
  }
}

// ================================================================================================
hipError_t ihipDeviceGet(hipDevice_t* device, int deviceId) {
  if (device == nullptr) {
    return hipErrorInvalidValue;
  }

  if (deviceId < 0 || static_cast<size_t>(deviceId) >= g_devices.size()) {
    return hipErrorInvalidDevice;
  }

  *device = deviceId;
  return hipSuccess;
}

// ================================================================================================
hipError_t hipDeviceGet(hipDevice_t* device, int deviceId) {
  HIP_INIT_API(hipDeviceGet, device, deviceId);

  HIP_RETURN(ihipDeviceGet(device, deviceId));
}

// ================================================================================================
hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t device) {
  HIP_INIT_API(hipDeviceTotalMem, bytes, device);

  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  if (bytes == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto* deviceHandle = g_devices[device]->devices()[0];
  const auto& info = deviceHandle->info();
  *bytes = info.globalMemSize_;

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipDeviceComputeCapability(int* major, int* minor, hipDevice_t device) {
  HIP_INIT_API(hipDeviceComputeCapability, major, minor, device);

  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  if (major == nullptr || minor == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto* deviceHandle = g_devices[device]->devices()[0];
  const auto& isa = deviceHandle->isa();
  *major = isa.versionMajor();
  *minor = isa.versionMinor();

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipDeviceGetCount(int* count) {
  HIP_INIT_API(hipDeviceGetCount, count);

  HIP_RETURN(ihipDeviceGetCount(count));
}

// ================================================================================================
hipError_t ihipDeviceGetCount(int* count) {
  if (count == nullptr) {
    return hipErrorInvalidValue;
  }

  // Get all available devices
  *count = g_devices.size();

  if (*count < 1) {
    return hipErrorNoDevice;
  }

  return hipSuccess;
}

// ================================================================================================
hipError_t hipDeviceGetName(char* name, int len, hipDevice_t device) {
  HIP_INIT_API(hipDeviceGetName, static_cast<void*>(name), len, device);

  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  if (name == nullptr || len <= 0) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto* deviceHandle = g_devices[device]->devices()[0];
  const auto& info = deviceHandle->info();
  const auto nameLen = ::strlen(info.boardName_);

  // Only copy partial name if size of `dest` is smaller than size of `src` including
  // trailing zero byte
  const auto memcpySize = (static_cast<size_t>(len) <= (nameLen + 1) ? (len - 1) : nameLen);
  ::memcpy(name, info.boardName_, memcpySize);
  name[memcpySize] = '\0';

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t device) {
  HIP_INIT_API(hipDeviceGetUuid, reinterpret_cast<void*>(uuid), device);

  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  if (uuid == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto* deviceHandle = g_devices[device]->devices()[0];
  const auto& info = deviceHandle->info();
  memcpy(uuid->bytes, info.uuid_, sizeof(info.uuid_));

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipDeviceGetLuid(char* luid, unsigned int* deviceNodeMask, hipDevice_t device) {
  HIP_INIT_API(hipDeviceGetLuid, reinterpret_cast<void*>(luid),
               reinterpret_cast<void*>(deviceNodeMask), device);

  if (device < 0 || static_cast<size_t>(device) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }

  if (luid == nullptr || deviceNodeMask == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  auto* deviceHandle = g_devices[device]->devices()[0];
  const auto& info = deviceHandle->info();

  // No WDDM/DXGI adapter behind this device, so no LUID to report.
  if (info.luidLowPart_ == 0 && info.luidHighPart_ == 0) {
    HIP_RETURN(hipErrorNotSupported);
  }

  // The LUID is an 8-byte value formed from the low and high parts reported by the backend.
  static_assert(sizeof(info.luidLowPart_) + sizeof(info.luidHighPart_) == 8,
                "LUID is expected to be 8 bytes");
  memcpy(&luid[0], &info.luidLowPart_, sizeof(info.luidLowPart_));
  memcpy(&luid[sizeof(info.luidLowPart_)], &info.luidHighPart_, sizeof(info.luidHighPart_));
  *deviceNodeMask = info.luidDeviceNodeMask_;

  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipDeviceGetExecAffinitySupport(int* pi, hipExecAffinityType type, hipDevice_t dev) {
  HIP_INIT_API(hipDeviceGetExecAffinitySupport, pi, type, dev);
  if (pi == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (dev < 0 || static_cast<size_t>(dev) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }
  auto* deviceHandle = g_devices[dev]->devices()[0];
  const bool isWgp = deviceHandle->settings().enableWgpMode_;
  switch (type) {
    case hipExecAffinityTypeCUCount:
      *pi = 1;
      break;
    case hipExtExecAffinityTypeGranularityCU:
      *pi = isWgp ? 0 : 1;
      break;
    case hipExtExecAffinityTypeGranularityWGP:
      *pi = isWgp ? 1 : 0;
      break;
    default:
      HIP_RETURN(hipErrorInvalidValue);
  }
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t ihipGetDeviceProperties(hipDeviceProp_t* props, int device) {
  if (props == nullptr) {
    return hipErrorInvalidValue;
  }

  if (static_cast<unsigned>(device) >= g_devices.size()) {
    return hipErrorInvalidDevice;
  }
  auto* deviceHandle = g_devices[device]->devices()[0];

  constexpr auto kPixelSizeMax = 16;
  constexpr auto kInt32Max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  hipDeviceProp_tR0600 deviceProps = {};

  const auto& info = deviceHandle->info();
  const auto& isa = deviceHandle->isa();
  ::snprintf(deviceProps.name, sizeof(deviceProps.name), "%s", info.boardName_);
  memcpy(deviceProps.uuid.bytes, info.uuid_, sizeof(info.uuid_));
  deviceProps.totalGlobalMem = info.globalMemSize_;
  const size_t ldsPerMultiprocessor = static_cast<size_t>(info.localMemSizePerCU_) *
      (deviceHandle->settings().enableWgpMode_ ? 2 : 1);
  deviceProps.sharedMemPerBlock = info.localMemSizePerCU_;
  deviceProps.sharedMemPerMultiprocessor = ldsPerMultiprocessor;
  deviceProps.regsPerBlock = info.availableRegistersPerCU_;
  deviceProps.warpSize = info.wavefrontWidth_;
  deviceProps.maxThreadsPerBlock = info.maxWorkGroupSize_;
  deviceProps.maxThreadsDim[0] = info.maxWorkItemSizes_[0];
  deviceProps.maxThreadsDim[1] = info.maxWorkItemSizes_[1];
  deviceProps.maxThreadsDim[2] = info.maxWorkItemSizes_[2];
  deviceProps.maxGridSize[0] = std::min(static_cast<uint64_t>(info.maxGridDim_[0]), kInt32Max);
  deviceProps.maxGridSize[1] = std::min(static_cast<uint64_t>(info.maxGridDim_[1]), kInt32Max);
  deviceProps.maxGridSize[2] = std::min(static_cast<uint64_t>(info.maxGridDim_[2]), kInt32Max);
  deviceProps.clockRate = info.maxEngineClockFrequency_ * 1000;
  deviceProps.memoryClockRate = info.maxMemoryClockFrequency_ * 1000;
  deviceProps.memoryBusWidth = info.vramBusBitWidth_;
  deviceProps.totalConstMem = std::min(info.maxConstantBufferSize_, kInt32Max);
  deviceProps.major = isa.versionMajor();
  deviceProps.minor = isa.versionMinor();
  deviceProps.multiProcessorCount = info.maxComputeUnits_;
  deviceProps.l2CacheSize = info.l2CacheSize_;
  deviceProps.maxThreadsPerMultiProcessor = info.maxThreadsPerCU_;
  deviceProps.maxBlocksPerMultiProcessor = static_cast<int>(info.maxThreadsPerCU_ / info.wavefrontWidth_);
  deviceProps.computeMode = 0;
  deviceProps.clockInstructionRate = info.timeStampFrequency_;
  deviceProps.arch.hasGlobalInt32Atomics = 1;
  deviceProps.arch.hasGlobalFloatAtomicExch = 1;
  deviceProps.arch.hasSharedInt32Atomics = 1;
  deviceProps.arch.hasSharedFloatAtomicExch = 1;
  deviceProps.arch.hasFloatAtomicAdd = 1;
  deviceProps.arch.hasGlobalInt64Atomics = 1;
  deviceProps.arch.hasSharedInt64Atomics = 1;
  deviceProps.hostNativeAtomicSupported = info.pcie_atomics_ ? 1 : 0;
  deviceProps.arch.hasDoubles = 1;
  deviceProps.arch.hasWarpVote = 1;
  deviceProps.arch.hasWarpBallot = 1;
  deviceProps.arch.hasWarpShuffle = 1;
  deviceProps.arch.hasFunnelShift = 0;
  deviceProps.arch.hasThreadFenceSystem = 1;
  deviceProps.arch.hasSyncThreadsExt = 0;
  deviceProps.arch.hasSurfaceFuncs = 0;
  deviceProps.arch.has3dGrid = 1;
  deviceProps.arch.hasDynamicParallelism = 0;
  deviceProps.concurrentKernels = 1;
  deviceProps.pciDomainID = info.pciDomainID;
  deviceProps.pciBusID = info.deviceTopology_.pcie.bus;
  deviceProps.pciDeviceID = info.deviceTopology_.pcie.device;
  deviceProps.maxSharedMemoryPerMultiProcessor = ldsPerMultiprocessor;
  deviceProps.canMapHostMemory = 1;
  deviceProps.regsPerMultiprocessor = info.availableRegistersPerCU_;
  snprintf(deviceProps.gcnArchName, sizeof(deviceProps.gcnArchName), "%s", isa.targetId());
  deviceProps.cooperativeLaunch = info.cooperativeGroups_;
  deviceProps.cooperativeMultiDeviceLaunch = info.cooperativeMultiDeviceGroups_;

  deviceProps.cooperativeMultiDeviceUnmatchedFunc = info.cooperativeMultiDeviceGroups_;
  deviceProps.cooperativeMultiDeviceUnmatchedGridDim = info.cooperativeMultiDeviceGroups_;
  deviceProps.cooperativeMultiDeviceUnmatchedBlockDim = info.cooperativeMultiDeviceGroups_;
  deviceProps.cooperativeMultiDeviceUnmatchedSharedMem = info.cooperativeMultiDeviceGroups_;

  deviceProps.maxTexture1DLinear = std::min(kPixelSizeMax * info.imageMaxBufferSize_, kInt32Max);
  deviceProps.maxTexture1DMipmap = std::min(kPixelSizeMax * info.imageMaxBufferSize_, kInt32Max);
  deviceProps.maxTexture1D = deviceProps.maxSurface1D = std::min(info.image1DMaxWidth_, kInt32Max);
  deviceProps.maxTexture2D[0] = deviceProps.maxSurface2D[0] =
      std::min(info.image2DMaxWidth_, kInt32Max);
  deviceProps.maxTexture2D[1] = deviceProps.maxSurface2D[1] =
      std::min(info.image2DMaxHeight_, kInt32Max);
  deviceProps.maxTexture3D[0] = deviceProps.maxSurface3D[0] =
      std::min(info.image3DMaxWidth_, kInt32Max);
  deviceProps.maxTexture3D[1] = deviceProps.maxSurface3D[1] =
      std::min(info.image3DMaxHeight_, kInt32Max);
  deviceProps.maxTexture3D[2] = deviceProps.maxSurface3D[2] =
      std::min(info.image3DMaxDepth_, kInt32Max);
  deviceProps.maxTexture1DLayered[0] = deviceProps.maxSurface1DLayered[0] =
      std::min(info.image1DAMaxWidth_, kInt32Max);
  deviceProps.maxTexture1DLayered[1] = deviceProps.maxSurface1DLayered[1] =
      std::min(info.imageMaxArraySize_, kInt32Max);
  deviceProps.maxTexture2DLayered[0] = deviceProps.maxSurface2DLayered[0] =
      std::min(info.image2DAMaxWidth_[0], kInt32Max);
  deviceProps.maxTexture2DLayered[1] = deviceProps.maxSurface2DLayered[1] =
      std::min(info.image2DAMaxWidth_[1], kInt32Max);
  deviceProps.maxTexture2DLayered[2] = deviceProps.maxSurface2DLayered[2] =
      std::min(info.imageMaxArraySize_, kInt32Max);
  deviceProps.hdpMemFlushCntl = info.hdpMemFlushCntl;
  deviceProps.hdpRegFlushCntl = info.hdpRegFlushCntl;

  deviceProps.memPitch = std::min(info.maxMemAllocSize_, kInt32Max);
  deviceProps.textureAlignment = deviceProps.surfaceAlignment = info.imageBaseAddressAlignment_;
  deviceProps.texturePitchAlignment = info.imagePitchAlignment_;
  deviceProps.kernelExecTimeoutEnabled = 0;
  deviceProps.ECCEnabled = info.errorCorrectionSupport_ ? 1 : 0;
  deviceProps.isLargeBar = info.largeBar_ ? 1 : 0;
  deviceProps.asicRevision = info.asicRevision_;
  deviceProps.ipcEventSupported = 1;
  deviceProps.streamPrioritiesSupported = 1;
  deviceProps.multiGpuBoardGroupID = info.deviceTopology_.pcie.device;

  // HMM capabilities
  deviceProps.asyncEngineCount = info.numAsyncQueues_;
  deviceProps.deviceOverlap = (info.numAsyncQueues_ > 0) ? 1 : 0;
  deviceProps.unifiedAddressing = info.hmmDirectHostAccess_;
  deviceProps.managedMemory = info.hmmSupported_;
  deviceProps.concurrentManagedAccess = info.hmmSupported_;
  deviceProps.directManagedMemAccessFromHost = info.hmmDirectHostAccess_;
  deviceProps.canUseHostPointerForRegisteredMem = info.hostUnifiedMemory_;
  deviceProps.pageableMemoryAccess = info.hmmCpuMemoryAccessible_;
  deviceProps.hostRegisterSupported = true;
  deviceProps.pageableMemoryAccessUsesHostPageTables = info.iommuv2_;

  // Mem pool
  deviceProps.memoryPoolsSupported = HIP_MEM_POOL_SUPPORT;
  unsigned int memPoolHandleType = 0;
  if (HIP_MEM_POOL_SUPPORT) {
#if defined(__linux__)
    memPoolHandleType |= hipMemHandleTypePosixFileDescriptor;
#elif defined(_WIN32)
    memPoolHandleType |= hipMemHandleTypeWin32;
    memPoolHandleType |= hipMemHandleTypeWin32Kmt;
#endif
  }
  deviceProps.memoryPoolSupportedHandleTypes = memPoolHandleType;

  // Caching behavior
  deviceProps.globalL1CacheSupported = 1;
  deviceProps.localL1CacheSupported = 1;
  deviceProps.persistingL2CacheMaxSize = info.persistingL2CacheMaxSize_;
  deviceProps.reservedSharedMemPerBlock = 0;
  deviceProps.sharedMemPerBlockOptin = info.localMemSizePerCU_;

  // Unsupported features
  // Single to double precision perf ratio
  deviceProps.singleToDoublePrecisionPerfRatio = 0;
  // Flag hipHostRegisterReadOnly
  deviceProps.hostRegisterReadOnlySupported = 0;
  // Compute preemption
  deviceProps.computePreemptionSupported = 0;
  // Cubemaps
  deviceProps.maxTextureCubemap = 0;
  deviceProps.maxTextureCubemapLayered[0] = 0;
  deviceProps.maxTextureCubemapLayered[1] = 0;
  deviceProps.maxSurfaceCubemap = 0;
  deviceProps.maxSurfaceCubemapLayered[0] = 0;
  deviceProps.maxSurfaceCubemapLayered[1] = 0;
  // Texture gather ops
  deviceProps.maxTexture2DGather[0] = 0;
  deviceProps.maxTexture2DGather[1] = 0;
  // Textures bound to pitch memory
  deviceProps.maxTexture2DLinear[0] = std::min(info.image2DMaxWidth_, kInt32Max);
  deviceProps.maxTexture2DLinear[1] = std::min(info.image2DMaxHeight_, kInt32Max);
  deviceProps.maxTexture2DLinear[2] = std::min(kPixelSizeMax * info.image2DMaxWidth_, kInt32Max);
  // Alternate 3D texture
  deviceProps.maxTexture3DAlt[0] = 0;
  deviceProps.maxTexture3DAlt[1] = 0;
  deviceProps.maxTexture3DAlt[2] = 0;
  // access policy
  deviceProps.accessPolicyMaxWindowSize = 0;
  // cluster launch
  // A cluster of size 1 is a regular single-block launch (legal on all GPUs); clusterLaunch
  // advertises multi-block cluster support, which only devices reporting a max size > 1 have.
  deviceProps.clusterLaunch = info.clusterMaxSize_ > 1;
  // Mapping HIP array
  deviceProps.deferredMappingHipArraySupported = 0;
  // RDMA options
  // Set option if we have a HDP register
  deviceProps.gpuDirectRDMAFlushWritesOptions =
      hip::ihipRdmaFlushWritesOptions(info.hdpMemFlushCntl);
  deviceProps.gpuDirectRDMAWritesOrdering = hip::ihipRdmaWritesOrdering();
  // RDMA is only usable if an inbound write can be made visible, either by native ordering or
  // by a flush.
  const bool rdmaVisibilityPath =
      (deviceProps.gpuDirectRDMAWritesOrdering != hipGPUDirectRDMAWritesOrderingNone) ||
      (deviceProps.gpuDirectRDMAFlushWritesOptions != 0);
  deviceProps.gpuDirectRDMASupported =
      (info.dmabufSupported_ && info.largeBar_ && rdmaVisibilityPath) ? 1 : 0;
  // The LUID is a Windows/DXGI adapter concept; the backend reports a zero LUID
  // and zero node mask on platforms without a WDDM adapter.
  *reinterpret_cast<uint32_t*>(&deviceProps.luid[0]) = info.luidLowPart_;
  *reinterpret_cast<uint32_t*>(&deviceProps.luid[sizeof(uint32_t)]) = info.luidHighPart_;
  deviceProps.luidDeviceNodeMask = info.luidDeviceNodeMask_;

  deviceProps.sparseHipArraySupported = 0;
  deviceProps.timelineSemaphoreInteropSupported = 0;
  deviceProps.unifiedFunctionPointers = 0;

  deviceProps.integrated = info.hostUnifiedMemory_;

  *props = deviceProps;
  return hipSuccess;
}

// ================================================================================================
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int device) {
  HIP_INIT_API(hipGetDevicePropertiesR0600, prop, device);

  // For now, we can forward to the internal/unstable API. In the future, if
  // hipDeviceProp_t is different, this will fail to compile.
  HIP_RETURN(ihipGetDeviceProperties(prop, device));
}

// ================================================================================================
hipError_t hipGetDevicePropertiesR0000(hipDeviceProp_tR0000* prop, int device) {
  HIP_INIT_API(hipGetDevicePropertiesR0000, prop, device);

  if (prop == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  if (static_cast<unsigned>(device) >= g_devices.size()) {
    HIP_RETURN(hipErrorInvalidDevice);
  }
  auto* deviceHandle = g_devices[device]->devices()[0];

  constexpr auto kPixelSizeMax = 16;
  constexpr auto kInt32Max = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  hipDeviceProp_tR0000 deviceProps = {};

  const auto& info = deviceHandle->info();
  const auto& isa = deviceHandle->isa();
  ::strncpy(deviceProps.name, info.boardName_, sizeof(deviceProps.name));
  deviceProps.totalGlobalMem = info.globalMemSize_;
  const size_t ldsPerMultiprocessor = static_cast<size_t>(info.localMemSizePerCU_) *
      (deviceHandle->settings().enableWgpMode_ ? 2 : 1);
  deviceProps.sharedMemPerBlock = info.localMemSizePerCU_;
  deviceProps.regsPerBlock = info.availableRegistersPerCU_;
  deviceProps.warpSize = info.wavefrontWidth_;
  deviceProps.maxThreadsPerBlock = info.maxWorkGroupSize_;
  deviceProps.maxThreadsDim[0] = info.maxWorkItemSizes_[0];
  deviceProps.maxThreadsDim[1] = info.maxWorkItemSizes_[1];
  deviceProps.maxThreadsDim[2] = info.maxWorkItemSizes_[2];
  deviceProps.maxGridSize[0] = std::min(static_cast<uint64_t>(info.maxGridDim_[0]), kInt32Max);
  deviceProps.maxGridSize[1] = std::min(static_cast<uint64_t>(info.maxGridDim_[1]), kInt32Max);
  deviceProps.maxGridSize[2] = std::min(static_cast<uint64_t>(info.maxGridDim_[2]), kInt32Max);
  deviceProps.clockRate = info.maxEngineClockFrequency_ * 1000;
  deviceProps.memoryClockRate = info.maxMemoryClockFrequency_ * 1000;
  deviceProps.memoryBusWidth = info.vramBusBitWidth_;
  deviceProps.totalConstMem = std::min(info.maxConstantBufferSize_, kInt32Max);
  deviceProps.major = isa.versionMajor();
  deviceProps.minor = isa.versionMinor();
  deviceProps.multiProcessorCount = info.maxComputeUnits_;
  deviceProps.l2CacheSize = info.l2CacheSize_;
  deviceProps.maxThreadsPerMultiProcessor = info.maxThreadsPerCU_;
  deviceProps.computeMode = 0;
  deviceProps.clockInstructionRate = info.timeStampFrequency_;
  deviceProps.arch.hasGlobalInt32Atomics = 1;
  deviceProps.arch.hasGlobalFloatAtomicExch = 1;
  deviceProps.arch.hasSharedInt32Atomics = 1;
  deviceProps.arch.hasSharedFloatAtomicExch = 1;
  deviceProps.arch.hasFloatAtomicAdd = 1;
  deviceProps.arch.hasGlobalInt64Atomics = 1;
  deviceProps.arch.hasSharedInt64Atomics = 1;
  deviceProps.arch.hasDoubles = 1;
  deviceProps.arch.hasWarpVote = 1;
  deviceProps.arch.hasWarpBallot = 1;
  deviceProps.arch.hasWarpShuffle = 1;
  deviceProps.arch.hasFunnelShift = 0;
  deviceProps.arch.hasThreadFenceSystem = 1;
  deviceProps.arch.hasSyncThreadsExt = 0;
  deviceProps.arch.hasSurfaceFuncs = 0;
  deviceProps.arch.has3dGrid = 1;
  deviceProps.arch.hasDynamicParallelism = 0;
  deviceProps.concurrentKernels = 1;
  deviceProps.pciDomainID = info.pciDomainID;
  deviceProps.pciBusID = info.deviceTopology_.pcie.bus;
  deviceProps.pciDeviceID = info.deviceTopology_.pcie.device;
  deviceProps.maxSharedMemoryPerMultiProcessor = ldsPerMultiprocessor;
  deviceProps.canMapHostMemory = 1;
  // FIXME: This should be removed, targets can have character names as well.
  deviceProps.gcnArch = isa.versionMajor() * 100 + isa.versionMinor() * 10 + isa.versionStepping();
  snprintf(deviceProps.gcnArchName, sizeof(deviceProps.gcnArchName), "%s", isa.targetId());
  deviceProps.cooperativeLaunch = info.cooperativeGroups_;
  deviceProps.cooperativeMultiDeviceLaunch = info.cooperativeMultiDeviceGroups_;

  deviceProps.cooperativeMultiDeviceUnmatchedFunc = info.cooperativeMultiDeviceGroups_;
  deviceProps.cooperativeMultiDeviceUnmatchedGridDim = info.cooperativeMultiDeviceGroups_;
  deviceProps.cooperativeMultiDeviceUnmatchedBlockDim = info.cooperativeMultiDeviceGroups_;
  deviceProps.cooperativeMultiDeviceUnmatchedSharedMem = info.cooperativeMultiDeviceGroups_;

  deviceProps.maxTexture1DLinear =
      std::min(kPixelSizeMax * info.imageMaxBufferSize_, kInt32Max);
  deviceProps.maxTexture1D = std::min(info.image1DMaxWidth_, kInt32Max);
  deviceProps.maxTexture2D[0] = std::min(info.image2DMaxWidth_, kInt32Max);
  deviceProps.maxTexture2D[1] = std::min(info.image2DMaxHeight_, kInt32Max);
  deviceProps.maxTexture3D[0] = std::min(info.image3DMaxWidth_, kInt32Max);
  deviceProps.maxTexture3D[1] = std::min(info.image3DMaxHeight_, kInt32Max);
  deviceProps.maxTexture3D[2] = std::min(info.image3DMaxDepth_, kInt32Max);
  deviceProps.hdpMemFlushCntl = info.hdpMemFlushCntl;
  deviceProps.hdpRegFlushCntl = info.hdpRegFlushCntl;

  deviceProps.memPitch = std::min(info.maxMemAllocSize_, kInt32Max);
  deviceProps.textureAlignment = info.imageBaseAddressAlignment_;
  deviceProps.texturePitchAlignment = info.imagePitchAlignment_;
  deviceProps.kernelExecTimeoutEnabled = 0;
  deviceProps.ECCEnabled = info.errorCorrectionSupport_ ? 1 : 0;
  deviceProps.isLargeBar = info.largeBar_ ? 1 : 0;
  deviceProps.asicRevision = info.asicRevision_;

  // HMM capabilities
  deviceProps.managedMemory = info.hmmSupported_;
  deviceProps.concurrentManagedAccess = info.hmmSupported_;
  deviceProps.directManagedMemAccessFromHost = info.hmmDirectHostAccess_;
  deviceProps.pageableMemoryAccess = info.hmmCpuMemoryAccessible_;
  deviceProps.pageableMemoryAccessUsesHostPageTables = info.hostUnifiedMemory_;

  *prop = deviceProps;
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipGetProcAddress_common(const char* symbol, void** pfn, int hipVersion, uint64_t flags,
                             hipDriverProcAddressQueryResult* symbolStatus) {
  if (symbol == nullptr || *symbol == '\0' || pfn == nullptr) {
    return hipErrorInvalidValue;
  }
  std::string symbolString = symbol;

  if (flags != HIP_GET_PROC_ADDRESS_DEFAULT && flags != HIP_GET_PROC_ADDRESS_LEGACY_STREAM &&
      flags != HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) {
    return hipErrorInvalidValue;
  }

  bool checkSpt = (flags == HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
  if (symbolString == "hipGetDeviceProperties") {
    if (hipVersion >= 600) {
      symbolString = "hipGetDevicePropertiesR0600";
    }
    checkSpt = false;
  } else if (symbolString == "hipChooseDevice") {
    if (hipVersion >= 600) {
      symbolString = "hipChooseDeviceR0600";
    }
    checkSpt = false;
  } else if (symbolString == "hipAmdFileRead") {
    *pfn = reinterpret_cast<void*>(&hipAmdFileRead);
    if (symbolStatus != nullptr) {
      *symbolStatus = HIP_GET_PROC_ADDRESS_SUCCESS;
    }
    return hipSuccess;
  } else if (symbolString == "hipAmdFileWrite") {
    *pfn = reinterpret_cast<void*>(&hipAmdFileWrite);
    if (symbolStatus != nullptr) {
      *symbolStatus = HIP_GET_PROC_ADDRESS_SUCCESS;
    }
    return hipSuccess;
  }

  void* handle = hip::PlatformState::Instance().GetDynamicLibraryHandle();
  if (handle == nullptr) {
    return hipErrorInvalidValue;
  }

  if (checkSpt) {
    symbolString += "_spt";
  }

  *pfn = amd::Os::getSymbol(handle, symbolString.c_str());
  if (*pfn == nullptr) {
    if (checkSpt) {
      *pfn = amd::Os::getSymbol(handle, symbol);
    }
    if (*pfn == nullptr) {
      if (symbolStatus != nullptr) {
        *symbolStatus = HIP_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
      }
      return hipErrorInvalidValue;
    }
  }

  if (symbolStatus != nullptr) {
    *symbolStatus = HIP_GET_PROC_ADDRESS_SUCCESS;
  }

  return hipSuccess;
}

// ================================================================================================
hipError_t hipGetProcAddress(const char* symbol, void** pfn, int hipVersion, uint64_t flags,
                             hipDriverProcAddressQueryResult* symbolStatus) {
  HIP_INIT_API(hipGetProcAddress, symbol, pfn, hipVersion, flags, symbolStatus);
  HIP_RETURN(hipGetProcAddress_common(symbol, pfn, hipVersion, flags, symbolStatus));
}

// ================================================================================================
hipError_t hipGetProcAddress_spt(const char* symbol, void** pfn, int hipVersion, uint64_t flags,
                                 hipDriverProcAddressQueryResult* symbolStatus) {
  HIP_INIT_API(hipGetProcAddress, symbol, pfn, hipVersion, flags, symbolStatus);
  flags = (flags == HIP_GET_PROC_ADDRESS_DEFAULT) ? HIP_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
                                                  : flags;
  HIP_RETURN(hipGetProcAddress_common(symbol, pfn, hipVersion, flags, symbolStatus));
}

}  // namespace hip
