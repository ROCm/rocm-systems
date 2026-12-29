/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime.h>
#include "hip_event.hpp"
#include "hip_graph_internal.hpp"

#if !defined(_MSC_VER)
#include <unistd.h>
#endif

namespace hip {

// Guards global event set
static std::shared_mutex eventSetLock{};
static std::unordered_set<hipEvent_t> eventSet;

// ================================================================================================
bool Event::ready() {
  // Check HW status of the ROCcrl event. Note: not all ROCclr modes support HW status
  if (CheckHwEvent() || event_->status() == CL_COMPLETE) {
    return true;
  }

  event_->notifyCmdQueue();
  return false;
}

// ================================================================================================
bool EventDD::ready() {
  // Check HW status of the ROCcrl event. Note: not all ROCclr modes support HW status
  return CheckHwEvent() || (event_->status() == CL_COMPLETE);
}

// ================================================================================================
hipError_t Event::query() {
  std::scoped_lock lock(lock_);

  // If event is not recorded, event_ is null, hence return hipSuccess
  if (event_ == nullptr) {
    return hipSuccess;
  }

  return ready() ? hipSuccess : hipErrorNotReady;
}

// ================================================================================================
hipError_t Event::synchronize() {
  std::scoped_lock lock(lock_);

  // If event is not recorded, event_ is null, hence return hipSuccess
  if (event_ == nullptr) {
    return hipSuccess;
  }

  // Check HW status of the ROCcrl event. Note: not all ROCclr modes support HW status
  constexpr bool kWaitCompletion = true;
  const amd::SyncPolicy policy =
      (flags_ == hipEventBlockingSync) ? amd::SyncPolicy::Blocking : amd::SyncPolicy::Auto;

  const amd::Device* device = g_devices[deviceId()]->devices()[0];
  if (!device->IsHwEventReady(*event_, kWaitCompletion, policy)) {
    event_->awaitCompletion();
  }
  return hipSuccess;
}

// ================================================================================================
bool Event::awaitEventCompletion() { return event_->awaitCompletion(); }

// ================================================================================================
bool EventDD::awaitEventCompletion() {
  constexpr bool kWaitCompletion = true;
  const amd::SyncPolicy policy =
      (flags_ == hipEventBlockingSync) ? amd::SyncPolicy::Blocking : amd::SyncPolicy::Auto;
  return g_devices[deviceId()]->devices()[0]->IsHwEventReady(*event_, kWaitCompletion, policy);
}

// ================================================================================================
hipError_t Event::elapsedTime(Event& eStop, float& ms) {
  std::scoped_lock startLock(lock_);

  // Handle same event case
  if (this == &eStop) {
    if (event_ == nullptr || (flags_ & hipEventDisableTiming)) {
      return hipErrorInvalidHandle;
    }
    ms = 0.f;
    return ready() ? hipSuccess : hipErrorNotReady;
  }

  std::scoped_lock stopLock(eStop.lock());

  // Validate events
  if (event_ == nullptr || eStop.event() == nullptr) {
    return hipErrorInvalidHandle;
  }
  if ((flags_ | eStop.flags_) & hipEventDisableTiming) {
    return hipErrorInvalidHandle;
  }
  if (!ready() || !eStop.ready()) {
    return hipErrorNotReady;
  }

  constexpr float kNsToMs = 1.0f / 1000000.0f;

  if (event_ == eStop.event_) {
    // Events are the same, which indicates the stream is empty and likely
    // eventRecord is called on another stream. For such cases insert and measure a marker.
    auto* command = new amd::Marker(*event_->command().queue(), kMarkerDisableFlush);
    command->EnableTiming();
    command->enqueue();
    command->awaitCompletion();
    ms = static_cast<float>(static_cast<int64_t>(command->event().profilingInfo().end_) -
                            time(false)) * kNsToMs;
    command->release();
  } else {
    // Note: with direct dispatch eStop.ready() relies on HW event, but CPU status can be delayed.
    // Hence for now make sure CPU status is updated by calling awaitCompletion();
    awaitEventCompletion();
    eStop.awaitEventCompletion();
    // Stop first: if ROCr needs a newer clock pair for the stop end (normally the later tick), the
    // start end translated next uses it too, unless another thread re-reads the pair in between
    // (rare). This holds for direct-dispatch events (EventDD::time -> roc::Device::getHwEventTime);
    // other events return the times cached when their Timestamp was processed.
    const int64_t stop_ns = eStop.time(false);
    const int64_t start_ns = time(false);
    ms = static_cast<float>(stop_ns - start_ns) * kNsToMs;
  }
  return hipSuccess;
}

// ================================================================================================
int64_t Event::time(bool getStartTs) const {
  assert(event_ != nullptr);
  if (getStartTs) {
    return static_cast<int64_t>(event_->profilingInfo().start_);
  } else {
    return static_cast<int64_t>(event_->profilingInfo().end_);
  }
}

// ================================================================================================
int64_t EventDD::time(bool getStartTs) const {
  assert(event_ != nullptr);
  uint64_t start = 0, end = 0;
  g_devices[deviceId()]->devices()[0]->getHwEventTime(*event_, &start, &end);

  // Select the requested timestamp and fallback to CPU profiling if not available
  const uint64_t timestamp = getStartTs ? start : end;
  if (timestamp == 0) {
    return Event::time(getStartTs);
  }
  return static_cast<int64_t>(timestamp);
}
// ================================================================================================
hipError_t Event::streamWaitCommand(amd::Command*& command, hip::Stream* stream) {
  // Guard event_ against concurrent record/sync. Graph stream-wait nodes call
  // this directly (not via the locked streamWait path); lock_ is recursive.
  std::scoped_lock lock(lock_);
  const amd::Command::EventWaitList eventWaitList =
      (event_ != nullptr) ? amd::Command::EventWaitList{event_} : amd::Command::EventWaitList{};

  command = new amd::Marker(*stream, kMarkerDisableFlush, eventWaitList);
  // Since we only need to have a dependency on an existing event,
  // we may not need to flush any caches.
  command->setCommandEntryScope(amd::Device::kCacheStateIgnore);
  return hipSuccess;
}
// ================================================================================================
hipError_t Event::streamWait(hip::Stream* stream, uint flags) {
  std::scoped_lock lock(lock_);

  // Early return if event is not recorded, same stream, or already ready
  if ((event_ == nullptr) || (event_->command().queue() == stream) || ready()) {
    return hipSuccess;
  }

  if (!event_->notifyCmdQueue()) {
    return hipErrorLaunchOutOfResources;
  }

  amd::Command* command;
  if (const auto status = streamWaitCommand(command, stream); status != hipSuccess) {
    return status;
  }

  command->enqueue();
  command->release();
  return hipSuccess;
}

// ================================================================================================
hipError_t Event::recordCommand(amd::Command*& command, amd::HostQueue* stream, uint32_t ext_flags,
                                bool batch_flush) {
  // Guard event state against concurrent access. Graph event-record nodes call
  // this directly (not via the locked addMarker path); lock_ is recursive.
  std::scoped_lock lock(lock_);
  if (command != nullptr) {
    return hipSuccess;
  }

  const auto flags = (ext_flags == 0) ? flags_ : ext_flags;

  const auto releaseFlags = [&]() {
    if (flags & hipEventDisableSystemFence) {
      return amd::Device::kCacheStateIgnore;
    }
    return amd::Device::kCacheStateInvalid;
  }();

  constexpr bool kSignalRequired = true;
  constexpr bool kFlushCache = false;

  // Check hipEventDisableTiming flag to skip profiling/timing infrastructure
  const bool enable_profiling = !(flags & hipEventDisableTiming);

  auto* marker = new hip::EventMarker(*stream, kFlushCache, kSignalRequired, releaseFlags,
                                      batch_flush, enable_profiling);

  // Only timing-disabled events opt into coalescing: a non-null coalesceEvent()
  // marks the record eligible and carries its identity for the device layer.
  if (flags & hipEventDisableTiming) {
    // Assign monotonic ID on first record to avoid address-reuse collision
    if (coalesce_id_ == 0) {
      coalesce_id_ = GenerateCoalesceId();
    }
    marker->setCoalesceEvent(coalesce_id_);
    marker->setSyncedSinceRecord(WasSyncedSinceLastRecord());
  }

  command = marker;

  return hipSuccess;
}

// ================================================================================================
hipError_t Event::enqueueRecordCommand(hip::Stream* stream, amd::Command* command) {
  // Guard event_ release/replace against concurrent access. Graph event-record
  // nodes call this directly (not via locked addMarker); lock_ is recursive.
  std::scoped_lock lock(lock_);
  command->enqueue();

  amd::Event& new_event = command->event();
  if (event_ == &new_event) {
    return hipSuccess;
  }

  if (event_ != nullptr) {
    event_->release();
  }
  event_ = &new_event;

  return hipSuccess;
}

// ================================================================================================
hipError_t Event::addMarker(hip::Stream* hip_stream, amd::Command* command, bool batch_flush) {
  // Keep the lock always at the beginning of this to avoid a race. SWDEV-277847
  std::scoped_lock lock(lock_);
  if (const auto status = recordCommand(command, hip_stream, 0, batch_flush);
      status != hipSuccess) {
    return status;
  }
  return enqueueRecordCommand(hip_stream, command);
}

// ================================================================================================
bool isValid(hipEvent_t event) {
  if (event == nullptr) {
    return true;
  }

  std::shared_lock lock(eventSetLock);
  return eventSet.find(event) != eventSet.end();
}

// ================================================================================================
hipError_t ihipEventCreateWithFlags(hipEvent_t* event, uint32_t flags) {
  // Define supported event flags
  constexpr uint32_t kSupportedFlags = hipEventDefault | hipEventBlockingSync |
                                       hipEventDisableTiming | hipEventReleaseToDevice |
                                       hipEventReleaseToSystem | hipEventInterprocess |
                                       hipEventDisableSystemFence;
  constexpr uint32_t kReleaseFlags = (hipEventReleaseToDevice | hipEventReleaseToSystem |
                                      hipEventDisableSystemFence);

  // Helper to count set bits for validating multiple release flags
  constexpr auto countBits = [](uint32_t num) {
    uint32_t count = 0;
    while (num) {
      num &= num - 1;
      ++count;
    }
    return count;
  };

  // Validate flags: no unsupported flags, max one release flag,
  // interprocess requires disable timing
  if ((flags & ~kSupportedFlags) || (countBits(flags & kReleaseFlags) > 1) ||
      ((flags & hipEventInterprocess) && !(flags & hipEventDisableTiming))) {
    return hipErrorInvalidValue;
  }

  // Create appropriate event type based on flags
  hip::Event* e = nullptr;
  if (flags & hipEventInterprocess) {
    auto* dev = g_devices[hip::getCurrentDevice()->deviceId()]->devices()[0];
    // Probe whether the device supports IPC signals
    auto* probe = dev->createIpcSignal();
    if (probe != nullptr) {
      delete probe;
      e = new hip::IPCEvent(flags);
    } else {
      e = new hip::IPCEventEmulated(flags);
    }
  } else if (AMD_DIRECT_DISPATCH) {
    e = new hip::EventDD(flags);
  } else {
    e = new hip::Event(flags);
  }
  *event = reinterpret_cast<hipEvent_t>(e);

  // Register event in global set
  std::unique_lock lock(hip::eventSetLock);
  hip::eventSet.insert(*event);

  return hipSuccess;
}

// ================================================================================================
// Create an IPC event of a specific implementation type (ROCr or Emulated).
// Used by hipIpcOpenEventHandle to match the opener to the exporter's type.
hipError_t ihipCreateIpcEventByType(hipEvent_t* event, ihipIpcEventHandleType type) {
  constexpr uint32_t kIpcEventFlags = hipEventDisableTiming | hipEventInterprocess;

  hip::Event* e = nullptr;
  switch (type) {
    case kIpcEventHandleROCr:
      e = new hip::IPCEvent(kIpcEventFlags);
      break;
    case kIpcEventHandleEmulated:
      e = new hip::IPCEventEmulated(kIpcEventFlags);
      break;
    default:
      return hipErrorInvalidValue;
  }

  if (e == nullptr) {
    return hipErrorOutOfMemory;
  }

  *event = reinterpret_cast<hipEvent_t>(e);
  std::unique_lock lock(hip::eventSetLock);
  hip::eventSet.insert(*event);
  return hipSuccess;
}

// ================================================================================================
// Destroy an event created by ihipCreateIpcEventByType (removes from eventSet + deletes).
void ihipDestroyIpcEvent(hipEvent_t event) {
  if (event == nullptr) return;
  std::unique_lock lock(hip::eventSetLock);
  hip::eventSet.erase(event);
  lock.unlock();
  delete reinterpret_cast<hip::Event*>(event);
}

// ================================================================================================
hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned flags) {
  HIP_INIT_API(hipEventCreateWithFlags, event, flags);

  if (event == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipEventCreateWithFlags(event, flags), *event);
}

// ================================================================================================
hipError_t hipEventCreate(hipEvent_t* event) {
  HIP_INIT_API(hipEventCreate, event);

  if (event == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }

  HIP_RETURN(ihipEventCreateWithFlags(event, 0), *event);
}

// ================================================================================================
hipError_t hipEventDestroy(hipEvent_t event) {
  HIP_INIT_API(hipEventDestroy, event);

  if (event == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  std::unique_lock lock(hip::eventSetLock);
  if (hip::eventSet.erase(event) == 0) {
    HIP_RETURN(hipErrorContextIsDestroyed);
  }

  auto* e = reinterpret_cast<hip::Event*>(event);
  // Handle capture stream cleanup (stream might be destroyed first)
  hipStream_t stream = e->GetCaptureStream();
  if (hip::isValid(stream) && stream != nullptr && stream != hipStreamLegacy) {
    reinterpret_cast<hip::Stream*>(stream)->EraseCaptureEvent(event);
  }

  delete e;
  HIP_RETURN(hipSuccess);
}

// ================================================================================================
hipError_t hipEventElapsedTime(float* ms, hipEvent_t start, hipEvent_t stop) {
  HIP_INIT_API(hipEventElapsedTime, ms, start, stop);

  // Validate parameters
  if (ms == nullptr) {
    HIP_RETURN(hipErrorInvalidValue);
  }
  if (start == nullptr || stop == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  auto* const eStart = reinterpret_cast<hip::Event*>(start);
  auto* const eStop = reinterpret_cast<hip::Event*>(stop);

  if (eStart->deviceId() != eStop->deviceId()) {
    HIP_RETURN(hipErrorInvalidResourceHandle);
  }

  HIP_RETURN(eStart->elapsedTime(*eStop, *ms), "Elapsed Time = ", *ms);
}

// ================================================================================================
hipError_t hipEventRecord_common(hipEvent_t event, hipStream_t stream, uint32_t flags) {
  // Validate flags and event
  if (flags != hipEventRecordDefault && flags != hipEventRecordExternal) {
    return hipErrorInvalidValue;
  }
  if (event == nullptr) {
    return hipErrorInvalidHandle;
  }

  getStreamPerThread(stream);
  CHECK_STREAM_DETACHED(stream);
  auto* const e = reinterpret_cast<hip::Event*>(event);
  auto* const hip_stream = hip::getStream(stream);
  if (hip_stream == nullptr) {
    return hipErrorInvalidValue;
  }

  // Reject before touching the event's capture association (ROCM-37085, ROCM-37086).
  if (stream != nullptr && stream != hipStreamLegacy) {
    const auto status = hip_stream->GetCaptureStatus();
    if (status == hipStreamCaptureStatusInvalidated) {
      return hipErrorStreamCaptureInvalidated;
    }
    // As in CUDA, an external record may use another device's event, and the capture stays valid.
    if (status == hipStreamCaptureStatusActive && flags == hipEventRecordDefault &&
        e->deviceId() != hip_stream->DeviceId()) {
      return hipErrorInvalidResourceHandle;
    }
  }

  // Clean up previous capture stream association
  hipStream_t lastCaptureStream = e->GetCaptureStream();
  if (hip::isValid(lastCaptureStream) && lastCaptureStream != nullptr &&
      lastCaptureStream != hipStreamLegacy) {
    reinterpret_cast<hip::Stream*>(lastCaptureStream)->EraseCaptureEvent(event);
  }
  e->SetCaptureStream(stream);

  // Handle stream capture mode
  if (stream != nullptr && stream != hipStreamLegacy &&
      hip_stream->GetCaptureStatus() == hipStreamCaptureStatusActive) {
    ClPrint(amd::LOG_INFO, amd::LOG_CODE,
            "[hipGraph] Current capture node EventRecord on stream : %p, Event %p", stream, event);
    hip_stream->SetCaptureEvent(event);
    const auto& lastCapturedNodes = hip_stream->GetLastCapturedNodes();
    e->SetNodesPrevToRecorded(lastCapturedNodes);

    if (flags == hipEventRecordExternal) {
      auto* const node = new hip::GraphEventRecordNode(event);
      const auto status = hip::ihipGraphAddNode(node, hip_stream->GetCaptureGraph(),
                                                lastCapturedNodes.data(),
                                                lastCapturedNodes.size(), false);
      if (status != hipSuccess) {
        ClPrint(amd::LOG_ERROR, amd::LOG_CODE, "hipEventRecord add external event node failed");
        return status;
      }
      hip_stream->SetLastCapturedNode(node);
    }
    return hipSuccess;
  }

  // Normal event recording
  if (e->deviceId() != hip_stream->DeviceId()) {
    return hipErrorInvalidResourceHandle;
  }
  return e->addMarker(hip_stream, nullptr, !hip::Event::kBatchFlush);
}

// ================================================================================================
hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  HIP_INIT_API(hipEventRecord, event, stream);
  HIP_RETURN(hipEventRecord_common(event, stream, hipEventRecordDefault));
}

// ================================================================================================
hipError_t hipEventRecord_spt(hipEvent_t event, hipStream_t stream) {
  HIP_INIT_API(hipEventRecord, event, stream);
  PER_THREAD_DEFAULT_STREAM(stream);
  HIP_RETURN(hipEventRecord_common(event, stream, hipEventRecordDefault));
}

// ================================================================================================
hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream, uint32_t flags) {
  HIP_INIT_API(hipEventRecordWithFlags, event, stream, flags);
  HIP_RETURN(hipEventRecord_common(event, stream, flags));
}

// ================================================================================================
static hipError_t checkEventCaptureRestrictions(hipEvent_t event) {
  auto* e = reinterpret_cast<hip::Event*>(event);
  auto hip_stream = e->GetCaptureStream();
  if (hip_stream == nullptr || hip_stream == hipStreamLegacy) {
    return hipSuccess;
  }
  // Case 1: Event was recorded during an active stream capture and is part of an active capture.
  // The whole sequence is invalidated, not just the stream the query names.
  // The recording stream may already be destroyed.
  auto* s = reinterpret_cast<hip::Stream*>(hip_stream);
  if (hip::isValid(hip_stream) && s->GetCaptureStatus() == hipStreamCaptureStatusActive &&
      s->IsEventCaptured(event)) {
    s->InvalidateCapture();
    return hipErrorCapturedEvent;
  }
  // Case 2: The event was recorded on a stream that is neither actively capturing nor part of an
  // active capture session (proceed to next checks).

  // Allow everything in RELAXED mode
  if (hip::tls.stream_capture_mode_ == hipStreamCaptureModeRelaxed) {
    return hipSuccess;
  }

  // Block in GLOBAL mode if any global captures are ongoing
  if (hip::tls.stream_capture_mode_ == hipStreamCaptureModeGlobal) {
    amd::ScopedLock lock(g_captureStreamsLock);
    if (!g_captureStreams.empty()) {
      for (auto stream : g_captureStreams) {
        stream->InvalidateCapture();
      }
      return hipErrorStreamCaptureUnsupported;
    }
  }

  // Block if calling thread itself is capturing (both GLOBAL and THREAD_LOCAL)
  if (!hip::tls.capture_streams_.empty()) {
    for (auto stream : hip::tls.capture_streams_) {
      stream->InvalidateCapture();
    }
    return hipErrorStreamCaptureUnsupported;
  }

  return hipSuccess;
}

// ================================================================================================
hipError_t hipEventSynchronize(hipEvent_t event) {
  HIP_INIT_API(hipEventSynchronize, event);

  if (event == nullptr) {
    HIP_RETURN(hipErrorInvalidHandle);
  }

  // Check capture mode restrictions
  hipError_t captureStatus = checkEventCaptureRestrictions(event);
  if (captureStatus != hipSuccess) {
    HIP_RETURN(captureStatus);
  }

  auto* e = reinterpret_cast<hip::Event*>(event);
  const auto status = e->synchronize();
  // Mark event as synced to prevent coalescing until next record
  if (status == hipSuccess) {
    e->MarkSynced();
  }
  // Release freed memory for all memory pools on the device
  g_devices[e->deviceId()]->ReleaseFreedMemory();
  HIP_RETURN(status);
}

// ================================================================================================
hipError_t ihipEventQuery(hipEvent_t event) {
  if (event == nullptr) {
    return hipErrorInvalidHandle;
  }

  // Check capture mode restrictions
  hipError_t captureStatus = checkEventCaptureRestrictions(event);
  if (captureStatus != hipSuccess) {
    return captureStatus;
  }

  auto* e = reinterpret_cast<hip::Event*>(event);
  return e->query();
}

// ================================================================================================
hipError_t hipEventQuery(hipEvent_t event) {
  HIP_INIT_API(hipEventQuery, event);
  HIP_RETURN(ihipEventQuery(event));
}
}  // namespace hip
