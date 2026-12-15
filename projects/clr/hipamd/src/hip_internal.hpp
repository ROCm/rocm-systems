/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#ifndef HIP_SRC_HIP_INTERNAL_H
#define HIP_SRC_HIP_INTERNAL_H

#include "vdi_common.hpp"
#include "hip_prof_api.h"
#include "hip_error_internal.hpp"
#include "trace_helper.h"
#include "rocclr/utils/debug.hpp"
#include "hip_graph_capture.hpp"

#include <atomic>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <thread>
#include <stack>
#include <mutex>
#include <iterator>
#include <algorithm>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#define KNRM "\x1B[0m"
#define KRED "\x1B[31m"
#define KGRN "\x1B[32m"
#define KYEL "\x1B[33m"
#define KBLU "\x1B[34m"
#define KMAG "\x1B[35m"
#define KCYN "\x1B[36m"
#define KWHT "\x1B[37m"

namespace amd::device {
class Signal;
}

template <typename T> T ReturnPtrValue(T* ptr) { return (ptr != nullptr) ? *ptr : nullptr; }

typedef struct hipArray {
    void* data;                        //!< Raw device pointer to array storage
    struct hipChannelFormatDesc desc;  //!< Channel format descriptor (bit depths and format)
    unsigned int type;                 //!< Array type (e.g. 1D, 2D, 3D)
    unsigned int width;                //!< Width of the array in elements
    unsigned int height;               //!< Height of the array in elements (1 for 1D)
    unsigned int depth;                //!< Depth of the array in elements (1 for 1D/2D)
    enum hipArray_Format Format;       //!< Element format (e.g. float, half, int)
    unsigned int NumChannels;          //!< Number of channels per element (1–4)
    bool isDrv;                        //!< True if allocated via the driver API
    unsigned int textureType;          //!< Texture type (1D, 2D, 3D, cubemap, etc.)
    unsigned int flags;                //!< Creation flags (e.g. hipArraySurfaceLoadStore)
} hipArray;

namespace hip{
extern std::once_flag g_ihipInitialized;

  struct ResourceMeta {
    uint32_t familyId;
    uint32_t startCU;
  };
enum MemcpyType {
  hipHostToHost,      //!< Memcpy from host to host
  hipWriteBuffer,     //!< Memcpy from host to device
  hipReadBuffer,      //!< Memcpy from device to host
  hipCopyBuffer,      //!< Memcpy within same device or pinned host buffer <-> device
  hipCopyBufferSDMA,  //!< Memcpy within same device, user forced to SDMA
  hipCopyBufferP2P,   //!< Memcpy from device A to device B
};

class Graph;
class GraphNode;
class GraphExecBase;
class GraphExecSegmented;
class UserObject;
class Stream;

#define IHIP_IPC_EVENT_HANDLE_SIZE 32

enum ihipIpcEventHandleType : uint32_t {
    kIpcEventHandleEmulated = 0,
    kIpcEventHandleROCr     = 1,
};

typedef struct ihipIpcEventHandle_st {
    ihipIpcEventHandleType type;
    int32_t creator_pid;
    union {
        char shmem_name[IHIP_IPC_EVENT_HANDLE_SIZE];
        char ipc_signal_handle[IHIP_IPC_EVENT_HANDLE_SIZE];
    };
} ihipIpcEventHandle_t;

static_assert(sizeof(ihipIpcEventHandle_t) <= sizeof(hipIpcEventHandle_t),
              "ihipIpcEventHandle_t exceeds hipIpcEventHandle_t storage");

} // namespace hip

#if defined(__GNUC__) || defined(__clang__)
#define HIP_PUBLIC_API extern "C" __attribute__((visibility("default")))
#define HIP_INTERNAL_EXPORTED_API extern "C" __attribute__((visibility("default")))
#else
// MSVC could have use __declspec(dllexport), but we'll see a redeclaration
// warning. Let's just rely on the .def file under MSVC.
#define HIP_PUBLIC_API extern "C"
#define HIP_INTERNAL_EXPORTED_API extern "C"
#endif

HIP_PUBLIC_API void __hipOnError(const void *err_info);

// Helper: set up TLS device pointer on first use.
#define HIP_INIT_TLS_DEVICE()                                                                      \
  if (hip::tls.device_ == nullptr && !hip::g_devices.empty()) {                                    \
    hip::tls.device_ = hip::g_devices[0];                                                          \
    amd::Os::setPreferredNumaNode(hip::g_devices[0]->devices()[0]->getPreferredNumaNode());        \
  }

#define HIP_INIT(noReturn)                                                                         \
  {                                                                                                \
    bool status = true;                                                                            \
    std::call_once(hip::g_ihipInitialized, hip::init, &status);                                    \
    if (!status && !noReturn) {                                                                    \
      HIP_RETURN(hipErrorInvalidDevice);                                                           \
    }                                                                                              \
    HIP_INIT_TLS_DEVICE()                                                                          \
  }

#define HIP_INIT_VOID()                                                                            \
  {                                                                                                \
    bool status = true;                                                                            \
    std::call_once(hip::g_ihipInitialized, hip::init, &status);                                    \
    HIP_INIT_TLS_DEVICE()                                                                          \
  }


#define HIP_API_PRINT(...)                                          \
  uint64_t startTimeUs = 0;                                         \
  HIPPrintDuration(amd::LOG_INFO, amd::LOG_API, &startTimeUs,       \
                  "%s %s ( %s ) %s", KGRN,                          \
                  __func__, ToString( __VA_ARGS__ ).c_str(), KNRM);

#define HIP_ERROR_PRINT(err, ...)                                                  \
  ClPrint(amd::LOG_INFO, amd::LOG_API, "%s: Returned %s : %s",                     \
          __func__, hip::ihipGetErrorName(err), ToString( __VA_ARGS__ ).c_str());

#define HIP_INIT_API_INTERNAL(noReturn, cid, ...)                                                  \
  HIP_INIT(noReturn)                                                                               \
  HIP_API_PRINT(__VA_ARGS__)                                                                       \
  HIP_CB_SPAWNER_OBJECT(cid);

// This macro should be called at the beginning of every HIP API.
#define HIP_INIT_API(cid, ...)                                                                     \
  if (amd::Device::IsGPUInError()) {                                                               \
    HIP_RETURN(ConvertCLErrorIntoHIPError(amd::Device::GetGPUError()));                            \
  }                                                                                                \
  HIP_INIT_API_INTERNAL(0, cid, __VA_ARGS__)                                                       \
  if (hip::g_devices.empty()) {                                                                    \
    HIP_RETURN(hipErrorNoDevice);                                                                  \
  }                                                                                                \

#define HIP_INIT_API_NO_RETURN(cid, ...)                                                           \
  HIP_INIT_API_INTERNAL(1, cid, __VA_ARGS__)

// Version without logging for internal __hip* functions (high frequency, low value logs)
#define HIP_INIT_API_NOLOG(cid)                                                                    \
  if (amd::Device::IsGPUInError()) {                                                              \
    HIP_RETURN_NOLOG(ConvertCLErrorIntoHIPError(amd::Device::GetGPUError()));                      \
  }                                                                                                \
  HIP_INIT(0)                                                                                      \
  HIP_CB_SPAWNER_OBJECT(cid);                                                                      \
  if (hip::g_devices.empty()) {                                                                    \
    HIP_RETURN_NOLOG(hipErrorNoDevice);                                                            \
  }

// Helper: update thread-local error state from a return code.
// Overrides with GPU error if the device is in an error state.
#define HIP_UPDATE_ERROR_STATE(ret)                                                                \
  hip::tls.last_command_error_ = ret;                                                              \
  if (amd::Device::IsGPUInError()) {                                                               \
    hipError_t hip_error = ConvertCLErrorIntoHIPError(amd::Device::GetGPUError());                 \
    hip::tls.last_error_ = hip_error;                                                              \
    hip::tls.last_command_error_ = hip_error;                                                      \
  } else if (hip::tls.last_command_error_ != hipSuccess &&                                         \
             hip::tls.last_command_error_ != hipErrorNotReady) {                                   \
    hip::tls.last_error_ = hip::tls.last_command_error_;                                           \
  }                                                                                                \
  if (hip::tls.last_command_error_ != hipSuccess &&                                                \
      hip::tls.last_command_error_ != hipErrorNotReady) {                                          \
    /*                                                                                             \
     * The "version" is bumped when more fields are added to the structure.                        \
     * Newer versions must keep backward compatibility with the previous ones,                     \
     * by only tacking new fields at the end of the structure, so that older                       \
     * clients can still extract the parameters they know.                                         \
     */                                                                                            \
    struct {                                                                                       \
      uint32_t version;                                                                            \
      uint32_t err_no;                                                                             \
      const char *err_name;                                                                        \
      const char *err_string;                                                                      \
    } err_info = {                                                                                 \
      1,                                                                                           \
      hip::tls.last_command_error_,                                                                \
      hip::ihipGetErrorName(hip::tls.last_command_error_),                                         \
      hip::ihipGetErrorString(hip::tls.last_command_error_)                                        \
    };                                                                                             \
    /* The debugger may place a breakpoint at __hipOnError to catch failed API calls. */           \
    __hipOnError((void *) &err_info);                                                              \
  }

#define HIP_RETURN_DURATION(ret, ...)                                                              \
  HIP_UPDATE_ERROR_STATE(ret)                                                                      \
  HIPPrintDuration(amd::LOG_INFO, amd::LOG_API, &startTimeUs, "%s: Returned %s : %s", __func__,    \
                   hip::ihipGetErrorName(hip::tls.last_command_error_),                            \
                   ToString(__VA_ARGS__).c_str());                                                 \
  return hip::tls.last_command_error_;

#define HIP_RETURN(ret, ...)                                                                       \
  HIP_UPDATE_ERROR_STATE(ret)                                                                      \
  HIP_ERROR_PRINT(hip::tls.last_command_error_, __VA_ARGS__)                                       \
  return hip::tls.last_command_error_;

// Version without logging for internal __hip* functions
#define HIP_RETURN_NOLOG(ret)                                                                      \
  HIP_UPDATE_ERROR_STATE(ret)                                                                      \
  return hip::tls.last_command_error_;

#define HIP_RETURN_ONFAIL(func)          \
  do {                                   \
    hipError_t herror = (func);          \
    if (herror != hipSuccess) {          \
      HIP_RETURN(herror);                \
    }                                    \
  } while (0);

// Cannot be use in place of HIP_RETURN.
// Refrain from using for external HIP APIs
#define IHIP_RETURN_ONFAIL(func)         \
  do {                                   \
    hipError_t herror = (func);          \
    if (herror != hipSuccess) {          \
      return herror;                     \
    }                                    \
  } while (0);

// During stream capture some actions, such as a call to hipMalloc, may be unsafe and prohibited
// during capture. It is allowed only in relaxed mode.
#define CHECK_STREAM_CAPTURE_SUPPORTED()                                                           \
  if (hip::tls.stream_capture_mode_ == hipStreamCaptureModeThreadLocal ||                          \
      hip::tls.stream_capture_mode_ == hipStreamCaptureModeGlobal) {                               \
    if (!hip::tls.capture_streams_.empty()) {                                                      \
      for (auto stream : hip::tls.capture_streams_) {                                              \
        stream->InvalidateCapture();                                                               \
      }                                                                                            \
      HIP_RETURN(hipErrorStreamCaptureUnsupported);                                                \
    }                                                                                              \
  }                                                                                                \
  if (hip::tls.stream_capture_mode_ == hipStreamCaptureModeGlobal &&                               \
      !g_captureStreams.empty()) {                                                                 \
    for (auto stream : g_captureStreams) {                                                         \
      stream->InvalidateCapture();                                                                 \
    }                                                                                              \
    HIP_RETURN(hipErrorStreamCaptureUnsupported);                                                  \
  }

// Helper: invalidate all capturing streams on the current device and return an error.
// Invalidation is device-scoped, not thread-scoped or mode-scoped. A sync API invalidates
// all captures on the same device, regardless of which thread they belong to or what
// capture mode they use.
#define INVALIDATE_DEVICE_CAPTURING_AND_RETURN(err)                                                \
  {                                                                                                \
    int _devId = hip::ihipGetDevice();                                                             \
    bool _found = false;                                                                           \
    {                                                                                              \
      amd::ScopedLock lock(g_streamSetLock);                                                      \
      for (auto* _s : g_allCapturingStreams) {                                                    \
        if (_s->DeviceId() == _devId) {                                                           \
          _s->InvalidateCapture();                                                                 \
          _found = true;                                                                           \
        }                                                                                          \
      }                                                                                            \
    }                                                                                              \
    if (_found) return err;                                                                        \
  }

// Device sync is not supported during capture.
#define CHECK_SUPPORTED_DURING_CAPTURE()                                                           \
  INVALIDATE_DEVICE_CAPTURING_AND_RETURN(hipErrorStreamCaptureUnsupported)

// Legacy-stream sync APIs (hipMemset, hipMemcpy, etc.) invalidate captures on
// blocking streams or Global-mode captures. NonBlocking origins with ThreadLocal
// or Relaxed capture are exempt only if none of their participants are blocking,
// since a blocking participant retains its implicit legacy-stream dependency.
#define CHECK_STREAM_CAPTURING()                                                                   \
  {                                                                                                \
    int _devId = hip::ihipGetDevice();                                                             \
    bool _invalidated = false;                                                                     \
    {                                                                                              \
      amd::ScopedLock lock(g_streamSetLock);                                                       \
      for (auto* _s : g_allCapturingStreams) {                                                    \
        if (_s->DeviceId() != _devId) {                                                           \
          continue;                                                                                \
        }                                                                                          \
        if ((_s->Flags() & hipStreamNonBlocking) &&                                                \
            _s->GetCaptureMode() != hipStreamCaptureModeGlobal &&                                 \
            !_s->HasBlockingParticipant()) {                                                      \
          continue;                                                                                \
        }                                                                                          \
        _s->InvalidateCapture();                                                                   \
        _invalidated = true;                                                                       \
      }                                                                                            \
    }                                                                                              \
    if (_invalidated) return hipErrorStreamCaptureImplicit;                                        \
  }

#define STREAM_CAPTURE(name, stream, ...)                                                          \
  hip::getStreamPerThread(stream);                                                                 \
  if (!g_allCapturingStreams.empty()) {                                                            \
    if (!hip::isValid(stream)) {                                                                   \
      return hipErrorInvalidValue;                                                                 \
    }                                                                                              \
    if (stream != nullptr && stream != hipStreamLegacy) {                                          \
      auto captureStatus = reinterpret_cast<hip::Stream*>(stream)->GetCaptureStatus();             \
      if (captureStatus == hipStreamCaptureStatusActive) {                                         \
        return hip::capture##name(stream, ##__VA_ARGS__);                                          \
      } else if (captureStatus == hipStreamCaptureStatusInvalidated) {                             \
        return hipErrorStreamCaptureInvalidated;                                                   \
      }                                                                                            \
    }                                                                                              \
  }

#define PER_THREAD_DEFAULT_STREAM(stream)                                                         \
  if (stream == nullptr || stream == hipStreamLegacy) {                                           \
    stream = getPerThreadDefaultStream();                                                         \
  }

// Detach guard. If the owning hipExecutionCtx_t has been destroyed, the
// stream is flagged detached_; work-submit / sync / capture / graph-launch
// APIs must early-return hipErrorStreamDetached. Default / legacy /
// per-thread streams are never owned by an ExecutionCtx and therefore
// never detach.
//
// Use CHECK_STREAM_DETACHED_API at top-level API entry points (those that ran
// HIP_INIT_API) so the return goes through HIP_RETURN and updates the
// per-thread last-error state / API-return trace; use CHECK_STREAM_DETACHED in
// internal helpers whose caller already wraps the result in HIP_RETURN.
#define CHECK_STREAM_DETACHED(stream)                                                              \
  if ((stream) != nullptr && (stream) != hipStreamLegacy && (stream) != hipStreamPerThread &&      \
      reinterpret_cast<hip::Stream*>(stream)->IsDetached()) {                                      \
    return hipErrorStreamDetached;                                                                 \
  }

#define CHECK_STREAM_DETACHED_API(stream)                                                          \
  if ((stream) != nullptr && (stream) != hipStreamLegacy && (stream) != hipStreamPerThread &&      \
      reinterpret_cast<hip::Stream*>(stream)->IsDetached()) {                                      \
    HIP_RETURN(hipErrorStreamDetached);                                                            \
  }

/// Stores the kernel launch configuration set by hipConfigureCall /
/// __hipPushCallConfiguration and consumed by hipLaunchByPtr.
/// Instances are managed on a per-thread stack (TlsAggregator::exec_stack_).
struct ihipExec_t {
  dim3 gridDim_;                   //!< Grid dimensions (number of blocks)
  dim3 blockDim_;                  //!< Block dimensions (threads per block)
  size_t sharedMem_;               //!< Dynamic shared memory size in bytes
  hipStream_t hStream_;            //!< Stream on which the kernel will be launched
  std::vector<char> arguments_;    //!< Raw kernel arguments accumulated via hipSetupArgument
};

namespace hip {
  /// Manages a per-thread default stream for each device.
  /// Each thread lazily creates one stream per device on first use via get().
  /// Owned by TlsAggregator::stream_per_thread_obj_ (thread-local).
  class StreamPerThread {
  public:
    StreamPerThread();
    ~StreamPerThread();

    StreamPerThread(const StreamPerThread&) = delete;
    StreamPerThread& operator=(const StreamPerThread&) = delete;

    /// Returns (or lazily creates) the per-thread default stream for the current device.
    hipStream_t Get();

    /// Clears the per-thread stream for the current device (used by hipDeviceReset).
    void Clear();

  private:
    std::vector<hipStream_t> streams_;  //!< One stream handle per device (indexed by device ID)
  };

  class Device;
  class MemoryPool;
  class Event;
  class ExecutionCtx;
  class Stream : public amd::HostQueue {
  public:
    enum Priority : int { High = -1, Normal = 0, Low = 1 };

    Stream(Device* dev, Priority p = Priority::Normal, unsigned int f = 0, bool null_stream = false,
           const std::vector<uint32_t>& cuMask = {});

    // --- Core stream operations ---

    /// Creates the hip stream object, including AMD host queue
    bool Create();
    /// Get device ID associated with the current stream
    int DeviceId() const;
    /// Get HIP device associated with the stream
    Device* GetDevice() const { return device_; }
    /// Get device ID associated with a stream
    static int DeviceId(const hipStream_t hStream);
    /// Returns true if this is the null (default legacy) stream
    bool Null() const { return null_; }
    /// Returns the creation flags for the current stream
    unsigned int Flags() const { return flags_; }
    /// Returns the priority for the current stream
    Priority GetPriority() const { return priority_; }
    /// Returns the CU mask for the current stream
    const std::vector<uint32_t>& GetCUMask() const { return cuMask_; }
    /// Fetch the stream Id
    uint64_t GetStreamId() const { return stream_id_; }

    void SetAsyncError(hipError_t err) {
      hipError_t expected = hipSuccess;
      async_error_.compare_exchange_strong(expected, err,
          std::memory_order_release, std::memory_order_relaxed);
    }
    hipError_t GetAndClearAsyncError() {
      // Fast path: no error, skip the locked RMW.
      if (async_error_.load(std::memory_order_acquire) == hipSuccess) {
        return hipSuccess;
      }
      return async_error_.exchange(hipSuccess, std::memory_order_acq_rel);
    }

    static void Destroy(hip::Stream* stream, bool forceDestroy = false);
    /// Unregisters the stream from the device stream set and the device's
    /// active-queue list, which invalidates its handle (hip::isValid and
    /// null-stream synchronization stop seeing it), but does not release the
    /// creation reference. Memory-pool and capture-tracking cleanup is done by
    /// the caller (hipStreamDestroy). The caller keeps ownership and must still
    /// release the stream once it is safe to do so.
    static void Unregister(hip::Stream* stream);
    virtual bool terminate();

    /// Defers destruction until the stream's queued work has finished, so that
    /// hipStreamDestroy can return immediately (matching CUDA, which releases
    /// the stream once its work completes). The stream is unregistered and its
    /// handle invalidated synchronously; its creation reference is then handed
    /// to a pending-destroy reaper. The stream object itself is only released
    /// once the queued work has drained, from a thread outside the stream's own
    /// completion callback (see Device::DrainDeferredStreamDestroys).
    void DestroyDeferred();

    // --- Stream capture ---

    /// Check whether any blocking stream running
    static bool StreamCaptureBlocking();
    /// Check Stream Capture status to make sure it is done
    static bool StreamCaptureOngoing(hipStream_t hStream);
    /// Returns capture status of the current stream
    hipStreamCaptureStatus GetCaptureStatus() const {
      return captureStatus_.load(std::memory_order_acquire);
    }
    /// Returns capture mode of the current stream
    hipStreamCaptureMode GetCaptureMode() const { return captureMode_; }
    /// Returns if stream is origin stream
    bool IsOriginStream() const { return originStream_; }
    /// Returns the graph being recorded by the capture this stream takes part in, or null when
    /// it is not capturing. The graph lives on the origin.
    hip::Graph* GetCaptureGraph() const {
      return captureOwner_ != nullptr ? captureOwner_->captureGraph_.get() : nullptr;
    }
    /// Returns last captured graph node
    const std::vector<hip::GraphNode*>& GetLastCapturedNodes() const { return lastCapturedNodes_; }
    /// Set last captured graph node; copies stream priority onto kernel nodes.
    void SetLastCapturedNode(hip::GraphNode* graphNode);
    /// Returns dependencies removed during capture
    const std::vector<hip::GraphNode*>& GetRemovedDependencies() const {
      return removedDependencies_;
    }
    /// Append captured node via the wait event cross stream
    hipError_t AddCrossCapturedNode(const std::vector<hip::GraphNode*>& graphNodes,
                                    bool replace = false);
    /// Begin a capture with this stream as its origin, and its only member until others join.
    /// The origin owns the graph for the life of the capture.
    void StartCapture(std::unique_ptr<hip::Graph> graph, hipStreamCaptureMode mode);
    /// Enroll this stream in the capture that `member` takes part in. Membership is tracked on
    /// the capture's origin, so this publishes into the origin's set, not into `member`'s.
    void JoinCapture(hip::Stream* member);
    /// Returns true if any participant in this capture is a blocking stream.
    bool HasBlockingParticipant() const {
      std::scoped_lock lock(lock_);
      for (auto* participant : captureStreams_) {
        if ((participant->Flags() & hipStreamNonBlocking) == 0) {
          return true;
        }
      }
      return false;
    }
    /// Reset capture parameters, optionally keeping an invalidated status observable.
    /// The single entry point for capture teardown, on the origin and on participants alike,
    /// and the only place the captured graph is disposed of.
    ///
    /// Returns the graph, which the caller then owns, when the origin ends a capture that is
    /// still valid. Returns null for a participant, whose departure leaves the capture running,
    /// and for an invalidated capture, whose graph is destroyed here instead.
    [[nodiscard]] hip::Graph* EndCapture(bool preserveInvalidated = false);
    /// Set capture status
    void SetCaptureStatus(hipStreamCaptureStatus captureStatus) {
      captureStatus_.store(captureStatus, std::memory_order_release);
    }
    /// Get capture ID
    uint64_t GetCaptureID() const { return captureID_; }
    /// Associate an event with the current capture
    void SetCaptureEvent(hipEvent_t e) {
      std::scoped_lock lock(lock_);
      captureEvents_.emplace(e);
    }
    /// Returns true if the event is part of this capture
    bool IsEventCaptured(hipEvent_t e) const {
      std::scoped_lock lock(lock_);
      return captureEvents_.count(e) != 0;
    }
    /// Remove an event from the current capture
    void EraseCaptureEvent(hipEvent_t e) {
      std::scoped_lock lock(lock_);
      captureEvents_.erase(e);
    }
    /// Mark the whole capture that this stream belongs to as invalidated: the origin and
    /// every stream enrolled in it. Callable from the origin or from any participant, and a
    /// no-op on a stream that is not taking part in a capture.
    void InvalidateCapture();

    // --- Execution context (green context) lifecycle ---
    /// Marks the stream as detached: its owning ExecutionCtx has been
    /// destroyed. Behavior:
    ///   - Subsequent work-submit / sync APIs on this stream must return
    ///     hipErrorStreamDetached (enforced by CHECK_STREAM_DETACHED).
    ///   - If a stream capture is active or already invalidated on this stream,
    ///     Detach() performs the invalidated EndCapture cleanup that API calls
    ///     can no longer reach.
    ///   - hipStreamDestroy continues to succeed on a detached stream.
    void Detach();
    /// Returns true once Detach() has been called.
    bool IsDetached() const {
      return detached_.load(std::memory_order_acquire);
    }

    // --- Null-stream blocking tracker ---

    /// True if this stream already waits on null-stream HW signal \p signal.
    [[nodiscard]] bool IsBlockedOn(void* signal) const;

    /// Records the null-stream signal this stream waits on. Call after the wait is enqueued.
    void SetBlockedOn(void* signal);

  private:
    ~Stream();

    /// Callback invoked on the command queue thread when the deferred-destroy
    /// marker completes. The stream was already parked on the device's
    /// pending-destroy reaper before the marker was armed, so this only records
    /// that the work drained; the stream is never destroyed on this thread.
    static void CL_CALLBACK DeferredDestroyCallback(cl_event event, int32_t command_exec_status,
                                                    void* user_data);

    //! Null-stream signal this stream waits on; retained so HwQueueTracker won't re-arm it.
    std::atomic<void*> blocked_on_signal_{nullptr};

    /// Generate ID for stream capture unique over the lifetime of the process
    static uint64_t GenerateCaptureID() {
      static std::atomic<uint64_t> uid(0);
      return ++uid;
    }

    /// Return this stream's capture fields to defaults. Requires lock_ to be held, since
    /// EndCapture applies it to a participant while holding the origin's lock too.
    void ResetCaptureStateLocked(bool preserveInvalidated);

    mutable std::recursive_mutex lock_;      //!< Guards captureEvents_ and captureStreams_
    Device* device_;                         //!< Device that owns this stream
    Priority priority_;                      //!< Scheduling priority (High / Normal / Low)
    unsigned int flags_;                     //!< Creation flags (e.g. hipStreamNonBlocking)
    bool null_;                              //!< True for the null (default legacy) stream
    const std::vector<uint32_t> cuMask_;     //!< CU mask restricting which CUs may be used
    uint64_t stream_id_;                     //!< Process-unique monotonic stream identifier

    // Per-stream async error from fire-and-forget commands; cleared on read.
    std::atomic<hipError_t> async_error_{hipSuccess};

    // ----- Stream capture state -----
    //!< Current capture status. Atomic because every capture API reads it without taking lock_.
    std::atomic<hipStreamCaptureStatus> captureStatus_{hipStreamCaptureStatusNone};
    /// Graph being constructed by the capture this stream started, and set on no other
    /// stream. EndCapture hands it to the caller, or destroys it if the capture was
    /// invalidated.
    std::unique_ptr<hip::Graph> captureGraph_;
    hipStreamCaptureMode captureMode_{hipStreamCaptureModeGlobal}; //!< API restriction mode
    bool originStream_ = false;                           //!< True if this stream started capture
    hip::Stream* captureOwner_ = nullptr;                 //!< Origin owning this capture; the
                                                          //!< origin points at itself
    std::vector<hip::GraphNode*> lastCapturedNodes_;      //!< Last graph node(s) captured
    std::vector<hip::GraphNode*> removedDependencies_;    //!< Deps removed via UpdateCaptureDeps
    std::unordered_set<hip::Stream*> captureStreams_;     //!< Streams enrolled in this capture,
                                                          //!< excluding the origin. Origin only.
    std::unordered_set<hipEvent_t> captureEvents_;        //!< Events tied to this capture
    uint64_t captureID_ = 0;                              //!< Unique ID for this capture sequence
    uint64_t captureSeq_ = 0;                             //!< Nodes captured on this stream so far

    // ----- Execution context (green context) state -----
    std::atomic<bool> detached_{false};  //!< True once the owning ExecutionCtx has been destroyed

    static CommandQueue::Priority convertToQueuePriority(Priority p) {
      return p == Priority::High  ? amd::CommandQueue::Priority::High
             : p == Priority::Low ? amd::CommandQueue::Priority::Low
                                  : amd::CommandQueue::Priority::Normal;
    }
    /// Generates unique stream Id for the lifetime of the process
    static uint64_t GenerateStreamId() {
      static std::atomic<uint64_t> uniqueId{0};
      return ++uniqueId;
    }
  };

  /// Thread-safe registry for tracking objects of type T (e.g. graphics resources).
  template <typename T>
  class ObjectRegistry {
  public:
    /// Adds the object to the set. Returns true if newly inserted.
    bool add(T object) {
      if (object == nullptr) return false;
      std::scoped_lock lock(mtx_);
      return objects_.insert(object).second;
    }
    /// Removes the object from the set. Returns true if it was present.
    bool remove(T object) {
      std::scoped_lock lock(mtx_);
      return objects_.erase(object) > 0;
    }
    /// Returns true if the set contains the object.
    bool isValid(T object) const {
      if (object == nullptr) return false;
      std::scoped_lock lock(mtx_);
      return objects_.count(object) != 0;
    }
    /// Removes all tracked objects.
    void clear() {
      std::scoped_lock lock(mtx_);
      objects_.clear();
    }

  private:
    mutable std::mutex mtx_;              //!< Guards all access to objects_
    std::unordered_set<T> objects_;       //!< Tracked object set
  };

  /// HIP Device class
  class Device : public amd::ReferenceCountedObject {
   public:
    Device(amd::Context* ctx, int devId)
        : context_(ctx),
          deviceId_(devId),
          flags_(hipDeviceScheduleSpin) {
      assert(ctx != nullptr);
    }
    ~Device();

    bool Create();
    void Reset();

    // --- Accessors ---

    amd::Context* asContext() const { return context_; }
    int deviceId() const { return deviceId_; }
    void retain() const { context_->retain(); }
    void release() const { context_->release(); }

    void IncrementCtxCreateCount() {
      std::scoped_lock lock(lock_);
      ++ctxCreateCount_;
    }

    bool DecrementCtxCreateCount() {
      std::scoped_lock lock(lock_);
      if (ctxCreateCount_ == 0) {
        return false;
      }
      --ctxCreateCount_;
      return true;
    }

    const std::vector<amd::Device*>& devices() const { return context_->devices(); }
    unsigned int getFlags() const { return flags_; }
    void setFlags(unsigned int flags) { flags_ = flags; }

    // --- Peer access ---

    /// Enable peer access from this device to peerDeviceId
    hipError_t EnablePeerAccess(int peerDeviceId);
    /// Disable peer access from this device to peerDeviceId
    hipError_t DisablePeerAccess(int peerDeviceId);

    // --- Stream management ---

    hip::Stream* NullStream(bool wait = true);
    Stream* GetNullStream() const { return null_stream_; }
    /// Register a stream with this device
    void AddStream(Stream* stream);
    /// Unregister a stream from this device
    void RemoveStream(Stream* stream);
    /// Returns true if stream belongs to this device
    bool StreamExists(const Stream* stream);
    /// Synchronize all streams (optionally only blocking ones)
    void SyncAllStreams(bool cpu_wait = true, bool wait_blocking_streams_only = false);
    /// Returns and clears an async error from blocking streams on this device
    hipError_t GetAndClearBlockingStreamsAsyncError();
    /// Returns true if any stream on this device is in capture mode
    bool StreamCaptureBlocking();

    // --- Deferred stream destruction (reaper) ---

    /// Hands a stream whose queued work is still running over to this device's
    /// pending-destroy reaper. The stream is already unregistered; the reaper
    /// takes over its creation reference and releases it once the work has
    /// drained, on a thread other than the stream's own completion callback.
    void EnqueueDeferredStreamDestroy(Stream* stream);
    /// Releases every stream parked on this device's pending-destroy reaper
    /// whose queued work has completed. Streams still running are kept for a
    /// later drain. Never waits on the GPU, so it is safe to call from any
    /// API thread, including the stream's own completion-callback thread.
    void DrainDeferredStreamDestroys();
    /// Releases every stream parked on this device's pending-destroy reaper,
    /// waiting for each one's queued work to finish. Used when the device or
    /// the runtime is being torn down, so no stream can outlive its owner.
    void DrainAllDeferredStreamDestroys();
    /// Enqueue a barrier on blocking_stream that waits for all active blocking streams
    /// (or just the null stream) of this device. This doesn't stall the current thread.
    /// blocking_stream can be on the same or a different device.
    void WaitActiveStreams(hip::Stream* blocking_stream, bool wait_null_stream = false);

    // Destroying a recorded IPC event must wait for the GPU barrier that decrements the
    // event's IPC signal before the signal can be freed (otherwise the GPU could write to
    // freed memory).

    /// Transfer an IPC signal (and its record marker's event, may be null) to this device's
    /// deferred-cleanup queue. Frees inline if the queue grows past its bound.
    void EnqueueDeferredIpcSignal(amd::device::Signal* signal, amd::Event* event);
    /// Wait for the pending barriers of all deferred IPC signals on this device and free them.
    void DrainDeferredIpcSignals();

    // --- Device activity ---

    void SetActiveStatus() { isActive_.store(true, std::memory_order_release); }
    bool GetActiveStatus();

    // --- Memory pools ---

    /// Set the current memory pool on the device
    void SetCurrentMemoryPool(MemoryPool* pool = nullptr) {
      current_mem_pool_ = (pool == nullptr) ? default_mem_pool_ : pool;
    }
    MemoryPool* GetCurrentMemoryPool() const { return current_mem_pool_; }
    MemoryPool* GetDefaultMemoryPool() const { return default_mem_pool_; }
    MemoryPool* GetGraphMemoryPool() const { return graph_mem_pool_; }
    void SetCurrentManagedMemoryPool(MemoryPool* pool) { current_managed_mem_pool_ = pool; }
    MemoryPool* GetCurrentManagedMemoryPool() const { return current_managed_mem_pool_; }
    MemoryPool* GetDefaultManagedMemoryPool() const { return default_managed_mem_pool_; }
    void AddMemoryPool(MemoryPool* pool);
    void RemoveMemoryPool(MemoryPool* pool);
    bool FreeMemory(amd::Memory* memory, Stream* stream, Event* event = nullptr,
                    bool skip_event = false);
    void ReleaseFreedMemory();
    void RemoveStreamFromPools(Stream* stream);
    void AddSafeStream(Stream* event_stream, Stream* wait_stream);
    bool IsMemoryPoolValid(MemoryPool* pool);

    // --- Graphics resource tracking ---

    ObjectRegistry<hipGraphicsResource_t>& registeredGraphics() {
      return registeredGraphicsResources_;
    }
    ObjectRegistry<hipGraphicsResource_t>& mappedGraphics() {
      return mappedGraphicsResources_;
    }

    // --- Execution context management ---
    ExecutionCtx* getPrimaryExecCtx() const { return primaryExecCtx_; }
    void setPrimaryExecCtx(ExecutionCtx* ctx) { primaryExecCtx_ = ctx; }
    std::recursive_mutex& getLock() { return lock_; }

    void registerResource(uint32_t resId, uint32_t familyId, uint32_t startCU);
    const ResourceMeta* lookupResource(uint32_t resId);

  private:
    /// Destroy all streams on this device (called by Reset)
    void destroyAllStreams();

    std::recursive_mutex lock_;                //!< Device-wide lock
    std::shared_mutex streamSetLock_;          //!< Guards streamSet_ (reader-writer)
    std::unordered_set<hip::Stream*> streamSet_; //!< Active streams on this device
    amd::Context* context_;                    //!< ROCclr context
    int deviceId_;                             //!< Cached device ID (avoids linear scan)
    Stream* null_stream_ = nullptr;            //!< Default (null/legacy) stream
    unsigned int flags_;                       //!< Device flags (e.g. hipDeviceScheduleSpin)
    uint32_t ctxCreateCount_ = 0;              //!< Outstanding hipCtxCreate calls
    std::vector<int> userEnabledPeers_;        //!< Peer device IDs enabled via hipEnablePeerAccess
    std::atomic<bool> isActive_{false};        //!< True once any work has been submitted

    // ----- Memory pool state -----
    MemoryPool* default_mem_pool_ = nullptr;          //!< Default memory pool
    MemoryPool* current_mem_pool_ = nullptr;          //!< Currently active memory pool
    MemoryPool* graph_mem_pool_ = nullptr;            //!< Memory pool for graph allocations
    MemoryPool* current_managed_mem_pool_ = nullptr;  //!< Active managed-memory pool
    MemoryPool* default_managed_mem_pool_ = nullptr;  //!< Default managed-memory pool
    std::set<MemoryPool*> mem_pools_;                 //!< All pools associated with this device

    // ----- Graphics resource tracking -----
    ObjectRegistry<hipGraphicsResource_t> registeredGraphicsResources_;
    ObjectRegistry<hipGraphicsResource_t> mappedGraphicsResources_;

    // ----- Execution context state -----
    ExecutionCtx* primaryExecCtx_ = nullptr;      //!< Primary execution context
    std::unordered_map<uint32_t, ResourceMeta> resourceFamilyMap_;
    std::mutex resourceFamilyMapLock_;

    struct DeferredIpcSignal {
      amd::device::Signal* signal;  //!< IPC signal to free once its barrier completes
      amd::Event* event;            //!< record marker's event (non-null => signal was armed)
    };
    /// Wait for an armed signal's in-flight barrier, then free the signal and release its event.
    static void CleanupDeferredIpcSignal(const DeferredIpcSignal& item);

    std::mutex deferredIpcLock_;                        //!< Guards deferredIpcSignals_
    std::vector<DeferredIpcSignal> deferredIpcSignals_; //!< Signals awaiting deferred cleanup
    /// Drain inline once the queue reaches this many entries, bounding memory if an app
    /// destroys many IPC events without an intervening device sync.
    static constexpr size_t kDeferredIpcDrainThreshold = 256;

    // ----- Deferred stream destruction -----
    std::mutex deferredStreamDestroyLock_;              //!< Guards deferredStreamDestroys_
    std::vector<Stream*> deferredStreamDestroys_;       //!< Unregistered streams awaiting reaping
  };

  /// Per-thread state aggregator for HIP runtime (one instance per thread via thread_local).
  class TlsAggregator {
  public:
    Device* device_ = nullptr;                 //!< Current device for this thread
    std::stack<Device*> ctxt_stack_;            //!< CUDA-style context stack
    hipError_t last_error_ = hipSuccess;       //!< Sticky error (persists until queried)
    hipError_t last_command_error_ = hipSuccess;//!< Last per-command error
    std::vector<hip::Stream*> capture_streams_;//!< Streams currently capturing on this thread
    hipStreamCaptureMode stream_capture_mode_ = hipStreamCaptureModeGlobal; //!< Active capture mode
    std::stack<ihipExec_t> exec_stack_;        //!< Pending kernel launch configurations
    StreamPerThread stream_per_thread_obj_;    //!< Per-thread default streams (one per device)
    bool isSetDeviceCalled = false;            //!< True after explicit hipSetDevice call

    TlsAggregator() = default;
    ~TlsAggregator() = default;
  };
  extern thread_local TlsAggregator tls;

  /// Device representing the host - for pinned memory
  extern amd::Context* host_context;

  extern void init(bool* status);

  extern Device* getCurrentDevice();

  extern void setCurrentDevice(unsigned int index);

  /// If we have the flush register set, we return the option
  inline unsigned int ihipRdmaFlushWritesOptions(const uint32_t* hdpMemFlushCntl) {
    return (hdpMemFlushCntl != nullptr)
        ? static_cast<unsigned int>(hipFlushGPUDirectRDMAWritesOptionHost)
        : 0u;
  }

  /// The hardware does not make the writes visible on its own. Hence it's none here
  inline int ihipRdmaWritesOrdering() {
    return static_cast<int>(hipGPUDirectRDMAWritesOrderingNone);  // i.e. 0
  }

  /// Get ROCclr queue associated with hipStream
  /// Note: This follows the CUDA spec to sync with default streams
  ///       and Blocking streams
  extern hip::Stream* getStream(hipStream_t stream, bool wait = true);
  /// Get default stream associated with the ROCclr context
  extern hip::Stream* getNullStream(amd::Context&, bool wait = true);
  /// Get default stream of the thread
  extern hip::Stream* getNullStream(bool wait = true);
  /// Check if stream is valid
  extern bool isValid(hipStream_t& stream);
  extern bool isValid(hipEvent_t event);
  extern amd::Monitor hipArraySetLock;
  extern std::unordered_set<hipArray*> hipArraySet;

  extern std::vector<hip::Device*> g_devices;
  extern hipError_t ihipDeviceGetCount(int* count);
  extern int ihipGetDevice();

  extern hipError_t ihipMalloc(void** ptr, size_t sizeBytes, unsigned int flags);

  //! Owner of the storage behind a managed allocation, which determines its lifetime.
  enum class ManagedMemOwner {
    kApplication,     //!< Released by the application, or by a device reset
    kModuleVariable,  //!< Released with the module declaring the __managed__ variable
  };

  extern hipError_t ihipMallocManaged(void** ptr, size_t size, size_t align = 0,
                                       bool use_host_ptr = false,
                                       ManagedMemOwner owner = ManagedMemOwner::kApplication);

  extern hipError_t ihipHostMalloc(void** ptr, size_t sizeBytes, unsigned int flags);
  extern hipError_t ihipMemGetInfo(size_t* free, size_t* total);
  extern amd::Memory* getMemoryObject(hip::Device* device, const void* ptr, size_t& offset,
                                       size_t size = 0);
  extern bool IsManagedMemory(cl_mem_flags flags);
  extern std::vector<amd::Memory*> getMemoryObjectBatch(hip::Device* device, void* const* ptrs,
                                                         size_t count,
                                                         std::vector<size_t>& offsets);
  extern void getMemoryObjectBatchPairs(hip::Device* device, void* const* srcs, void* const* dsts,
                                         size_t count,
                                         std::vector<amd::Memory*>& src_memories,
                                         std::vector<amd::Memory*>& dst_memories,
                                         std::vector<size_t>& src_offsets,
                                         std::vector<size_t>& dst_offsets,
                                         size_t* object_count = nullptr);
  extern void getMemoryObjectPairs(hip::Device* device, const void* src, const void* dst,
                                    amd::Memory*& src_memory, amd::Memory*& dst_memory,
                                    size_t& src_offset, size_t& dst_offset);
  extern amd::Memory* getMemoryObjectWithOffset(hip::Device* device, const void* ptr,
                                                 const size_t size = 0);

  /// Convenience wrapper for use in Command::submit() bodies (graph and non-graph) where
  /// hoisting hip::getCurrentDevice() across worker-thread state is unsafe. Re-fetches TLS
  /// each call. Do NOT use from API entry points — use the explicit-device getMemoryObject.
  inline amd::Memory* getMemoryObjectForCurrentDevice(const void* ptr, size_t& offset,
                                                       size_t size = 0) {
    return getMemoryObject(getCurrentDevice(), ptr, offset, size);
  }
  extern void getStreamPerThread(hipStream_t& stream);
  extern hipStream_t getPerThreadDefaultStream();
  extern hipError_t ihipUnbindTexture(textureReference* texRef);
  extern hipError_t ihipHostRegister(void* hostPtr, size_t sizeBytes, unsigned int flags);
  extern hipError_t ihipHostUnregister(void* hostPtr);
  extern hipError_t ihipGetDeviceProperties(hipDeviceProp_t* props, hipDevice_t device);

  extern hipError_t ihipDeviceGet(hipDevice_t* device, int deviceId);
  extern hipError_t ihipStreamOperation(hipStream_t stream, cl_command_type cmdType, void* ptr,
                                        uint64_t value, uint64_t mask, unsigned int flags,
                                        size_t sizeBytes);
  hipError_t ihipMemcpy(void* dst, const void* src, size_t sizeBytes, hipMemcpyKind kind,
                        hip::Stream& stream, bool isHostAsync = false, bool isGPUAsync = true);
  hipError_t ihipMemcpy3D(const hipMemcpy3DParms* p, hipStream_t stream = nullptr,
                          bool isAsync = false);

  extern hipError_t ihipMemcpy_validate_memory(amd::Device& device, amd::Memory* memObj,
                                                size_t sizeBytes, size_t offset, bool read_write);

  inline hipError_t ihipMemcpy_validate(amd::Device& device, amd::Memory* dstMemory,
                                         amd::Memory* srcMemory, size_t sizeBytes,
                                         size_t dstOffset, size_t srcOffset) {
    hipError_t status =
        ihipMemcpy_validate_memory(device, srcMemory, sizeBytes, srcOffset, /*read_write*/ false);
    if (status != hipSuccess) return status;
    status =
        ihipMemcpy_validate_memory(device, dstMemory, sizeBytes, dstOffset, /*read_write*/ true);
    if (status != hipSuccess) return status;
    return hipSuccess;
  }

  // Two-size variant used by the batch memcpy path: indirect copies place a
  // sizeof(void*) pointer-holder on one side and the real data buffer on the other,
  // so src and dst must be validated against independent region sizes.
  inline hipError_t ihipMemcpy_validate(amd::Device& device, amd::Memory* dstMemory,
                                         amd::Memory* srcMemory, size_t srcSizeBytes,
                                         size_t dstSizeBytes, size_t dstOffset, size_t srcOffset) {
    hipError_t status = ihipMemcpy_validate_memory(device, srcMemory, srcSizeBytes, srcOffset,
                                                    /*read_write*/ false);
    if (status != hipSuccess) return status;
    status = ihipMemcpy_validate_memory(device, dstMemory, dstSizeBytes, dstOffset,
                                         /*read_write*/ true);
    if (status != hipSuccess) return status;
    return hipSuccess;
  }

  constexpr bool kMarkerDisableFlush = true;  //!< Avoids command batch flush in ROCclr

  extern std::vector<hip::Stream*> g_captureStreams;
  extern amd::Monitor g_captureStreamsLock;
  extern amd::Monitor g_streamSetLock;
  extern std::unordered_set<hip::Stream*> g_allCapturingStreams;
} // namespace hip
#endif  // HIP_SRC_HIP_INTERNAL_H
