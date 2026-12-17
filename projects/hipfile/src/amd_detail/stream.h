/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "thread-safety.h"

#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <unordered_map>

template <typename T> class PassKey;

namespace hipFile {

/// @brief True for the null stream, hipStreamPerThread, and hipStreamLegacy, which are never registered
bool isDefaultStream(hipStream_t hip_stream);

/// @brief The stream is at the device's greatest priority, which hipFile reserves for its fallback IO streams
struct ReservedStreamPriority : public std::invalid_argument {
    ReservedStreamPriority() : std::invalid_argument("Stream priority is reserved for fallback IO")
    {
    }
};

class IStream {
public:
    IStream()          = default;
    virtual ~IStream() = default;

    IStream(const IStream &)            = delete;
    IStream &operator=(const IStream &) = delete;
    IStream(IStream &&)                 = delete;
    IStream &operator=(IStream &&)      = delete;

    virtual hipStream_t getHipStream() const = 0;
    virtual hipDevice_t getHipDevice() const = 0;

    /// @brief The stream's lock, which guards whether it's retired and its signal targets and slot
    Mutex &getMutex() const HIPFILE_RETURN_CAPABILITY(mutex)
    {
        return mutex;
    }

    virtual bool canUseStreamWaitValue() const = 0;

    // Set by the constructor and never changed, so they need no lock.
    virtual bool fixedBufferOffset() const = 0;
    virtual bool fixedFileOffset() const   = 0;
    virtual bool fixedIOSize() const       = 0;
    virtual bool pageAligned() const       = 0;

    // ensureSignalSlot() allocates the signal slot once, on first gated use.
    virtual uint64_t *signalSlot() const HIPFILE_REQUIRES(mutex)    = 0;
    virtual bool      isRetired() const HIPFILE_REQUIRES(mutex)     = 0;
    virtual uint64_t  nextSignalTarget() HIPFILE_REQUIRES(mutex)    = 0;
    virtual uint64_t  releaseSignalTarget() HIPFILE_REQUIRES(mutex) = 0;
    virtual void      ensureSignalSlot() HIPFILE_REQUIRES(mutex)    = 0;

    virtual void drainAndRelease() HIPFILE_REQUIRES(!mutex) = 0;

private:
    mutable Mutex mutex;
};

struct SignalSlotDeleter {
    int  device_id{0};
    void operator()(uint64_t *slot) const noexcept;
};
using SignalSlot = std::unique_ptr<uint64_t, SignalSlotDeleter>;

class StreamMap;

class Stream : public IStream {
public:
    virtual ~Stream() override = default;

    hipStream_t getHipStream() const override;
    hipDevice_t getHipDevice() const override;

    bool canUseStreamWaitValue() const override;

    bool fixedBufferOffset() const override;
    bool fixedFileOffset() const override;
    bool fixedIOSize() const override;
    bool pageAligned() const override;

    uint64_t *signalSlot() const override HIPFILE_REQUIRES(getMutex());
    bool      isRetired() const override HIPFILE_REQUIRES(getMutex());
    uint64_t  nextSignalTarget() override HIPFILE_REQUIRES(getMutex());
    uint64_t  releaseSignalTarget() override HIPFILE_REQUIRES(getMutex());
    void      ensureSignalSlot() override HIPFILE_REQUIRES(getMutex());

    void drainAndRelease() override HIPFILE_REQUIRES(!getMutex());

    // blocking_only forces the blocking offload path (no wait-value gating, no signal slot), used for
    // transient streams that are never registered.
    Stream(const hipStream_t hip_stream, uint32_t flags, bool blocking_only, const PassKey<StreamMap> &k);

private:
    Stream(const Stream &)             = delete;
    Stream &operator=(const Stream &)  = delete;
    Stream(const Stream &&)            = delete;
    Stream &operator=(const Stream &&) = delete;

    void setFlags(uint32_t flags);

    // Set by the constructor and never changed
    hipStream_t hip_stream;
    hipDevice_t device_id;
    bool        can_use_stream_wait_value;
    bool        fixed_buf_offset{false};
    bool        fixed_file_offset{false};
    bool        fixed_io_size{false};
    bool        page_aligned{false};

    bool retired HIPFILE_GUARDED_BY(getMutex()){false};
    // Targets reserved; each is bumped into signal_slot exactly once.
    uint64_t signal_counter HIPFILE_GUARDED_BY(getMutex()){0};
    // Device signal memory; freed by drainAndRelease or the dtor.
    SignalSlot signal_slot HIPFILE_GUARDED_BY(getMutex());
};

class StreamMap {
public:
    ~StreamMap();

    /// @brief Build the stream object to register for a HIP stream, without touching any map
    /// @param hip_stream A HIP stream
    /// @param flags Stream flags
    /// @return The stream, or null for a default stream, which is never registered
    /// @throws std::invalid_argument if the flags are invalid
    /// @throws ReservedStreamPriority if the stream has the priority reserved for fallback IO
    /// @note This makes HIP calls, so call it without holding a lock
    static std::shared_ptr<IStream> makeRegisteredStream(hipStream_t hip_stream, uint32_t flags);

    /// @brief Registers a stream built by makeRegisteredStream() to use for async operations
    /// @param stream The stream to register
    /// @throws std::invalid_argument if the stream is null or its HIP stream is already registered,
    ///         in which case the registered stream is unchanged
    void registerStream(std::shared_ptr<IStream> stream);

    /// @brief Deregisters a stream from use
    /// @param hip_stream A HIP stream
    /// @return The removed stream, for the caller to drain after releasing its lock; null for the
    ///         default stream, which is never registered
    std::shared_ptr<IStream> deregisterStream(const hipStream_t hip_stream);

    /// @brief Build the stream object for a default stream, which is never registered
    /// @param hip_stream The null stream, hipStreamPerThread, or hipStreamLegacy
    static std::shared_ptr<IStream> makeDefaultStream(hipStream_t hip_stream);

    /// @brief Lookup a registered stream
    /// @param hip_stream A HIP stream
    /// @return The registered stream, or null if it isn't registered
    std::shared_ptr<IStream> findStream(hipStream_t hip_stream) const;

    /// @brief Build a transient, unregistered stream for a single async submission on an unregistered
    ///        stream, without touching any map
    /// @param hip_stream A non-default HIP stream
    /// @note The stream uses the blocking offload path, so nothing persistent is keyed to the handle;
    ///       a later stream that reuses the handle value cannot pick up stale state.
    static std::shared_ptr<IStream> makeTransientStream(hipStream_t hip_stream);

private:
    /// Stream lookup table. Protected by DriverState::state_mutex
    std::unordered_map<hipStream_t, std::shared_ptr<IStream>> from_ptr;
};

}
