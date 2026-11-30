/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <mutex>
#include <unordered_map>

template <typename T> class PassKey;

namespace hipFile {

/// @brief True for the null stream, hipStreamPerThread, and hipStreamLegacy, which are never registered
bool isDefaultStream(hipStream_t hip_stream);

class IStream {
public:
    virtual ~IStream() = default;

    virtual hipStream_t                  getHipStream() const       = 0;
    virtual hipDevice_t                  getHipDevice() const       = 0;
    virtual bool                         fixedBufferOffset() const  = 0;
    virtual bool                         fixedFileOffset() const    = 0;
    virtual bool                         fixedIOSize() const        = 0;
    virtual bool                         pageAligned() const        = 0;
    virtual std::unique_lock<std::mutex> getLock()                  = 0;
    virtual void                        *asyncBufferHostPtr() const = 0;
    virtual void                        *asyncBufferDevPtr() const  = 0;
    virtual size_t                       asyncBufferSize() const    = 0;

    /// @brief Device signal memory that async IO bumps to release a stream wait, or null if the stream
    ///        can't be held on a wait value
    virtual uint64_t *signalSlot() const = 0;
    /// @brief Reserve the next value the signal slot must reach. The caller must hold getLock().
    virtual uint64_t nextSignalTarget() = 0;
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

    virtual hipStream_t                  getHipStream() const override;
    virtual hipDevice_t                  getHipDevice() const override;
    virtual bool                         fixedBufferOffset() const override;
    virtual bool                         fixedFileOffset() const override;
    virtual bool                         fixedIOSize() const override;
    virtual bool                         pageAligned() const override;
    virtual std::unique_lock<std::mutex> getLock() override;
    virtual void                        *asyncBufferHostPtr() const override;
    virtual void                        *asyncBufferDevPtr() const override;
    virtual size_t                       asyncBufferSize() const override;
    virtual uint64_t                    *signalSlot() const override;
    virtual uint64_t                     nextSignalTarget() override;

    /// @param registered Only a registered stream gets a signal slot; a stream object built for a single
    ///                   transfer on an unregistered stream doesn't.
    Stream(const hipStream_t hip_stream, uint32_t flags, bool registered, const PassKey<StreamMap> &k);

private:
    Stream(const Stream &)             = delete;
    Stream &operator=(const Stream &)  = delete;
    Stream(const Stream &&)            = delete;
    Stream &operator=(const Stream &&) = delete;

    hipStream_t hip_stream;
    hipDevice_t device_id;
    bool        fixed_buf_offset;
    bool        fixed_file_offset;
    bool        fixed_io_size;
    bool        page_aligned;
    std::mutex  mutex;

    std::unique_ptr<void, void (*)(void *)> async_buffer;
    void                                   *async_buffer_dev_ptr;
    size_t                                  async_buffer_size;

    SignalSlot signal_slot;       // Set once in the constructor.
    uint64_t   signal_counter{0}; // Guarded by mutex. Targets reserved on signal_slot.
};

class StreamMap {
public:
    ~StreamMap();

    /// @brief Build the stream object to register for a HIP stream, without touching any map
    /// @param hip_stream A HIP stream
    /// @param flags Stream flags
    /// @return The stream, or null for a default stream, which is never registered
    /// @throws std::invalid_argument if the flags are invalid
    /// @note This makes HIP calls, so call it without holding a lock
    static std::shared_ptr<IStream> makeRegisteredStream(hipStream_t hip_stream, uint32_t flags);

    /// @brief Registers a stream built by makeRegisteredStream() to use for async operations
    /// @param stream The stream to register
    /// @throws std::invalid_argument if the stream is null or its HIP stream is already registered,
    ///         in which case the registered stream is unchanged
    void registerStream(std::shared_ptr<IStream> stream);

    /// @brief Deregisters a stream from use
    /// @param hip_stream A HIP stream
    void deregisterStream(const hipStream_t hip_stream);

    /// @brief Lookup a stream using the hipStream
    /// @param hip_stream A HIP stream
    std::shared_ptr<IStream> getStream(hipStream_t hip_stream);

private:
    std::unordered_map<hipStream_t, std::shared_ptr<IStream>> from_ptr;
};

}
