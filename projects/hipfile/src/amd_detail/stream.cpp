/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#include "configuration.h"
#include "context.h"
#include "device-guard.h"
#include "hip.h"
#include "hipfile.h"
#include "passkey.h"
#include "stream.h"
#include "sys.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <mutex>
#include <syslog.h>
#include <stdexcept>
#include <utility>

namespace hipFile {

bool
isDefaultStream(hipStream_t hip_stream)
{
    return hip_stream == nullptr || hip_stream == hipStreamPerThread || hip_stream == hipStreamLegacy;
}

static void
hipHostDeleter(void *buffer)
{
    try {
        Context<Hip>::get()->hipHostFree(buffer);
    }
    catch (...) {
        Context<Sys>::get()->syslog(LOG_CRIT, "Error freeing pinned host memory.");
    }
}

void
SignalSlotDeleter::operator()(uint64_t *slot) const noexcept
{
    try {
        DeviceGuard guard{device_id};
        Context<Hip>::get()->hipFree(slot);
    }
    catch (...) {
        Context<Sys>::get()->syslog(LOG_CRIT, "Error freeing stream signal memory.");
    }
}

Stream::Stream(const hipStream_t _hip_stream, uint32_t flags, bool _registered,
               std::shared_ptr<std::mutex> submit_lock, const PassKey<StreamMap> &)
    : hip_stream{_hip_stream}, device_id{0}, fixed_buf_offset{(flags & HIPFILE_STREAM_FIXED_BUF_OFFSET) != 0},
      fixed_file_offset{(flags & HIPFILE_STREAM_FIXED_FILE_OFFSET) != 0},
      fixed_io_size{(flags & HIPFILE_STREAM_FIXED_FILE_SIZE) != 0},
      page_aligned{(flags & HIPFILE_STREAM_PAGE_ALIGNED_INPUTS) != 0}, registered{_registered},
      mutex{std::move(submit_lock)}, async_buffer{nullptr, hipHostDeleter}, async_buffer_dev_ptr{nullptr},
      async_buffer_size{0}

{
    if ((flags & HIPFILE_STREAM_FLAGS_MASK) != flags) {
        throw std::invalid_argument("Invalid flags for stream");
    }

    // hipStreamLegacy names the current device's null stream. hipStreamGetDevice() dereferences it.
    device_id = hip_stream == hipStreamLegacy ? Context<Hip>::get()->hipGetDevice()
                                              : Context<Hip>::get()->hipStreamGetDevice(hip_stream);
}

void
Stream::ensureAsyncBuffer(size_t transfer_size)
{
    if (async_buffer) {
        return;
    }
    size_t buffer_size = Context<Configuration>::get()->asyncBufferSize();
    if (!registered) {
        // This buffer serves a single transfer and is pinned until that transfer is freed, so many small
        // transfers in flight must not each pin a full-size buffer.
        buffer_size = std::clamp<size_t>(transfer_size, 1, buffer_size);
    }
    void *host_ptr = Context<Hip>::get()->hipHostMalloc(buffer_size, 0);
    if (!host_ptr) {
        throw std::runtime_error("Failed to allocate pinned host memory for async buffer");
    }
    // Keep the stream unchanged unless every step succeeds, so that a failure is retried by the next
    // transfer and never leaves a buffer without a size.
    std::unique_ptr<void, void (*)(void *)> new_buffer{host_ptr, hipHostDeleter};
    void *dev_ptr        = Context<Hip>::get()->hipHostGetDevicePointer(new_buffer.get(), 0);
    async_buffer         = std::move(new_buffer);
    async_buffer_dev_ptr = dev_ptr;
    async_buffer_size    = buffer_size;
}

void
Stream::ensureSignalSlot()
{
    if (!registered || signal_slot_checked) {
        return;
    }
    if (Context<Hip>::get()->hipDeviceGetAttribute(hipDeviceAttributeCanUseStreamWaitValue, device_id) != 0) {
        DeviceGuard guard{device_id};
        signal_slot  = SignalSlot{static_cast<uint64_t *>(Context<Hip>::get()->hipExtMallocWithFlags(
                                     sizeof(uint64_t), hipMallocSignalMemory)),
                                 SignalSlotDeleter{device_id}};
        *signal_slot = 0;
    }
    signal_slot_checked = true;
}

hipStream_t
Stream::getHipStream() const
{
    return hip_stream;
}
hipDevice_t
Stream::getHipDevice() const
{
    return device_id;
}
bool
Stream::fixedBufferOffset() const
{
    return fixed_buf_offset;
}
bool
Stream::fixedFileOffset() const
{
    return fixed_file_offset;
}
bool
Stream::fixedIOSize() const
{
    return fixed_io_size;
}
bool
Stream::pageAligned() const
{
    return page_aligned;
}
std::unique_lock<std::mutex>
Stream::getLock()
{
    return std::unique_lock<std::mutex>{*mutex};
}

std::shared_ptr<IStream>
StreamMap::makeRegisteredStream(hipStream_t hip_stream, uint32_t flags)
{
    // The default stream is always available; registering it is a no-op, matching cuFile.
    if (isDefaultStream(hip_stream)) {
        return nullptr;
    }

    return std::shared_ptr<Stream>(
        new Stream(hip_stream, flags, true, submitLock(hip_stream), PassKey<StreamMap>{}));
}

void
StreamMap::registerStream(std::shared_ptr<IStream> stream)
{
    if (!stream) {
        throw std::invalid_argument("Stream cannot be null");
    }

    // try_emplace() leaves stream alone if the key is already present
    auto hip_stream = stream->getHipStream();
    if (!from_ptr.try_emplace(hip_stream, std::move(stream)).second) {
        throw std::invalid_argument("Stream is already registered");
    }
}

std::shared_ptr<IStream>
StreamMap::deregisterStream(hipStream_t hip_stream)
{
    if (isDefaultStream(hip_stream)) {
        return nullptr;
    }

    auto itr = StreamMap::from_ptr.find(hip_stream);
    if (StreamMap::from_ptr.end() == itr) {
        throw std::invalid_argument("Stream is not registered");
    }

    // extract() unlinks the node from the map without destroying it, so the stream moves out of the node
    // directly into the return value. The node, now holding a null pointer, is destroyed afterward.
    return std::move(StreamMap::from_ptr.extract(itr).mapped());
}

std::shared_ptr<std::mutex>
StreamMap::submitLock(hipStream_t hip_stream)
{
    std::lock_guard<std::mutex> guard{submit_locks_mutex};

    auto lock = submit_locks[hip_stream].lock();
    if (!lock) {
        lock                     = std::make_shared<std::mutex>();
        submit_locks[hip_stream] = lock;
        // Drop the entries of streams that are gone, so the table doesn't grow with every stream ever used.
        if (submit_locks.size() > submit_locks_prune_at) {
            std::erase_if(submit_locks, [](const auto &entry) { return entry.second.expired(); });
            submit_locks_prune_at = std::max<size_t>(64, 2 * submit_locks.size());
        }
    }
    return lock;
}

std::shared_ptr<IStream>
StreamMap::getStream(hipStream_t hip_stream)
{
    auto itr = StreamMap::from_ptr.find(hip_stream);
    if (StreamMap::from_ptr.end() == itr) {
        return std::shared_ptr<Stream>(
            new Stream(hip_stream, 0, false, submitLock(hip_stream), PassKey<StreamMap>{}));
    }

    return itr->second;
}

void *
Stream::asyncBufferHostPtr() const
{
    return async_buffer.get();
}

void *
Stream::asyncBufferDevPtr() const
{
    return async_buffer_dev_ptr;
}

size_t
Stream::asyncBufferSize() const
{
    return async_buffer_size;
}

uint64_t *
Stream::signalSlot() const
{
    return signal_slot.get();
}

uint64_t
Stream::nextSignalTarget()
{
    return ++signal_counter;
}

StreamMap::~StreamMap()
{
    // Complain in the logs if we're shutting down a Stream
    // with outstanding operations.
    int count = 0;
    for (const auto &p : from_ptr) {
        if (p.second.use_count() > 1) {
            count++;
        }
    }

    if (count > 0) {
        Context<Sys>::get()->syslog(LOG_CRIT, "Stream state is being destructed with outstanding operations");
    }
}

}
