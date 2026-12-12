/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "async.h"
#include "backend.h"
#include "buffer.h"
#include "backend/asyncop-fallback.h"
#include "backend/memcpy-kernel.h"
#include "configuration.h"
#include "context.h"
#include "fallback.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "io.h"
#include "stats.h"
#include "sys.h"
#include "stream.h"
#include "util.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <syslog.h>
#include <system_error>
#include <variant>
#include <utility>

using namespace hipFile;

using std::min;
using std::shared_ptr;
using std::unique_ptr;

namespace {

// Makes the buffer's GPU current for the lifetime of the guard (hipMemcpy operates on the current
// device's context) and restores the caller's device on scope exit, including during exceptions.
class DeviceGuard {
public:
    explicit DeviceGuard(int buffer_device) : prev_device_{Context<Hip>::get()->hipGetDevice()}
    {
        if (buffer_device != prev_device_) {
            Context<Hip>::get()->hipSetDevice(buffer_device);
            switched_ = true;
        }
    }
    ~DeviceGuard()
    {
        if (switched_) {
            try {
                Context<Hip>::get()->hipSetDevice(prev_device_);
            }
            catch (...) {
                Context<Sys>::get()->syslog(LOG_CRIT, "Unable to restore the caller's HIP device.");
            }
        }
    }
    DeviceGuard(const DeviceGuard &)            = delete;
    DeviceGuard &operator=(const DeviceGuard &) = delete;
    DeviceGuard(DeviceGuard &&)                 = delete;
    DeviceGuard &operator=(DeviceGuard &&)      = delete;

private:
    int  prev_device_;
    bool switched_{false};
};

} // namespace

BounceStream::BounceStream(int _device_id, hipStream_t _stream) : device_id{_device_id}, stream{_stream}
{
}

BounceStream::~BounceStream()
{
    if (!stream) {
        return;
    }
    try {
        Context<Hip>::get()->hipStreamDestroy(stream);
    }
    catch (...) {
        Context<Sys>::get()->syslog(LOG_CRIT, "Unable to destroy fallback bounce stream");
    }
}

BounceStreamPool::~BounceStreamPool()
{
    clear();
}

void
BounceStreamPool::clear()
{
    std::lock_guard<std::mutex> lock(mtx);
    stream_rings.clear();
}

std::shared_ptr<BounceStream>
BounceStreamPool::getStream(int device_id)
{
    std::lock_guard<std::mutex> lock(mtx);

    auto [it, inserted] = stream_rings.try_emplace(device_id, StreamRing{});

    auto &ring = it->second;

    if (inserted || ring.streams.empty()) {
        ring.streams.assign(Context<Configuration>::get()->deviceStreamPoolSize(), nullptr);
    }
    auto &slot   = ring.streams[ring.current];
    ring.current = (ring.current + 1) % ring.streams.size();
    if (!slot) {
        DeviceGuard device_guard{device_id};
        // HIP pools hardware queues per stream priority. A priority callers rarely use keeps bounce copies
        // off queues where caller streams can be parked on stream waits or host functions.
        auto priority = Context<Hip>::get()->hipDeviceGetStreamPriorityRange().greatest;
        slot          = std::make_shared<BounceStream>(
            device_id, Context<Hip>::get()->hipStreamCreateWithPriority(hipStreamNonBlocking, priority));
    }
    return slot;
}

int
Fallback::score(const std::shared_ptr<IFile> &file, const std::shared_ptr<IBuffer> &buffer, size_t size,
                hoff_t file_offset, hoff_t buffer_offset) const
{
    (void)buffer_offset;
    (void)file;
    (void)file_offset;
    (void)size;

    return Context<Configuration>::get()->fallback() && buffer->getType() == hipMemoryTypeDevice ? 0 : -1;
}

ssize_t
Fallback::io(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer, size_t size,
             hoff_t file_offset, hoff_t buffer_offset, size_t chunk_size)
{
    return _io_impl(type, std::move(file), std::move(buffer), size, file_offset, buffer_offset, chunk_size);
}

ssize_t
Fallback::_io_impl(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer, size_t size,
                   hoff_t file_offset, hoff_t buffer_offset)
{
    return _io_impl(type, std::move(file), std::move(buffer), size, file_offset, buffer_offset,
                    DefaultChunkSize);
}

ssize_t
Fallback::_io_impl(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer, size_t size,
                   hoff_t file_offset, hoff_t buffer_offset, size_t chunk_size)
{
    if (!Context<Configuration>::get()->fallback()) {
        throw BackendDisabled();
    }

    StatsIoTracker ioTracker{type, StatsBackend::Fallback, file, buffer, size, file_offset, buffer_offset};

    size = min(size, hipFile::getMaxRwCount());

    if (!paramsValid(buffer, size, file_offset, buffer_offset)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }

    DeviceGuard device_guard{buffer->getGpuId()};

    auto ptr     = Context<Sys>::get()->mmap(nullptr, chunk_size, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto deleter = [&](void *addr) { Context<Sys>::get()->munmap(addr, chunk_size); };
    unique_ptr<void, decltype(deleter)> bounce_buffer{ptr, deleter};
    auto                                stream_holder = bounce_stream_pool.getStream(buffer->getGpuId());
    hipStream_t                         stream        = stream_holder->stream;

    ssize_t total_io_bytes = 0;
    do {
        auto    count                  = min(chunk_size, size - static_cast<size_t>(total_io_bytes));
        auto    offset                 = file_offset + total_io_bytes;
        ssize_t io_bytes               = 0;
        auto    device_buffer_position = reinterpret_cast<void *>(
            reinterpret_cast<uintptr_t>(buffer->getBuffer()) + static_cast<size_t>(buffer_offset) +
            static_cast<size_t>(total_io_bytes));
        try {
            switch (type) {
                case IoType::Read:
                    io_bytes =
                        Context<Sys>::get()->pread(file->bufferedFd(), bounce_buffer.get(), count, offset);
                    if (io_bytes > 0) {
                        Context<Hip>::get()->hipMemcpyWithStream(device_buffer_position, bounce_buffer.get(),
                                                                 static_cast<size_t>(io_bytes),
                                                                 hipMemcpyHostToDevice, stream);
                        Context<Hip>::get()->hipStreamSynchronize(stream);
                    }
                    break;
                case IoType::Write:
                    Context<Hip>::get()->hipMemcpyWithStream(bounce_buffer.get(), device_buffer_position,
                                                             count, hipMemcpyDeviceToHost, stream);
                    Context<Hip>::get()->hipStreamSynchronize(stream);
                    io_bytes =
                        Context<Sys>::get()->pwrite(file->bufferedFd(), bounce_buffer.get(), count, offset);
                    Context<Sys>::get()->fdatasync(file->bufferedFd());
                    break;
                default:
                    throw std::runtime_error("Invalid IO type");
            }
        }
        catch (const std::system_error &e) {
            if (e.code().value() == EINTR) {
                continue;
            }
            Context<StatsCollection>::get()->error(type, StatsBackend::Fallback, size, buffer->getGpuId());
            throw;
        }
        catch (...) {
            Context<StatsCollection>::get()->error(type, StatsBackend::Fallback, size, buffer->getGpuId());
            throw;
        }

        total_io_bytes += io_bytes;
        if (io_bytes == 0) {
            break;
        }
    } while (static_cast<size_t>(total_io_bytes) < size);

    ioTracker.complete(static_cast<size_t>(total_io_bytes));

    return total_io_bytes;
}

void
Fallback::async_io(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer, size_t *size_p,
                   hoff_t *file_offset_p, hoff_t *buffer_offset_p, ssize_t *bytes_transferred_p,
                   std::shared_ptr<IStream> stream)
{
    enqueueAsyncIo(type, std::move(file), std::move(buffer), size_p, file_offset_p, buffer_offset_p,
                   bytes_transferred_p, std::move(stream), nullptr);
}

void
Fallback::enqueueAsyncIo(IoType type, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer,
                         size_t *size_p, hoff_t *file_offset_p, hoff_t *buffer_offset_p,
                         ssize_t *bytes_transferred_p, std::shared_ptr<IStream> stream,
                         std::shared_ptr<AsyncFailoverState> failover)
{
    size_t limited_size = min(*size_p, hipFile::getMaxRwCount());

    if (!paramsValid(buffer, limited_size, *file_offset_p, *buffer_offset_p)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }

    if (buffer->getGpuId() != stream->getHipDevice()) {
        throw std::invalid_argument("Buffer GPU ID does not match Stream GPU ID");
    }

    if (!failover) {
        *bytes_transferred_p = 0;
    }

    // A zero-byte request has no file IO stages, but it is still queued, so that its result is published
    // at its place in the stream. It needs no bounce buffer or signal slot.
    size_t chunk_count = 0;
    if (limited_size > 0) {
        stream->ensureSignalSlot();
        stream->ensureAsyncBuffer(limited_size);

        size_t chunk_size = stream->asyncBufferSize();
        chunk_count       = (limited_size + chunk_size - 1) / chunk_size;
    }

    auto op = std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback(
        type, std::move(file), buffer, stream, size_p, file_offset_p, buffer_offset_p, bytes_transferred_p));
    if (failover) {
        op->failover                   = std::move(failover);
        op->bytes_transferred_internal = -1;
        op->write_result               = false;
        op->committed                  = false;
    }
    op->chunks_left = chunk_count;
    // Resolve the device pointer before the monitor takes the op: nothing would clean the op up if this threw
    // afterwards.
    auto  op_dev_ptr     = op->devPtr();
    void *kernel_args[1] = {static_cast<void *>(&op_dev_ptr)};
    Context<AsyncMonitor>::get()->addOp(op);

    try {
        int max_threads_per_block = Context<Hip>::get()->hipDeviceGetAttribute(
            hipDeviceAttributeMaxThreadsPerBlock, buffer->getGpuId());

        // Arm-or-skip the fallback based on the primary's outcome before any of the
        // fallback work runs.
        if (op->failover) {
            Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_failover_gate, op.get());
        }

        // Launch a host function to bind parameters if anything not fixed
        if (!op->stream->fixedBufferOffset() || !op->stream->fixedFileOffset() ||
            !op->stream->fixedIOSize()) {
            Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_io_bind_params,
                                                   op.get());
        }
        for (size_t i{}; i < chunk_count; ++i) {
            switch (op->io_type) {
                case IoType::Read:
                    op->enqueueOffload(async_io_cpu_copy, op.get());
                    Context<Hip>::get()->hipLaunchKernel(reinterpret_cast<void *>(hipFileMemcpyKernel),
                                                         dim3(1),
                                                         dim3(static_cast<uint32_t>(max_threads_per_block)),
                                                         kernel_args, 0, op->stream->getHipStream());
                    break;
                case IoType::Write:
                    Context<Hip>::get()->hipLaunchKernel(reinterpret_cast<void *>(hipFileMemcpyKernel),
                                                         dim3(1),
                                                         dim3(static_cast<uint32_t>(max_threads_per_block)),
                                                         kernel_args, 0, op->stream->getHipStream());
                    op->enqueueOffload(async_io_cpu_copy, op.get());
                    break;
                default:
                    throw std::runtime_error("Invalid IO type");
            }
            Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_io_advance, op.get());
        }
        op->committed = true;
        Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_io_cleanup, op.get());
    }
    catch (...) {
        // The op can't complete. Stop it, so that the stages already queued do no IO and leave the
        // caller's memory alone. The chunks that ran before the failure have already been transferred.
        op->abandon();
        // If something threw, still try to enqueue cleanup function
        try {
            Context<Hip>::get()->hipLaunchHostFunc(op->stream->getHipStream(), async_io_cleanup, op.get());
        }
        catch (...) {
            Context<Sys>::get()->syslog(LOG_CRIT,
                                        "Unable to enqueue async cleanup function. This will leak memory.");
        }
        throw;
    }
}

void
Fallback::driver_state_teardown()
{
    bounce_stream_pool.clear();
}

// Reads or writes one chunk between the file and the bounce buffer. Runs on a pool thread.
static void
cpuCopyWork(AsyncOp *base_op)
{
    auto *op = dynamic_cast<AsyncOpFallback *>(base_op);
    if (!op) {
        // Not a fallback op. The cast also yields null for a null pointer, so check before using it.
        if (base_op) {
            base_op->bytes_transferred_internal = -hipFileInternalError;
        }
        return;
    }
    size_t       bytes_transferred = 0;
    const size_t size              = std::get<size_t>(op->size);
    const hoff_t file_offset       = std::get<const hoff_t>(op->file_offset);
    ssize_t      ret               = 0;

    const size_t chunk_offset = static_cast<size_t>(op->bytes_transferred_internal);
    const size_t chunk_count  = op->io_type == IoType::Read ? min(op->bounce_buffer_size, size - chunk_offset)
                                                            : op->chunk_bytes_copied;

    while (bytes_transferred < chunk_count) {
        void *cur_buf_position = reinterpret_cast<void *>(
            reinterpret_cast<uintptr_t>(op->bounce_buffer_host_ptr) + bytes_transferred);
        hoff_t cur_file_offset = file_offset + static_cast<hoff_t>(chunk_offset + bytes_transferred);
        size_t remaining_bytes = chunk_count - bytes_transferred;
        try {
            switch (op->io_type) {
                case IoType::Read:
                    ret = Context<Sys>::get()->pread(op->file->bufferedFd(), cur_buf_position,
                                                     remaining_bytes, cur_file_offset);
                    break;
                case IoType::Write:
                    ret = Context<Sys>::get()->pwrite(op->file->bufferedFd(), cur_buf_position,
                                                      remaining_bytes, cur_file_offset);
                    break;
                default:
                    throw std::runtime_error("Invalid IO type");
            }
        }
        catch (const std::system_error &e) {
            if (e.code().value() == EINTR) {
                continue;
            }
            op->bytes_transferred_internal = -1;
            return;
        }
        if (ret == 0) {
            break;
        }
        bytes_transferred += static_cast<size_t>(ret);
    }
    op->chunk_bytes_copied = bytes_transferred;

    // Flush before the stream is released, so that a transfer the stream reports as finished is on
    // storage, and a writeback error is reported as a failed transfer.
    while (op->flush_after_chunk) {
        try {
            Context<Sys>::get()->fdatasync(op->file->bufferedFd());
            break;
        }
        catch (const std::system_error &e) {
            if (e.code().value() == EINTR) {
                continue;
            }
            op->bytes_transferred_internal = -1;
            return;
        }
    }
}

extern "C" {
void
async_io_bind_params(void *userargs)
{
    auto          op = static_cast<AsyncOpFallback *>(userargs);
    AsyncCallback callback{*op};
    if (!callback.live()) {
        return;
    }
    // Bind params. Will maintain same value if already bound.
    const hoff_t *buffer_offset = get_variant_ptr(op->buffer_offset);
    op->buffer_offset.emplace<const hoff_t>(*buffer_offset);
    const hoff_t *file_offset = get_variant_ptr(op->file_offset);
    op->file_offset.emplace<const hoff_t>(*file_offset);
    const size_t *size = get_variant_ptr(op->size);
    op->size           = std::min(*size, hipFile::getMaxRwCount());

    if (std::get<size_t>(op->size) > op->submitted_size) {
        op->bytes_transferred_internal = -hipFileInvalidValue;
        return;
    }
    if (!paramsValid(op->buffer, std::get<size_t>(op->size), std::get<const hoff_t>(op->file_offset),
                     std::get<const hoff_t>(op->buffer_offset))) {
        op->bytes_transferred_internal = -hipFileInvalidValue;
    }
}

void
async_io_cpu_copy(void *userargs)
{
    auto          op = static_cast<AsyncOpFallback *>(userargs);
    AsyncCallback callback{*op};
    bool          run = callback.live() && op->bytes_transferred_internal >= 0;
    if (callback.live()) {
        // A write is flushed once, by its last file IO stage.
        bool last_chunk = false;
        if (op->chunks_left > 0) {
            op->chunks_left--;
            last_chunk = op->chunks_left == 0;
        }
        op->flush_after_chunk = last_chunk && op->io_type == IoType::Write;
    }
    if (run) {
        // If the record can't be made, the transfer still runs; it just isn't counted.
        (void)op->startStats();
    }
    op->offload(run ? cpuCopyWork : nullptr);
}

void
async_io_advance(void *userargs)
{
    auto          op = static_cast<AsyncOpFallback *>(userargs);
    AsyncCallback callback{*op};
    if (!callback.live() || op->bytes_transferred_internal < 0) {
        return;
    }
    if (!std::in_range<ssize_t>(op->chunk_bytes_copied)) {
        op->bytes_transferred_internal = -hipFileInternalError;
        return;
    }
    op->bytes_transferred_internal += static_cast<ssize_t>(op->chunk_bytes_copied);
}

void
async_failover_gate(void *userargs)
{
    auto          op = static_cast<AsyncOpFallback *>(userargs);
    AsyncCallback callback{*op};
    if (!callback.live()) {
        return;
    }
    if (op->failover && op->failover->fallback_needed) {
        op->bytes_transferred_internal = 0;
        op->write_result               = true;
    }
}
}
