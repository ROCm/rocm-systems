/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "backend.h"
#include "buffer.h"
#include "configuration.h"
#include "context.h"
#include "device-guard.h"
#include "fallback-file-io.h"
#include "fallback.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "io.h"
#include "stats.h"
#include "sys.h"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <hip/driver_types.h>
#include <hip/hip_runtime_api.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <syslog.h>
#include <system_error>
#include <utility>

using namespace hipFile;

using std::min;
using std::shared_ptr;
using std::unique_ptr;

FallbackFileIo::FallbackFileIo(const Sys &system, const IFile &file)
    : sys{system}, buffered_fd{file.bufferedFd()}, direct_fd{file.unbufferedFd()},
      memory_alignment{file.dioMemAlign()}, offset_alignment{file.dioOffsetAlign()}
{
}

template <typename F>
static auto
retryInterrupted(F syscall)
{
    for (;;) {
        try {
            return syscall();
        }
        catch (const std::system_error &e) {
            if (e.code().value() != EINTR) {
                throw;
            }
        }
    }
}

ssize_t
FallbackFileIo::transfer(IoType type, void *data, size_t count, hoff_t offset)
{
    // Check the actual segment on every call: a short transfer can change all three alignments.
    const bool aligned = count != 0 && offset_alignment != 0 && memory_alignment != 0 &&
                         offset % offset_alignment == 0 && count % offset_alignment == 0 &&
                         reinterpret_cast<uintptr_t>(data) % memory_alignment == 0;
    int  fd      = aligned && direct_fd ? *direct_fd : buffered_fd;
    auto perform = [&] {
        return type == IoType::Read ? sys.pread(fd, data, count, offset)
                                    : sys.pwrite(fd, data, count, offset);
    };
    ssize_t bytes{};
    try {
        bytes = retryInterrupted(perform);
    }
    catch (const std::system_error &e) {
        // Some filesystems cannot report DIO alignment or reject DIO for particular extents.
        if (fd == buffered_fd || (e.code().value() != EINVAL && e.code().value() != EOPNOTSUPP)) {
            throw;
        }
        direct_fd.reset();
        fd    = buffered_fd;
        bytes = retryInterrupted(perform);
    }
    if (bytes < 0 || std::cmp_greater(bytes, count)) {
        throw std::system_error(EIO, std::generic_category());
    }
    if (type == IoType::Write) {
        retryInterrupted([&] { sys.fdatasync(fd); });
    }
    return bytes;
}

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

std::optional<ssize_t>
Fallback::tryDirectIo(IoType, const std::shared_ptr<IFile> &, const std::shared_ptr<IBuffer> &, size_t,
                      hoff_t, hoff_t)
{
    if (!Context<Configuration>::get()->fallback()) {
        throw BackendDisabled();
    }
    return std::nullopt;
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

    if (!paramsValid(buffer, size, file_offset, buffer_offset) ||
        std::cmp_greater(size, std::numeric_limits<hoff_t>::max() - file_offset)) {
        throw std::invalid_argument("The selected file or buffer region is invalid");
    }

    DeviceGuard device_guard{buffer->getGpuId()};

    auto ptr     = Context<Sys>::get()->mmap(nullptr, chunk_size, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    auto deleter = [&](void *addr) { Context<Sys>::get()->munmap(addr, chunk_size); };
    unique_ptr<void, decltype(deleter)> bounce_buffer{ptr, deleter};
    auto                                stream_holder = bounce_stream_pool.getStream(buffer->getGpuId());
    hipStream_t                         stream        = stream_holder->stream;

    FallbackFileIo file_io{*Context<Sys>::get(), *file};
    ssize_t        total_io_bytes = 0;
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
                    io_bytes = file_io.transfer(type, bounce_buffer.get(), count, offset);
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
                    io_bytes = file_io.transfer(type, bounce_buffer.get(), count, offset);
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
Fallback::driver_state_teardown()
{
    bounce_stream_pool.clear();
}
