/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "async.h"
#include "asyncop-fallback.h"
#include "backend.h"
#include "buffer.h"
#include "context.h"
#include "hip.h"
#include "stats.h"
#include "sys.h"

#include <cstdint>
#include <memory>
#include <new>
#include <syslog.h>
#include <variant>

namespace hipFile {
class IFile;
}
namespace hipFile {
class IStream;
}
namespace hipFile {
enum class IoType;
}

using namespace hipFile;

AsyncOpFallback::AsyncOpFallback(IoType _io_type, std::shared_ptr<IFile> _file,
                                 std::shared_ptr<IBuffer> _buffer, std::shared_ptr<IStream> _stream,
                                 size_t *_size, hoff_t *_file_offset, hoff_t *_buffer_offset,
                                 ssize_t *_bytes_transferred)
    : AsyncOp{_io_type, std::move(_file), std::move(_buffer), std::move(_stream),
              _size,    _file_offset,     _buffer_offset,     _bytes_transferred},
      submitted_size{std::min(*_size, hipFile::getMaxRwCount())}, chunk_bytes_copied{},
      gpu_buffer{buffer->getBuffer()}, bounce_buffer_host_ptr{stream->asyncBufferHostPtr()},
      bounce_buffer_dev_ptr{stream->asyncBufferDevPtr()}, bounce_buffer_size{stream->asyncBufferSize()}
{
}

void *
AsyncOpFallback::devPtr()
{
    return Context<Hip>::get()->hipHostGetDevicePointer(this, 0);
}

AsyncOpFallback::~AsyncOpFallback()
{
}

void
AsyncOpFallback::startStats()
{
    if (io_tracker) {
        return;
    }
    io_tracker = std::make_unique<StatsIoTracker>(io_type, StatsBackend::Fallback, file, buffer,
                                                  std::get<size_t>(size), std::get<const hoff_t>(file_offset),
                                                  std::get<const hoff_t>(buffer_offset));
}

void
AsyncOpFallback::finish()
{
    if (!io_tracker) {
        return;
    }
    // One record for the whole transfer, however many chunks it took.
    if (bytes_transferred_internal >= 0) {
        io_tracker->complete(static_cast<uint64_t>(bytes_transferred_internal));
    }
    else {
        Context<StatsCollection>::get()->error(io_type, StatsBackend::Fallback, std::get<size_t>(size),
                                               buffer->getGpuId());
    }
    io_tracker.reset();
}

void *
AsyncOpFallback::operator new(size_t size_)
{
    try {
        return Context<Hip>::get()->hipHostMalloc(size_, 0);
    }
    catch (...) {
        throw std::bad_alloc{};
    }
}

void
AsyncOpFallback::operator delete(void *ptr) noexcept
{
    try {
        Context<Hip>::get()->hipHostFree(ptr);
    }
    catch (...) {
        Context<Sys>::get()->syslog(LOG_CRIT, "Freeing AsyncOpFallback failed.");
    }
}
