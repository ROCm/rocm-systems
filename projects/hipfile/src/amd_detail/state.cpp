/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "backend/fallback.h"
#include "backend/fastpath.h"
#include "backend/host.h"
#include "batch/batch.h"
#include "buffer.h"
#include "configuration.h"
#include "context.h"
#include "file.h"
#include "state.h"
#include "stream.h"
#include "sys.h"

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <syslog.h>
#include <unordered_map>
#include <utility>

using namespace std;

namespace hipFile {
struct Backend;
}

namespace hipFile {

DriverState::DriverState() : ref_count{0}
{
    this->file_map   = std::make_unique<FileMap>();
    this->batch_map  = std::make_unique<BatchContextMap>();
    this->buffer_map = std::make_unique<BufferMap>();
    this->stream_map = std::make_unique<StreamMap>();
}

DriverState::~DriverState()
{
}

//
// Batch interface
//

hipFileBatchHandle_t
DriverState::createBatchContext(unsigned capacity)
{
    return batch_map->createContext(capacity);
}

void
DriverState::destroyBatchContext(hipFileBatchHandle_t handle)
{
    batch_map->destroyContext(handle);
}

std::shared_ptr<IBatchContext>
DriverState::getBatchContext(hipFileBatchHandle_t handle)
{
    return batch_map->get(handle);
}

//
// Buffer interface
//

void
DriverState::registerBuffer(const void *buf, size_t length, int flags)
{
    unique_lock<shared_mutex> ulock{state_mutex};

    // For NVIDIA cuFile compatibility, implicitly "initialize"
    // the driver if it's currently uninitialized
    if (ref_count == 0) {
        ref_count++;
    }

    buffer_map->registerBuffer(buf, length, flags);
}

void
DriverState::deregisterBuffer(const void *buf)
{
    unique_lock<shared_mutex> ulock{state_mutex};

    if (ref_count == 0) {
        throw DriverNotInitialized();
    }

    buffer_map->deregisterBuffer(buf);
}

shared_ptr<IBuffer>
DriverState::getRegisteredBuffer(const void *buf)
{
    shared_lock<shared_mutex> slock{state_mutex};

    if (ref_count == 0) {
        throw DriverNotInitialized();
    }

    return buffer_map->getRegisteredBuffer(buf);
}

shared_ptr<IBuffer>
DriverState::getBuffer(const void *buf)
{
    // NOTE: This mutex only protects the map, so we'll
    //       also need to protect the data
    shared_lock<shared_mutex> slock{state_mutex};

    return buffer_map->getBuffer(buf);
}

//
// File interface
//

hipFileHandle_t
DriverState::registerFile(UnregisteredFile &&uf)
{
    unique_lock<shared_mutex> ulock{state_mutex};

    // For NVIDIA cuFile compatibility, implicitly "initialize"
    // the driver if it's currently uninitialized
    if (ref_count == 0) {
        ref_count++;
    }

    return file_map->registerFile(std::move(uf));
}

void
DriverState::deregisterFile(hipFileHandle_t fh)
{
    unique_lock<shared_mutex> ulock{state_mutex};

    if (ref_count == 0) {
        throw DriverNotInitialized();
    }

    file_map->deregisterFile(fh);
}

shared_ptr<IFile>
DriverState::getFile(hipFileHandle_t fh)
{
    // NOTE: This mutex only protects the map, so we'll
    //       also need to protect the data
    shared_lock<shared_mutex> slock{state_mutex};

    if (ref_count == 0) {
        throw DriverNotInitialized();
    }

    return file_map->getFile(fh);
}

//
// Stream interface
//

void
DriverState::registerStream(const hipStream_t hip_stream, uint32_t flags)
{
    // Built outside state_mutex: it makes HIP calls. Two threads registering the same stream both build one,
    // and the second to insert it gets "already registered".
    auto stream = StreamMap::makeRegisteredStream(hip_stream, flags);
    if (!stream) {
        return;
    }

    unique_lock<shared_mutex> ulock{state_mutex};
    stream_map->registerStream(std::move(stream));
}

void
DriverState::deregisterStream(const hipStream_t hip_stream)
{
    shared_ptr<IStream> stream;
    {
        unique_lock<shared_mutex> ulock{state_mutex};
        stream = stream_map->deregisterStream(hip_stream);
    }
    // Drain outside state_mutex: it waits on in-flight IO, which must not hold the global lock.
    if (stream) {
        stream->drainAndRelease();
    }
}

//
// Buffer and file calls
//
// These are for reducing the number of lock calls and are implemented
// as needed for the hipFile code
//

file_buffer_pair
DriverState::getFileAndBuffer(hipFileHandle_t fh, const void *buf)
{
    // NOTE: This mutex only protects the map, so we'll
    //       also need to protect the data
    shared_lock<shared_mutex> slock{state_mutex};

    if (ref_count == 0) {
        throw DriverNotInitialized();
    }

    return {file_map->getFile(fh), buffer_map->getBuffer(buf)};
}

//
// Buffer and file and stream calls
//

file_buffer_stream_tuple
DriverState::getFileBufferAndStream(hipFileHandle_t fh, const void *buf, hipStream_t hipStream)
{
    shared_ptr<IFile>   file;
    shared_ptr<IBuffer> buffer;
    shared_ptr<IStream> stream;
    {
        shared_lock<shared_mutex> slock{state_mutex};

        if (ref_count == 0) {
            throw DriverNotInitialized();
        }

        file   = file_map->getFile(fh);
        buffer = buffer_map->getBuffer(buf);
        if (!isDefaultStream(hipStream)) {
            stream = stream_map->findStream(hipStream);
        }
    }

    // Built outside state_mutex: it makes HIP calls.
    if (isDefaultStream(hipStream)) {
        stream = StreamMap::makeDefaultStream(hipStream);
    }
    else if (!stream) {
        // An unregistered stream runs the transfer transiently, without being registered, as cuFile
        // does. Nothing is keyed to the handle, so a later stream that reuses the handle value can't
        // pick up stale state.
        stream = StreamMap::makeTransientStream(hipStream);
    }

    return {std::move(file), std::move(buffer), std::move(stream)};
}

//
// Reference counts
//

void
DriverState::incrRefCount()
{
    unique_lock<shared_mutex> ulock{state_mutex};

    ref_count++;
}

void
DriverState::decrRefCount()
{
    // What the driver held when the count reached zero. It's released after
    // state_mutex is, since releasing it waits for batch operations, closes
    // files, and makes HIP calls. Declared in this order so that buffers are
    // released before files if the teardown throws.
    unique_ptr<FileMap>       old_file_map;
    unique_ptr<BufferMap>     old_buffer_map;
    BatchContextMap::Contexts old_batch_contexts;

    {
        unique_lock<shared_mutex> ulock{state_mutex};

        // Check and decrement under the same lock, so that concurrent callers
        // can't both see a count of one and both decrement it
        if (ref_count == 0) {
            throw DriverNotInitialized();
        }

        if (ref_count == 1) {
            // Swap in empty maps, so that registrations made once the lock is
            // released go into the new ones. Allocate them first, so that a
            // failure leaves the state unchanged.
            auto new_file_map   = std::make_unique<FileMap>();
            auto new_buffer_map = std::make_unique<BufferMap>();
            old_file_map        = std::exchange(file_map, std::move(new_file_map));
            old_buffer_map      = std::exchange(buffer_map, std::move(new_buffer_map));

            // The batch map has its own lock, and is used without state_mutex,
            // so it's emptied rather than replaced
            old_batch_contexts = batch_map->detach();
        }

        ref_count--;
    }

    if (!old_file_map) {
        return;
    }

    for (const auto &entry : old_batch_contexts) {
        entry.second->cancelOperationsAndWait();
    }
    old_batch_contexts.clear();

    // Clear the maps before they're destroyed. Their destructors log entries
    // that are still in use, and in-flight I/O can still hold some.
    old_buffer_map->clear();
    old_file_map->clear();

    for (auto &backend : getBackends()) {
        try {
            backend->driver_state_teardown();
        }
        catch (...) {
            // Keep going, so the other backends are torn down too
            Context<Sys>::get()->syslog(LOG_ERR, "Unable to tear down a backend's driver state");
        }
    }
}

int64_t
DriverState::getRefCount() const
{
    shared_lock<shared_mutex> slock{state_mutex};

    return ref_count;
}

void
DriverState::ensureInitialized()
{
    unique_lock<shared_mutex> ulock{state_mutex};

    if (ref_count == 0) {
        ref_count++;
    }
}

std::vector<std::shared_ptr<Backend>>
DriverState::getBackends() const
{
    static bool once = [&]() {
        std::shared_ptr<Fallback> fallback_backend = std::make_shared<Fallback>();
        std::shared_ptr<Fastpath> fastpath_backend = std::make_shared<Fastpath>();
        std::shared_ptr<Host>     host_backend     = std::make_shared<Host>();
        fastpath_backend->register_fallback_backend(fallback_backend);
        backends.push_back(fallback_backend);
        backends.push_back(fastpath_backend);
        backends.push_back(host_backend);
        return true;
    }();
    (void)once;

    return backends;
}
}
