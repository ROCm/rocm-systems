/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "async.h"
#include "backend.h"
#include "context.h"
#include "hip.h"
#include "hipfile.h"
#include "stream.h"
#include "sys.h"
#include "thread-pool.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <syslog.h>
#include <utility>

namespace hipFile {
class IBuffer;
}
namespace hipFile {
class IFile;
}
namespace hipFile {
enum class IoType;
}

namespace hipFile {

static void
releaseStream(uint64_t *signal_slot) noexcept
{
    if (signal_slot) {
        std::atomic_ref<uint64_t>{*signal_slot}.fetch_add(1, std::memory_order_release);
    }
}

AsyncMonitor::AsyncMonitor() : AsyncMonitor{std::make_unique<ThreadPool>()}
{
}

AsyncMonitor::AsyncMonitor(std::unique_ptr<IThreadPool> _pool)
    : is_finished{false}, pool{std::move(_pool)}, tasks{pool->makeTaskGroup()}
{
    thread = std::thread(&AsyncMonitor::completion_thread, this);
}

AsyncMonitor::~AsyncMonitor()
{
    // Pool tasks point at ops this monitor owns, so let them finish before anything is torn down.
    tasks->wait();
    {
        std::lock_guard<std::mutex> lock{mutex};
        is_finished = true;
    }
    cv.notify_one();
    thread.join();
    if (submitted_ops.size() > 0) {
        Context<Sys>::get()->syslog(LOG_CRIT,
                                    "Async state is being destructed while operations are outstanding.");
    }
}

void
AsyncMonitor::addOp(std::shared_ptr<AsyncOp> op)
{
    std::lock_guard<std::mutex> lock{mutex};
    submitted_ops.insert({op.get(), std::move(op)});
}

void
AsyncMonitor::completeOp(AsyncOp *op)
{
    {
        std::lock_guard<std::mutex> lock{mutex};
        if (auto found = submitted_ops.find(op); found == submitted_ops.end()) {
            throw std::invalid_argument("Op does not appear in submitted_ops");
        }
        op->file.reset();
        op->buffer.reset();
        completed_ops.push_back(op);
    }
    cv.notify_one();
}

void
AsyncMonitor::runTask(std::function<void()> task)
{
    tasks->run(std::move(task));
}

void
AsyncMonitor::completion_thread()
{
    while (true) {
        std::unique_lock<std::mutex> lock{mutex};
        if (!completed_ops.empty()) {
            AsyncOp *op{completed_ops.back()};
            completed_ops.pop_back();
            auto nh = submitted_ops.extract(op);
            // Lock needs to be released before destructor runs, as hipHostFree calls hipDeviceSynchronize.
            // If another host function is running completeOp and waiting for the lock, this would cause
            // deadlock.
            lock.unlock();
        }
        else if (!is_finished) {
            cv.wait(lock, [this] { return is_finished || !completed_ops.empty(); });
        }
        else {
            break;
        }
    }
}

AsyncOp::AsyncOp(IoType _io_type, std::shared_ptr<IFile> _file, std::shared_ptr<IBuffer> _buffer,
                 std::shared_ptr<IStream> _stream, size_t *_size, hoff_t *_file_offset,
                 hoff_t *_buffer_offset, ssize_t *_bytes_transferred)
    : io_type{_io_type}, file{std::move(_file)}, buffer{std::move(_buffer)}, stream{std::move(_stream)},

      size{stream->fixedIOSize() ? std::variant<size_t, size_t *>{std::min(*_size, hipFile::getMaxRwCount())}
                                 : std::variant<size_t, size_t *>{_size}},
      file_offset{stream->fixedFileOffset() ? std::variant<const hoff_t, hoff_t *>{*_file_offset}
                                            : std::variant<const hoff_t, hoff_t *>{_file_offset}},
      buffer_offset{stream->fixedBufferOffset() ? std::variant<const hoff_t, hoff_t *>{*_buffer_offset}
                                                : std::variant<const hoff_t, hoff_t *>{_buffer_offset}},
      bytes_transferred{_bytes_transferred}, bytes_transferred_internal{0},
      submitted_size{std::min(*_size, hipFile::getMaxRwCount())}, signal_slot{stream->signalSlot()},
      offload_state{std::make_shared<AsyncOffloadState>()}
{
}

AsyncCallback::AsyncCallback(AsyncOp &op) : state{op.offload_state}, is_live{false}
{
    std::unique_lock<std::mutex> lock{state->mutex};
    state->changed.wait(lock, [this] { return !state->busy; });
    if (!state->abandoned) {
        state->active++;
        is_live = true;
    }
}

AsyncCallback::~AsyncCallback()
{
    if (!is_live) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock{state->mutex};
        state->active--;
    }
    state->changed.notify_all();
}

bool
AsyncOp::join()
{
    std::unique_lock<std::mutex> lock{offload_state->mutex};
    offload_state->changed.wait(lock, [this] { return !offload_state->busy; });
    return !offload_state->abandoned;
}

void
AsyncOp::offload(Work work)
{
    bool start{false};
    if (work) {
        std::unique_lock<std::mutex> lock{offload_state->mutex};
        offload_state->changed.wait(lock, [this] { return !offload_state->busy; });
        if (!offload_state->abandoned) {
            offload_state->busy = true;
            start               = true;
        }
    }
    if (!start) {
        // An abandoned op is marked failed before the stream is released, under the lock abandon() sets
        // the flag under, so that a copy kernel the stream reaches next does nothing.
        std::lock_guard<std::mutex> lock{offload_state->mutex};
        if (offload_state->abandoned) {
            bytes_transferred_internal = -hipFileInternalError;
        }
        releaseStream(signal_slot);
        return;
    }

    // The stream is released before busy clears, so the stream, which owns the slot, is still alive: the
    // op holds it, and the op is only freed after a join(). The last step uses only the shared state.
    //
    // The task must not wait on the thread that is submitting the op. That thread can be blocked in HIP
    // behind a device synchronize, which waits for this stream, which waits for this task.
    auto task = [op = this, state = offload_state, slot = signal_slot, work] {
        bool run{false};
        {
            std::lock_guard<std::mutex> lock{state->mutex};
            run = !state->abandoned;
        }
        if (run) {
            try {
                work(op);
            }
            catch (...) {
                op->bytes_transferred_internal = -hipFileInternalError;
            }
        }
        {
            // As above: if the op was abandoned, before or during the work, mark it failed before the
            // stream is released. The op is still alive here, since busy is set.
            std::lock_guard<std::mutex> lock{state->mutex};
            if (state->abandoned) {
                op->bytes_transferred_internal = -hipFileInternalError;
            }
            releaseStream(slot);
            state->busy = false;
        }
        state->changed.notify_all();
    };

    try {
        Context<AsyncMonitor>::get()->runTask(task);
    }
    catch (...) {
        // The work can't be handed to the pool. Don't run it here: this is a host function, which must
        // not make HIP calls, and the work may. Fail the transfer and release the stream.
        bytes_transferred_internal = -hipFileInternalError;
        releaseStream(signal_slot);
        {
            std::lock_guard<std::mutex> lock{offload_state->mutex};
            offload_state->busy = false;
        }
        offload_state->changed.notify_all();
    }
}

void
AsyncOp::abandon()
{
    std::unique_lock<std::mutex> lock{offload_state->mutex};
    offload_state->abandoned = true;
    offload_state->changed.notify_all();
    offload_state->changed.wait(lock, [this] { return !offload_state->busy && offload_state->active == 0; });
    // Nothing else writes the op from here on. The copy kernels read this and do nothing.
    bytes_transferred_internal = -hipFileInternalError;
}

void
AsyncOp::enqueueOffload(void (*fn)(void *), void *fn_arg)
{
    auto        hip        = Context<Hip>::get();
    hipStream_t hip_stream = stream->getHipStream();

    hip->hipLaunchHostFunc(hip_stream, fn, fn_arg);

    // fn is queued, so it will bump the slot once; reserve the value that bump produces.
    if (signal_slot) {
        uint64_t target = stream->nextSignalTarget();
        try {
            hip->hipStreamWaitValue64(hip_stream, signal_slot, target, hipStreamWaitValueGte, UINT64_MAX);
            return;
        }
        catch (...) {
            Context<Sys>::get()->syslog(
                LOG_WARNING, "Unable to queue a stream wait value; holding the stream with a host function.");
        }
    }
    try {
        hip->hipLaunchHostFunc(hip_stream, async_io_join, this);
    }
    catch (...) {
        // Nothing holds the stream for fn's work. Stop the op while the caller still holds the stream
        // lock, so that work is over before another op that shares the stream's buffers can be queued.
        abandon();
        throw;
    }
}

AsyncOp::~AsyncOp()
{
}

}

extern "C" {
void
async_io_cleanup(void *userargs)
{
    using namespace hipFile;
    auto op = static_cast<AsyncOp *>(userargs);
    // Held until the result is written, so that abandon() waits for it. It doesn't point into the op,
    // which completeOp() hands off to be freed.
    AsyncCallback callback{*op};
    ssize_t      *bytes_transferred          = nullptr;
    ssize_t       bytes_transferred_internal = 0;
    bool          publish                    = false;
    if (callback.live()) {
        bytes_transferred          = op->bytes_transferred;
        bytes_transferred_internal = op->bytes_transferred_internal;
        publish                    = op->write_result && op->committed;
        op->finish();
    }
    try {
        Context<AsyncMonitor>::get()->completeOp(op);
    }
    catch (...) {
        // Nothing may escape into the HIP runtime, which called this.
        if (publish) {
            *bytes_transferred = -hipFileInternalError;
        }
        return;
    }
    if (publish) {
        *bytes_transferred = bytes_transferred_internal;
    }
}

void
async_io_join(void *userargs)
{
    (void)static_cast<hipFile::AsyncOp *>(userargs)->join();
}
}
