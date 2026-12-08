/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include "hipfile.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <sys/types.h>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

namespace hipFile {
class IBuffer;
}
namespace hipFile {
class IFile;
}
namespace hipFile {
class IStream;
}
namespace hipFile {
enum class IoType;
}
namespace hipFile {
class IThreadPool;
}
namespace hipFile {
class ITaskGroup;
}

namespace hipFile {

/// @brief Asynchronous IO doesn't support host buffers
struct AsyncHostBufferNotSupported : public std::invalid_argument {
    AsyncHostBufferNotSupported() : std::invalid_argument("Asynchronous IO doesn't support host buffers")
    {
    }
};

struct AsyncFailoverState {
    std::atomic<bool> fallback_needed{false};
};

// Shared by an op, its pool task, and its running host function, so that none of them touches the op
// in its last step.
struct AsyncOffloadState {
    enum class Phase {
        Submitting, // The op's stages are still being queued.
        Submitted,  // Every stage is queued.
        Abandoned,  // Submission failed. No work may start, and the caller's memory is off limits.
    };

    std::mutex              mutex;                    // Guards everything below.
    std::condition_variable changed;                  // Notified when anything below changes.
    bool                    busy{false};              // A pool task is queued or running.
    unsigned                active{0};                // Host functions of the op that are running.
    Phase                   phase{Phase::Submitting}; //
    // Pool tasks wait for the submission to finish before they do any work, so that a failed submission
    // leaves the file and the device buffer untouched. Only possible while wait values hold the stream
    // for them: a host function must never wait on the submitting thread, because HIP can run it on that
    // thread.
    bool hold_work{false};
};

class AsyncOp;

/// @brief Marks a host function as running on an op, for as long as it touches the op or the caller's
///        memory. Construction waits for the op's pool task, if it has one.
class AsyncCallback {
public:
    explicit AsyncCallback(AsyncOp &op);
    ~AsyncCallback();

    AsyncCallback(const AsyncCallback &)            = delete;
    AsyncCallback &operator=(const AsyncCallback &) = delete;
    AsyncCallback(AsyncCallback &&)                 = delete;
    AsyncCallback &operator=(AsyncCallback &&)      = delete;

    /// @return False if the op was abandoned. The host function must then leave the op's results and the
    ///         caller's memory alone.
    bool live() const
    {
        return is_live;
    }

private:
    std::shared_ptr<AsyncOffloadState> state;
    bool                               is_live;
};

class AsyncOp {
public:
    const IoType                         io_type;
    std::shared_ptr<IFile>               file;
    std::shared_ptr<IBuffer>             buffer;
    std::shared_ptr<IStream>             stream;
    std::variant<size_t, size_t *>       size;
    std::variant<const hoff_t, hoff_t *> file_offset;
    std::variant<const hoff_t, hoff_t *> buffer_offset;
    ssize_t *const                       bytes_transferred;
    ssize_t                              bytes_transferred_internal;
    std::shared_ptr<AsyncFailoverState>  failover{};
    bool                                 write_result{true};
    bool                                 committed{true};

    AsyncOp(const AsyncOp &)            = delete;
    AsyncOp &operator=(const AsyncOp &) = delete;
    AsyncOp(AsyncOp &&)                 = delete;
    AsyncOp &&operator=(AsyncOp &&)     = delete;
    virtual ~AsyncOp();

    AsyncOp(IoType ioType, std::shared_ptr<IFile> file, std::shared_ptr<IBuffer> buffer,
            std::shared_ptr<IStream> stream, size_t *size, hoff_t *file_offset, hoff_t *buffer_offset,
            ssize_t *bytes_transferred);

    /// @brief Called by the cleanup host function, before the result is published, when the op wasn't
    ///        abandoned
    virtual void finish()
    {
    }

    /// @brief Work that offload() runs on a pool thread. It must not throw, and must only touch the op,
    ///        its file, and hipFile's own buffers, never memory the caller passed in.
    using Work = void (*)(AsyncOp *);

    /// @brief Wait for the op's pool task, if it has one.
    /// @return False if the op was abandoned.
    bool join();

    /// @brief Run work on the async pool, then release the stream wait that follows this host function.
    ///        An offloading host function calls this exactly once, while it holds an AsyncCallback.
    /// @param work Null releases the stream at once, as does an abandoned op.
    void offload(Work work);

    /// @brief Tell the op that all of its stages are queued. Pool tasks that were waiting for the
    ///        submission to finish start their work.
    void markSubmitted();

    /// @brief Queue a host function that offloads work, followed by something that holds the stream
    ///        until that work finishes: a wait value on the stream's signal slot, or a host function
    ///        that blocks.
    /// @param fn     Host function. It must call offload() on this op exactly once.
    /// @param fn_arg Argument for fn
    /// @note The caller must hold the stream's lock.
    void enqueueOffload(void (*fn)(void *), void *fn_arg);

    /// @brief Stop an op whose submission failed. Once this returns, none of its pool tasks or host
    ///        functions is running, none will do any work, and its copy kernels that haven't started
    ///        will do nothing.
    void abandon();

private:
    friend class AsyncCallback;

    uint64_t *const                          signal_slot; // The stream's slot, or null. The stream owns it.
    const std::shared_ptr<AsyncOffloadState> offload_state;
};

class AsyncMonitor {
public:
    virtual ~AsyncMonitor();
    AsyncMonitor();
    explicit AsyncMonitor(std::unique_ptr<IThreadPool> pool);

    virtual void addOp(std::shared_ptr<AsyncOp> op);
    virtual void completeOp(AsyncOp *op);

    /// @brief Run a task on the async pool. Tasks run concurrently with each other.
    virtual void runTask(std::function<void()> task);

private:
    void                                                 completion_thread();
    std::unordered_map<void *, std::shared_ptr<AsyncOp>> submitted_ops;
    std::vector<AsyncOp *>                               completed_ops;
    std::thread                                          thread;
    std::mutex                                           mutex;
    std::condition_variable                              cv;
    bool                                                 is_finished;

    std::unique_ptr<IThreadPool> pool;  // Dedicated to async IO; not the batch pool.
    std::unique_ptr<ITaskGroup>  tasks; // From pool. Its tasks point at ops in submitted_ops.
};

}

extern "C" {
void async_io_cleanup(void *userargs);
/// @brief Host function that blocks until the op's pool task finishes. userargs is an AsyncOp *.
void async_io_join(void *userargs);
}
