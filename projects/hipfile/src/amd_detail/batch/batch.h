/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hipfile.h"
#include "thread-safety.h"

#include <chrono>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace hipFile {
class IBuffer;
}
namespace hipFile {
class IFile;
}
namespace hipFile {
class ITaskGroup;
}

namespace hipFile {

struct InvalidBatchHandle : public std::invalid_argument {
    InvalidBatchHandle() : std::invalid_argument{"Invalid batch handle"}
    {
    }
};

struct BatchFull : public std::invalid_argument {
    BatchFull() : std::invalid_argument{"Not enough room in batch"}
    {
    }
};

struct InvalidStateTransition : public std::logic_error {
    InvalidStateTransition(const char *from, const char *to);
};

namespace batchOperationState {

    struct Waiting;
    struct Pending;
    struct Running;
    struct Complete;
    struct Canceled;
    struct Invalid;
    struct Timeout;
    struct Failed;

    template <class Derived> struct StateBase {
        // Every state must also define:
        //     static constexpr bool isTerminal() noexcept;
        // which is true when the operation has reached a final state and will
        // never run again. It is static so that it can be queried on a state
        // type that is not default constructible.
        //
        // and a noexcept ret(), static or not, that returns the operation's
        // result as an ssize_t: the number of bytes transferred, a negative
        // error, or 0 when the state has neither.

        template <class To> [[noreturn]] To transitionTo(const To &to) const
        {
            throw InvalidStateTransition{self().name(), to.name()};
        }

    private:
        // Only Derived can construct its base, so a state can't name the
        // wrong class, as in struct Pending : StateBase<Waiting>. A state
        // must declare a constructor, since an aggregate would construct its
        // base from outside the class
        StateBase() = default;
        friend Derived;

        const Derived &self() const noexcept
        {
            return static_cast<const Derived &>(*this);
        }
    };

    struct Waiting : StateBase<Waiting> {
        using StateBase<Waiting>::transitionTo;

        Waiting() = default;

        const char *name() const noexcept
        {
            return "hipFileWaiting";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFileWaiting;
        }

        static constexpr bool isTerminal() noexcept
        {
            return false;
        }

        [[nodiscard]] static constexpr ssize_t ret() noexcept
        {
            return 0;
        }

        Pending transitionTo(const Pending &next) const;
        Invalid transitionTo(const Invalid &next) const;
        Failed  transitionTo(const Failed &next) const;
    };

    struct Pending : StateBase<Pending> {
        using StateBase<Pending>::transitionTo;

        Pending() = default;

        const char *name() const noexcept
        {
            return "hipFilePending";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFilePending;
        }

        static constexpr bool isTerminal() noexcept
        {
            return false;
        }

        [[nodiscard]] static constexpr ssize_t ret() noexcept
        {
            return 0;
        }

        Running  transitionTo(const Running &next) const;
        Canceled transitionTo(const Canceled &next) const;
        Failed   transitionTo(const Failed &next) const;
    };

    struct Running : StateBase<Running> {
        using StateBase<Running>::transitionTo;

        Running() = default;

        const char *name() const noexcept
        {
            return "hipFileRunning";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFilePending;
        }

        static constexpr bool isTerminal() noexcept
        {
            return false;
        }

        [[nodiscard]] static constexpr ssize_t ret() noexcept
        {
            return 0;
        }

        Complete transitionTo(const Complete &next) const;
        Failed   transitionTo(const Failed &next) const;
        Timeout  transitionTo(const Timeout &next) const;
    };

    struct Complete : StateBase<Complete> {
        using StateBase<Complete>::transitionTo;

        explicit Complete(ssize_t _num_bytes) : num_bytes{_num_bytes}
        {
        }

        const char *name() const noexcept
        {
            return "hipFileComplete";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFileComplete;
        }

        static constexpr bool isTerminal() noexcept
        {
            return true;
        }

        ssize_t ret() const noexcept
        {
            return num_bytes;
        }

        Failed transitionTo(const Failed &next) const;

        ssize_t num_bytes;
    };

    struct Canceled : StateBase<Canceled> {
        using StateBase<Canceled>::transitionTo;

        Canceled() = default;

        const char *name() const noexcept
        {
            return "hipFileCanceled";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFileCanceled;
        }

        static constexpr bool isTerminal() noexcept
        {
            return true;
        }

        [[nodiscard]] static constexpr ssize_t ret() noexcept
        {
            return 0;
        }

        Canceled transitionTo(const Canceled &) const;
        Failed   transitionTo(const Failed &next) const;
    };

    struct Invalid : StateBase<Invalid> {
        using StateBase<Invalid>::transitionTo;

        Invalid() = default;

        const char *name() const noexcept
        {
            return "hipFileInvalid";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFileInvalid;
        }

        static constexpr bool isTerminal() noexcept
        {
            return true;
        }

        [[nodiscard]] static constexpr ssize_t ret() noexcept
        {
            return 0;
        }

        Failed transitionTo(const Failed &next) const;
    };

    struct Timeout : StateBase<Timeout> {
        using StateBase<Timeout>::transitionTo;

        Timeout() = default;

        const char *name() const noexcept
        {
            return "hipFileTimeout";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFileTimeout;
        }

        static constexpr bool isTerminal() noexcept
        {
            return true;
        }

        [[nodiscard]] static constexpr ssize_t ret() noexcept
        {
            return 0;
        }

        Failed transitionTo(const Failed &next) const;
    };

    struct Failed : StateBase<Failed> {
        using StateBase<Failed>::transitionTo;

        explicit Failed(ssize_t _error) : error{_error}
        {
        }

        const char *name() const noexcept
        {
            return "hipFileFailed";
        }

        hipFileStatus_t toPublic() const noexcept
        {
            return hipFileFailed;
        }

        static constexpr bool isTerminal() noexcept
        {
            return true;
        }

        ssize_t ret() const noexcept
        {
            return error;
        }

        Failed transitionTo(const Failed &next) const;

        ssize_t error;
    };

    using OperationState =
        std::variant<Waiting, Pending, Running, Complete, Canceled, Invalid, Timeout, Failed>;
}

/// @brief Represents a single IO Request
class IBatchOperation {
public:
    virtual ~IBatchOperation() = default;

    /// @brief Mark the operation as accepted and ready to run.
    virtual void markPending() = 0;

    /// @brief Cancel the operation if it can be transitioned to Canceled; otherwise no-op.
    /// @return True if the operation is Canceled and will not run, false otherwise.
    virtual bool tryCancel() = 0;

    /// @brief Execute the operation.
    virtual void run() noexcept = 0;

    /// @brief Record an internal execution failure on the operation.
    virtual void recordInternalError() = 0;

    /// @brief Return a snapshot of the operation event state.
    virtual hipFileIOEvents_t event() const = 0;
};

/// @brief Represents a single IO Request
class BatchOperation : public IBatchOperation {
public:
    // Don't allow copying
    BatchOperation(const BatchOperation &)            = delete;
    BatchOperation &operator=(const BatchOperation &) = delete;

    // Don't allow moving
    BatchOperation(BatchOperation &&)            = delete;
    BatchOperation &operator=(BatchOperation &&) = delete;
    ~BatchOperation() override                   = default;

    /// @brief Create an operation to handle and track an IO request.
    /// @param [in] params IO parameters
    /// @param [in] buffer Buffer corresponding to params->u.batch.devPtr_base
    /// @param [in] file File corresponding params->fh
    BatchOperation(std::unique_ptr<const hipFileIOParams_t> params, std::shared_ptr<IBuffer> buffer,
                   std::shared_ptr<IFile> file);

    /// @brief Mark the operation as accepted and ready to run.
    void markPending() override HIPFILE_REQUIRES(!state_mutex);

    /// @brief Cancel the operation if it can be transitioned to Canceled; otherwise no-op.
    /// @return True if the operation now has Canceled state, false otherwise.
    bool tryCancel() override HIPFILE_REQUIRES(!state_mutex);

    /// @brief Execute the operation.
    void run() noexcept override HIPFILE_REQUIRES(!state_mutex);

    /// @brief Record an internal execution failure on the operation.
    void recordInternalError() override HIPFILE_REQUIRES(!state_mutex);

    /// @brief Return a snapshot of the operation event state.
    hipFileIOEvents_t event() const override HIPFILE_REQUIRES(!state_mutex);

private:
    /// @brief A copy of the params provided by the application.
    /// @internal Keep this listed at the top of BatchOperation.
    const std::unique_ptr<const hipFileIOParams_t> io_params;

    /// @brief Guards the operation state.
    mutable Mutex state_mutex;

    /// @brief A reference to the specified Buffer.
    ///
    /// Not guarded by state_mutex. It's only reset by the move to a terminal state, and
    /// once the operation is Running, only the thread running it makes that move, so
    /// run() reads it without the lock.
    std::shared_ptr<IBuffer> buffer;

    /// @brief A reference to the specified registered File. As buffer.
    std::shared_ptr<IFile> file;

    /// @brief Current operation state.
    batchOperationState::OperationState state HIPFILE_GUARDED_BY(state_mutex){batchOperationState::Waiting{}};

    /// @brief Move to the next operation state.
    template <class Next> void transitionTo(Next next) HIPFILE_REQUIRES(state_mutex);
};

using BatchOperations = std::vector<std::shared_ptr<IBatchOperation>>;

///
/// @internal
/// @brief Point in time after which a batch status wait gives up.
///
/// An empty optional means the caller is willing to wait indefinitely.
///
using BatchDeadline = std::optional<std::chrono::steady_clock::time_point>;

///
/// @internal
/// @brief Convert a caller supplied timeout into a `BatchDeadline`.
///
/// @param [in] timeout Relative timeout, or `nullptr` to wait indefinitely.
/// @param [in] now Current time used to calculate the deadline.
///
/// @return The absolute deadline, or an empty optional when @p timeout is `nullptr`.
/// @throws std::invalid_argument if @p timeout is not a normalized, non-negative duration.
///
BatchDeadline
makeBatchDeadline(const struct timespec                             *timeout,
                  std::chrono::time_point<std::chrono::steady_clock> now = std::chrono::steady_clock::now());

class IBatchContext {
public:
    static constexpr unsigned MAX_SIZE = 128;

    virtual ~IBatchContext()                                             = default;
    virtual unsigned               getCapacity() const noexcept          = 0;
    virtual void                   submitOperations(BatchOperations ops) = 0;
    [[nodiscard]] virtual unsigned getStatus(unsigned min_nr, std::span<hipFileIOEvents_t> events,
                                             BatchDeadline deadline)     = 0;
    virtual void                   cancelOperations()                    = 0;
    virtual void                   cancelOperationsAndWait()             = 0;
};

class BatchContext : public IBatchContext, public std::enable_shared_from_this<BatchContext> {
public:
    // Don't allow copying
    BatchContext(const BatchContext &)            = delete;
    BatchContext &operator=(const BatchContext &) = delete;

    // Don't allow moving
    BatchContext(BatchContext &&)            = delete;
    BatchContext &operator=(BatchContext &&) = delete;

    ~BatchContext() override;

    ///
    /// @brief Return the max number of concurrent operations supported by this BatchContext.
    ///
    /// @return The max number of concurrent operations that can be processed by this BatchContext.
    /// @note This may not exceed the value returned by `MAX_SIZE`.
    unsigned getCapacity() const noexcept override;

    ///
    /// @brief Submit one or more operations to this Context.
    /// @param [in] ops Operations to enqueue.
    ///
    /// @note This is an All or None operation.
    ///
    void submitOperations(BatchOperations ops) override HIPFILE_REQUIRES(!context_mutex);

    ///
    /// @brief Poll for completed operations from this Context.
    /// @param [in]  min_nr   Minimum number of events requested before returning.
    /// @param [out] events   Event output buffer. Its size is the most events returned.
    /// @param [in]  deadline Point in time to stop waiting, or empty to wait indefinitely.
    ///
    /// @return The number of events written to the start of @p events.
    /// @throws std::invalid_argument if @p events is empty, or @p min_nr exceeds
    ///         the size of @p events or the batch capacity.
    ///
    [[nodiscard]] unsigned getStatus(unsigned min_nr, std::span<hipFileIOEvents_t> events,
                                     BatchDeadline deadline) override HIPFILE_REQUIRES(!context_mutex);

    ///
    /// @brief Cancel outstanding operations from this Context.
    ///
    void cancelOperations() override HIPFILE_REQUIRES(!context_mutex);

    ///
    /// @brief Prevent future submissions, cancel outstanding operations, and wait for running ops.
    /// @note This is the terminal cleanup operation used when destroying a Context.
    ///
    void cancelOperationsAndWait() override HIPFILE_REQUIRES(!context_mutex);

private:
    const unsigned capacity;

    /// Per-Context mutex to limit access to one caller at a time.
    /// Every critical section mutates submitted_ops or completed_ops, so all
    /// access is exclusive.
    mutable Mutex context_mutex;

    /// Wakes callers waiting for operations to become terminal.
    ConditionVariable status_cv;

    /// IO Operations that have been submitted, but not completed
    /// shared_ptr as it may need to be passed to a backend.
    std::unordered_set<std::shared_ptr<IBatchOperation>> submitted_ops HIPFILE_GUARDED_BY(context_mutex);

    /// IO operations that have been completed, but whose result has
    /// not been retrieved
    std::vector<std::shared_ptr<IBatchOperation>> completed_ops HIPFILE_GUARDED_BY(context_mutex);

    /// Task group used for all submitted operations owned by this context.
    /// Set by the constructor and never changed. The task group has its own lock.
    std::unique_ptr<ITaskGroup> task_group;

    /// Prevents operations from being submitted after destruction has begun.
    bool finished HIPFILE_GUARDED_BY(context_mutex) = false;

    BatchContext(unsigned capacity);

    ///
    /// @brief Cancel each submitted operation that can be canceled and move it
    ///        to completed_ops.
    ///
    void completeCanceledOperations() HIPFILE_REQUIRES(context_mutex);

    friend class BatchContextMap;
};

class BatchContextMap {
public:
    /*!
     * @brief Create a new batch context
     * @param capacity Maximum number of outstanding operations that this context can manage
     * @return An opaque handle used to reference this new batch context
     */
    hipFileBatchHandle_t createContext(unsigned capacity) HIPFILE_REQUIRES(!batch_mutex);

    /*!
     * @brief Destroy a batch context and release all associated resources
     * @param handle The handle for the batch context to destroy
     */
    void destroyContext(hipFileBatchHandle_t handle) HIPFILE_REQUIRES(!batch_mutex);

    /*!
     * @brief Get a batch context
     * @param handle The opaque handle associated with a batch context
     * @return A batch context
     */
    std::shared_ptr<IBatchContext> get(hipFileBatchHandle_t handle) HIPFILE_REQUIRES(!batch_mutex);

    /*!
     * @brief Clear the contents
     */
    void clear() HIPFILE_REQUIRES(!batch_mutex);

private:
    /// Mutex to protect the active context map
    mutable SharedMutex batch_mutex;

    /// batch context lookup table
    std::unordered_map<hipFileBatchHandle_t, std::shared_ptr<IBatchContext>> active_contexts
        HIPFILE_GUARDED_BY(batch_mutex);
};

}
