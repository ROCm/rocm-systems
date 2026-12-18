/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Mutexes and locks that Clang's thread safety analysis checks.
 *
 * With -Wthread-safety, Clang checks at compile time that code holds a
 * mutex wherever it reads or writes what the mutex guards, and that it
 * releases every mutex it takes. It only knows what a mutex or a lock
 * does from attributes on its declaration, and libstdc++'s mutexes and
 * locks have none, so the library uses these wrappers instead. Each
 * mutex is declared with what it guards, and each function that needs a
 * mutex held, or not held, says so:
 *
 *     mutable Mutex mutex;
 *     size_t        count HIPFILE_GUARDED_BY(mutex){0};
 *
 *     // Takes mutex, so the caller mustn't hold it
 *     size_t getCount() const HIPFILE_REQUIRES(!mutex);
 *     // Reads count, so the caller has to hold mutex
 *     bool   isEmpty() const HIPFILE_REQUIRES(mutex);
 *
 * A function that takes a mutex that's a member of its class has to
 * declare that it requires the mutex not to be held, as getCount() does
 * (-Wthread-safety-negative). Its callers in the same class have to
 * declare it too, but callers outside it don't.
 *
 * The analysis has gaps, so it doesn't replace ThreadSanitizer:
 *
 * - It doesn't check constructors and destructors, which can use what a
 *   mutex guards without holding it.
 * - A lambda doesn't know what its caller holds, so it can't use what
 *   a mutex guards. That's why ConditionVariable's waits take no
 *   predicate: the caller checks what it's waiting for in a loop.
 * - Calling a member function of a guarded variable, such as
 *   std::map::erase(), or through a pointer whose target is guarded,
 *   only counts as reading it, so a shared lock is enough for the
 *   analysis even when the function changes it.
 * - It identifies a mutex by the expression that names it, so it
 *   doesn't know when two pointers or references refer to the same
 *   one.
 * - It only checks the order of mutexes that are members of the same
 *   class, so the order of the library's locks is written down in
 *   AGENTS.md instead.
 *
 * https://clang.llvm.org/docs/ThreadSafetyAnalysis.html describes the
 * attributes. GCC doesn't have them, so the macros are empty there, and
 * the wrappers are only the standard library's mutexes. */

#pragma once

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <shared_mutex>

/* These have to be macros: they expand to attributes, which are part of
 * a declaration, so a function can't supply them */
// NOLINTBEGIN(cppcoreguidelines-macro-usage)

/* clang-format off */
#ifdef __clang__
    #define HIPFILE_THREAD_ANNOTATION(x) __attribute__((x))
#else
    #define HIPFILE_THREAD_ANNOTATION(x)
#endif
/* clang-format on */

/* On a class: its objects are mutexes */
#define HIPFILE_CAPABILITY(name) HIPFILE_THREAD_ANNOTATION(capability(name))
/* On a class: its objects hold a mutex for as long as they live */
#define HIPFILE_SCOPED_CAPABILITY HIPFILE_THREAD_ANNOTATION(scoped_lockable)

/* On a member or global variable: reading it requires mutex to be held,
 * at least shared, and writing it requires mutex to be held
 * exclusively */
#define HIPFILE_GUARDED_BY(mutex) HIPFILE_THREAD_ANNOTATION(guarded_by(mutex))
/* On a pointer or smart pointer: as HIPFILE_GUARDED_BY, but for what it
 * points to rather than the pointer itself */
#define HIPFILE_PT_GUARDED_BY(mutex) HIPFILE_THREAD_ANNOTATION(pt_guarded_by(mutex))
/* On a mutex: when it's held with any of the others, it's taken after
 * them. It can be taken while they're held, but they can't be taken while
 * it is. */
#define HIPFILE_ACQUIRED_AFTER(...) HIPFILE_THREAD_ANNOTATION(acquired_after(__VA_ARGS__))

/* On a function: the caller has to hold the mutexes exclusively, or for
 * a negative capability, !mutex, not hold it at all */
#define HIPFILE_REQUIRES(...) HIPFILE_THREAD_ANNOTATION(requires_capability(__VA_ARGS__))
/* On a function: the caller has to hold the mutexes, at least shared */
#define HIPFILE_REQUIRES_SHARED(...) HIPFILE_THREAD_ANNOTATION(requires_shared_capability(__VA_ARGS__))
/* On a function: it takes the mutexes, exclusively or shared, and
 * returns with them held. Without arguments, on a member of a mutex, it
 * takes the mutex itself. */
#define HIPFILE_ACQUIRE(...)        HIPFILE_THREAD_ANNOTATION(acquire_capability(__VA_ARGS__))
#define HIPFILE_ACQUIRE_SHARED(...) HIPFILE_THREAD_ANNOTATION(acquire_shared_capability(__VA_ARGS__))
/* On a function: it releases the mutexes, which the caller holds
 * exclusively, or shared. Without arguments, on a member of a mutex, it
 * releases the mutex itself, and on a member of a lock, it releases the
 * mutex the lock holds, however it holds it. */
#define HIPFILE_RELEASE(...)        HIPFILE_THREAD_ANNOTATION(release_capability(__VA_ARGS__))
#define HIPFILE_RELEASE_SHARED(...) HIPFILE_THREAD_ANNOTATION(release_shared_capability(__VA_ARGS__))
/* On a function that returns a reference to a mutex: the mutex it
 * returns, so that callers can name it through the function */
#define HIPFILE_RETURN_CAPABILITY(mutex) HIPFILE_THREAD_ANNOTATION(lock_returned(mutex))

// NOLINTEND(cppcoreguidelines-macro-usage)

namespace hipFile {

/// @internal
/// @brief A std::mutex that the analysis knows is a mutex. Take it with a ScopedLock.
class HIPFILE_CAPABILITY("mutex") Mutex {
public:
    Mutex() noexcept = default;
    ~Mutex()         = default;

    Mutex(const Mutex &)            = delete;
    Mutex &operator=(const Mutex &) = delete;
    Mutex(Mutex &&)                 = delete;
    Mutex &operator=(Mutex &&)      = delete;

    void lock() HIPFILE_ACQUIRE()
    {
        mutex.lock();
    }

    void unlock() HIPFILE_RELEASE()
    {
        mutex.unlock();
    }

    /// @brief Lets HIPFILE_REQUIRES(!mutex) name the negative capability.
    ///
    /// It's only used in attributes, which never call it, so it isn't defined.
    const Mutex &operator!() const;

private:
    friend class ConditionVariable;

    std::mutex mutex;
};

/// @internal
/// @brief A std::shared_mutex that the analysis knows is a mutex.
///
/// Take it exclusively with a ScopedLock, or shared with a SharedLock.
class HIPFILE_CAPABILITY("mutex") SharedMutex {
public:
    SharedMutex()  = default;
    ~SharedMutex() = default;

    SharedMutex(const SharedMutex &)            = delete;
    SharedMutex &operator=(const SharedMutex &) = delete;
    SharedMutex(SharedMutex &&)                 = delete;
    SharedMutex &operator=(SharedMutex &&)      = delete;

    void lock() HIPFILE_ACQUIRE()
    {
        mutex.lock();
    }

    void unlock() HIPFILE_RELEASE()
    {
        mutex.unlock();
    }

    void lock_shared() HIPFILE_ACQUIRE_SHARED()
    {
        mutex.lock_shared();
    }

    void unlock_shared() HIPFILE_RELEASE_SHARED()
    {
        mutex.unlock_shared();
    }

    /// @brief As Mutex's
    const SharedMutex &operator!() const;

private:
    std::shared_mutex mutex;
};

/// @internal
/// @brief Holds a Mutex or a SharedMutex exclusively for as long as it lives,
///        like a std::scoped_lock of one mutex
template <typename M> class HIPFILE_SCOPED_CAPABILITY ScopedLock {
public:
    explicit ScopedLock(M &_mutex) HIPFILE_ACQUIRE(_mutex) : mutex(&_mutex)
    {
        _mutex.lock();
    }

    ~ScopedLock() HIPFILE_RELEASE()
    {
        mutex->unlock();
    }

    ScopedLock(const ScopedLock &)            = delete;
    ScopedLock &operator=(const ScopedLock &) = delete;
    ScopedLock(ScopedLock &&)                 = delete;
    ScopedLock &operator=(ScopedLock &&)      = delete;

private:
    M *mutex;
};

/// @internal
/// @brief Holds a SharedMutex shared for as long as it lives, like a
///        std::shared_lock that's never unlocked or moved
class HIPFILE_SCOPED_CAPABILITY SharedLock {
public:
    explicit SharedLock(SharedMutex &_mutex) HIPFILE_ACQUIRE_SHARED(_mutex) : mutex(&_mutex)
    {
        _mutex.lock_shared();
    }

    ~SharedLock() HIPFILE_RELEASE()
    {
        mutex->unlock_shared();
    }

    SharedLock(const SharedLock &)            = delete;
    SharedLock &operator=(const SharedLock &) = delete;
    SharedLock(SharedLock &&)                 = delete;
    SharedLock &operator=(SharedLock &&)      = delete;

private:
    SharedMutex *mutex;
};

/// @internal
/// @brief A std::condition_variable that waits with a Mutex
class ConditionVariable {
public:
    ConditionVariable()  = default;
    ~ConditionVariable() = default;

    ConditionVariable(const ConditionVariable &)            = delete;
    ConditionVariable &operator=(const ConditionVariable &) = delete;
    ConditionVariable(ConditionVariable &&)                 = delete;
    ConditionVariable &operator=(ConditionVariable &&)      = delete;

    /// @brief Release mutex, wait to be notified, and take mutex back before returning
    ///
    /// It can also return without being notified, so call it in a loop that checks
    /// what it's waiting for. To the analysis, mutex is held throughout.
    ///
    /// noexcept, since if the wait threw, the std::unique_lock would release mutex,
    /// and then so would the caller's lock.
    void wait(Mutex &mutex) noexcept HIPFILE_REQUIRES(mutex)
    {
        // Adopts the mutex the caller holds, for the wait, and gives it
        // back without releasing it
        std::unique_lock<std::mutex> lock(mutex.mutex, std::adopt_lock);
        changed.wait(lock);
        (void)lock.release();
    }

    /// @brief As wait(), but gives up at deadline
    /// @return std::cv_status::timeout if it returned because deadline passed
    template <typename Clock, typename Duration>
    std::cv_status waitUntil(Mutex &mutex, const std::chrono::time_point<Clock, Duration> &deadline) noexcept
        HIPFILE_REQUIRES(mutex)
    {
        std::unique_lock<std::mutex> lock(mutex.mutex, std::adopt_lock);
        const auto                   status = changed.wait_until(lock, deadline);
        (void)lock.release();
        return status;
    }

    void notify_one() noexcept
    {
        changed.notify_one();
    }

    void notify_all() noexcept
    {
        changed.notify_all();
    }

private:
    std::condition_variable changed;
};

}
