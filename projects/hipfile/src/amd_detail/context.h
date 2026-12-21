/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "hipfile-warnings.h"
#include "stats.h"

#ifdef AIS_TESTING
#include <atomic>
#endif
#include <concepts>
#include <stdexcept>

#define HIPFILE_CONTEXT_DEFAULT_IMPL(T, Impl)                                                                \
    template <> struct ContextDefaultImpl<T> : ContextDefaultImplChecked<T, Impl> {}

namespace hipFile {

template <typename T> struct ContextOverride;

template <typename T, typename Impl>
    requires(std::derived_from<Impl, T>)
struct ContextDefaultImplChecked {
    using type = Impl;
};

template <typename T> struct ContextDefaultImpl : ContextDefaultImplChecked<T, T> {};
HIPFILE_CONTEXT_DEFAULT_IMPL(IStatsServer, StatsServer);

template <typename T> struct Context {
    using DefaultImpl = typename ContextDefaultImpl<T>::type;
    static_assert(std::is_base_of_v<T, DefaultImpl>, "ContextDefaultImpl<T>::type must derive from T");
    Context()                           = delete;
    Context(const Context &)            = delete;
    Context(Context &&)                 = delete;
    Context &operator=(const Context &) = delete;
    Context &operator=(Context &&)      = delete;
    ~Context()                          = delete;
#ifdef AIS_TESTING
    // The override a test has installed, or null. An atomic, not a mutex, so
    // that get() stays lock-free on the IO path.
    inline static std::atomic<T *> replacement{nullptr};

    /// @brief Get the context
    /// @return A pointer to the context
    static T *get()
    {
        if (T * current{replacement.load(std::memory_order_acquire)}) {
            return current;
        }
        HIPFILE_WARN_NO_EXIT_DTOR_OFF
        static DefaultImpl standard{};
        HIPFILE_WARN_NO_EXIT_DTOR_ON
        return &standard;
    }

private:
    /// @brief Set a context to temporarily override the default
    /// @param _replacement A pointer to the replacement context
    static void override(T *_replacement)
    {
        T *expected{nullptr};
        if (!replacement.compare_exchange_strong(expected, _replacement)) {
            throw std::runtime_error("A replacement is already set.");
        }
    }
    /// @brief Restore the default context
    static void restore()
    {
        if (replacement.exchange(nullptr) == nullptr) {
            throw std::runtime_error("No context is available to restore.");
        }
    }

    friend struct ContextOverride<T>;
#else
    /// @brief Get the context
    /// @return A pointer to the context
    static T *get()
    {
        HIPFILE_WARN_NO_EXIT_DTOR_OFF
        static DefaultImpl context{};
        HIPFILE_WARN_NO_EXIT_DTOR_ON
        return &context;
    }
#endif
};

#ifdef AIS_TESTING
template <typename T> struct ContextOverride {
    /// @brief Override a context.
    ///        The context will be restored upon destruction.
    /// @param val A pointer to the new context
    template <typename U> ContextOverride(U *val)
    {
        Context<T>::override(val);
    }
    ~ContextOverride()
    {
        Context<T>::restore();
    }
    ContextOverride(const ContextOverride &)            = delete;
    ContextOverride &operator=(const ContextOverride &) = delete;
};
#endif

void hipFileInit();

}
