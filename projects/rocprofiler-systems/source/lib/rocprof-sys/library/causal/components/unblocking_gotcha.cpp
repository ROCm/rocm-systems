// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "library/causal/components/unblocking_gotcha.hpp"
#include "core/config.hpp"
#include "core/state.hpp"
#include "library/causal/components/causal_gotcha.hpp"
#include "library/causal/delay.hpp"
#include "library/causal/experiment.hpp"
#include "library/causal/sampling.hpp"
#include "library/runtime.hpp"

#include <timemory/components/macros.hpp>
#include <timemory/macros.hpp>
#include <timemory/operations/types/storage_initializer.hpp>
#include <timemory/process/process.hpp>
#include <timemory/storage/definition.hpp>

#include <atomic>
#include <csignal>
#include <cstdint>
#include <pthread.h>
#include <stdexcept>

#pragma weak pthread_mutex_unlock
#pragma weak pthread_spin_unlock
#pragma weak pthread_cond_signal
#pragma weak pthread_cond_broadcast
#pragma weak pthread_kill
#pragma weak pthread_sigqueue
#pragma weak pthread_barrier_wait
#pragma weak kill

namespace rocprofsys::causal::component
{
std::string
unblocking_gotcha::label()
{
    return "causal_unblocking_gotcha";
}

std::string
unblocking_gotcha::description()
{
    return "Handles executing all necessary pauses before the thread performs some "
           "blocking function";
}

void
unblocking_gotcha::preinit()
{
    configure();
}

void
unblocking_gotcha::configure()
{
    unblocking_gotcha_t::get_initializer() = []() {
        if(!config::get_use_causal())
        {
            return;
        }

        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 0, pthread_mutex_unlock);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 1, pthread_spin_unlock);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 2, pthread_rwlock_unlock);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 3, pthread_cond_signal);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 4, pthread_cond_broadcast);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 5, pthread_kill);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 6, pthread_sigqueue);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 7, pthread_barrier_wait);
        TIMEMORY_C_GOTCHA(unblocking_gotcha_t, 8, kill);
    };
}

// Same fast_gotcha gap as blocking_gotcha: disable() does not uninstall the GOT
// hook. delay::process() can sleep_for accumulated credits; skip it after shutdown.
static std::atomic<bool> g_shutdown{ false };

void
unblocking_gotcha::shutdown()
{
    g_shutdown.store(true, std::memory_order_release);
    unblocking_gotcha_t::disable();
}

template <size_t Idx, typename Ret, typename... Args>
    requires(Idx < unblocking_gotcha::indexes::kill_idx)
Ret
unblocking_gotcha::operator()(gotcha_index<Idx>, Ret (*_func)(Args...),
                              Args... _args) const noexcept
{
    if(g_shutdown.load(std::memory_order_relaxed))
    {
        return (*_func)(_args...);
    }

    auto const _active = state::thread::get() < ::rocprofsys::state::thread::Internal;

    if(_active)
    {
        causal::delay::process();

        if constexpr(Idx == pthread_barrier_wait_idx)
        {
            const std::int64_t _delay_value =
                _active ? causal::delay::get_global().load() : 0;

            causal::sampling::block_backtrace_samples();
            auto const _ret = (*_func)(_args...);
            causal::sampling::unblock_backtrace_samples();

            causal::delay::postblock(_delay_value);
            return _ret;
        }
    }

    return (*_func)(_args...);
}

int
unblocking_gotcha::operator()(gotcha_index<kill_idx>, int (*_func)(pid_t, int),
                              pid_t _pid, int _sig) const noexcept
{
    if(g_shutdown.load(std::memory_order_relaxed))
    {
        return (*_func)(_pid, _sig);
    }

    auto const _active = state::thread::get() < ::rocprofsys::state::thread::Internal;

    if(_active && _pid == process::get_id())
    {
        causal::delay::process();
    }

    causal::sampling::block_backtrace_samples();
    auto const _ret = (*_func)(_pid, _sig);
    causal::sampling::unblock_backtrace_samples();

    return _ret;
}
}  // namespace rocprofsys::causal::component

TIMEMORY_INVOKE_PREINIT(rocprofsys::causal::component::unblocking_gotcha)
