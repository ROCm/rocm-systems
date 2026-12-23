// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "common/env_vars.hpp"
#include "common/static_object.hpp"
#include "common/string_utility.hpp"

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <pthread.h>
#include <string>
#include <string_view>
#include <sys/cdefs.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace rocprofsys
{

namespace logger_detail
{
std::string
include_process_id_in_filename(std::string_view filename);
}  // namespace logger_detail

struct logger_settings_t
{
    logger_settings_t()
    : m_log_level(log_level_from_env(std::getenv(env_vars::LOG_LEVEL)))
    , m_log_file(std::getenv(env_vars::LOG_FILE))
    {
        const char* rocprofsys_monochrome_env = std::getenv(env_vars::MONOCHROME);
        const char* monochrome_env            = std::getenv("MONOCHROME");
        if(rocprofsys_monochrome_env)
        {
            m_monochrome = utility::string::to_bool(rocprofsys_monochrome_env);
        }
        if(monochrome_env)
        {
            m_monochrome = m_monochrome || utility::string::to_bool(monochrome_env);
        }
    }

    spdlog::level::level_enum log_level_from_env(const char* env)
    {
        if(!env)
        {
            return m_default_level;
        }

        return parse_level(env);
    }

    spdlog::level::level_enum parse_level(std::string_view level)
    {
        const auto lower = utility::string::to_lower(level);

        if(lower == "trace")
        {
            return spdlog::level::trace;
        }
        if(lower == "debug")
        {
            return spdlog::level::debug;
        }
        if(lower == "info")
        {
            return spdlog::level::info;
        }
        if(lower == "warn" || lower == "warning")
        {
            return spdlog::level::warn;
        }
        if(lower == "error" || lower == "err")
        {
            return spdlog::level::err;
        }
        if(lower == "critical")
        {
            return spdlog::level::critical;
        }
        if(lower == "off")
        {
            return spdlog::level::off;
        }

        return m_default_level;
    }

    spdlog::level::level_enum get_log_level() const { return m_log_level; }

    std::string get_log_file() const
    {
        if(m_log_file == nullptr)
        {
            return {};
        }

        return { m_log_file };
    }

    const char* get_log_pattern() const
    {
        return m_monochrome ? m_log_pattern_monochrome : m_log_pattern;
    }

protected:
    const spdlog::level::level_enum m_default_level{ spdlog::level::info };
    const spdlog::level::level_enum m_log_level;
    const char*                     m_log_file;

    bool m_monochrome{ false };

    // Pattern:
    // [TIME][P:PID T:THREAD_ID][LOG_LEVEL][FILE:LINE FUNCTION] MESSAGE
    const char* m_log_pattern{ "%^[%H:%M:%S.%e][P:%P T:%t][%s:%# %!][%l] %v %$" };
    const char* m_log_pattern_monochrome{ "[%H:%M:%S.%e][P:%P T:%t][%s:%# %!][%l] %v" };
};

class logger_t
{
public:
    static spdlog::logger& instance()
    {
        std::call_once(state().atfork_flag, [] {
            pthread_atfork(
                // prefork: lock init_mutex.  Safe because it is only held
                // briefly during one-time logger creation, never during
                // normal log calls - so no lock-ordering inversion with
                // glibc-internal locks acquired by fork().
                [] { state().init_mutex.lock(); },
                // parent postfork: unlock, resume normal operation.
                [] { state().init_mutex.unlock(); },
                // child postfork: defense-in-depth reset.  The authoritative
                // reset happens earlier via reset_after_fork() called at the
                // top of fork_gotcha::postfork_child (see note there); this
                // handler covers fork() paths that do not route through the
                // gotcha.
                [] {
                    reset_after_fork();
                    state().init_mutex.unlock();
                });
        });

        if(state().initialized.load(std::memory_order_acquire))
        {
            return *state().instance_ptr;
        }

        const std::lock_guard<std::mutex> lock(state().init_mutex);
        if(!state().initialized.load(std::memory_order_relaxed))
        {
            state().instance_ptr = create_logger(state().log_lock);
            state().initialized.store(true, std::memory_order_release);
        }

        return *state().instance_ptr;
    }

    /**
     * Resets the logger's fork-safe lock state in a post-fork child.
     *
     * Clears the atomic spinlock guarding the single-threaded sinks (it may
     * have been inherited held by a thread that does not exist in the child)
     * and discards the inherited logger so the next instance() call rebuilds
     * it.  After this returns the fork-safe spinlock is acquirable without
     * spinning, making logging in the child safe.
     *
     * @note Must be the first thing run in the child before any log call.
     *       Safe to call from a pthread_atfork child handler: it performs
     *       only an atomic store and a shared_ptr reset, no blocking.
     * @warning Call only in the child; calling it in a live multithreaded
     *          process would race with concurrent log calls.
     */
    static void reset_after_fork()
    {
        state().log_lock.store(false, std::memory_order_relaxed);
        state().instance_ptr.reset();
        state().initialized.store(false, std::memory_order_release);
    }

    logger_t() = delete;

private:
    struct shared_state
    {
        std::shared_ptr<spdlog::logger> instance_ptr;
        std::atomic<bool>               initialized{ false };
        std::mutex                      init_mutex;
        std::atomic<bool>               log_lock{ false };
        std::once_flag                  atfork_flag;
    };

    static shared_state& state()
    {
        // Never destroyed: threads can log during and after exit.
        static auto*& s_state =
            common::static_object<shared_state>::construct(common::do_not_destroy{});
        return *s_state;
    }

    // Serializes _st sink access through an atomic spinlock.  Unlike a
    // mutex or shared_mutex the spinlock can be safely reset in a
    // post-fork child with a plain atomic store - no undefined behaviour,
    // no TSan complaints, and the old logger can be cleanly deleted.
    class fork_safe_logger : public spdlog::logger
    {
    public:
        template <typename It>
        fork_safe_logger(std::string name, It begin, It end, std::atomic<bool>& log_lock)
        : spdlog::logger(std::move(name), begin, end)
        , m_log_lock(log_lock)
        {}

    protected:
        void sink_it_(const spdlog::details::log_msg& msg) override
        {
            const sink_guard guard{ m_log_lock };
            spdlog::logger::sink_it_(msg);
        }

        void flush_() override
        {
            const sink_guard guard{ m_log_lock };
            spdlog::logger::flush_();
        }

    private:
        // Holds the sink spinlock with cancellation disabled: a sink write is a
        // cancellation point, and logging must not be one (noexcept callers).
        class sink_guard
        {
        public:
            explicit sink_guard(std::atomic<bool>& lock)
            : m_lock{ lock }
            {
                pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &m_cancel_state);
                while(m_lock.exchange(true, std::memory_order_acquire))
                {
                    std::this_thread::yield();
                }
            }

            ~sink_guard()
            {
                m_lock.store(false, std::memory_order_release);
                pthread_setcancelstate(m_cancel_state, nullptr);
            }

            sink_guard(const sink_guard&)            = delete;
            sink_guard& operator=(const sink_guard&) = delete;
            sink_guard(sink_guard&&)                 = delete;
            sink_guard& operator=(sink_guard&&)      = delete;

        private:
            std::atomic<bool>& m_lock;
            int                m_cancel_state{ PTHREAD_CANCEL_ENABLE };
        };

        std::atomic<bool>& m_log_lock;
    };

    static std::shared_ptr<spdlog::logger> create_logger(std::atomic<bool>& log_lock)
    {
        // Prime glibc's timezone cache once, up front. The spdlog pattern formats
        // %H:%M:%S per message via localtime_r; without this the first log call on
        // an arbitrary thread pays the lazy tzset() cost, and hot paths such as the
        // process sampler repeatedly reach into the non-thread-safe TZ/environ path.
        ::tzset();

        const logger_settings_t logger_settings;

        std::vector<spdlog::sink_ptr> sinks;

        // Use _st sinks - no internal mutex.  Thread safety is provided
        // by fork_safe_logger's atomic spinlock, which can be safely
        // reset after fork() with a plain atomic store (no UB).
        sinks.push_back(std::make_shared<spdlog::sinks::stdout_color_sink_st>());

        auto log_file = logger_settings.get_log_file();
        if(!log_file.empty())
        {
            log_file = logger_detail::include_process_id_in_filename(log_file);

            sinks.push_back(
                std::make_shared<spdlog::sinks::basic_file_sink_st>(log_file, true));
        }

        auto log = std::shared_ptr<spdlog::logger>(
            new fork_safe_logger(s_logger_name, sinks.begin(), sinks.end(), log_lock));

        log->set_pattern(logger_settings.get_log_pattern());
        log->set_level(logger_settings.get_log_level());

        return log;
    }

    static constexpr const char* s_logger_name = "rocprofiler-systems";
};

}  // namespace rocprofsys
