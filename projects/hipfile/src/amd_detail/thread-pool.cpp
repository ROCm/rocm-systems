/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hipfile-warnings.h"

// Taskflow uses fences, which GCC's ThreadSanitizer doesn't support
HIPFILE_WARN_TSAN_FENCE_OFF
#include "taskflow/taskflow.hpp"
HIPFILE_WARN_TSAN_FENCE_ON

#include "thread-pool.h"
#include "thread-safety.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <utility>

namespace hipFile {

namespace {

    class TaskflowTaskGroup final : public ITaskGroup {
    public:
        explicit TaskflowTaskGroup(std::shared_ptr<tf::Executor> _executor) : executor{std::move(_executor)}
        {
        }

        ~TaskflowTaskGroup() override
        {
            cancel();
            wait();
        }

        void run(std::function<void()> task) override HIPFILE_REQUIRES(!state.mutex)
        {
            uint64_t task_generation = 0;
            auto     task_state      = &state;

            {
                ScopedLock<Mutex> lock{task_state->mutex};

                task_generation = task_state->generation;
                task_state->outstanding++;
            }

            try {
                executor->silent_async([task_state, task_generation, work = std::move(task)]() mutable {
                    Completion            completion{task_state};
                    std::function<void()> local_work;
                    local_work.swap(work);

                    {
                        ScopedLock<Mutex> lock{task_state->mutex};
                        if (task_generation != task_state->generation) {
                            return;
                        }
                    }

                    local_work();
                });
            }
            catch (...) {
                finish(task_state);
                throw;
            }
        }

        void cancel() override HIPFILE_REQUIRES(!state.mutex)
        {
            ScopedLock<Mutex> lock{state.mutex};

            state.generation++;
        }

        void wait() override HIPFILE_REQUIRES(!state.mutex)
        {
            ScopedLock<Mutex> lock{state.mutex};

            while (state.outstanding != 0) {
                state.cv.wait(state.mutex);
            }
        }

    private:
        struct State {
            Mutex             mutex;
            ConditionVariable cv;
            uint64_t          generation HIPFILE_GUARDED_BY(mutex)  = 0;
            size_t            outstanding HIPFILE_GUARDED_BY(mutex) = 0;
        };

        class Completion {
        public:
            explicit Completion(State *_state) : state{_state}
            {
            }

            ~Completion()
            {
                finish(state);
            }

            Completion(const Completion &)            = delete;
            Completion &operator=(const Completion &) = delete;

            Completion(Completion &&)            = delete;
            Completion &operator=(Completion &&) = delete;

        private:
            State *state;
        };

        static void finish(State *state)
        {
            {
                ScopedLock<Mutex> lock{state->mutex};

                state->outstanding--;
                state->cv.notify_all();
            }
        }

        std::shared_ptr<tf::Executor> executor;
        State                         state;
    };

}

struct ThreadPool::Impl {
    explicit Impl(size_t workers) : executor{std::make_shared<tf::Executor>(std::max<size_t>(workers, 1))}
    {
    }

    std::shared_ptr<tf::Executor> executor;
};

ThreadPool::ThreadPool(size_t workers) : impl{std::make_unique<Impl>(workers)}
{
}

ThreadPool::~ThreadPool() = default;

std::unique_ptr<ITaskGroup>
ThreadPool::makeTaskGroup()
{
    return std::make_unique<TaskflowTaskGroup>(impl->executor);
}

}
