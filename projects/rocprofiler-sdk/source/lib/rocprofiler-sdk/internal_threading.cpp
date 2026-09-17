// MIT License
//
// Copyright (c) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "lib/rocprofiler-sdk/internal_threading.hpp"
#include "lib/common/container/stable_vector.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/common/static_object.hpp"
#include "lib/common/utility.hpp"
#include "lib/rocprofiler-sdk/buffer.hpp"
#include "lib/rocprofiler-sdk/context/context.hpp"
#include "lib/rocprofiler-sdk/registration.hpp"

#include <rocprofiler-sdk/fwd.h>
#include <rocprofiler-sdk/internal_threading.h>

#include <PTL/Types.hh>

#include <pthread.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace rocprofiler
{
namespace internal_threading
{
// Constant-initialised so no lazy init hides behind the atfork child handler,
// which must be async-signal-safe (one atomic RMW, no lock/alloc/join).
std::atomic<uint64_t> g_fork_generation{0};
static_assert(std::atomic<uint64_t>::is_always_lock_free,
              "g_fork_generation must be lock-free for async-signal-safe atfork bump");

bool
fork_stale()
{
    // Acquire pairs with the atfork child handler's release bump, so a stale
    // stamp comparison and any post-fork inline-pool state are seen consistently.
    return g_fork_generation.load(std::memory_order_acquire) != 0;
}

namespace
{
using task_group_vec_t     = common::container::stable_vector<task_group_t*>;
using thread_pool_config_t = PTL::ThreadPool::Config;

auto affinity_functor(intmax_t)
{
    static auto assigned = std::atomic<intmax_t>{0};
    intmax_t    _assign  = assigned++;
    return _assign % std::thread::hardware_concurrency();
}

auto
get_thread_pool_config(size_t pool_size = 1)
{
    return thread_pool_config_t{.init         = true,
                                .use_tbb      = false,
                                .use_affinity = false,
                                .verbose      = 0,
                                .priority     = 0,
                                .pool_size    = pool_size,
                                .task_queue   = nullptr,
                                .set_affinity = affinity_functor,
                                .initializer  = []() {},
                                .finalizer    = []() {}};
}
}  // namespace

TaskGroup::TaskGroup(size_t pool_size)
: parent_type{new thread_pool_t{get_thread_pool_config(pool_size)}, false}
, m_pool{parent_type::thread_pool()}
, m_fork_generation{g_fork_generation.load(std::memory_order_acquire)}
{}

TaskGroup::~TaskGroup()
{
    // A pool stamped in an earlier generation was inherited across a fork: its
    // worker threads do not exist in this child, so destroy_threadpool() would
    // join threads that never ran. Leak m_pool deliberately rather than hang.
    if(m_fork_generation != g_fork_generation.load(std::memory_order_acquire)) return;
    m_pool->destroy_threadpool();
    delete m_pool;
}

void
TaskGroup::exec(std::function<void()>&& _func)
{
    auto lk = std::unique_lock<std::mutex>{m_mutex};
    m_async_only.store(false, std::memory_order_release);
    m_tasks.emplace_back(parent_type::async(std::move(_func)));
}

void
TaskGroup::async(std::function<void()>&& _func)
{
    ++m_tasks_count;
    auto _async_func = [func = std::move(_func)](std::atomic<uint64_t>* tasks_count) {
        // ensure m_tasks_count is decremented even if func throws
        auto _dtor = common::scope_destructor{[tasks_count]() { --(*tasks_count); }};
        func();
    };
    parent_type::async(std::move(_async_func), &m_tasks_count);
}

void
TaskGroup::wait(bool async_only)
{
    while(m_tasks_count.load(std::memory_order_relaxed) > 0)
    {
        std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::microseconds{100});
    }

    if(async_only || m_async_only.load(std::memory_order_acquire)) return;

    auto lk = std::unique_lock<std::mutex>{m_mutex};
    for(auto& itr : m_tasks)
        itr->wait();
    // we hold the handles for the completed tasks to prevent a rare (but possible) data race on the
    // destruction of the shared_ptr
    m_completed_tasks.clear();
    // makes m_tasks empty but delays the destruction of the shared_ptrs until the next wait or the
    // destruction of the task group
    std::swap(m_tasks, m_completed_tasks);
}

void
TaskGroup::join(bool async_only)
{
    wait(async_only);
}

namespace
{
template <rocprofiler_runtime_library_t... Idx>
using library_sequence_t     = std::integer_sequence<rocprofiler_runtime_library_t, Idx...>;
using creation_notifier_cb_t = void (*)(rocprofiler_runtime_library_t, void*);

// this is used to loop over the different libraries
constexpr auto creation_notifier_library_seq = library_sequence_t<ROCPROFILER_LIBRARY,
                                                                  ROCPROFILER_HSA_LIBRARY,
                                                                  ROCPROFILER_HIP_LIBRARY,
                                                                  ROCPROFILER_MARKER_LIBRARY,
                                                                  ROCPROFILER_RCCL_LIBRARY,
                                                                  ROCPROFILER_ROCDECODE_LIBRARY,
                                                                  ROCPROFILER_ROCJPEG_LIBRARY,
                                                                  ROCPROFILER_OMPT_LIBRARY,
                                                                  ROCPROFILER_ROCSHMEM_LIBRARY,
                                                                  ROCPROFILER_HIPFILE_LIBRARY>{};

// check that creation_notifier_library_seq is up to date
static_assert((1 << (creation_notifier_library_seq.size() - 1)) == ROCPROFILER_LIBRARY_LAST,
              "Update creation_notifier_library_seq to include new libraries");

// used to distinguish invoking pre vs. post at compile-time
enum class notifier_stage
{
    precreation = 0,
    postcreation,
};

// data structure holding list of callbacks
template <rocprofiler_runtime_library_t LibT>
struct creation_notifier
{
    static constexpr auto value = LibT;

    std::vector<creation_notifier_cb_t> precreate_callbacks  = {};
    std::vector<creation_notifier_cb_t> postcreate_callbacks = {};
    std::vector<void*>                  user_data            = {};
    std::vector<uint32_t>               client_ids           = {};
    std::mutex                          mutex                = {};
};

// static accessor for creation_notifier instance
template <rocprofiler_runtime_library_t LibT>
auto&
get_creation_notifier()
{
    static auto _v = creation_notifier<LibT>{};
    return _v;
}

// adds callbacks to creation_notifier instance(s)
template <rocprofiler_runtime_library_t... Idx>
void
update_creation_notifiers(creation_notifier_cb_t pre,
                          creation_notifier_cb_t post,
                          int                    libs,
                          void*                  data,
                          uint32_t               client_id,
                          library_sequence_t<Idx...>)
{
    auto update = [pre, post, libs, data, client_id](auto& notifier) {
        if(libs == 0 || ((libs & notifier.value) == notifier.value))
        {
            auto lock = std::lock_guard<std::mutex>{notifier.mutex};
            notifier.precreate_callbacks.emplace_back(pre);
            notifier.postcreate_callbacks.emplace_back(post);
            notifier.user_data.emplace_back(data);
            notifier.client_ids.emplace_back(client_id);
        }
    };

    (update(get_creation_notifier<Idx>()), ...);
}

template <rocprofiler_runtime_library_t... Idx>
void
remove_client_creation_notifiers(uint32_t client_id, library_sequence_t<Idx...>)
{
    auto remove = [client_id](auto& notifier) {
        auto lock = std::lock_guard<std::mutex>{notifier.mutex};
        for(auto i = notifier.client_ids.size(); i > 0; --i)
        {
            auto idx = i - 1;
            if(notifier.client_ids.at(idx) != client_id) continue;
            notifier.precreate_callbacks.erase(notifier.precreate_callbacks.begin() + idx);
            notifier.postcreate_callbacks.erase(notifier.postcreate_callbacks.begin() + idx);
            notifier.user_data.erase(notifier.user_data.begin() + idx);
            notifier.client_ids.erase(notifier.client_ids.begin() + idx);
        }
    };

    (remove(get_creation_notifier<Idx>()), ...);
}

// invokes creation notifiers
template <notifier_stage StageT, rocprofiler_runtime_library_t... Idx>
void
execute_creation_notifiers(rocprofiler_runtime_library_t libs,
                           std::integer_sequence<rocprofiler_runtime_library_t, Idx...>)
{
    auto execute = [libs](auto& notifier) {
        if(((libs & notifier.value) == notifier.value))
        {
            notifier.mutex.lock();
            if constexpr(StageT == notifier_stage::precreation)
            {
                for(size_t i = 0; i < notifier.precreate_callbacks.size(); ++i)
                {
                    auto itr = notifier.precreate_callbacks.at(i);
                    if(itr) itr(notifier.value, notifier.user_data.at(i));
                }
            }
            else if constexpr(StageT == notifier_stage::postcreation)
            {
                for(size_t i = 0; i < notifier.postcreate_callbacks.size(); ++i)
                {
                    auto itr = notifier.postcreate_callbacks.at(i);
                    if(itr) itr(notifier.value, notifier.user_data.at(i));
                }
            }
            notifier.mutex.unlock();
        }
    };

    (execute(get_creation_notifier<Idx>()), ...);
}

auto*&
get_task_groups()
{
    static auto* _v = new task_group_vec_t{};
    return _v;
}

// The child handler builds thread pools, which takes both of these locks. Holding them across
// fork() keeps the child from inheriting them locked by a thread that does not exist there. Nested
// use takes the notifier lock first, so lock in that order. An atfork child handler that needs
// either lock must be registered after this one: it runs while the forking thread still holds them.
void
lock_for_fork()
{
    get_creation_notifier<ROCPROFILER_LIBRARY>().mutex.lock();
    PTL::TypeMutex<PTL::ThreadPool>().lock();
}

void
unlock_after_fork()
{
    PTL::TypeMutex<PTL::ThreadPool>().unlock();
    get_creation_notifier<ROCPROFILER_LIBRARY>().mutex.unlock();
}

void
create_forked_callback_threads()
{
    // Bump BEFORE any replacement TaskGroup is constructed, so child-created pools
    // carry the new generation and destroy normally while inherited pools stay
    // stale. First statement so no third atfork registration can reorder ahead of
    // it. Release pairs with fork_stale()/the destructor guard's acquire.
    g_fork_generation.fetch_add(1, std::memory_order_release);

    // Taken by this thread in lock_for_fork(); it is the only thread in the child.
    unlock_after_fork();

    if(get_task_groups())
    {
        for(auto& itr : *get_task_groups())
        {
            notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);
            itr = new task_group_t{};
            notify_post_internal_thread_create(ROCPROFILER_LIBRARY);
        }
    }
}
}  // namespace

// initialize the default thread pool
void
initialize()
{
    static auto _once = std::once_flag{};
    std::call_once(_once, []() {
        // assume a task group per buffer so 1024 * 16 / 64 = 256 task group chunks
        constexpr auto max_task_group_chunks_before_realloc =
            (1UL << 10) * buffer::unique_buffer_vec_t::chunk_size;
        get_task_groups()->reserve_chunks(max_task_group_chunks_before_realloc /
                                          task_group_vec_t::chunk_size);

        // Note: create_callback_thread() must occur before atexit
        // registration or else the static objects it is pointing to
        // will be destroyed before finalize is invoked.
        create_callback_thread();
        ::atexit(&registration::finalize);
        // ensure the callback threads are created on the forked process
        ::pthread_atfork(lock_for_fork, unlock_after_fork, create_forked_callback_threads);
    });
}

void
finalize()
{
    // PLT::ThreadPool::f_thread_ids() is not destruction order safe
    // if it does become safe, these two calls could be removed.
    if(get_task_groups())
    {
        for(auto& itr : *get_task_groups())
            itr->join();
        for(auto& itr : *get_task_groups())
            delete itr;
        get_task_groups()->clear();
        delete get_task_groups();
        get_task_groups() = nullptr;
    }
}

void
deregister_client_callbacks(uint64_t client_id)
{
    remove_client_creation_notifiers(static_cast<uint32_t>(client_id),
                                     creation_notifier_library_seq);
}

void
notify_pre_internal_thread_create(rocprofiler_runtime_library_t libs)
{
    execute_creation_notifiers<notifier_stage::precreation>(libs, creation_notifier_library_seq);
}

void
notify_post_internal_thread_create(rocprofiler_runtime_library_t libs)
{
    execute_creation_notifiers<notifier_stage::postcreation>(libs, creation_notifier_library_seq);
}

rocprofiler_callback_thread_t
create_callback_thread()
{
    // notify that rocprofiler library is about to create an internal thread
    notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);

    // this will be index after emplace_back
    auto idx = CHECK_NOTNULL(get_task_groups())->size();

    // construct the task group to use the newly created thread pool
    get_task_groups()->emplace_back(new task_group_t{});

    // notify that rocprofiler library finished creating an internal thread
    notify_post_internal_thread_create(ROCPROFILER_LIBRARY);

    return rocprofiler_callback_thread_t{idx};
}

// returns the task group for the given callback thread identifier
task_group_t*
get_task_group(rocprofiler_callback_thread_t cb_tid)
{
    if(!get_task_groups() || get_task_groups()->empty()) return nullptr;
    return get_task_groups()->at(cb_tid.handle);
}

std::unique_ptr<task_group_t>
create_task_group(size_t pool_size)
{
    // notify that rocprofiler library is about to create an internal thread
    notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);

    // construct the task group to use the newly created thread pool
    auto _tg = std::make_unique<task_group_t>(pool_size);

    // notify that rocprofiler library finished creating an internal thread
    notify_post_internal_thread_create(ROCPROFILER_LIBRARY);

    return _tg;
}

task_group_t*
create_task_group(void* addr, size_t pool_size)
{
    // notify that rocprofiler library is about to create an internal thread
    notify_pre_internal_thread_create(ROCPROFILER_LIBRARY);

    // placement new to construct task group at provided address
    auto* _tg = new(addr) task_group_t{pool_size};

    // notify that rocprofiler library finished creating an internal thread
    notify_post_internal_thread_create(ROCPROFILER_LIBRARY);

    return _tg;
}
}  // namespace internal_threading
}  // namespace rocprofiler

extern "C" {
rocprofiler_status_t
rocprofiler_at_internal_thread_create(rocprofiler_internal_thread_library_cb_t precreate,
                                      rocprofiler_internal_thread_library_cb_t postcreate,
                                      int                                      libs,
                                      void*                                    data)
{
    auto client_id = rocprofiler::context::get_current_client();
    rocprofiler::internal_threading::update_creation_notifiers(
        precreate,
        postcreate,
        libs,
        data,
        client_id.value_or(std::numeric_limits<uint32_t>::max()),
        rocprofiler::internal_threading::creation_notifier_library_seq);
    return ROCPROFILER_STATUS_SUCCESS;
}

rocprofiler_status_t
rocprofiler_create_callback_thread(rocprofiler_callback_thread_t* cb_thread_id)
{
    if(rocprofiler::registration::get_init_status() > 0)
        return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;

    rocprofiler::internal_threading::initialize();

    auto cb_tid = rocprofiler::internal_threading::create_callback_thread();
    if(cb_tid.handle > 0)
    {
        *cb_thread_id = cb_tid;
        return ROCPROFILER_STATUS_SUCCESS;
    }

    return ROCPROFILER_STATUS_ERROR;
}

rocprofiler_status_t
rocprofiler_assign_callback_thread(rocprofiler_buffer_id_t       buffer_id,
                                   rocprofiler_callback_thread_t cb_thread_id)
{
    if(rocprofiler::registration::get_init_status() > 0)
        return ROCPROFILER_STATUS_ERROR_CONFIGURATION_LOCKED;

    if(!rocprofiler::internal_threading::get_task_groups())
        return ROCPROFILER_STATUS_ERROR_THREAD_NOT_FOUND;

    if(cb_thread_id.handle >= rocprofiler::internal_threading::get_task_groups()->size())
        return ROCPROFILER_STATUS_ERROR_THREAD_NOT_FOUND;

    auto* buff_v = rocprofiler::buffer::get_buffer(buffer_id);
    if(buff_v)
    {
        buff_v->task_group_id = cb_thread_id.handle;
        return ROCPROFILER_STATUS_SUCCESS;
    }

    return ROCPROFILER_STATUS_ERROR_BUFFER_NOT_FOUND;
}
}
