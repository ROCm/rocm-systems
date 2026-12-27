// MIT License
//
// Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "queue_registration.h"
#include "queue_registration.hpp"
#include "table.hpp"

#include "lib/common/mpl.hpp"
#include "lib/common/scope_destructor.hpp"
#include "lib/common/static_object.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>

namespace
{
using callback_t = void (*)(hsa_status_t status, hsa_queue_t* source, void* data);

template <typename... Args>
std::tuple<Args...> as_tuple(rocprofiler::common::mpl::type_list<Args...>);

struct queue_entry_t
{
    queue_entry_t(hsa_agent_t         _agent,
                  write_interceptor_t _func       = nullptr,
                  void*               _data       = nullptr,
                  bool                _published  = false,
                  uint64_t            _generation = 0)
    : agent{_agent}
    , user_write_interceptor_func{_func}
    , user_write_interceptor_data{_data}
    , published{_published}
    , generation{_generation}
    {}

    hsa_agent_t         agent                       = hsa_agent_t{};
    write_interceptor_t user_write_interceptor_func = nullptr;
    void*               user_write_interceptor_data = nullptr;
    bool                published                   = false;
    uint64_t            generation                  = 0;
    size_t              active_replays              = 0;
    std::atomic<bool>   destroying{false};
    std::atomic<size_t> active_interceptors{0};
};

struct queue_cb_entry_t
{
    rocprofiler_attach_queue_cb_t cb   = nullptr;
    void*                         data = nullptr;
};

using queue_collection_t = std::unordered_map<hsa_queue_t*, std::unique_ptr<queue_entry_t>>;

struct queue_registration_t
{
    // guards access to both queues and cb_list
    std::mutex                    mutex;
    std::condition_variable       interceptor_cv;
    queue_collection_t            queues;
    std::vector<queue_cb_entry_t> cb_list;
    uint64_t                      next_queue_generation = 1;

    decltype(AmdExtTable::hsa_amd_queue_intercept_create_fn) hsa_amd_queue_intercept_create_fn =
        nullptr;
    decltype(AmdExtTable::hsa_amd_profiling_set_profiler_enabled_fn)
        hsa_amd_profiling_set_profiler_enabled_fn = nullptr;
    decltype(AmdExtTable::hsa_amd_queue_intercept_register_fn) hsa_amd_queue_intercept_register_fn =
        nullptr;
    decltype(AmdExtTable::hsa_amd_queue_set_priority_fn) hsa_amd_queue_set_priority_fn = nullptr;
    decltype(AmdExtTable::hsa_amd_queue_cu_set_mask_fn)  hsa_amd_queue_cu_set_mask_fn  = nullptr;
#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
    // Real ROCr hsa_amd_queue_create, used to forward non-compute (e.g. SDMA) queue requests that
    // cannot be wrapped in an InterceptQueue.
    decltype(AmdExtTable::hsa_amd_queue_create_fn) hsa_amd_queue_create_fn = nullptr;
#endif
    decltype(CoreApiTable::hsa_queue_destroy_fn) hsa_queue_destroy_fn = nullptr;
};

queue_registration_t*
get_queue_registration()
{
    static auto*& registration =
        rocprofiler::common::static_object<queue_registration_t>::construct();
    return registration;
}

// This is the attach library's WriteInterceptor that is provided to HSA.
// Since the interceptor function cannot be changed later, this shim is provided immediately upon
// queue creation. This shim's user data is a reference to the queue_entry_t for this queue, which
// will then by cast and used to call the user write interceptor if it is non-null.
void
write_interceptor(const void*                             packets,
                  uint64_t                                pkt_count,
                  uint64_t                                unused,
                  void*                                   data,
                  hsa_amd_queue_intercept_packet_writer_t writer)
{
    ROCP_FATAL_IF(data == nullptr) << "WriteInterceptor was not passed a valid pointer";
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    auto* entry        = static_cast<queue_entry_t*>(data);
    entry->active_interceptors.fetch_add(1, std::memory_order_acq_rel);
    auto interceptor_scope = rocprofiler::common::scope_destructor{[entry, registration]() {
        auto last_interceptor = false;
        {
            std::lock_guard lock{registration->mutex};
            last_interceptor =
                (entry->active_interceptors.fetch_sub(1, std::memory_order_acq_rel) == 1);
        }
        if(last_interceptor) registration->interceptor_cv.notify_all();
    }};

    write_interceptor_t func  = nullptr;
    void*               udata = nullptr;
    {
        std::lock_guard lg(registration->mutex);
        if(!entry->destroying.load(std::memory_order_acquire))
        {
            func  = entry->user_write_interceptor_func;
            udata = entry->user_write_interceptor_data;
        }
    }

    if(func != nullptr)
    {
        func(packets, pkt_count, unused, udata, writer);
    }
    else
    {
        writer(packets, pkt_count);
    }
}

// Shared finalization for a freshly created InterceptQueue: enable profiling, register the write
// interceptor shim, record the queue, and notify queue-created callbacks. Used by both the classic
// (hsa_queue_create) and descriptor-based (hsa_amd_queue_create) intercept paths.
hsa_status_t
finalize_intercept_queue(hsa_agent_t agent, hsa_queue_t* new_queue)
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    if(registration->hsa_amd_profiling_set_profiler_enabled_fn == nullptr ||
       registration->hsa_amd_queue_intercept_register_fn == nullptr)
        return HSA_STATUS_ERROR_NOT_INITIALIZED;

    using enable_args_type  = rocprofiler::common::mpl::function_traits<decltype(
        registration->hsa_amd_profiling_set_profiler_enabled_fn)>::args_type;
    using enable_args_tuple = decltype(as_tuple(enable_args_type{}));
    using enable_type       = std::tuple_element_t<1, enable_args_tuple>;
    auto status             = registration->hsa_amd_profiling_set_profiler_enabled_fn(
        new_queue, static_cast<enable_type>(true));
    if(status != HSA_STATUS_SUCCESS) return status;

    // Store the callback state before installing the interceptor. Enumeration and replay skip this
    // pending entry until setup completes.
    auto* write_interceptor_data = static_cast<queue_entry_t*>(nullptr);
    {
        std::lock_guard lg(registration->mutex);
        auto [itr, inserted] = registration->queues.try_emplace(
            new_queue,
            std::make_unique<queue_entry_t>(
                agent, nullptr, nullptr, false, registration->next_queue_generation++));
        if(!inserted) return HSA_STATUS_ERROR_INVALID_QUEUE;
        write_interceptor_data = itr->second.get();
    }

    status = registration->hsa_amd_queue_intercept_register_fn(
        new_queue, write_interceptor, write_interceptor_data);
    if(status != HSA_STATUS_SUCCESS)
    {
        std::lock_guard lg(registration->mutex);
        registration->queues.erase(new_queue);
        return status;
    }

    auto snapshot = std::vector<queue_cb_entry_t>{};
    {
        std::lock_guard lg(registration->mutex);
        // Publish and snapshot subscribers together so a concurrent subscription receives
        // this queue through either its existing-queue replay or the snapshot, exactly once.
        snapshot                          = std::vector<queue_cb_entry_t>{registration->cb_list};
        write_interceptor_data->published = true;
    }

    ROCP_INFO << "created attach queue for HSA agent handle " << agent.handle;

    for(auto& cb_entry : snapshot)
    {
        if(cb_entry.cb != nullptr)
        {
            cb_entry.cb(new_queue, agent, ROCPROFILER_ATTACH_QUEUE_CREATED, cb_entry.data);
        }
    }

    return HSA_STATUS_SUCCESS;
}

void
destroy_unpublished_queue(queue_registration_t* registration, hsa_queue_t* queue)
{
    if(registration->hsa_queue_destroy_fn == nullptr || queue == nullptr) return;
    auto status = registration->hsa_queue_destroy_fn(queue);
    ROCP_ERROR_IF(status != HSA_STATUS_SUCCESS)
        << "Failed to destroy unpublished interceptor queue " << queue << ": " << status;
}

// HSA Intercept Functions (create_queue/destroy_queue)
hsa_status_t
create_queue(hsa_agent_t        agent,
             uint32_t           size,
             hsa_queue_type32_t type,
             callback_t         callback,
             void*              data,
             uint32_t           private_segment_size,
             uint32_t           group_segment_size,
             hsa_queue_t**      queue)
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    if(queue == nullptr) return HSA_STATUS_ERROR_INVALID_ARGUMENT;
    *queue = nullptr;

    if(registration->hsa_amd_queue_intercept_create_fn == nullptr ||
       registration->hsa_queue_destroy_fn == nullptr)
        return HSA_STATUS_ERROR_NOT_INITIALIZED;

    auto* new_queue = static_cast<hsa_queue_t*>(nullptr);
    auto  status    = registration->hsa_amd_queue_intercept_create_fn(
        agent, size, type, callback, data, private_segment_size, group_segment_size, &new_queue);
    if(status != HSA_STATUS_SUCCESS) return status;

    status = finalize_intercept_queue(agent, new_queue);
    if(status != HSA_STATUS_SUCCESS)
    {
        destroy_unpublished_queue(registration, new_queue);
        return status;
    }

    *queue = new_queue;
    return HSA_STATUS_SUCCESS;
}

#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
// Descriptor-created queues cannot accept a ROCr packet interceptor after creation. Build the
// InterceptQueue now so a later attachment client can profile queues that already exist.
//
// Compute descriptors bypass the real hsa_amd_queue_create, so full runtime descriptor validation
// is unavailable. The InterceptQueue is created through the classic queue API, so a requested
// device-memory ring buffer is not honored and the queue uses a system-memory ring.
//
// Descriptors are processed independently: successful outputs are retained, failed outputs remain
// null, and the function returns the first error.
hsa_status_t
create_amd_queue(hsa_agent_t agent, hsa_amd_queue_create_desc_t* descs, uint32_t num_descs)
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    if(descs == nullptr || num_descs == 0) return HSA_STATUS_ERROR_INVALID_ARGUMENT;

    auto first_error  = HSA_STATUS_SUCCESS;
    auto record_error = [&first_error](hsa_status_t status) {
        if(first_error == HSA_STATUS_SUCCESS) first_error = status;
    };

    for(uint32_t desc_idx = 0; desc_idx < num_descs; ++desc_idx)
    {
        auto& desc = descs[desc_idx];
        desc.queue = nullptr;

        if(desc.engine_type != HSA_AMD_QUEUE_ENGINE_COMPUTE)
        {
            auto status = (registration->hsa_amd_queue_create_fn)
                              ? registration->hsa_amd_queue_create_fn(agent, &desc, 1)
                              : HSA_STATUS_ERROR_NOT_INITIALIZED;
            if(status != HSA_STATUS_SUCCESS) record_error(status);
            continue;
        }

        const auto& compute_params = desc.engine.compute;
        if((compute_params.cu_mask_count == 0 && compute_params.cu_mask != nullptr) ||
           (compute_params.cu_mask_count > 0 && compute_params.cu_mask == nullptr))
        {
            record_error(HSA_STATUS_ERROR_INVALID_ARGUMENT);
            continue;
        }

        if(registration->hsa_amd_queue_intercept_create_fn == nullptr ||
           registration->hsa_queue_destroy_fn == nullptr)
        {
            record_error(HSA_STATUS_ERROR_NOT_INITIALIZED);
            continue;
        }

        const uint32_t ring_packets = static_cast<uint32_t>(descs[desc_idx].queue_size_bytes /
                                                            sizeof(hsa_kernel_dispatch_packet_t));

        auto* new_queue = static_cast<hsa_queue_t*>(nullptr);
        auto  status    = registration->hsa_amd_queue_intercept_create_fn(
            agent,
            ring_packets,
            compute_params.type,
            desc.callback,
            desc.callback_data,
            compute_params.private_segment_size,
            // Descriptor v1 has no group-segment field; request the runtime default.
            UINT32_MAX,
            &new_queue);
        if(status != HSA_STATUS_SUCCESS)
        {
            record_error(status);
            continue;
        }

        if(desc.priority != HSA_AMD_QUEUE_PRIORITY_NORMAL)
        {
            status = (registration->hsa_amd_queue_set_priority_fn)
                         ? registration->hsa_amd_queue_set_priority_fn(new_queue, desc.priority)
                         : HSA_STATUS_ERROR_NOT_INITIALIZED;
            if(status != HSA_STATUS_SUCCESS)
            {
                destroy_unpublished_queue(registration, new_queue);
                record_error(status);
                continue;
            }
        }

        if(compute_params.cu_mask_count > 0)
        {
            status = (registration->hsa_amd_queue_cu_set_mask_fn)
                         ? registration->hsa_amd_queue_cu_set_mask_fn(
                               new_queue, compute_params.cu_mask_count, compute_params.cu_mask)
                         : HSA_STATUS_ERROR_NOT_INITIALIZED;
            if(status != HSA_STATUS_SUCCESS &&
               status != static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED))
            {
                destroy_unpublished_queue(registration, new_queue);
                record_error(status);
                continue;
            }
        }

        status = finalize_intercept_queue(agent, new_queue);
        if(status != HSA_STATUS_SUCCESS)
        {
            destroy_unpublished_queue(registration, new_queue);
            record_error(status);
            continue;
        }

        constexpr uint16_t device_memory_flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF |
                                                 HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR;
        desc.flags &= static_cast<uint16_t>(~device_memory_flags);
        desc.queue = new_queue;
    }

    return first_error;
}
#endif

hsa_status_t
destroy_queue(hsa_queue_t* hsa_queue)
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    auto  node         = queue_collection_t::node_type{};
    auto  snapshot     = std::vector<queue_cb_entry_t>{};
    auto* entry        = static_cast<queue_entry_t*>(nullptr);
    {
        auto lock = std::unique_lock{registration->mutex};
        auto itr  = registration->queues.find(hsa_queue);
        if(itr != registration->queues.end())
        {
            if(itr->second->destroying.load(std::memory_order_acquire))
                return HSA_STATUS_ERROR_INVALID_QUEUE;

            entry = itr->second.get();
            if(itr->second->published)
                snapshot = std::vector<queue_cb_entry_t>{registration->cb_list};
            entry->destroying.store(true, std::memory_order_release);
            registration->interceptor_cv.wait(lock, [entry]() {
                return entry->active_replays == 0 && entry->active_interceptors.load() == 0;
            });
            node = registration->queues.extract(hsa_queue);
        }
    }
    if(entry != nullptr)
    {
        for(auto& cb_entry : snapshot)
        {
            if(cb_entry.cb != nullptr)
                cb_entry.cb(
                    hsa_queue, entry->agent, ROCPROFILER_ATTACH_QUEUE_DESTROYED, cb_entry.data);
        }
    }

    auto status = CHECK_NOTNULL(registration->hsa_queue_destroy_fn)(hsa_queue);

    // ROCr may still invoke the write interceptor while queue destruction is in progress. The
    // shim bypasses SDK state once destroying is set; retain its user data until teardown and all
    // such invocations have completed.
    if(entry != nullptr)
    {
        auto lock = std::unique_lock{registration->mutex};
        registration->interceptor_cv.wait(
            lock, [entry]() { return entry->active_interceptors.load() == 0; });
        if(status != HSA_STATUS_SUCCESS)
        {
            entry->user_write_interceptor_func = nullptr;
            entry->user_write_interceptor_data = nullptr;
            entry->published                   = false;
            entry->destroying.store(false, std::memory_order_release);
            auto insert_result = registration->queues.insert(std::move(node));
            ROCP_FATAL_IF(!insert_result.inserted)
                << "Failed to restore queue registration after hsa_queue_destroy failed for "
                << hsa_queue;
        }
    }
    return status;
}

int
iterate_all_queues(rocprof_attach_queue_iterator_t func, void* user_data)
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());

    std::lock_guard lg(registration->mutex);
    for(const auto& qr_pair : registration->queues)
    {
        if(qr_pair.second->published && !qr_pair.second->destroying.load(std::memory_order_acquire))
            func(qr_pair.first, qr_pair.second->agent, user_data);
    }

    return ROCPROFILER_STATUS_SUCCESS;
}

int
set_write_interceptor(hsa_queue_t* queue, write_interceptor_t func, void* data)
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    auto  lg           = std::lock_guard{registration->mutex};
    auto  qr_pair      = registration->queues.find(queue);
    if(qr_pair == registration->queues.end())
    {
        ROCP_ERROR << "couldn't find registration to set write interceptor for queue " << queue;
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    }
    if(!qr_pair->second->published || qr_pair->second->destroying.load(std::memory_order_acquire))
        return ROCPROFILER_STATUS_ERROR_NOT_AVAILABLE;
    qr_pair->second->user_write_interceptor_func = func;
    qr_pair->second->user_write_interceptor_data = data;
    return 0;
}

int
add_queue_cb(rocprofiler_attach_queue_cb_t cb, void* data)
{
    if(cb == nullptr)
    {
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    }
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    auto  snapshot     = std::vector<std::pair<hsa_queue_t*, uint64_t>>{};
    {
        auto lg        = std::lock_guard{registration->mutex};
        auto duplicate = std::find_if(
            registration->cb_list.begin(),
            registration->cb_list.end(),
            [cb, data](const auto& entry) { return entry.cb == cb && entry.data == data; });
        // Anytime HSA replay can request the same SDK subscription again. Replaying existing
        // queues would replace live Queue objects while packet interceptors may still reference
        // them, so an identical callback and data pair is a successful no-op.
        if(duplicate != registration->cb_list.end()) return ROCPROFILER_STATUS_SUCCESS;

        registration->cb_list.push_back({cb, data});
        for(const auto& qr_pair : registration->queues)
        {
            if(qr_pair.second->published &&
               !qr_pair.second->destroying.load(std::memory_order_acquire))
                snapshot.emplace_back(qr_pair.first, qr_pair.second->generation);
        }
    }
    for(const auto& [queue, generation] : snapshot)
    {
        auto* entry = static_cast<queue_entry_t*>(nullptr);
        auto  agent = hsa_agent_t{};
        {
            auto lock = std::lock_guard{registration->mutex};
            auto itr  = registration->queues.find(queue);
            if(itr == registration->queues.end() || itr->second->generation != generation ||
               !itr->second->published || itr->second->destroying.load(std::memory_order_acquire))
                continue;

            entry = itr->second.get();
            agent = entry->agent;
            ++entry->active_replays;
        }

        auto replay_scope = rocprofiler::common::scope_destructor{[registration, entry]() {
            auto drained = false;
            {
                auto lock = std::lock_guard{registration->mutex};
                drained   = (--entry->active_replays == 0);
            }
            if(drained) registration->interceptor_cv.notify_all();
        }};
        cb(queue, agent, ROCPROFILER_ATTACH_QUEUE_CREATED, data);
    }
    return ROCPROFILER_STATUS_SUCCESS;
}

int
remove_queue_cb(rocprofiler_attach_queue_cb_t cb)
{
    if(cb == nullptr)
    {
        return ROCPROFILER_STATUS_ERROR_INVALID_ARGUMENT;
    }
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    auto  lg           = std::lock_guard{registration->mutex};
    auto  pred         = [cb](const queue_cb_entry_t& e) { return e.cb == cb; };
    registration->cb_list.erase(
        std::remove_if(registration->cb_list.begin(), registration->cb_list.end(), pred),
        registration->cb_list.end());
    // Returns SUCCESS whether or not cb was found, to simplify cleanup paths.
    return ROCPROFILER_STATUS_SUCCESS;
}

}  // namespace

namespace rocprofiler
{
namespace attach
{
void
queue_registration_init(HsaApiTable* table)
{
    ROCP_TRACE << "Initializing Queue Registration";
    auto* registration = CHECK_NOTNULL(get_queue_registration());

    CoreApiTable& core_table = *table->core_;

    registration->hsa_queue_destroy_fn = core_table.hsa_queue_destroy_fn;
    core_table.hsa_queue_create_fn     = create_queue;
    core_table.hsa_queue_destroy_fn    = destroy_queue;

#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
    // Save descriptor configuration operations before installing the interception wrapper.
    registration->hsa_amd_queue_create_fn       = *table->amd_ext_->hsa_amd_queue_create_fn;
    registration->hsa_amd_queue_set_priority_fn = *table->amd_ext_->hsa_amd_queue_set_priority_fn;
    registration->hsa_amd_queue_cu_set_mask_fn  = *table->amd_ext_->hsa_amd_queue_cu_set_mask_fn;
    table->amd_ext_->hsa_amd_queue_create_fn    = create_amd_queue;
#endif

    registration->hsa_amd_queue_intercept_create_fn =
        *table->amd_ext_->hsa_amd_queue_intercept_create_fn;
    registration->hsa_amd_profiling_set_profiler_enabled_fn =
        *table->amd_ext_->hsa_amd_profiling_set_profiler_enabled_fn;
    registration->hsa_amd_queue_intercept_register_fn =
        *table->amd_ext_->hsa_amd_queue_intercept_register_fn;
}

}  // namespace attach
}  // namespace rocprofiler

ROCPROFILER_EXTERN_C_INIT

int
rocprofiler_attach_iterate_all_queues(rocprof_attach_queue_iterator_t func, void* data)
{
    return iterate_all_queues(func, data);
}

int
rocprofiler_attach_set_write_interceptor(hsa_queue_t* queue, write_interceptor_t func, void* data)
{
    return set_write_interceptor(queue, func, data);
}

int
rocprofiler_attach_add_queue_cb(rocprofiler_attach_queue_cb_t cb, void* data)
{
    return add_queue_cb(cb, data);
}

int
rocprofiler_attach_remove_queue_cb(rocprofiler_attach_queue_cb_t cb)
{
    return remove_queue_cb(cb);
}

ROCPROFILER_EXTERN_C_FINI
