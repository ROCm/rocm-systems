// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// White-box inclusion is intentional: these regressions verify private publication and callback
// ordering without adding a production test API or relying on GPU scheduling.
#include "lib/rocprofiler-sdk-attach/queue_registration.cpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace
{
auto create_count     = std::atomic<uint64_t>{0};
auto callback_entered = std::atomic<bool>{false};
auto release_callback = std::atomic<bool>{false};

void
duplicate_queue_event(hsa_queue_t*, hsa_agent_t, rocprofiler_attach_queue_phase_t phase, void*)
{
    if(phase != ROCPROFILER_ATTACH_QUEUE_CREATED) return;

    auto invocation = create_count.fetch_add(1);
    if(invocation == 0)
    {
        callback_entered.store(true, std::memory_order_release);
        while(!release_callback.load(std::memory_order_acquire))
            std::this_thread::yield();
    }
}

bool
test_duplicate_callback()
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    // Opaque handles are sufficient because this test exercises callback bookkeeping only.
    auto* first_queue   = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x1000});
    auto* second_queue  = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x2000});
    auto  agent         = hsa_agent_t{0x42};
    auto  callback_data = uint64_t{0};

    create_count.store(0);
    callback_entered.store(false);
    release_callback.store(false);
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
        registration->cb_list.clear();
        registration->queues.emplace(first_queue, queue_entry_t{agent, nullptr, nullptr, true});
    }

    auto status_1 = 0;
    auto first_registration =
        std::thread{[&]() { status_1 = add_queue_cb(duplicate_queue_event, &callback_data); }};
    while(!callback_entered.load(std::memory_order_acquire))
        std::this_thread::yield();

    // HSA replay may request the same subscription while the first existing-queue replay is active.
    auto status_2 = add_queue_cb(duplicate_queue_event, &callback_data);
    release_callback.store(true, std::memory_order_release);
    first_registration.join();

    auto callbacks = std::vector<queue_cb_entry_t>{};
    {
        auto lock = std::lock_guard{registration->mutex};
        callbacks = registration->cb_list;
    }
    for(const auto& entry : callbacks)
        entry.cb(second_queue, agent, ROCPROFILER_ATTACH_QUEUE_CREATED, entry.data);

    remove_queue_cb(duplicate_queue_event);
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
    }

    if(status_1 == 0 && status_2 == 0 && callbacks.size() == 1 && create_count.load() == 2)
        return true;

    std::cerr << "duplicate callback: status_1=" << status_1 << " status_2=" << status_2
              << " callbacks=" << callbacks.size() << " creates=" << create_count.load() << '\n';
    return false;
}

auto interceptor_entered = std::atomic<bool>{false};
auto release_interceptor = std::atomic<bool>{false};
auto interceptor_status  = HSA_STATUS_SUCCESS;

template <typename EnabledT>
hsa_status_t
publication_enable_profiling(hsa_queue_t*, EnabledT)
{
    return HSA_STATUS_SUCCESS;
}

hsa_status_t
publication_register_interceptor(hsa_queue_t*, hsa_amd_queue_intercept_handler, void*)
{
    interceptor_entered.store(true, std::memory_order_release);
    while(!release_interceptor.load(std::memory_order_acquire))
        std::this_thread::yield();
    return interceptor_status;
}

bool
test_queue_publication(hsa_status_t install_status)
{
    auto* registration      = CHECK_NOTNULL(get_queue_registration());
    auto  original_enable   = registration->hsa_amd_profiling_set_profiler_enabled_fn;
    auto  original_register = registration->hsa_amd_queue_intercept_register_fn;
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
        registration->cb_list.clear();
    }
    registration->hsa_amd_profiling_set_profiler_enabled_fn = publication_enable_profiling;
    registration->hsa_amd_queue_intercept_register_fn       = publication_register_interceptor;
    interceptor_status                                      = install_status;
    interceptor_entered.store(false);
    release_interceptor.store(false);

    auto* queue  = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x5000});
    auto  status = HSA_STATUS_ERROR;
    auto  events = std::atomic<uint64_t>{0};
    auto  creator =
        std::thread{[&]() { status = finalize_intercept_queue(hsa_agent_t{0x42}, queue); }};
    while(!interceptor_entered.load(std::memory_order_acquire))
        std::this_thread::yield();

    // Subscribe and enumerate while the queue exists internally but setup is incomplete.
    auto callback_status = add_queue_cb(
        [](hsa_queue_t*, hsa_agent_t, rocprofiler_attach_queue_phase_t phase, void* data) {
            if(phase == ROCPROFILER_ATTACH_QUEUE_CREATED)
                ++*static_cast<std::atomic<uint64_t>*>(data);
        },
        &events);
    auto count_queue = [](hsa_queue_t*, hsa_agent_t, void* data) {
        ++*static_cast<uint64_t*>(data);
    };
    auto pending_count = uint64_t{0};
    iterate_all_queues(count_queue, &pending_count);
    auto events_before_publish = events.load();

    release_interceptor.store(true, std::memory_order_release);
    creator.join();
    auto published_count = uint64_t{0};
    iterate_all_queues(count_queue, &published_count);
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
        registration->cb_list.clear();
    }
    registration->hsa_amd_profiling_set_profiler_enabled_fn = original_enable;
    registration->hsa_amd_queue_intercept_register_fn       = original_register;

    const auto expected = (install_status == HSA_STATUS_SUCCESS) ? uint64_t{1} : uint64_t{0};
    if(callback_status == 0 && status == install_status && pending_count == 0 &&
       events_before_publish == 0 && events.load() == expected && published_count == expected)
        return true;

    std::cerr << "queue publication: status=" << status << " pending=" << pending_count
              << " events_before=" << events_before_publish << " events_after=" << events.load()
              << " published=" << published_count << '\n';
    return false;
}

struct destroy_mock_state
{
    std::vector<std::string> calls          = {};
    hsa_queue_t*             notified_queue = nullptr;
    hsa_queue_t*             runtime_queue  = nullptr;
    hsa_agent_t              notified_agent = {};
};

auto destroy_state = destroy_mock_state{};

void
destroy_queue_event(hsa_queue_t*                     queue,
                    hsa_agent_t                      agent,
                    rocprofiler_attach_queue_phase_t phase,
                    void*                            data)
{
    if(phase != ROCPROFILER_ATTACH_QUEUE_DESTROYED) return;
    auto* state           = static_cast<destroy_mock_state*>(data);
    state->notified_queue = queue;
    state->notified_agent = agent;
    state->calls.emplace_back("notify");
}

hsa_status_t
mock_runtime_destroy_queue(hsa_queue_t* queue)
{
    destroy_state.runtime_queue = queue;
    destroy_state.calls.emplace_back("runtime");
    return HSA_STATUS_SUCCESS;
}

bool
test_destroy_queue_notifications()
{
    auto* registration    = CHECK_NOTNULL(get_queue_registration());
    auto* tracked_queue   = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x3000});
    auto* untracked_queue = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x4000});
    auto  agent           = hsa_agent_t{0x42};

    auto original_destroy = registration->hsa_queue_destroy_fn;
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
        registration->cb_list.clear();
    }
    registration->hsa_queue_destroy_fn = mock_runtime_destroy_queue;
    auto callback_status               = add_queue_cb(destroy_queue_event, &destroy_state);
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.emplace(tracked_queue, queue_entry_t{agent, nullptr, nullptr, true});
    }

    // Registered compute queues notify the SDK before ROCr destruction.
    destroy_state       = destroy_mock_state{};
    auto tracked_status = destroy_queue(tracked_queue);
    auto tracked_state  = destroy_state;

    auto registry_empty = false;
    {
        auto lock      = std::lock_guard{registration->mutex};
        registry_empty = registration->queues.empty();
    }

    // Forwarded queues are absent from the helper registry and skip notifications.
    destroy_state         = destroy_mock_state{};
    auto untracked_status = destroy_queue(untracked_queue);
    auto untracked_state  = destroy_state;

    remove_queue_cb(destroy_queue_event);
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
        registration->cb_list.clear();
    }
    registration->hsa_queue_destroy_fn = original_destroy;

    const auto tracked_expected   = std::vector<std::string>{"notify", "runtime"};
    const auto untracked_expected = std::vector<std::string>{"runtime"};
    if(callback_status == 0 && tracked_status == HSA_STATUS_SUCCESS &&
       untracked_status == HSA_STATUS_SUCCESS && registry_empty &&
       tracked_state.calls == tracked_expected && tracked_state.notified_queue == tracked_queue &&
       tracked_state.runtime_queue == tracked_queue &&
       tracked_state.notified_agent.handle == agent.handle &&
       untracked_state.calls == untracked_expected && untracked_state.notified_queue == nullptr &&
       untracked_state.runtime_queue == untracked_queue)
        return true;

    std::cerr << "destroy queue: callback_status=" << callback_status
              << " tracked_calls=" << tracked_state.calls.size()
              << " untracked_calls=" << untracked_state.calls.size()
              << " registry_empty=" << registry_empty << '\n';
    return false;
}

#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
constexpr uint16_t kDeviceMemoryFlags =
    HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF | HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR;

struct descriptor_mock_state
{
    std::vector<std::string> calls               = {};
    hsa_status_t             create_status       = HSA_STATUS_SUCCESS;
    hsa_status_t             priority_status     = HSA_STATUS_SUCCESS;
    hsa_status_t             mask_status         = HSA_STATUS_SUCCESS;
    hsa_status_t             profiling_status    = HSA_STATUS_SUCCESS;
    hsa_status_t             register_status     = HSA_STATUS_SUCCESS;
    hsa_amd_queue_priority_t observed_priority   = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    uint32_t                 observed_mask_count = 0;
    uint32_t                 observed_mask       = 0;
    uintptr_t                next_queue_address  = 0x3000;
    bool                     priority_applied    = false;
    bool                     mask_applied        = false;
};

auto descriptor_state = descriptor_mock_state{};

hsa_status_t
mock_intercept_create(hsa_agent_t,
                      uint32_t,
                      hsa_queue_type32_t,
                      callback_t,
                      void*,
                      uint32_t,
                      uint32_t,
                      hsa_queue_t** queue)
{
    descriptor_state.calls.emplace_back("create");
    if(descriptor_state.create_status != HSA_STATUS_SUCCESS) return descriptor_state.create_status;
    *queue = reinterpret_cast<hsa_queue_t*>(descriptor_state.next_queue_address);
    descriptor_state.next_queue_address += 0x1000;
    return HSA_STATUS_SUCCESS;
}

hsa_status_t
mock_set_priority(hsa_queue_t*, hsa_amd_queue_priority_t priority)
{
    descriptor_state.calls.emplace_back("priority");
    descriptor_state.priority_applied  = true;
    descriptor_state.observed_priority = priority;
    return descriptor_state.priority_status;
}

hsa_status_t
mock_set_mask(const hsa_queue_t*, uint32_t count, const uint32_t* mask)
{
    descriptor_state.calls.emplace_back("mask");
    descriptor_state.mask_applied        = true;
    descriptor_state.observed_mask_count = count;
    descriptor_state.observed_mask       = (mask) ? mask[0] : 0;
    return descriptor_state.mask_status;
}

// ROCr headers use either bool or int here; the table field selects the matching instantiation.
template <typename EnabledT>
hsa_status_t
mock_enable_profiling(hsa_queue_t*, EnabledT)
{
    descriptor_state.calls.emplace_back("profiling");
    return descriptor_state.profiling_status;
}

hsa_status_t
mock_register_interceptor(hsa_queue_t*, hsa_amd_queue_intercept_handler, void*)
{
    descriptor_state.calls.emplace_back("register");
    return descriptor_state.register_status;
}

hsa_status_t
mock_destroy_queue(hsa_queue_t*)
{
    descriptor_state.calls.emplace_back("destroy");
    return HSA_STATUS_SUCCESS;
}

void
reset_descriptor_mocks()
{
    descriptor_state   = descriptor_mock_state{};
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
        registration->cb_list.clear();
    }
    registration->hsa_amd_queue_intercept_create_fn         = mock_intercept_create;
    registration->hsa_amd_queue_set_priority_fn             = mock_set_priority;
    registration->hsa_amd_queue_cu_set_mask_fn              = mock_set_mask;
    registration->hsa_amd_profiling_set_profiler_enabled_fn = mock_enable_profiling;
    registration->hsa_amd_queue_intercept_register_fn       = mock_register_interceptor;
    registration->hsa_queue_destroy_fn                      = mock_destroy_queue;
}

hsa_amd_queue_create_desc_t
make_descriptor(const uint32_t* mask)
{
    auto desc                                = hsa_amd_queue_create_desc_t{};
    desc.version                             = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.queue_size_bytes                    = 256 * sizeof(hsa_kernel_dispatch_packet_t);
    desc.priority                            = HSA_AMD_QUEUE_PRIORITY_HIGH;
    desc.engine_type                         = HSA_AMD_QUEUE_ENGINE_COMPUTE;
    desc.engine.compute.type                 = HSA_QUEUE_TYPE_MULTI;
    desc.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;
    desc.engine.compute.cu_mask_count        = 32;
    desc.engine.compute.cu_mask              = mask;
    desc.flags                               = kDeviceMemoryFlags;
    return desc;
}

struct publish_observer
{
    const hsa_amd_queue_create_desc_t* desc                 = nullptr;
    bool                               callback_seen        = false;
    bool                               attributes_ready     = false;
    bool                               output_still_private = false;
};

void
descriptor_queue_event(hsa_queue_t*,
                       hsa_agent_t,
                       rocprofiler_attach_queue_phase_t phase,
                       void*                            data)
{
    if(phase != ROCPROFILER_ATTACH_QUEUE_CREATED) return;
    auto* observer = static_cast<publish_observer*>(data);
    descriptor_state.calls.emplace_back("notify");
    observer->callback_seen    = true;
    observer->attributes_ready = descriptor_state.priority_applied && descriptor_state.mask_applied;
    observer->output_still_private = observer->desc->queue == nullptr;
}

bool
test_descriptor_attributes_before_publish()
{
    reset_descriptor_mocks();
    auto mask     = uint32_t{0x3};
    auto desc     = make_descriptor(&mask);
    auto observer = publish_observer{&desc};
    add_queue_cb(descriptor_queue_event, &observer);

    auto status = create_amd_queue(hsa_agent_t{0x42}, &desc, 1);
    auto calls  = descriptor_state.calls;
    if(desc.queue) destroy_queue(desc.queue);
    remove_queue_cb(descriptor_queue_event);

    const auto expected =
        std::vector<std::string>{"create", "priority", "mask", "profiling", "register", "notify"};
    if(status == HSA_STATUS_SUCCESS && desc.queue != nullptr && calls == expected &&
       observer.callback_seen && observer.attributes_ready && observer.output_still_private &&
       descriptor_state.observed_priority == HSA_AMD_QUEUE_PRIORITY_HIGH &&
       descriptor_state.observed_mask_count == 32 && descriptor_state.observed_mask == mask &&
       (desc.flags & kDeviceMemoryFlags) == 0)
        return true;

    std::cerr << "descriptor success: status=" << status << " queue=" << desc.queue
              << " callback_seen=" << observer.callback_seen
              << " attributes_ready=" << observer.attributes_ready
              << " output_private=" << observer.output_still_private << '\n';
    return false;
}

bool
test_descriptor_failure_is_not_published()
{
    reset_descriptor_mocks();
    descriptor_state.priority_status = HSA_STATUS_ERROR_INVALID_ARGUMENT;
    auto mask                        = uint32_t{0x3};
    auto desc                        = make_descriptor(&mask);
    auto observer                    = publish_observer{&desc};
    add_queue_cb(descriptor_queue_event, &observer);

    auto status = create_amd_queue(hsa_agent_t{0x42}, &desc, 1);
    remove_queue_cb(descriptor_queue_event);
    auto* registration   = CHECK_NOTNULL(get_queue_registration());
    auto  registry_empty = false;
    {
        auto lock      = std::lock_guard{registration->mutex};
        registry_empty = registration->queues.empty();
    }

    const auto expected = std::vector<std::string>{"create", "priority", "destroy"};
    if(status == HSA_STATUS_ERROR_INVALID_ARGUMENT && desc.queue == nullptr &&
       descriptor_state.calls == expected && !observer.callback_seen && registry_empty &&
       (desc.flags & kDeviceMemoryFlags) == kDeviceMemoryFlags)
        return true;

    std::cerr << "descriptor failure: status=" << status << " queue=" << desc.queue
              << " callback_seen=" << observer.callback_seen << " registry_empty=" << registry_empty
              << '\n';
    return false;
}

bool
test_reduced_cu_mask_is_published()
{
    reset_descriptor_mocks();
    descriptor_state.mask_status = static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED);
    auto mask                    = uint32_t{0x3};
    auto desc                    = make_descriptor(&mask);
    auto observer                = publish_observer{&desc};
    add_queue_cb(descriptor_queue_event, &observer);

    auto status = create_amd_queue(hsa_agent_t{0x42}, &desc, 1);
    if(desc.queue) destroy_queue(desc.queue);
    remove_queue_cb(descriptor_queue_event);

    if(status == HSA_STATUS_SUCCESS && desc.queue != nullptr && observer.callback_seen &&
       observer.attributes_ready && (desc.flags & kDeviceMemoryFlags) == 0)
        return true;

    std::cerr << "reduced mask: status=" << status << " queue=" << desc.queue
              << " callback_seen=" << observer.callback_seen << '\n';
    return false;
}
#endif
}  // namespace

int
main()
{
    auto passed = test_duplicate_callback();
    passed      = test_destroy_queue_notifications() && passed;
    passed      = test_queue_publication(HSA_STATUS_SUCCESS) && passed;
    passed      = test_queue_publication(HSA_STATUS_ERROR_INVALID_QUEUE) && passed;
#if defined(HSA_AMD_EXT_API_TABLE_STEP_VERSION) && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x10
    passed = test_descriptor_attributes_before_publish() && passed;
    passed = test_descriptor_failure_is_not_published() && passed;
    passed = test_reduced_cu_mask_is_published() && passed;
#endif

    if(!passed)
    {
        std::cerr << "Queue registration test FAILED\n";
        return 1;
    }

    std::cout << "Queue registration test PASSED\n";
    return 0;
}
