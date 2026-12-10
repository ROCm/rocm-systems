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

// White-box inclusion is intentional: this regression verifies the helper's private callback
// registry and replay behavior without requiring GPU timing or adding a production test API.
#include "lib/rocprofiler-sdk-attach/queue_registration.cpp"

#include <atomic>
#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

namespace
{
auto create_count     = std::atomic<uint64_t>{0};
auto callback_entered = std::atomic<bool>{false};
auto release_callback = std::atomic<bool>{false};

void
queue_event(hsa_queue_t*, hsa_agent_t, rocprofiler_attach_queue_phase_t phase, void*)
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
}  // namespace

int
main()
{
    auto* registration = CHECK_NOTNULL(get_queue_registration());
    // Opaque handles are sufficient because this test exercises callback bookkeeping only; no HSA
    // operation dereferences either queue.
    auto* first_queue   = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x1000});
    auto* second_queue  = reinterpret_cast<hsa_queue_t*>(uintptr_t{0x2000});
    auto  agent         = hsa_agent_t{0x42};
    auto  callback_data = uint64_t{0};

    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.emplace(first_queue, queue_entry_t{agent, nullptr, nullptr});
    }

    auto status_1 = 0;
    // Keep the first existing-queue replay active while the duplicate registration is attempted.
    // This models HSA replay racing queue activity without relying on GPU scheduling.
    auto first_registration =
        std::thread{[&]() { status_1 = add_queue_cb(queue_event, &callback_data); }};
    while(!callback_entered.load(std::memory_order_acquire))
        std::this_thread::yield();

    // Attempt the duplicate registration while the first registration is replaying an existing
    // queue. The duplicate must return without storing another callback or replaying the queue.
    auto status_2 = add_queue_cb(queue_event, &callback_data);
    release_callback.store(true, std::memory_order_release);
    first_registration.join();

    auto callbacks = std::vector<queue_cb_entry_t>{};
    {
        auto lock = std::lock_guard{registration->mutex};
        callbacks = registration->cb_list;
    }

    // Model notification for a queue created after both subscription attempts.
    for(const auto& entry : callbacks)
        entry.cb(second_queue, agent, ROCPROFILER_ATTACH_QUEUE_CREATED, entry.data);

    remove_queue_cb(queue_event);
    {
        auto lock = std::lock_guard{registration->mutex};
        registration->queues.clear();
    }

    if(status_1 != 0 || status_2 != 0 || callbacks.size() != 1 || create_count.load() != 2)
    {
        std::cerr << "Duplicate queue callback test FAILED: status_1=" << status_1
                  << " status_2=" << status_2 << " callbacks=" << callbacks.size()
                  << " creates=" << create_count.load() << '\n';
        return 1;
    }

    std::cout << "Duplicate queue callback test PASSED\n";
    return 0;
}
