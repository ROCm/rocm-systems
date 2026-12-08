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
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "lib/rocprofiler-sdk/hsa/device_signal_pool.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>

namespace
{
using rocprofiler::hsa::create_device_signal_pool;

struct api_tables
{
    CoreApiTable core{};
    AmdExtTable  ext{};

    api_tables()
    {
        core.version = {
            HSA_CORE_API_TABLE_MAJOR_VERSION, sizeof(core), HSA_CORE_API_TABLE_STEP_VERSION, 0};
        ext.version = {HSA_AMD_EXT_API_TABLE_MAJOR_VERSION,
                       sizeof(ext),
                       HSA_AMD_EXT_API_TABLE_STEP_VERSION,
                       0};
    }
};

struct device_signal_pool
: ::testing::Test
, api_tables
{
#if HSA_AMD_EXT_API_TABLE_MAJOR_VERSION >= 0x02 && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
    static constexpr hsa_agent_t unsupported_gpu{3};
    static constexpr hsa_agent_t failed_query_gpu{4};
    static uint64_t              candidate_pool(hsa_agent_t gpu) { return gpu.handle * 10 + 1; }

    struct member
    {
        uint64_t           pool;
        hsa_signal_value_t value;
    };

    std::map<uint64_t, member> live;
    std::set<uint64_t>         batches;
    uint64_t                   next           = 0;
    size_t                     creates        = 0;
    bool                       fail_create    = false;
    bool                       runtime_closed = false;

    // ROCr's C entry points take no test context.
    inline static device_signal_pool* active = nullptr;
    static device_signal_pool&        fake()
    {
        EXPECT_FALSE(active->runtime_closed) << "ROCr call after close";
        return *active;
    }

    template <typename R, typename... Args>
    static void forbid_rmw(R (*&fn)(Args...))
    {
        fn = [](Args...) -> R {
            ADD_FAILURE() << "host read-modify-write on a device signal";
            return R();
        };
    }

    void SetUp() override
    {
        active                                    = this;
        ext.hsa_amd_agent_iterate_memory_pools_fn = [](hsa_agent_t agent, auto visit, void* data) {
            fake();
            // Each agent has one incapable pool followed by a candidate pool.
            auto status = visit({agent.handle * 10}, data);
            return status == HSA_STATUS_SUCCESS ? visit({candidate_pool(agent)}, data) : status;
        };
        ext.hsa_amd_memory_pool_get_info_fn =
            [](hsa_amd_memory_pool_t pool, hsa_amd_memory_pool_info_t attr, void* out) {
                fake();
                if(attr != HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE)
                    return HSA_STATUS_ERROR_INVALID_ARGUMENT;
                *static_cast<bool*>(out) =
                    pool.handle % 10 == 1 && pool.handle != candidate_pool(unsupported_gpu);
                // This output is true even though the query failed; it must not be used.
                return pool.handle == candidate_pool(failed_query_gpu) ? HSA_STATUS_ERROR
                                                                       : HSA_STATUS_SUCCESS;
            };
        ext.hsa_amd_signal_batch_create_fn = [](uint32_t                  count,
                                                const hsa_signal_value_t* initial,
                                                uint32_t                  consumers,
                                                const hsa_agent_t*        agents,
                                                uint64_t                  attributes,
                                                hsa_amd_memory_pool_t     pool,
                                                hsa_amd_signal_batch_t*   batch,
                                                hsa_signal_t*             out) {
            auto& f = fake();
            ++f.creates;
            if(f.fail_create) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
            EXPECT_EQ(consumers, 1u);
            EXPECT_NE(agents, nullptr);
            if(consumers == 1 && agents)
            {
                EXPECT_EQ(pool.handle, candidate_pool(agents[0]));
            }
            EXPECT_NE(attributes & HSA_AMD_SIGNAL_AMD_GPU_ONLY, 0u);
            batch->handle = ++f.next;
            f.batches.insert(batch->handle);
            for(uint32_t i = 0; i < count; ++i)
            {
                out[i].handle = ++f.next * 64;
                f.live.emplace(out[i].handle, member{pool.handle, initial[i]});
            }
            return HSA_STATUS_SUCCESS;
        };
        ext.hsa_amd_signal_batch_destroy_fn = [](hsa_amd_signal_batch_t batch) {
            EXPECT_EQ(fake().batches.erase(batch.handle), 1u);
            return HSA_STATUS_SUCCESS;
        };
        core.hsa_signal_destroy_fn = [](hsa_signal_t signal) {
            EXPECT_EQ(fake().live.erase(signal.handle), 1u);
            return HSA_STATUS_SUCCESS;
        };
        core.hsa_signal_store_relaxed_fn =
            core.hsa_signal_store_screlease_fn = [](hsa_signal_t signal, hsa_signal_value_t value) {
                fake().live.at(signal.handle).value = value;
            };

#    define FORBID_RMW(op)                                                                         \
        forbid_rmw(core.hsa_signal_##op##_relaxed_fn);                                             \
        forbid_rmw(core.hsa_signal_##op##_scacquire_fn);                                           \
        forbid_rmw(core.hsa_signal_##op##_screlease_fn);                                           \
        forbid_rmw(core.hsa_signal_##op##_scacq_screl_fn)
        FORBID_RMW(add);
        FORBID_RMW(subtract);
        FORBID_RMW(and);
        FORBID_RMW(or);
        FORBID_RMW(xor);
        FORBID_RMW(exchange);
        FORBID_RMW(cas);
#    undef FORBID_RMW
    }

    void TearDown() override { active = nullptr; }

    void complete(rocprofiler::hsa::device_signal_pool& pool, hsa_signal_t signal)
    {
        live.at(signal.handle).value = 0;  // simulated GPU completion
        release_device_signal(pool, signal);
    }
#endif
};

TEST_F(device_signal_pool, no_batch_api)
{
    // Entries absent from the runtime table stay null; older headers need not declare them.
    auto api = api_tables{};
    EXPECT_FALSE(create_device_signal_pool({1}, api.core, api.ext));
}

#if HSA_AMD_EXT_API_TABLE_MAJOR_VERSION >= 0x02 && HSA_AMD_EXT_API_TABLE_STEP_VERSION >= 0x17
TEST_F(device_signal_pool, missing_entries_or_short_table)
{
    auto no_create                             = ext;
    auto no_destroy                            = ext;
    auto truncated                             = ext;
    auto wrong_major                           = ext;
    no_create.hsa_amd_signal_batch_create_fn   = nullptr;
    no_destroy.hsa_amd_signal_batch_destroy_fn = nullptr;
    // The slot exists in this test's storage but its last byte is outside the advertised extent.
    truncated.version.minor_id = offsetof(AmdExtTable, hsa_amd_signal_batch_destroy_fn) +
                                 sizeof(ext.hsa_amd_signal_batch_destroy_fn) - 1;
    ++wrong_major.version.major_id;
    for(const auto& table : {no_create, no_destroy, truncated, wrong_major})
    {
        EXPECT_FALSE(create_device_signal_pool({1}, core, table));
    }
    EXPECT_EQ(creates, 0u);
}

TEST_F(device_signal_pool, unsupported_gpu_or_failed_capability_query)
{
    for(auto gpu : {unsupported_gpu, failed_query_gpu})
    {
        SCOPED_TRACE(gpu.handle);
        EXPECT_FALSE(create_device_signal_pool(gpu, core, ext));
    }
    EXPECT_EQ(creates, 0u);
}

TEST_F(device_signal_pool, pools_are_per_agent)
{
    auto a = create_device_signal_pool({1}, core, ext);
    auto b = create_device_signal_pool({2}, core, ext);
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    auto x = acquire_device_signal(*a);
    auto y = acquire_device_signal(*b);
    ASSERT_NE(x.handle, 0u);
    ASSERT_NE(y.handle, 0u);
    EXPECT_EQ(live.at(x.handle).pool, candidate_pool({1}));
    EXPECT_EQ(live.at(y.handle).pool, candidate_pool({2}));
    complete(*a, x);
    close_device_signal_pool(*a);
    EXPECT_EQ(live.count(x.handle), 0u);
    ASSERT_EQ(live.count(y.handle), 1u);
    complete(*b, y);
    close_device_signal_pool(*b);
    EXPECT_TRUE(live.empty());
    EXPECT_TRUE(batches.empty());
}

TEST_F(device_signal_pool, failed_growth_preserves_returned_signals)
{
    auto pool = create_device_signal_pool({1}, core, ext);
    ASSERT_TRUE(pool);
    auto first = acquire_device_signal(*pool);
    ASSERT_NE(first.handle, 0u);
    EXPECT_EQ(live.at(first.handle).value, 1);
    // Hold every member, regardless of chunk size or free-list order.
    auto               capacity = live.size();
    std::set<uint64_t> held{first.handle};
    for(size_t i = 1; i < capacity; ++i)
    {
        auto s = acquire_device_signal(*pool);
        ASSERT_NE(s.handle, 0u);
        ASSERT_TRUE(held.insert(s.handle).second);
    }
    fail_create = true;
    auto before = creates;
    EXPECT_EQ(acquire_device_signal(*pool).handle, 0u);
    EXPECT_GT(creates, before);
    complete(*pool, first);
    auto reused = acquire_device_signal(*pool);
    ASSERT_EQ(reused.handle, first.handle);
    EXPECT_EQ(live.at(reused.handle).value, 1);
    for(auto id : held)
        complete(*pool, {id});
    close_device_signal_pool(*pool);
    EXPECT_TRUE(live.empty());
    EXPECT_TRUE(batches.empty());
}

TEST_F(device_signal_pool, close_leaves_in_flight_member_alone)
{
    auto pool = create_device_signal_pool({1}, core, ext);
    ASSERT_TRUE(pool);
    auto in_flight = acquire_device_signal(*pool);
    auto done      = acquire_device_signal(*pool);
    ASSERT_NE(in_flight.handle, 0u);
    ASSERT_NE(done.handle, 0u);
    ASSERT_NE(in_flight.handle, done.handle);
    complete(*pool, done);
    close_device_signal_pool(*pool);
    ASSERT_EQ(live.size(), 1u);
    EXPECT_EQ(live.count(in_flight.handle), 1u);
    EXPECT_TRUE(batches.empty());
    runtime_closed = true;
    complete(*pool, in_flight);
    EXPECT_EQ(acquire_device_signal(*pool).handle, 0u);
    close_device_signal_pool(*pool);
}
#endif
}  // namespace
