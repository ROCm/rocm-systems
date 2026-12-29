// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S8 extremes (plan 4.A.10, KEX-01 and KEX-02): what the detail getters of pytorch_source
// do with ids no event has and with args text that is not JSON. Both rows drive the
// source through a fake store loader.

#include "kineto_fixture.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include "common/thread_pool.hpp"
#    include "fakes/fake_store_loader.hpp"
#    include "fakes/trace_builder.hpp"
#    include "formats/pytorch/kineto_loader.hpp"
#    include "formats/pytorch/pytorch_source.hpp"
#    include "formats/pytorch/pytorch_store.hpp"

namespace profiler_hub::test
{
namespace
{

using rt::event_type_t;

struct opened_t
{
    std::shared_ptr<fake_store_loader>       loader;
    std::unique_ptr<pytorch::pytorch_source> source;
};

opened_t
open_fake(loaded_trace_t trace)
{
    opened_t opened;
    opened.loader = std::make_shared<fake_store_loader>(
        fake_store_script_t{}.returning(pytorch::derive_store(std::move(trace))));
    const source_request_t request{
        "/x/y.json",
        "uuid-1",
        rt::trace_format_t{ rt::trace_schema_t::pytorch_kineto, version_t{ 1, 0, 0 } }
    };
    opened.source = std::make_unique<pytorch::pytorch_source>(request, opened.loader);
    common::thread_pool workers{ 1 };
    catalog_cache_t     cache;
    opened.source->load_catalog(workers, cache);
    return opened;
}

rt::timeline_event_t
event_of(pytorch::pytorch_source& source, event_type_t type, std::size_t id)
{
    rt::timeline_event_t event{};
    event.unique_identifier = { id, type };
    event.track             = source.track_of(event);
    return event;
}

void
expect_one_load(const opened_t& opened)
{
    EXPECT_EQ(opened.loader->stats()->load_calls, 1u);
    EXPECT_EQ(opened.loader->stats()->paths, std::vector<std::string>{ "/x/y.json" });
}

}  // namespace

// KEX-01: id 0 and the largest id on every detail getter come back empty and do not
// throw.
TEST(KinetoDetailsFake, ExtremeEventIds)
{
    auto  opened = open_fake(f_gpu_trace());
    auto& source = *opened.source;

    for(const std::size_t id :
        { std::size_t{ 0 }, std::numeric_limits<std::size_t>::max() })
    {
        EXPECT_NO_THROW({
            EXPECT_FALSE(source.region_details(event_of(source, event_type_t::region, id))
                             .has_value())
                << id;
            EXPECT_FALSE(source
                             .kernel_dispatch_details(
                                 event_of(source, event_type_t::kernel_dispatch, id))
                             .has_value())
                << id;
            EXPECT_FALSE(
                source
                    .memory_copy_details(event_of(source, event_type_t::memory_copy, id))
                    .has_value())
                << id;
            EXPECT_FALSE(source
                             .memory_alloc_details(
                                 event_of(source, event_type_t::memory_allocate, id))
                             .has_value())
                << id;
        });
    }
    expect_one_load(opened);
}

// KEX-02: args text that is not JSON still gives the details: the raw text is the extdata
// and every value read from it is the default.
TEST(KinetoDetailsFake, ArgsNotJson)
{
    constexpr const char* k_bad = "not json {";

    auto trace = f_table_trace();
    for(const std::size_t index :
        { std::size_t{ 0 }, std::size_t{ 6 }, std::size_t{ 9 }, std::size_t{ 13 } })
    {
        set_event_args(trace, index, k_bad);
    }
    auto  opened = open_fake(std::move(trace));
    auto& source = *opened.source;

    // aten::mm (region 1)
    const auto region = source.region_details(event_of(source, event_type_t::region, 1));
    ASSERT_TRUE(region.has_value());
    EXPECT_EQ(region->name, "aten::mm");
    EXPECT_EQ(region->extdata, k_bad);
    EXPECT_TRUE(region->args.empty());

    // kA (kernel 1)
    const auto kernel = source.kernel_dispatch_details(
        event_of(source, event_type_t::kernel_dispatch, 1));
    ASSERT_TRUE(kernel.has_value());
    EXPECT_EQ(kernel->name, "kA");
    EXPECT_EQ(kernel->extdata, k_bad);
    EXPECT_EQ(kernel->grid_size_x, 0u);
    EXPECT_EQ(kernel->grid_size_y, 0u);
    EXPECT_EQ(kernel->grid_size_z, 0u);
    EXPECT_EQ(kernel->workgroup_size_x, 0u);
    EXPECT_EQ(kernel->workgroup_size_y, 0u);
    EXPECT_EQ(kernel->workgroup_size_z, 0u);
    EXPECT_FALSE(kernel->group_segment_size.has_value());

    // the HtoD copy (copy 1)
    const auto copy =
        source.memory_copy_details(event_of(source, event_type_t::memory_copy, 1));
    ASSERT_TRUE(copy.has_value());
    EXPECT_EQ(copy->extdata, k_bad);
    EXPECT_EQ(copy->size, 0u);
    EXPECT_FALSE(copy->dst_address.has_value());
    EXPECT_FALSE(copy->src_address.has_value());

    // the first memory event (alloc 1): size and address come from the memory sample,
    // not from the text, so only the extdata is the raw text.
    const auto alloc =
        source.memory_alloc_details(event_of(source, event_type_t::memory_allocate, 1));
    ASSERT_TRUE(alloc.has_value());
    EXPECT_EQ(alloc->extdata, k_bad);
    EXPECT_EQ(alloc->size, 4096u);
    ASSERT_TRUE(alloc->address.has_value());
    EXPECT_EQ(*alloc->address, 1000u);

    expect_one_load(opened);
}

}  // namespace profiler_hub::test

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO
