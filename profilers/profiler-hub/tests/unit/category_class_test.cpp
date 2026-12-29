// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S6: what a trace category string means (plan rows CC-01 .. CC-04). Pure functions, so
// the rows take no files.

#include "formats/pytorch/category_class.hpp"

#include <gtest/gtest.h>

#include <optional>
#include <string_view>

namespace profiler_hub::pytorch
{
namespace
{
using reader_types::event_type_t;

constexpr std::string_view k_any_name = "x";

// CC-01: one case per category in the table. `own_type` is the type the category carries
// itself; a category with none is served as regions.
void
expect_class(std::string_view            category,
             bool                        gpu,
             bool                        launch_site,
             std::optional<event_type_t> own_type)
{
    const auto cls = classify_category(category);
    EXPECT_EQ(cls.gpu, gpu) << category;
    EXPECT_EQ(cls.launch_site, launch_site) << category;
    EXPECT_EQ(cls.event_type, own_type) << category;
    EXPECT_EQ(event_type_of(cls, k_any_name), own_type.value_or(event_type_t::region))
        << category;
}

#define KINETO_CC_TABLE_CASE(case_name, category, gpu, launch_site, own_type)            \
    TEST(KinetoCategoryClass, Table_##case_name)                                         \
    {                                                                                    \
        expect_class(category, gpu, launch_site, own_type);                              \
    }

KINETO_CC_TABLE_CASE(cpu_op, "cpu_op", false, false, event_type_t::region)
KINETO_CC_TABLE_CASE(python_function,
                     "python_function",
                     false,
                     false,
                     event_type_t::region)
KINETO_CC_TABLE_CASE(cuda_runtime, "cuda_runtime", false, true, event_type_t::region)
KINETO_CC_TABLE_CASE(cuda_driver, "cuda_driver", false, true, event_type_t::region)
KINETO_CC_TABLE_CASE(mtia_runtime, "mtia_runtime", false, true, event_type_t::region)
KINETO_CC_TABLE_CASE(Runtime, "Runtime", false, true, event_type_t::region)
KINETO_CC_TABLE_CASE(kernel, "kernel", true, false, event_type_t::kernel_dispatch)
KINETO_CC_TABLE_CASE(Kernel, "Kernel", true, false, event_type_t::kernel_dispatch)
KINETO_CC_TABLE_CASE(gpu_memcpy, "gpu_memcpy", true, false, event_type_t::memory_copy)
KINETO_CC_TABLE_CASE(Memcpy, "Memcpy", true, false, event_type_t::memory_copy)
KINETO_CC_TABLE_CASE(gpu_memset, "gpu_memset", true, false, std::nullopt)
KINETO_CC_TABLE_CASE(gpu_user_annotation,
                     "gpu_user_annotation",
                     true,
                     false,
                     std::nullopt)
KINETO_CC_TABLE_CASE(Memset, "Memset", true, false, std::nullopt)
KINETO_CC_TABLE_CASE(cuda_sync, "cuda_sync", true, false, std::nullopt)
KINETO_CC_TABLE_CASE(mtia_ccp_events,
                     "mtia_ccp_events",
                     true,
                     false,
                     event_type_t::kernel_dispatch)

#undef KINETO_CC_TABLE_CASE

// CC-02: anything not in the table is a plain host event, whatever it looks like.
TEST(KinetoCategoryClass, UnknownIsHostRegion)
{
    for(const std::string_view category : { std::string_view{ "unknown_cat" },
                                            std::string_view{ "CPU_OP" },
                                            std::string_view{ "" },
                                            std::string_view{ "cpu_op " } })
    {
        const auto cls = classify_category(category);
        EXPECT_FALSE(cls.gpu) << '"' << category << '"';
        EXPECT_FALSE(cls.launch_site) << '"' << category << '"';
        EXPECT_EQ(event_type_of(cls, k_any_name), event_type_t::region)
            << '"' << category << '"';
    }
}

// CC-03: the one name per category that has a type of its own; the match is exact.
TEST(KinetoCategoryClass, NamedEventOverrides)
{
    const auto sync = classify_category("cuda_sync");
    EXPECT_EQ(event_type_of(sync, "Stream Wait Event"), event_type_t::hip_event);
    EXPECT_EQ(event_type_of(sync, "Stream Synchronize"), event_type_t::region);
    EXPECT_EQ(event_type_of(sync, "stream wait event"), event_type_t::region);

    const auto mtia = classify_category("mtia_ccp_events");
    EXPECT_EQ(event_type_of(mtia, "dma_request"), event_type_t::memory_copy);
    EXPECT_EQ(event_type_of(mtia, "dma_request2"), event_type_t::kernel_dispatch);
    EXPECT_EQ(event_type_of(mtia, "x"), event_type_t::kernel_dispatch);
}

// CC-04: a category without an override ignores a name that matches another category's.
TEST(KinetoCategoryClass, NamedEventIgnoredOnOtherCategories)
{
    EXPECT_EQ(event_type_of(classify_category("kernel"), "Stream Wait Event"),
              event_type_t::kernel_dispatch);
    EXPECT_EQ(event_type_of(classify_category("cpu_op"), "dma_request"),
              event_type_t::region);
}
}  // namespace
}  // namespace profiler_hub::pytorch
