// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Rows PC-01 .. PC-12 of the test plan (S11): how ph_ctx routes an event to the source
// that owns it, and what a source reports about itself. The Kineto rows read the
// two-source context of KX-10 (source 0 = F-GPU, source 1 = F-MEM-4) because it is the
// cheapest way to get two sources.

#include "kineto_fixture.hpp"
#include "profiler-hub/c/profiler_hub.h"
#include "trace_fixtures.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <string>

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO
#    include "fakes/trace_builder.hpp"
#endif

namespace profiler_hub::test
{
namespace
{

namespace fs = std::filesystem;

// Frees a context when the test leaves its scope.
class ctx_owner
{
public:
    ctx_owner()                            = default;
    ctx_owner(const ctx_owner&)            = delete;
    ctx_owner& operator=(const ctx_owner&) = delete;
    ~ctx_owner() { reset(); }

    void reset()
    {
        if(m_ctx != nullptr) ph_ctx_free(m_ctx);
        m_ctx = nullptr;
    }

    ph_ctx_t* out() { return &m_ctx; }
    ph_ctx_t  get() const { return m_ctx; }

private:
    ph_ctx_t m_ctx = nullptr;
};

ph_event_t
make_event(uint64_t id, ph_event_type_t type, uint32_t track_id)
{
    return ph_event_t{ id, 0, 0, nullptr, type, 0, track_id };
}

std::string
text_of(const char* text)
{
    return text == nullptr ? std::string{ "<null>" } : std::string{ text };
}

#if PROFILER_HUB_ENABLE_PYTORCH_KINETO

// F-GPU with the four extra args of plan 3.3 (Input Dims, Input type, Python id on
// aten::add and bytes on the launch call).
std::string
f_gpu_plus_json()
{
    return R"json({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"Fake GPU","totalGlobalMem":1}],"traceEvents":[{"ph":"M","name":"process_name","pid":10,"tid":0,"args":{"name":"python3"}},{"ph":"M","name":"thread_name","pid":10,"tid":11,"args":{"name":"main"}},{"ph":"X","cat":"cpu_op","name":"aten::add","pid":10,"tid":11,"ts":100.0,"dur":50.0,"args":{"External id":1,"Input Dims":[[2,3]],"Input type":["float"],"Python id":5}},{"ph":"X","cat":"cuda_runtime","name":"cudaLaunchKernel","pid":10,"tid":11,"ts":110.0,"dur":10.0,"args":{"correlation":7,"External id":1,"bytes":4}},{"ph":"X","cat":"kernel","name":"vec_add","pid":0,"tid":7,"ts":130.0,"dur":20.0,"args":{"device":0,"stream":7,"correlation":7,"External id":1,"grid":[4,1,1],"block":[64,2,1],"shared memory":128}}]})json";
}

// F-MEM-4 of plan 3.3: one op and four memory instants, so source 1 has the track
// `Thread 11` with five events and two memory tracks.
std::string
f_mem4_json()
{
    return R"json({"schemaVersion":1,"deviceProperties":[{"id":0,"name":"G0"}],"traceEvents":[{"ph":"X","cat":"cpu_op","name":"op","pid":10,"tid":11,"ts":1,"dur":200},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":120.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":4096,"Bytes":4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":140.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":-4096,"Device Id":0,"Device Type":1,"Addr":1000}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":150.0,"s":"t","args":{"Total Reserved":8192,"Total Allocated":0,"Bytes":0,"Device Id":0,"Device Type":1,"Addr":1}},{"ph":"i","cat":"cpu_instant_event","name":"[memory]","pid":10,"tid":11,"ts":160.0,"s":"t","args":{"Total Reserved":100,"Total Allocated":50,"Bytes":8,"Device Id":-1,"Device Type":1,"Addr":2}}]})json";
}

// The multi-source context of KX-10. Source 0 is f_gpu.json and source 1 is f_mem.json.
// Global track ids: 0 `main` and 1 `GPU 0 / Stream 7` (source 0); 2 `Thread 11`,
// 3 `ALLOCATED MEMORY` and 4 `RESERVED MEMORY` (source 1).
class KinetoPhCtxDetail : public KinetoFixture
{
protected:
    void SetUp() override
    {
        KinetoFixture::SetUp();
        if(HasFatalFailure()) return;
        m_gpu_path = write_text(per_test_dir(), "f_gpu.json", f_gpu_json()).string();
        m_mem_path = write_text(per_test_dir(), "f_mem.json", f_mem4_json()).string();
        const char* const paths[] = { m_gpu_path.c_str(), m_mem_path.c_str() };
        ASSERT_EQ(ph_ctx_create_files(m_ctx.out(), paths, 2, nullptr), PH_RESULT_SUCCESS);
    }

    void TearDown() override
    {
        m_ctx.reset();
        KinetoFixture::TearDown();
    }

    ph_ctx_t ctx() const { return m_ctx.get(); }

    // One-source context over @p json, written under @p name.
    void open_single(ctx_owner& owner, const char* name, const std::string& json)
    {
        const std::string path    = write_text(per_test_dir(), name, json).string();
        const char* const paths[] = { path.c_str() };
        ASSERT_EQ(ph_ctx_create_files(owner.out(), paths, 1, nullptr), PH_RESULT_SUCCESS);
    }

    ph_region_details_t region(ph_ctx_t c, uint32_t track, uint64_t id) const
    {
        ph_event_t          event   = make_event(id, PH_EVENT_TYPE_REGION, track);
        ph_region_details_t details = {};
        EXPECT_EQ(ph_get_region_details(c, &event, &details, nullptr), PH_RESULT_SUCCESS);
        return details;
    }

    ph_kernel_dispatch_details_t kernel(ph_ctx_t c, uint32_t track, uint64_t id) const
    {
        ph_event_t event = make_event(id, PH_EVENT_TYPE_KERNEL_DISPATCH, track);
        ph_kernel_dispatch_details_t details = {};
        EXPECT_EQ(ph_get_kernel_dispatch_details(c, &event, &details, nullptr),
                  PH_RESULT_SUCCESS);
        return details;
    }

    ph_memory_alloc_details_t alloc(ph_ctx_t c, uint32_t track, uint64_t id) const
    {
        ph_event_t event = make_event(id, PH_EVENT_TYPE_MEMORY_ALLOCATE, track);
        ph_memory_alloc_details_t details = {};
        EXPECT_EQ(ph_get_memory_alloc_details(c, &event, &details, nullptr),
                  PH_RESULT_SUCCESS);
        return details;
    }

    std::string m_gpu_path;
    std::string m_mem_path;
    ctx_owner   m_ctx;
};

// PC-01: a detail getter asks the source that owns the given track.
TEST_F(KinetoPhCtxDetail, RegionDetailsByTrackSource)
{
    const auto first = region(ctx(), 0, 1);
    EXPECT_EQ(first.is_valid, 1u);
    EXPECT_EQ(text_of(first.name), "aten::add");

    const auto second = region(ctx(), 2, 1);
    EXPECT_EQ(second.is_valid, 1u);
    EXPECT_EQ(text_of(second.name), "op");

    // Track 99 is unknown: the call searches the sources in order and finds source 0's
    // id 1.
    const auto unknown = region(ctx(), 99, 1);
    EXPECT_EQ(unknown.is_valid, 1u);
    EXPECT_EQ(text_of(unknown.name), "aten::add");
}

// PC-02: an id that the track's source lacks gives is_valid 0, and the call succeeds.
TEST_F(KinetoPhCtxDetail, RegionDetailsMissingId)
{
    EXPECT_EQ(region(ctx(), 0, 99).is_valid, 0u);
    EXPECT_EQ(region(ctx(), 2, 3).is_valid, 0u);
}

// PC-03: correlation and the call stack stay inside the source.
TEST_F(KinetoPhCtxDetail, CorrelationAcrossSources)
{
    const ph_event_t launch     = make_event(2, PH_EVENT_TYPE_REGION, 0);
    ph_event_list_t  correlated = {};
    ASSERT_EQ(ph_get_correlated_events(ctx(), &launch, &correlated, nullptr),
              PH_RESULT_SUCCESS);
    ASSERT_EQ(correlated.list_size, 1u);
    EXPECT_EQ(correlated.events[0].track_id, 1u);
    EXPECT_EQ(correlated.events[0].id, 1u);
    EXPECT_EQ(correlated.events[0].type, PH_EVENT_TYPE_KERNEL_DISPATCH);
    EXPECT_EQ(text_of(correlated.events[0].name), "vec_add");

    ph_call_stack_t stack = {};
    ASSERT_EQ(ph_get_call_stack(ctx(), &launch, &stack, nullptr), PH_RESULT_SUCCESS);
    ASSERT_EQ(stack.list_size, 2u);
    EXPECT_EQ(text_of(stack.frames[0].program_counter.function), "cudaLaunchKernel");
    EXPECT_EQ(text_of(stack.frames[1].program_counter.function), "aten::add");
}

// PC-04: the kernel's correlation names the launch.
TEST_F(KinetoPhCtxDetail, KernelCorrelation)
{
    const auto details = kernel(ctx(), 1, 1);
    EXPECT_EQ(details.is_valid, 1u);
    EXPECT_EQ(text_of(details.name), "vec_add");

    const ph_event_t dispatch   = make_event(1, PH_EVENT_TYPE_KERNEL_DISPATCH, 1);
    ph_event_list_t  correlated = {};
    ASSERT_EQ(ph_get_correlated_events(ctx(), &dispatch, &correlated, nullptr),
              PH_RESULT_SUCCESS);
    ASSERT_EQ(correlated.list_size, 1u);
    EXPECT_EQ(correlated.events[0].track_id, 0u);
    EXPECT_EQ(correlated.events[0].id, 2u);
    EXPECT_EQ(correlated.events[0].type, PH_EVENT_TYPE_REGION);
    EXPECT_EQ(text_of(correlated.events[0].name), "cudaLaunchKernel");
}

// PC-05: allocation details follow the track's source; an unknown track is searched.
TEST_F(KinetoPhCtxDetail, AllocDetailsRouting)
{
    const auto on_thread = alloc(ctx(), 2, 1);
    EXPECT_EQ(on_thread.is_valid, 1u);
    EXPECT_EQ(text_of(on_thread.type), "ALLOC");
    EXPECT_EQ(on_thread.size, 4096u);

    const auto on_memory_track = alloc(ctx(), 3, 1);
    EXPECT_EQ(on_memory_track.is_valid, 1u);
    EXPECT_EQ(text_of(on_memory_track.type), "ALLOC");

    // Track 99 is unknown, so every source is searched and source 1 has the row.
    const auto searched = alloc(ctx(), 99, 1);
    EXPECT_EQ(searched.is_valid, 1u);
    EXPECT_EQ(text_of(searched.type), "ALLOC");

    // Source 0 owns track 0 and has no allocations. Once the track's source is known
    // there is no fallback to the other source.
    EXPECT_EQ(alloc(ctx(), 0, 1).is_valid, 0u);
}

// PC-06: kernel details follow the track's source.
TEST_F(KinetoPhCtxDetail, KernelDetailsRouting)
{
    const auto searched = kernel(ctx(), 99, 1);
    EXPECT_EQ(searched.is_valid, 1u);
    EXPECT_EQ(text_of(searched.name), "vec_add");

    const auto host_track = kernel(ctx(), 0, 1);
    EXPECT_EQ(host_track.is_valid, 1u);
    EXPECT_EQ(text_of(host_track.name), "vec_add");

    EXPECT_EQ(kernel(ctx(), 3, 1).is_valid, 0u);
    EXPECT_EQ(kernel(ctx(), 2, 1).is_valid, 0u);
}

// PC-07: the PMC types are not duration types.
TEST_F(KinetoPhCtxDetail, PmcTypeRejected)
{
    const ph_event_t pmc = make_event(1, PH_EVENT_TYPE_PMC_COUNTER, 3);

    ph_event_list_t correlated = { 7, nullptr };
    EXPECT_EQ(ph_get_correlated_events(ctx(), &pmc, &correlated, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(correlated.list_size, 0u);

    // Both getters call is_duration_event_type first (profiler_hub_c_api.cpp:84).
    ph_call_stack_t stack = { 7, nullptr };
    EXPECT_EQ(ph_get_call_stack(ctx(), &pmc, &stack, nullptr),
              PH_RESULT_INVALID_ARGUMENT);
    EXPECT_EQ(stack.list_size, 0u);
}

// PC-08: kernel- and allocation-typed events are accepted by the correlated and
// call-stack getters.
TEST_F(KinetoPhCtxDetail, NonRegionOnDurationTypes)
{
    ctx_owner gpu;
    open_single(gpu, "f_gpu_only.json", f_gpu_json());
    ASSERT_NE(gpu.get(), nullptr);

    for(const ph_event_type_t type :
        { PH_EVENT_TYPE_KERNEL_DISPATCH, PH_EVENT_TYPE_MEMORY_ALLOCATE })
    {
        SCOPED_TRACE(static_cast<int>(type));
        const ph_event_t event      = make_event(1, type, 1);
        ph_event_list_t  correlated = {};
        EXPECT_EQ(ph_get_correlated_events(gpu.get(), &event, &correlated, nullptr),
                  PH_RESULT_SUCCESS);
        ph_call_stack_t stack = {};
        EXPECT_EQ(ph_get_call_stack(gpu.get(), &event, &stack, nullptr),
                  PH_RESULT_SUCCESS);
    }
}

// PC-09: the correlated events of PC-03 and PC-04 come back with the expected ids, on
// MS and on F-GPU+. Whether those calls enter the scan that calls track_holds_event
// (ph_ctx.cpp:98) is measured by coverage of ph_ctx.cpp:98-120 over this slice's own
// tests; see the result file.
TEST_F(KinetoPhCtxDetail, CorrelatedFallbackScan)
{
    ctx_owner plus;
    open_single(plus, "f_gpu_plus.json", f_gpu_plus_json());
    ASSERT_NE(plus.get(), nullptr);

    for(const ph_ctx_t c : { ctx(), plus.get() })
    {
        const ph_event_t launch     = make_event(2, PH_EVENT_TYPE_REGION, 0);
        ph_event_list_t  correlated = {};
        ASSERT_EQ(ph_get_correlated_events(c, &launch, &correlated, nullptr),
                  PH_RESULT_SUCCESS);
        ASSERT_EQ(correlated.list_size, 1u);
        EXPECT_EQ(correlated.events[0].id, 1u);
        EXPECT_EQ(correlated.events[0].type, PH_EVENT_TYPE_KERNEL_DISPATCH);

        const ph_event_t dispatch = make_event(1, PH_EVENT_TYPE_KERNEL_DISPATCH, 1);
        correlated                = {};
        ASSERT_EQ(ph_get_correlated_events(c, &dispatch, &correlated, nullptr),
                  PH_RESULT_SUCCESS);
        ASSERT_EQ(correlated.list_size, 1u);
        EXPECT_EQ(correlated.events[0].id, 2u);
        EXPECT_EQ(correlated.events[0].type, PH_EVENT_TYPE_REGION);
    }
}

// PC-10: trace_source_guid of a source without a GUID.
TEST_F(KinetoPhCtxDetail, TraceSourceGuidKineto)
{
    ph_trace_source_t first = {};
    ASSERT_EQ(ph_get_trace_source(ctx(), 0, &first), PH_RESULT_SUCCESS);
    EXPECT_EQ(text_of(first.guid), "");
    EXPECT_EQ(text_of(first.path), m_gpu_path);

    ph_trace_source_t second = {};
    ASSERT_EQ(ph_get_trace_source(ctx(), 1, &second), PH_RESULT_SUCCESS);
    EXPECT_EQ(text_of(second.guid), "");
    EXPECT_EQ(text_of(second.path), m_mem_path);
}

// PC-12: with one source every event goes to that source, whatever the track id.
TEST_F(KinetoPhCtxDetail, SourceForEventSingleSource)
{
    ctx_owner plus;
    open_single(plus, "f_gpu_plus.json", f_gpu_plus_json());
    ASSERT_NE(plus.get(), nullptr);

    const auto details = region(plus.get(), 99, 1);
    EXPECT_EQ(details.is_valid, 1u);
    EXPECT_EQ(text_of(details.name), "aten::add");
}

#endif  // PROFILER_HUB_ENABLE_PYTORCH_KINETO

// PC-11: a rocpd source reports the GUID of its database. Built on every build.
TEST(PhCtxDetail, TraceSourceGuidRocpd)
{
    const scoped_test_dir dir;
    const std::string     path = (dir.path() / "rocpd.db").string();
    write_thread_track_with_two_regions(path);

    ctx_owner owner;
    ASSERT_EQ(ph_ctx_create(owner.out(), path.c_str(), nullptr), PH_RESULT_SUCCESS);

    ph_trace_source_t source = {};
    ASSERT_EQ(ph_get_trace_source(owner.get(), 0, &source), PH_RESULT_SUCCESS);
    EXPECT_EQ(text_of(source.guid), std::string{ trace_uuid });
    EXPECT_EQ(text_of(source.path), path);
}

}  // namespace
}  // namespace profiler_hub::test
