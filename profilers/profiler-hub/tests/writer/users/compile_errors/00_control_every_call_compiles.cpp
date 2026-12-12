// error: none
// The control: the calls of the other snippets, written with the right struct, compile.
// If this snippet fails, the other snippets fail for a wrong reason.
#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer/writer_v2.hpp>

using namespace profiler_hub;

void
write_with_both_versions(writer_t<api_version::v1>& v1, writer_t<api_version::v2>& v2)
{
    api::v1::trace_environment_t env1;
    api::v2::trace_environment_t env2;

    api::v1::region_data_t region1;
    api::v2::region_data_t region2;
    region2.event.emplace().parent_event_id = 0;  // only API v2 has a parent event

    v1.insert_region_data(region1, env1);
    v2.insert_region_data(region2, env2);

    api::v1::pmc_event_data_t reading1;
    reading1.xcc = 1;  // only API v1 has the location on the reading
    v1.insert_pmc_event_data(reading1, api::v1::pmc_info_unique_id_t{});
    v2.insert_pmc_event_data(api::v2::pmc_event_data_t{},
                             api::v2::pmc_info_unique_id_t{});

    v1.insert_memory_alloc_data(api::v1::memory_alloc_data_t{}, env1);

    // API v2 has every call of API v1, with the structs of API v2 where they changed.
    v2.insert_kernel_dispatch_data(api::v2::kernel_dispatch_data_t{}, env2);
    v2.insert_memory_copy_data(api::v2::memory_copy_data_t{}, env2);
    v2.insert_memory_alloc_data(api::v2::memory_alloc_data_t{}, env2);
    v2.insert_graph_launch_data(api::v2::graph_launch_data_t{}, env2);
    v2.insert_hip_event_data(api::v2::hip_event_data_t{}, env2);

    // The calls that only API v2 has.
    v2.register_blob_schema_info(api::v2::blob_schema_info_t{});
    v2.register_blob_field_info(api::v2::blob_field_info_t{});
    v2.insert_blob_event_data(api::v2::blob_event_data_t{}, env2);
    v2.insert_gpu_pc_sample_data(api::v2::gpu_pc_sample_data_t{}, env2);
    v2.insert_disassembly_data(api::v2::disassembly_data_t{}, env2);
}
