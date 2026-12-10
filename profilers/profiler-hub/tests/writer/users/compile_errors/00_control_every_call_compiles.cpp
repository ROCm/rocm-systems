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
}
