// error: no member|no matching
// error: insert_memory_alloc_data
// The writer of API v2 has the calls that API v2 writes so far. It has no memory alloc.
#include <profiler-hub/cpp/writer/writer_v2.hpp>

using namespace profiler_hub;

void
write(writer_t<api_version::v2>& writer)
{
    writer.insert_memory_alloc_data(api::v2::memory_alloc_data_t{},
                                    api::v2::trace_environment_t{});
}
