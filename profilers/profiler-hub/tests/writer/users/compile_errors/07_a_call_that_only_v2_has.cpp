// error: no member|no matching
// error: register_blob_schema_info
// The blob calls were added with schema 3.1.0. The writer of API v1 has no such call.
#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer/writer_v2.hpp>

using namespace profiler_hub;

void
write(writer_t<api_version::v1>& writer)
{
    writer.register_blob_schema_info(api::v2::blob_schema_info_t{});
}
