// error: is not a member|no type named|no member named
// error: blob_schema_info_t
// The blob records were added in schema 3.1.0. API v1 has no such struct.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
fill()
{
    api::v1::blob_schema_info_t blob;
}
