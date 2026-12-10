// error: no matching|no viable|could not convert
// The writer of API v1 is made with the tag of API v1 only.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
make_a_writer()
{
    writer_t<api_version::v1> writer{ "trace.db", "uuid", api_v2 };
}
