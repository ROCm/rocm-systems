// error: deduction|no matching|no viable
// The version is the tag api_v1 or api_v2, not the value of the enum.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
make_a_writer()
{
    writer_t writer{ "trace.db", "uuid", api_version::v1 };
}
