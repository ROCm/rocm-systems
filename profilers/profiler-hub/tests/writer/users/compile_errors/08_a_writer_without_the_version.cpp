// error: deduction|no matching|no viable
// The writer needs the tag of the version as its last argument.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
make_a_writer()
{
    writer_t writer{ "trace.db", "uuid" };
}
