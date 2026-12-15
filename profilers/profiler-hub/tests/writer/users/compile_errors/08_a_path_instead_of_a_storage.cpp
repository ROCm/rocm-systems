// error: no matching|no viable|could not convert
// The writer is made from a storage, not from a path and a uuid.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
make_a_writer()
{
    writer_t writer{ "trace.db", "uuid" };
}
