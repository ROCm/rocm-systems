// error: deleted
// A writer owns its file, so it is moved or used by reference, never copied.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
copy(writer_t<api_version::v1>& writer)
{
    writer_t<api_version::v1> second = writer;
}
