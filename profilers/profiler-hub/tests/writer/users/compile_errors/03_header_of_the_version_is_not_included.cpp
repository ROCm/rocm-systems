// error: incomplete|undefined template
// The program asks for API v2 but includes only the header of API v1. The writer of
// API v2 is declared in version.hpp and defined in writer_v2.hpp, so it is incomplete.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
make_a_writer()
{
    writer_t<api_version::v2> writer{ std::unique_ptr<storage_t>{} };
}
