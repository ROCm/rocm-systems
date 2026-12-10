// DISABLED: users/CMakeLists.txt does not run this snippet. The deleted overloads of
// writer_v1.hpp are commented out, so the compiler says "cannot convert" and not
// "deleted". The line `// error: deleted` below is the old message.
// error: deleted
// error: v2::region_data_t
// A struct of API v2 given to the writer of API v1. The deleted overload of the call
// matches any other struct, and the compiler names the struct it got.
#include <profiler-hub/cpp/writer/api_v2.hpp>
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
write(writer_t<api_version::v1>& writer)
{
    api::v2::region_data_t       region;  // a struct of API v2
    api::v1::trace_environment_t env;
    writer.insert_region_data(region, env);
}
