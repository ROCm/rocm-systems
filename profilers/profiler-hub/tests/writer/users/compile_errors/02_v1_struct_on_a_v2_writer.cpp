// DISABLED: users/CMakeLists.txt does not run this snippet. The deleted overloads of
// writer_v2.hpp are commented out, so the compiler says "cannot convert" and not
// "deleted". The line `// error: deleted` below is the old message.
// error: deleted
// error: v1::region_data_t
// A struct of API v1 given to the writer of API v2.
#include <profiler-hub/cpp/writer/api_v1.hpp>
#include <profiler-hub/cpp/writer/writer_v2.hpp>

using namespace profiler_hub;

void
write(writer_t<api_version::v2>& writer)
{
    api::v1::region_data_t       region;  // a struct of API v1
    api::v2::trace_environment_t env;
    writer.insert_region_data(region, env);
}
