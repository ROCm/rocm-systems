// error: no member
// error: xcc
// In API v2 the location of a counter is in the counter (pmc_info_unique_id_t), and the
// reading has no xcc.
#include <profiler-hub/cpp/writer/writer_v2.hpp>

using namespace profiler_hub;

void
fill()
{
    api::v2::pmc_event_data_t reading;
    reading.xcc = 1;
}
