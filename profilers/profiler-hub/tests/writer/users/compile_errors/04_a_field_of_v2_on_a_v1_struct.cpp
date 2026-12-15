// error: no member
// error: parent_event_id
// parent_event_id was added in schema 3.1.0, so it is a field of API v2 only.
#include <profiler-hub/cpp/writer/writer_v1.hpp>

using namespace profiler_hub;

void
fill()
{
    api::v1::event_data_t event;
    event.parent_event_id = 0;
}
