// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>

namespace marker_trace
{
// Binary layout shared with the offline reader.
struct SpmSample
{
    uint64_t timestamp;
    uint64_t counter_id;
    double   value;
};
static_assert(sizeof(SpmSample) == 24);

}  // namespace marker_trace
