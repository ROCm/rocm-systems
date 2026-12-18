// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/cpp/reader_types.hpp"
#include "reader_catalog.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace
{

using namespace profiler_hub;

constexpr uint64_t max_u64 = std::numeric_limits<uint64_t>::max();

reader_types::track_info_ptr_t
make_track(size_t id, size_t event_count)
{
    auto track         = std::make_shared<reader_types::track_info_t>();
    track->id          = id;
    track->category    = reader_types::track_kind_t::pmc_memory;
    track->event_count = event_count;
    return track;
}

memory_activity_point_t
make_point(uint64_t id, uint64_t start, uint64_t end, double value)
{
    memory_activity_point_t point;
    point.id    = id;
    point.start = start;
    point.end   = end;
    point.value = value;
    return point;
}

// RCV-01: the timestamps at both ends of the range pass through whole, and taking the
// id span over them does no arithmetic that could overflow (UBSan).
TEST(ReaderCatalogData, MaxTimestamp)
{
    reader_catalog_t catalog;
    auto             track = make_track(7, 2);
    track->start_ts        = 0;
    track->end_ts          = static_cast<size_t>(max_u64);
    catalog.add_memory_activity_track(
        track, { make_point(1, 0, 0, 1.0), make_point(2, max_u64, max_u64, 2.0) });

    ASSERT_EQ(catalog.tracks.size(), 1U);
    EXPECT_EQ(catalog.tracks.front()->start_ts, 0U);
    EXPECT_EQ(catalog.tracks.front()->end_ts, static_cast<size_t>(max_u64));

    const auto* points = catalog.memory_activity_points(7);
    ASSERT_NE(points, nullptr);
    ASSERT_EQ(points->size(), 2U);
    EXPECT_EQ((*points)[0].start, 0U);
    EXPECT_EQ((*points)[0].end, 0U);
    EXPECT_EQ((*points)[1].start, max_u64);
    EXPECT_EQ((*points)[1].end, max_u64);

    uint64_t first = 0;
    uint64_t last  = 0;
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 1U);
    EXPECT_EQ(last, 2U);
}

// RCV-02: the plan's "track_of(unknown)" has no counterpart on the catalog, which has
// no track_of. The lookup of a track id that was never added is
// memory_activity_points, and that is what this row asks.
TEST(ReaderCatalogData, UnknownTrackIdIsEmpty)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(
        make_track(7, 2),
        { make_point(1, 0, 0, 1.0), make_point(2, max_u64, max_u64, 2.0) });

    EXPECT_NO_THROW({
        EXPECT_EQ(catalog.memory_activity_points(8), nullptr);
        EXPECT_EQ(catalog.memory_activity_points(0), nullptr);
        EXPECT_EQ(catalog.memory_activity_points(static_cast<size_t>(max_u64)), nullptr);
    });
    EXPECT_EQ(catalog.tracks.size(), 1U) << "a lookup adds nothing";
    EXPECT_NE(catalog.memory_activity_points(7), nullptr);
}

// RCV-03: a NaN or an infinity in a value must not reach the stored series or the
// track's range. DL-018 asks add_memory_activity_track to leave such points out; the
// guard is not in the code yet, so this row is red until 046 adds it.
TEST(ReaderCatalogData, NonFiniteValuesDoNotPoisonMinMax)
{
    constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf_value = std::numeric_limits<double>::infinity();

    reader_catalog_t catalog;
    const auto       track = make_track(7, 4);
    catalog.add_memory_activity_track(track,
                                      { make_point(20, 100, 110, 1.0),
                                        make_point(5, 200, 210, nan_value),
                                        make_point(30, 300, 310, 3.0),
                                        make_point(99, 400, 410, inf_value) });

    ASSERT_EQ(catalog.tracks.size(), 1U);
    const auto* points = catalog.memory_activity_points(7);
    ASSERT_NE(points, nullptr);
    EXPECT_EQ(points->size(), 2U) << "the NaN point and the +inf point are left out";
    for(const memory_activity_point_t& point : *points)
    {
        EXPECT_TRUE(std::isfinite(point.value)) << "stored point id " << point.id;
    }

    EXPECT_EQ(track->event_count, 2U) << "event_count is the number of points kept";

    uint64_t first = 0;
    uint64_t last  = 0;
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 20U) << "the id span covers the kept points only";
    EXPECT_EQ(last, 30U);

    ASSERT_TRUE(track->value_range.has_value());
    EXPECT_EQ(track->value_range->min, 1.0);
    EXPECT_EQ(track->value_range->max, 3.0);
}

// RCV-04: id 0 and the largest id are real ids. Neither may read as "no id", and the
// span runs from one to the other.
TEST(ReaderCatalogData, SentinelPointIds)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(
        make_track(7, 2),
        { make_point(0, 10, 20, 1.0), make_point(max_u64, 30, 40, 2.0) });

    const auto* points = catalog.memory_activity_points(7);
    ASSERT_NE(points, nullptr);
    ASSERT_EQ(points->size(), 2U);
    EXPECT_EQ((*points)[0].id, 0U);
    EXPECT_EQ((*points)[1].id, max_u64);

    uint64_t first = 1;
    uint64_t last  = 1;
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 0U);
    EXPECT_EQ(last, max_u64);
}

}  // namespace
