// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "profiler-hub/cpp/reader_types.hpp"
#include "reader_catalog.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <utility>
#include <vector>

namespace
{

using namespace profiler_hub;

reader_types::track_info_ptr_t
make_track(size_t id)
{
    auto track      = std::make_shared<reader_types::track_info_t>();
    track->id       = id;
    track->category = reader_types::track_kind_t::pmc_memory;
    return track;
}

memory_activity_point_t
make_point(uint64_t id)
{
    memory_activity_point_t point;
    point.id    = id;
    point.start = id * 100;
    point.end   = id * 100 + 50;
    point.value = static_cast<double>(id);
    return point;
}

std::vector<memory_activity_point_t>
make_points(std::initializer_list<uint64_t> ids)
{
    std::vector<memory_activity_point_t> points;
    for(const uint64_t id : ids)
    {
        points.push_back(make_point(id));
    }
    return points;
}

// RC-01
TEST(ReaderCatalogMemoryActivity, NullTrackIgnored)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(nullptr, make_points({ 1 }));

    EXPECT_TRUE(catalog.tracks.empty());
    uint64_t first = 0;
    uint64_t last  = 0;
    EXPECT_FALSE(catalog.memory_activity_id_span(first, last));
}

// RC-02
TEST(ReaderCatalogMemoryActivity, EmptyPointsIgnored)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(make_track(5), {});

    EXPECT_TRUE(catalog.tracks.empty());
    uint64_t first = 0;
    uint64_t last  = 0;
    EXPECT_FALSE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(catalog.memory_activity_points(5), nullptr);
}

// RC-03
TEST(ReaderCatalogMemoryActivity, TrackAdded)
{
    reader_catalog_t catalog;
    const auto       track = make_track(5);
    catalog.add_memory_activity_track(track, make_points({ 10, 11, 12 }));

    ASSERT_EQ(catalog.tracks.size(), 1U);
    EXPECT_EQ(catalog.tracks.front(), track);

    const auto* points = catalog.memory_activity_points(5);
    ASSERT_NE(points, nullptr);
    ASSERT_EQ(points->size(), 3U);
    const uint64_t expected_ids[] = { 10, 11, 12 };
    for(size_t i = 0; i < points->size(); ++i)
    {
        const memory_activity_point_t& point = (*points)[i];
        EXPECT_EQ(point.id, expected_ids[i]) << "point " << i;
        EXPECT_EQ(point.start, expected_ids[i] * 100) << "point " << i;
        EXPECT_EQ(point.end, expected_ids[i] * 100 + 50) << "point " << i;
        EXPECT_EQ(point.value, static_cast<double>(expected_ids[i])) << "point " << i;
    }
}

// RC-04
TEST(ReaderCatalogMemoryActivity, IdSpanCoversAllTracks)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(make_track(5), make_points({ 10, 11, 12 }));

    uint64_t first = 0;
    uint64_t last  = 0;
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 10U);
    EXPECT_EQ(last, 12U);

    catalog.add_memory_activity_track(make_track(6), make_points({ 3, 40 }));
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 3U);
    EXPECT_EQ(last, 40U);
    EXPECT_EQ(catalog.tracks.size(), 2U);
}

// RC-05: the code takes the minimum and maximum over every point, not the first and
// last of the list.
TEST(ReaderCatalogMemoryActivity, UnorderedPointsSpan)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(make_track(5), make_points({ 9, 2, 7 }));

    uint64_t first = 0;
    uint64_t last  = 0;
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 2U);
    EXPECT_EQ(last, 9U);
}

// RC-06 (O-10): two tracks with one id cannot come out of the library, where ids are
// unique. The row pins what the code does with them, so a change is noticed.
TEST(ReaderCatalogMemoryActivity, DuplicateTrackIdKeepsFirstPoints)
{
    reader_catalog_t catalog;
    catalog.add_memory_activity_track(make_track(5), make_points({ 10, 11, 12 }));
    catalog.add_memory_activity_track(make_track(5), make_points({ 20, 21 }));

    EXPECT_EQ(catalog.tracks.size(), 2U);

    const auto* points = catalog.memory_activity_points(5);
    ASSERT_NE(points, nullptr);
    ASSERT_EQ(points->size(), 3U) << "emplace does not replace the first series";
    EXPECT_EQ((*points)[0].id, 10U);
    EXPECT_EQ((*points)[1].id, 11U);
    EXPECT_EQ((*points)[2].id, 12U);

    uint64_t first = 0;
    uint64_t last  = 0;
    ASSERT_TRUE(catalog.memory_activity_id_span(first, last));
    EXPECT_EQ(first, 10U);
    EXPECT_EQ(last, 21U) << "the span still takes in the points that were not stored";
}

}  // namespace
