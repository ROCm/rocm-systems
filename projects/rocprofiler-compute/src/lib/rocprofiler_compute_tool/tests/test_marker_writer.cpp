// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "test_marker_writer.h"

#include <unistd.h>

#include <filesystem>
#include <iterator>
#include <string>
#include <string_view>

using namespace rocprofiler_compute_tool;

namespace
{
constexpr const char* kHeader = "tid,correlation_id,start_timestamp,end_timestamp,message\n";

std::filesystem::path test_directory()
{
    return std::filesystem::temp_directory_path() / ("marker_writer_test_" + std::to_string(::getpid()));
}
}  // namespace

std::string TestMarkerWriter::format()
{
    std::string csv;
    EXPECT_TRUE(format_markers_csv(m_tool_data,
                                   [&csv](std::string_view batch)
                                   {
                                       csv.append(batch);
                                       return true;
                                   }));
    return csv;
}

marker_record_t TestMarkerWriter::make_record(uint64_t correlation_id, const std::string& message)
{
    marker_record_t record{};
    record.thread_id       = 4242;
    record.correlation_id  = correlation_id;
    record.start_timestamp = 1000;
    record.end_timestamp   = 2000;
    record.message         = message;
    return record;
}

TEST_F(TestMarkerWriter, Records_AreWrittenOnePerLineInOrder)
{
    m_tool_data.marker_records = {make_record(7, "aten::mm"), make_record(8, "aten::add")};

    EXPECT_EQ(format(),
              std::string{kHeader} + "4242,7,1000,2000,\"aten::mm\"\n" +
                  "4242,8,1000,2000,\"aten::add\"\n");
}

TEST_F(TestMarkerWriter, MessageWithCommaAndQuote_IsQuoted)
{
    m_tool_data.marker_records = {make_record(7, "aten::mm|args=(a, \"b\")")};

    EXPECT_EQ(format(), std::string{kHeader} + "4242,7,1000,2000,\"aten::mm|args=(a, \"\"b\"\")\"\n");
}

TEST_F(TestMarkerWriter, NoRecords_WritesNoFile)
{
    const auto directory = test_directory();
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directories(directory));
    m_tool_data.markers_filename = (directory / "1234_markers.csv.gz").string();

    MarkerWriter writer;
    writer.write(m_tool_data);

    EXPECT_EQ(std::distance(std::filesystem::directory_iterator{directory},
                            std::filesystem::directory_iterator{}),
              0);

    std::filesystem::remove_all(directory);
}

TEST_F(TestMarkerWriter, Records_AreWrittenToTheMarkersFile)
{
    const auto directory = test_directory();
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directories(directory));
    const auto path = directory / "1234_markers.csv.gz";

    m_tool_data.markers_filename = path.string();
    m_tool_data.marker_records   = {make_record(7, "aten::mm")};

    MarkerWriter writer;
    writer.write(m_tool_data);

    EXPECT_TRUE(std::filesystem::exists(path));
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator{directory},
                            std::filesystem::directory_iterator{}),
              1);

    std::filesystem::remove_all(directory);
}
