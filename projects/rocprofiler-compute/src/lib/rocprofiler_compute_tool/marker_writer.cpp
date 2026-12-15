// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier:  MIT
#include "marker_writer.h"

#include "compression/gzip_output_stream.h"
#include "csv/csv.h"

#include <iostream>
#include <ostream>
#include <string>

namespace rocprofiler_compute_tool
{
namespace
{
constexpr std::string_view kHeader = "tid,correlation_id,start_timestamp,end_timestamp,message\n";

// The filename advertises gzip, so the writer must actually produce it.
static_assert(MarkerWriter::kFileSuffix.size() >= compression::kGzipSuffix.size() &&
                  MarkerWriter::kFileSuffix.substr(MarkerWriter::kFileSuffix.size() -
                                                   compression::kGzipSuffix.size()) ==
                      compression::kGzipSuffix,
              "MarkerWriter::kFileSuffix must end in the gzip suffix");

void write_row(std::ostream& out, const marker_record_t& record)
{
    out << record.thread_id << ',' << record.correlation_id << ',' << record.start_timestamp << ','
        << record.end_timestamp << ',' << csv::quote(record.message);
}
}  // namespace

bool format_markers_csv(const tool_data_t& tool_data, const csv::Sink& sink)
{
    return csv::format(kHeader, tool_data.marker_records, write_row, sink);
}

void MarkerWriter::write(tool_data_t& tool_data)
{
    if (tool_data.marker_records.empty() || tool_data.markers_filename.empty())
        return;

    compression::GzipFileOutputStream stream(tool_data.markers_filename);
    if (!stream.is_open())
    {
        std::cerr << "Failed to open output file: " << tool_data.markers_filename << std::endl;
        return;
    }

    const auto wrote = format_markers_csv(tool_data,
                                          [&stream](std::string_view text)
                                          { return stream.write(text); });

    if (!stream.close() || !wrote)
    {
        std::cerr << "Failed to write output file: " << tool_data.markers_filename << std::endl;
        return;
    }

    std::clog << "[rocprofiler-compute] ROCTX marker data has been written to: "
              << tool_data.markers_filename << std::endl;
}

}  // namespace rocprofiler_compute_tool
