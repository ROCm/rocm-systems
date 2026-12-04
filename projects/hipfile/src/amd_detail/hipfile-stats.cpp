/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "include_internal/hipfile-stats.h"
#include "stats.h"

#include <sstream>
#include <unistd.h>

using namespace hipFile;

hipFileStatsError_t
hipFileStatsCreateContext(hipFileStatsContext_t **context, int targetPid)
{
    if (!context) {
        return hipFileStatsInvalidArgument;
    }
    if (targetPid <= 0) {
        *context = nullptr;
        return hipFileStatsInvalidArgument;
    }
    try {
        *context = to_stats_context(new StatsClient{targetPid});
    }
    catch (const std::system_error &e) {
        *context = nullptr;
        if (e.code().value() == ENOSYS)
            return hipFileStatsTargetProcessNotAccessible;
        return hipFileStatsTargetProcessNotFound;
    }
    catch (...) {
        *context = nullptr;
        return hipFileStatsTargetProcessNotFound;
    }
    return hipFileStatsSuccess;
}

void
hipFileStatsCloseContext(hipFileStatsContext_t *context)
try {
    if (!context) {
        return;
    }
    delete from_stats_context(context);
}
catch (...) {
    return;
}

hipFileStatsError_t
hipFileStatsConnectToTargetProcess(hipFileStatsContext_t *context)
try {
    if (!context) {
        return hipFileStatsInvalidArgument;
    }
    IStatsClient *client{from_stats_context(context)};
    if (!client->connectServer()) {
        return hipFileStatsTargetProcessNotAccessible;
    }
    return hipFileStatsSuccess;
}
catch (...) {
    return hipFileStatsTargetProcessNotAccessible;
}

hipFileStatsError_t
hipFileStatsPollTargetProcess(const hipFileStatsContext_t *context, bool block)
try {
    if (!context) {
        return hipFileStatsInvalidArgument;
    }
    const IStatsClient *client{from_stats_context(context)};
    if (!client->pollProcess(block ? -1 : 0)) {
        return hipFileStatsTargetProcessNotAccessible;
    }
    return hipFileStatsSuccess;
}
catch (...) {
    return hipFileStatsTargetProcessNotAccessible;
}

hipFileStatsError_t
hipFileStatsGenerateReport(const hipFileStatsContext_t *context, int fd)
try {
    if (!context || fd < 0) {
        return hipFileStatsInvalidArgument;
    }
    const IStatsClient *client{from_stats_context(context)};
    std::ostringstream  stream;
    if (!client->generateReport(stream)) {
        return hipFileStatsReportGenerationFailed;
    }
    std::string report{stream.str()};
    const char *data{report.c_str()};
    size_t      total_size{report.size()};
    size_t      written{0};
    while (written < total_size) {
        ssize_t n{write(fd, data + written, total_size - written)};
        if (n <= 0) {
            if (errno == EINTR) {
                continue;
            }
            return hipFileStatsReportGenerationFailed;
        }
        written += static_cast<size_t>(n);
    }
    return hipFileStatsSuccess;
}
catch (...) {
    return hipFileStatsReportGenerationFailed;
}
