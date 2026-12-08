/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "include_internal/hipfile-stats.h"

#include <charconv>
#include <cstring>
#include <exception>
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <system_error>
#include <unistd.h>

/// @internal
/// @brief Parse a process ID
///
/// @param text The text to parse
/// @return The process ID, or nullopt if text isn't entirely a positive
/// decimal integer that fits in a pid_t
static std::optional<pid_t>
parsePid(std::string_view text)
{
    const char *first{std::to_address(text.begin())};
    const char *last{std::to_address(text.end())};
    pid_t       pid{};
    auto [ptr, ec]{std::from_chars(first, last, pid)};
    if (ec != std::errc{} || ptr != last || pid <= 0) {
        return std::nullopt;
    }
    return pid;
}

static void
printUsage()
{
    std::cerr << "Usage:\n"
              << "  ais-stats <program> [args...]\n"
              << "  ais-stats -p <PID> [-i]\n"
              << "  -p <PID> Process to collect data from\n"
              << "  -i Generate report immediately instead of waiting for process to exit\n";
}

int
main(int argc, char *argv[])
try {
    pid_t pid{-1};
    bool  imm{false};
    if (argc < 2) {
        printUsage();
        return 1;
    }
    if (std::strcmp(argv[1], "-p") == 0) {
        if (argc < 3) {
            printUsage();
            return 1;
        }
        std::optional<pid_t> parsed{parsePid(argv[2])};
        if (!parsed) {
            std::cerr << std::format("Invalid PID: {}\n", argv[2]);
            return 1;
        }
        pid = *parsed;
        imm = argc == 4 && std::strcmp(argv[3], "-i") == 0;
    }
    else {
        pid = fork();
        if (pid < 0) {
            std::cerr << std::format("Failed to launch {}\n", argv[1]);
            return 1;
        }
        if (pid == 0) {
            // Launching the user-specified command is this tool's entire
            // purpose, so argv is trusted input by design.
            // NOLINTNEXTLINE(clang-analyzer-optin.taint.GenericTaint)
            execvp(argv[1], &argv[1]);
            // The child is a copy of this process, so skip the exit handlers
            // and the flushing of stdio buffers that belong to the parent,
            // even if the message can't be written.
            // 127 is the shell's exit status for a command that can't be run.
            try {
                std::cerr << std::format("Failed to launch {}\n", argv[1]);
            }
            catch (...) {
                _exit(127);
            }
            _exit(127);
        }
    }

    hipFileStatsContext_t *context{};
    if (hipFileStatsCreateContext(&context, pid) != hipFileStatsSuccess) {
        std::cerr << "Failed to create context for target process.\n";
        return 1;
    }
    if (hipFileStatsConnectToTargetProcess(context) != hipFileStatsSuccess) {
        std::cerr << "Failed to connect to target process.\n";
        hipFileStatsCloseContext(context);
        return 1;
    }
    if (!imm) {
        if (hipFileStatsPollTargetProcess(context, true) != hipFileStatsSuccess) {
            std::cerr << "Failed to poll target process.\n";
            hipFileStatsCloseContext(context);
            return 1;
        }
    }
    int fd{dup(STDOUT_FILENO)};
    if (fd < 0) {
        std::cerr << "Failed to duplicate stdout file descriptor.\n";
        hipFileStatsCloseContext(context);
        return 1;
    }
    if (hipFileStatsGenerateReport(context, fd) != hipFileStatsSuccess) {
        std::cerr << "Failed to generate report from target process.\n";
        close(fd);
        hipFileStatsCloseContext(context);
        return 1;
    }
    close(fd);
    hipFileStatsCloseContext(context);
    return 0;
}
catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
