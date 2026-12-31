/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "include_internal/hipfile-stats.h"
#include "msys.h"
#include "stats.h"

#include <array>
#include <cerrno>
#include <cstddef>
#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <system_error>
#include <unistd.h>

using namespace hipFile;
using ::testing::StrictMock;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

class MStatsClient : public IStatsClient {
public:
    MOCK_METHOD(bool, pollProcess, (int timeout), (const, override));
    MOCK_METHOD(bool, connectServer, (), (override));
    MOCK_METHOD(bool, generateReport, (std::string & report), (const, override));
};

struct HipFileStatsApi : public HipFileUnopened {
    // A non-null context for initializing output arguments, so a test can
    // check that a call sets them to nullptr. Its client is a StrictMock, so
    // any call through it fails the test.
    StrictMock<MStatsClient> sentinel_client{};
    hipFileStatsContext_t   *sentinel_context{to_stats_context(&sentinel_client)};
};

TEST_F(HipFileStatsApi, CreateContextInvalidArgument)
{
    hipFileStatsContext_t *context{sentinel_context};
    EXPECT_EQ(hipFileStatsCreateContext(nullptr, 1234), hipFileStatsInvalidArgument);
    EXPECT_EQ(hipFileStatsCreateContext(&context, -1), hipFileStatsInvalidArgument);
    EXPECT_EQ(context, nullptr);
    context = sentinel_context;
    EXPECT_EQ(hipFileStatsCreateContext(&context, 0), hipFileStatsInvalidArgument);
    EXPECT_EQ(context, nullptr);
}

TEST_F(HipFileStatsApi, CreateContextInvalidTarget)
{
    StrictMock<MSys> msys{};
    EXPECT_CALL(msys, pidfd_open)
        .WillOnce(testing::Throw(std::system_error(EINVAL, std::generic_category())));
    hipFileStatsContext_t *context{sentinel_context};
    EXPECT_EQ(hipFileStatsCreateContext(&context, 1234), hipFileStatsTargetProcessNotFound);
    EXPECT_EQ(context, nullptr);
}

TEST_F(HipFileStatsApi, CreateContextNoSYS_pidfd_open)
{
    StrictMock<MSys> msys{};
    EXPECT_CALL(msys, pidfd_open)
        .WillOnce(testing::Throw(std::system_error(ENOSYS, std::generic_category())));
    hipFileStatsContext_t *context{sentinel_context};
    EXPECT_EQ(hipFileStatsCreateContext(&context, 1234), hipFileStatsTargetProcessNotAccessible);
    EXPECT_EQ(context, nullptr);
}

TEST_F(HipFileStatsApi, ConnectToTargetProcessInvalidArgument)
{
    EXPECT_EQ(hipFileStatsConnectToTargetProcess(nullptr), hipFileStatsInvalidArgument);
}

TEST_F(HipFileStatsApi, ConnectToTargetProcessFailure)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, connectServer).WillOnce(testing::Return(false));
    EXPECT_EQ(hipFileStatsConnectToTargetProcess(to_stats_context(&client)),
              hipFileStatsTargetProcessNotAccessible);
}

TEST_F(HipFileStatsApi, ConnectToTargetProcessException)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, connectServer).WillOnce(testing::Throw(std::bad_alloc{}));
    EXPECT_EQ(hipFileStatsConnectToTargetProcess(to_stats_context(&client)),
              hipFileStatsTargetProcessNotAccessible);
}

TEST_F(HipFileStatsApi, ConnectToTargetProcessSuccess)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, connectServer).WillOnce(testing::Return(true));
    EXPECT_EQ(hipFileStatsConnectToTargetProcess(to_stats_context(&client)), hipFileStatsSuccess);
}

TEST_F(HipFileStatsApi, PollTargetProcessInvalidArgument)
{
    EXPECT_EQ(hipFileStatsPollTargetProcess(nullptr, false), hipFileStatsInvalidArgument);
}

TEST_F(HipFileStatsApi, PollTargetProcessFailure)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, pollProcess).WillOnce(testing::Return(false));
    EXPECT_EQ(hipFileStatsPollTargetProcess(to_stats_context(&client), false),
              hipFileStatsTargetProcessNotAccessible);
}

TEST_F(HipFileStatsApi, PollTargetProcessException)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, pollProcess).WillOnce(testing::Throw(std::bad_alloc{}));
    EXPECT_EQ(hipFileStatsPollTargetProcess(to_stats_context(&client), false),
              hipFileStatsTargetProcessNotAccessible);
}

TEST_F(HipFileStatsApi, PollTargetProcessSuccess)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, pollProcess).WillOnce(testing::Return(true));
    EXPECT_EQ(hipFileStatsPollTargetProcess(to_stats_context(&client), false), hipFileStatsSuccess);
}

TEST_F(HipFileStatsApi, GenerateReportInvalidArgument)
{
    EXPECT_EQ(hipFileStatsGenerateReport(nullptr, 1), hipFileStatsInvalidArgument);
    EXPECT_EQ(hipFileStatsGenerateReport(reinterpret_cast<const hipFileStatsContext_t *>(0x1234), -1),
              hipFileStatsInvalidArgument);
}

TEST_F(HipFileStatsApi, GenerateReportSuccess)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, generateReport).WillOnce(testing::Return(true));
    EXPECT_EQ(hipFileStatsGenerateReport(to_stats_context(&client), 1), hipFileStatsSuccess);
}

TEST_F(HipFileStatsApi, GenerateReportWritesTheReport)
{
    static constexpr std::string_view expected{"The report\n"};
    StrictMock<MStatsClient>          client{};
    EXPECT_CALL(client, generateReport).WillOnce([](std::string &report) {
        report += expected;
        return true;
    });
    std::array<int, 2> pipe_fds{};
    ASSERT_EQ(pipe2(pipe_fds.data(), O_CLOEXEC), 0);
    const auto [read_fd, write_fd] = pipe_fds;
    EXPECT_EQ(hipFileStatsGenerateReport(to_stats_context(&client), write_fd), hipFileStatsSuccess);
    close(write_fd);
    // One byte more than expected, to catch a report that's too long
    std::array<char, expected.size() + 1> text{};
    const ssize_t                         nbytes{read(read_fd, text.data(), text.size())};
    close(read_fd);
    ASSERT_GE(nbytes, 0);
    const auto received{std::span{text}.first(static_cast<size_t>(nbytes))};
    EXPECT_EQ(std::string(received.begin(), received.end()), expected);
}

TEST_F(HipFileStatsApi, GenerateReportWriteFailure)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, generateReport).WillOnce([](std::string &report) {
        report += "The report\n";
        return true;
    });
    std::array<int, 2> pipe_fds{};
    ASSERT_EQ(pipe2(pipe_fds.data(), O_CLOEXEC), 0);
    const auto [read_fd, write_fd] = pipe_fds;
    // Writing to the read end of a pipe fails with EBADF
    EXPECT_EQ(hipFileStatsGenerateReport(to_stats_context(&client), read_fd),
              hipFileStatsReportGenerationFailed);
    close(read_fd);
    close(write_fd);
}

TEST_F(HipFileStatsApi, GenerateReportFailure)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, generateReport).WillOnce(testing::Return(false));
    EXPECT_EQ(hipFileStatsGenerateReport(to_stats_context(&client), 1), hipFileStatsReportGenerationFailed);
}

TEST_F(HipFileStatsApi, GenerateReportException)
{
    StrictMock<MStatsClient> client{};
    EXPECT_CALL(client, generateReport).WillOnce(testing::Throw(std::bad_alloc{}));
    EXPECT_EQ(hipFileStatsGenerateReport(to_stats_context(&client), 1), hipFileStatsReportGenerationFailed);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
