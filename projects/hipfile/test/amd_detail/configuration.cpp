/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "configuration.h"
#include "environment.h"
#include "hipfile-literals.h"
#include "hipfile-warnings.h"
#include "mhip.h"
#include "msys.h"

#include <cerrno>
#include <fcntl.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <ios>
#include <iostream>
#include <optional>
#include <streambuf>
#include <string>
#include <system_error>
#include <thread>

using namespace hipFile;
using namespace testing;
using namespace std;

// Calls write() on another thread while this thread calls read(), alternating
// between true and false and ending with false. ThreadSanitizer reports a data
// race if the value they share isn't atomic.
static void
read_while_writing(auto read, auto write)
{
    constexpr int iterations{1000};
    jthread       writer{[&write] {
        for (int i = 1; i <= iterations; ++i) {
            write(i % 2 != 0);
        }
    }};
    for (int i = 0; i < iterations; ++i) {
        static_cast<void>(read());
    }
}

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

// Makes every write to std::cerr throw std::ios_base::failure, as an
// application can by enabling exceptions on it, for the object's lifetime
class ThrowingCerr {
public:
    ThrowingCerr() : old_buffer{std::cerr.rdbuf(&failing_buffer)}, old_exceptions{std::cerr.exceptions()}
    {
        std::cerr.exceptions(std::ios_base::badbit);
    }

    ThrowingCerr(const ThrowingCerr &)            = delete;
    ThrowingCerr &operator=(const ThrowingCerr &) = delete;

    ~ThrowingCerr()
    {
        std::cerr.exceptions(old_exceptions);
        std::cerr.rdbuf(old_buffer);
    }

private:
    // std::streambuf's overflow() fails, so every write to it fails
    class FailingBuffer : public std::streambuf {};

    FailingBuffer          failing_buffer{};
    std::streambuf        *old_buffer;
    std::ios_base::iostate old_exceptions;
};

struct HipFileConfiguration : public Test {
    StrictMock<MSys> msys;
    StrictMock<MHip> mhip;

    void expect_configuration_fastpath(const char *hipfile_force_compat_mode,
                                       void       *hipAmdFileRead  = reinterpret_cast<void *>(0xDEADBEEF),
                                       void       *hipAmdFileWrite = reinterpret_cast<void *>(0xCAFEBABE))
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::FORCE_COMPAT_MODE)))
            .WillOnce(Return(const_cast<char *>(hipfile_force_compat_mode)));
        EXPECT_CALL(mhip, hipRuntimeGetVersion).Times(2);
        EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileRead"), _, _, _))
            .WillOnce(Return(hipAmdFileRead));
        EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileWrite"), _, _, _))
            .WillOnce(Return(hipAmdFileWrite));
    }

    void expect_configuration_dxg_detection(const char *hsa_enable_dxg_detection)
    {
        EXPECT_CALL(msys, getenv(StrEq("HSA_ENABLE_DXG_DETECTION")))
            .WillOnce(Return(const_cast<char *>(hsa_enable_dxg_detection)));
    }

    void expect_configuration_dxg_statx_fails(int dxg_statx_errno)
    {
        expect_configuration_dxg_detection(nullptr);
        EXPECT_CALL(msys, statx(AT_FDCWD, StrEq("/dev/dxg"), _, _))
            .WillOnce(Throw(std::system_error(dxg_statx_errno, std::generic_category())));
    }

    void expect_configuration_not_wsl()
    {
        expect_configuration_dxg_statx_fails(ENOENT);
    }

    void expect_configuration_wsl(const char *hsa_enable_dxg_detection = nullptr)
    {
        const struct statx dxg_statx {};
        expect_configuration_dxg_detection(hsa_enable_dxg_detection);
        EXPECT_CALL(msys, statx(AT_FDCWD, StrEq("/dev/dxg"), _, _)).WillOnce(Return(dxg_statx));
    }

    void expect_configuration_fallback(const char *hipfile_force_compat_mode,
                                       const char *hipfile_allow_compat_mode)
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::FORCE_COMPAT_MODE)))
            .WillOnce(Return(const_cast<char *>(hipfile_force_compat_mode)));
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::ALLOW_COMPAT_MODE)))
            .WillOnce(Return(const_cast<char *>(hipfile_allow_compat_mode)));
    }

    void expect_configuration_statslevel(const char *hipfile_stats_level)
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::STATS_LEVEL)))
            .WillOnce(Return(const_cast<char *>(hipfile_stats_level)));
    }

    void expect_configuration_unsupported_file_systems(const char *hipfile_unsupported_file_systems)
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::UNSUPPORTED_FILE_SYSTEMS)))
            .WillOnce(Return(const_cast<char *>(hipfile_unsupported_file_systems)));
    }

    void expect_configuration_host(const char *hipfile_host)
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::HOST)))
            .WillOnce(Return(const_cast<char *>(hipfile_host)));
    }

    void expect_configuration_device_stream_pool_size(const char *hipfile_device_stream_pool_size)
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::DEVICE_STREAM_POOL_SIZE)))
            .WillOnce(Return(const_cast<char *>(hipfile_device_stream_pool_size)));
    }

    void expect_configuration_fallback_bounce_streams(const char *hipfile_fallback_bounce_streams)
    {
        EXPECT_CALL(msys, getenv(StrEq(hipFile::Environment::FALLBACK_BOUNCE_STREAMS)))
            .WillOnce(Return(const_cast<char *>(hipfile_fallback_bounce_streams)));
    }
};

TEST_F(HipFileConfiguration, FastpathEnabledIfForceCompatModeEnvironmentVariableIsNotSet)
{
    expect_configuration_not_wsl();
    expect_configuration_fastpath(nullptr);
    ASSERT_TRUE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathEnabledIfForceCompatModeEnvironmentVariableIsInvalid)
{
    expect_configuration_not_wsl();
    expect_configuration_fastpath("not-a-bool");
    ASSERT_TRUE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathEnabledIfForceCompatModeEnvironmentVariableIsFalse)
{
    expect_configuration_not_wsl();
    expect_configuration_fastpath("false");
    ASSERT_TRUE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, OverrideEnabledFastpathBackend)
{
    Configuration config{};
    expect_configuration_not_wsl();
    expect_configuration_fastpath("false");
    ASSERT_TRUE(config.fastpath());

    config.fastpath(false);
    ASSERT_FALSE(config.fastpath());
}

TEST_F(HipFileConfiguration, FastpathDisabledIfForceCompatModeEnvironmentVariableIsTrue)
{
    expect_configuration_not_wsl();
    expect_configuration_fastpath("true");
    ASSERT_FALSE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathDisabledIfHipAmdFileReadIsNotFound)
{
    expect_configuration_not_wsl();
    expect_configuration_fastpath(nullptr, nullptr);
    ASSERT_FALSE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathDisabledIfHipAmdFileWriteIsNotFound)
{
    expect_configuration_not_wsl();
    expect_configuration_fastpath(nullptr, reinterpret_cast<void *>(0x1), nullptr);
    ASSERT_FALSE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, OverrideDisabledFastpathBackend)
{
    Configuration config{};
    expect_configuration_not_wsl();
    expect_configuration_fastpath("true");
    ASSERT_FALSE(config.fastpath());

    config.fastpath(true);
    ASSERT_TRUE(config.fastpath());
}

TEST_F(HipFileConfiguration, CantOverrideDisabledFastpathBackendIfHipAmdFileReadIsNotAvailable)
{
    Configuration config{};
    expect_configuration_not_wsl();
    expect_configuration_fastpath(nullptr, nullptr);
    ASSERT_FALSE(config.fastpath());

    config.fastpath(true);
    ASSERT_FALSE(config.fastpath());
}

TEST_F(HipFileConfiguration, CantOverrideDisabledFastpathBackendIfHipAmdFileWriteIsNotAvailable)
{
    Configuration config{};
    expect_configuration_not_wsl();
    expect_configuration_fastpath(nullptr, reinterpret_cast<void *>(0x1), nullptr);
    ASSERT_FALSE(config.fastpath());

    config.fastpath(true);
    ASSERT_FALSE(config.fastpath());
}

TEST_F(HipFileConfiguration, FastpathDisabledOnWsl)
{
    expect_configuration_wsl();
    expect_configuration_fastpath(nullptr);
    ASSERT_FALSE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, CantOverrideDisabledFastpathBackendOnWsl)
{
    Configuration config{};
    expect_configuration_wsl();
    expect_configuration_fastpath(nullptr);
    ASSERT_FALSE(config.fastpath());

    config.fastpath(true);
    ASSERT_FALSE(config.fastpath());
}

TEST_F(HipFileConfiguration, FastpathEnabledIfDxgPathHasNonDirectoryComponent)
{
    expect_configuration_dxg_statx_fails(ENOTDIR);
    expect_configuration_fastpath(nullptr);
    testing::internal::CaptureStderr();
    ASSERT_TRUE(Configuration().fastpath());
    ASSERT_THAT(testing::internal::GetCapturedStderr(), IsEmpty());
}

TEST_F(HipFileConfiguration, FastpathDisabledIfDxgProbeIsInconclusive)
{
    expect_configuration_dxg_statx_fails(ENOMEM);
    expect_configuration_fastpath(nullptr);
    testing::internal::CaptureStderr();
    ASSERT_FALSE(Configuration().fastpath());
    ASSERT_THAT(testing::internal::GetCapturedStderr(),
                AllOf(HasSubstr("/dev/dxg"), HasSubstr(std::generic_category().message(ENOMEM)),
                      HasSubstr("disabling the fastpath")));
}

TEST_F(HipFileConfiguration, FastpathDisabledIfDxgProbeIsInconclusiveAndWarningThrows)
{
    expect_configuration_dxg_statx_fails(ENOMEM);
    expect_configuration_fastpath(nullptr);
    const ThrowingCerr throwing_cerr{};
    ASSERT_FALSE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathDisabledOnWslIfDxgDetectionIsNotZero)
{
    expect_configuration_wsl("1");
    expect_configuration_fastpath(nullptr);
    ASSERT_FALSE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathEnabledIfDxgDetectionIsDisabled)
{
    // Matches ROCr: HSA_ENABLE_DXG_DETECTION=0 skips the /dev/dxg probe entirely
    expect_configuration_dxg_detection("0");
    expect_configuration_fastpath(nullptr);
    ASSERT_TRUE(Configuration().fastpath());
}

TEST_F(HipFileConfiguration, FastpathOverrideCanBeWrittenWhileRead)
{
    Configuration config{};
    expect_configuration_not_wsl();
    expect_configuration_fastpath(nullptr);
    ASSERT_TRUE(config.fastpath());

    read_while_writing([&config] { return config.fastpath(); },
                       [&config](bool enabled) { config.fastpath(enabled); });
    ASSERT_FALSE(config.fastpath());
}

TEST_F(HipFileConfiguration, FallbackEnabledIfAllowCompatModeEnvironmentVariableIsNotSet)
{
    expect_configuration_fallback(nullptr, nullptr);
    ASSERT_TRUE(Configuration().fallback());
}

TEST_F(HipFileConfiguration, FallbackEnabledIfAllowCompatModeEnvironmentVariableIsInvalid)
{
    expect_configuration_fallback(nullptr, "not-a-bool");
    ASSERT_TRUE(Configuration().fallback());
}

TEST_F(HipFileConfiguration, FallbackEnabledIfAllowCompatModeEnvironmentVariableIsTrue)
{
    expect_configuration_fallback(nullptr, "true");
    ASSERT_TRUE(Configuration().fallback());
}

TEST_F(HipFileConfiguration, OverrideEnabledFallbackBackend)
{
    Configuration config{};
    expect_configuration_fallback(nullptr, nullptr);
    ASSERT_TRUE(config.fallback());

    config.fallback(false);
    ASSERT_FALSE(config.fallback());
}

TEST_F(HipFileConfiguration, FallbackDisabledIfAllowCompatModeEnvironmentVariableIsFalse)
{
    expect_configuration_fallback(nullptr, "false");
    ASSERT_FALSE(Configuration().fallback());
}

TEST_F(HipFileConfiguration, OverrideDisabledFallbackBackend)
{
    Configuration config{};
    expect_configuration_fallback(nullptr, "false");
    ASSERT_FALSE(config.fallback());

    config.fallback(true);
    ASSERT_TRUE(config.fallback());
}

TEST_F(HipFileConfiguration, FallbackForcedOnWhenForceCompatTrueAndAllowCompatFalse)
{
    // HIPFILE_FORCE_COMPAT_MODE=true + HIPFILE_ALLOW_COMPAT_MODE=false would disable both backends.
    // The guard must force the fallback path back on.
    expect_configuration_fallback("true", "false");
    testing::internal::CaptureStderr();
    ASSERT_TRUE(Configuration().fallback());
    ASSERT_THAT(testing::internal::GetCapturedStderr(), HasSubstr("enabling the fallback path"));
}

TEST_F(HipFileConfiguration, FallbackForcedOnWhenForceCompatTrueAndAllowCompatFalseAndWarningThrows)
{
    expect_configuration_fallback("true", "false");
    const ThrowingCerr throwing_cerr{};
    ASSERT_TRUE(Configuration().fallback());
}

TEST_F(HipFileConfiguration, FallbackEnabledWhenForceCompatTrueAndAllowCompatTrue)
{
    // FORCE=true + ALLOW=true: forced fallback, unchanged behavior.
    expect_configuration_fallback("true", "true");
    ASSERT_TRUE(Configuration().fallback());
}

TEST_F(HipFileConfiguration, FallbackOverrideCanBeWrittenWhileRead)
{
    Configuration config{};
    expect_configuration_fallback(nullptr, nullptr);
    ASSERT_TRUE(config.fallback());

    read_while_writing([&config] { return config.fallback(); },
                       [&config](bool enabled) { config.fallback(enabled); });
    ASSERT_FALSE(config.fallback());
}

TEST_F(HipFileConfiguration, StatsLevelEnvironmentVariableIsNotSet)
{
    expect_configuration_statslevel(nullptr);
    ASSERT_EQ(1, Configuration().statsLevel());
}

TEST_F(HipFileConfiguration, StatsLevelEnvironmentVariableIsInvalid)
{
    expect_configuration_statslevel("not-a-number");
    ASSERT_EQ(1, Configuration().statsLevel());
}

TEST_F(HipFileConfiguration, StatsLevelEnvironmentVariableIsSet)
{
    expect_configuration_statslevel("2");
    ASSERT_EQ(2, Configuration().statsLevel());
}

TEST_F(HipFileConfiguration, UnsupportedFilesystemsDisabledIfEnvironmentVariableIsNotSet)
{
    expect_configuration_unsupported_file_systems(nullptr);
    ASSERT_FALSE(Configuration().unsupportedFileSystems());
}

TEST_F(HipFileConfiguration, UnsupportedFilesystemsDisabledIfEnvironmentVariableIsInvalid)
{
    expect_configuration_unsupported_file_systems("not-a-bool");
    ASSERT_FALSE(Configuration().unsupportedFileSystems());
}

TEST_F(HipFileConfiguration, UnsupportedFilesystemsEnabledIfEnvironmentVariableIsTrue)
{
    expect_configuration_unsupported_file_systems("true");
    ASSERT_TRUE(Configuration().unsupportedFileSystems());
}

TEST_F(HipFileConfiguration, UnsupportedFilesystemsDisabledIfEnvironmentVariableIsFalse)
{
    expect_configuration_unsupported_file_systems("false");
    ASSERT_FALSE(Configuration().unsupportedFileSystems());
}

TEST_F(HipFileConfiguration, HostOverrideCanBeWrittenWhileRead)
{
    Configuration config{};
    expect_configuration_host(nullptr);
    ASSERT_TRUE(config.host());

    read_while_writing([&config] { return config.host(); },
                       [&config](bool enabled) { config.host(enabled); });
    ASSERT_FALSE(config.host());
}

TEST_F(HipFileConfiguration, DeviceStreamPoolSizeEnvironmentVariableIsNotSet)
{
    expect_configuration_device_stream_pool_size(nullptr);
    ASSERT_EQ(4, Configuration().deviceStreamPoolSize());
}

TEST_F(HipFileConfiguration, DeviceStreamPoolSizeEnvironmentVariableIsInvalid)
{
    expect_configuration_device_stream_pool_size("not-a-number");
    ASSERT_EQ(4, Configuration().deviceStreamPoolSize());
}

TEST_F(HipFileConfiguration, DeviceStreamPoolSizeEnvironmentVariableIsSet)
{
    expect_configuration_device_stream_pool_size("64");
    ASSERT_EQ(64, Configuration().deviceStreamPoolSize());
}

TEST_F(HipFileConfiguration, DeviceStreamPoolSizeEnvironmentVariableIsZero)
{
    expect_configuration_device_stream_pool_size("0");
    ASSERT_EQ(4, Configuration().deviceStreamPoolSize());
}

TEST_F(HipFileConfiguration, FallbackBounceStreamsEnabledIfEnvironmentVariableIsNotSet)
{
    expect_configuration_fallback_bounce_streams(nullptr);
    ASSERT_TRUE(Configuration().fallbackBounceStreams());
}

TEST_F(HipFileConfiguration, FallbackBounceStreamsEnabledIfEnvironmentVariableIsInvalid)
{
    expect_configuration_fallback_bounce_streams("not-a-bool");
    ASSERT_TRUE(Configuration().fallbackBounceStreams());
}

TEST_F(HipFileConfiguration, FallbackBounceStreamsEnabledIfEnvironmentVariableIsTrue)
{
    expect_configuration_fallback_bounce_streams("true");
    ASSERT_TRUE(Configuration().fallbackBounceStreams());
}

TEST_F(HipFileConfiguration, FallbackBounceStreamsDisabledIfEnvironmentVariableIsFalse)
{
    expect_configuration_fallback_bounce_streams("false");
    ASSERT_FALSE(Configuration().fallbackBounceStreams());
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
