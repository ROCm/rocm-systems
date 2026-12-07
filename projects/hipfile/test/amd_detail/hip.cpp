/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip.h"
#include "hipfile-warnings.h"
#include "mhip.h"

#include <cerrno>
#include <cstdint>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <limits>
#include <system_error>

using namespace hipFile;
using namespace testing;

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

TEST(Hip, getHipAmdFileRead)
{
    StrictMock<MHip> mhip;

    int   hip_version{1234567890};
    void *hip_pointer{reinterpret_cast<void *>(0x0BADF00D)};

    EXPECT_CALL(mhip, hipRuntimeGetVersion).WillOnce(Return(hip_version));
    EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileRead"), hip_version, 0, nullptr))
        .WillOnce(Return(hip_pointer));

    ASSERT_EQ(getHipAmdFileReadPtr(), hip_pointer);
}

TEST(Hip, getHipAmdFileReadHandlesHipRuntimeGetVersionFailure)
{
    StrictMock<MHip> mhip;

    EXPECT_CALL(mhip, hipRuntimeGetVersion).WillOnce(Throw(Hip::RuntimeError(hipErrorTbd)));

    ASSERT_EQ(getHipAmdFileReadPtr(), nullptr);
}

TEST(Hip, getHipAmdFileReadHandlesHipGetProcAddressFailure)
{
    StrictMock<MHip> mhip;

    int hip_version{1234567890};

    EXPECT_CALL(mhip, hipRuntimeGetVersion).WillOnce(Return(hip_version));
    EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileRead"), hip_version, 0, nullptr))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorTbd)));

    ASSERT_EQ(getHipAmdFileReadPtr(), nullptr);
}

TEST(Hip, getHipAmdFileWrite)
{
    StrictMock<MHip> mhip;

    int   hip_version{1234567890};
    void *hip_pointer{reinterpret_cast<void *>(0x0BADF00D)};

    EXPECT_CALL(mhip, hipRuntimeGetVersion).WillOnce(Return(hip_version));
    EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileWrite"), hip_version, 0, nullptr))
        .WillOnce(Return(hip_pointer));

    ASSERT_EQ(getHipAmdFileWritePtr(), hip_pointer);
}

TEST(Hip, getHipAmdFileWriteHandlesHipRuntimeGetVersionFailure)
{
    StrictMock<MHip> mhip;

    EXPECT_CALL(mhip, hipRuntimeGetVersion).WillOnce(Throw(Hip::RuntimeError(hipErrorTbd)));

    ASSERT_EQ(getHipAmdFileWritePtr(), nullptr);
}

TEST(Hip, getHipAmdFileWriteHandlesHipGetProcAddressFailure)
{
    StrictMock<MHip> mhip;

    int hip_version{1234567890};

    EXPECT_CALL(mhip, hipRuntimeGetVersion).WillOnce(Return(hip_version));
    EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileWrite"), hip_version, 0, nullptr))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorTbd)));

    ASSERT_EQ(getHipAmdFileWritePtr(), nullptr);
}

// Stands in for hipAmdFileRead() and hipAmdFileWrite(), and fails with the
// given status
template <int32_t Status>
static hipError_t
failingHipAmdFileIo(hipAmdFileHandle_t, void *, uint64_t, int64_t, uint64_t *, int32_t *status)
{
    *status = Status;
    return hipSuccess;
}

// Checks that Hip::hipAmdFileRead() and Hip::hipAmdFileWrite() turn the given
// status into a std::system_error holding expected_errno. Each function looks
// up its HIP symbol once per process, so call this once per test.
template <int32_t Status>
static void
expectStatusBecomesErrno(int expected_errno)
{
    StrictMock<MHip> mhip;

    int   hip_version{1234567890};
    void *fake_io{reinterpret_cast<void *>(&failingHipAmdFileIo<Status>)};

    EXPECT_CALL(mhip, hipRuntimeGetVersion).Times(2).WillRepeatedly(Return(hip_version));
    EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileRead"), hip_version, 0, nullptr))
        .WillOnce(Return(fake_io));
    EXPECT_CALL(mhip, hipGetProcAddress(StrEq("hipAmdFileWrite"), hip_version, 0, nullptr))
        .WillOnce(Return(fake_io));

    Hip hip{};

    try {
        hip.hipAmdFileRead({}, nullptr, 0, 0);
        FAIL() << "hipAmdFileRead() was expected to throw, but it returned normally";
    }
    catch (const std::system_error &e) {
        EXPECT_EQ(std::generic_category(), e.code().category());
        EXPECT_EQ(expected_errno, e.code().value());
    }

    try {
        hip.hipAmdFileWrite({}, nullptr, 0, 0);
        FAIL() << "hipAmdFileWrite() was expected to throw, but it returned normally";
    }
    catch (const std::system_error &e) {
        EXPECT_EQ(std::generic_category(), e.code().category());
        EXPECT_EQ(expected_errno, e.code().value());
    }
}

TEST(Hip, hipAmdFileIoNegatesNegativeStatus)
{
    expectStatusBecomesErrno<-EINVAL>(EINVAL);
}

TEST(Hip, hipAmdFileIoKeepsPositiveStatus)
{
    expectStatusBecomesErrno<ENODEV>(ENODEV);
}

TEST(Hip, hipAmdFileIoReportsMostNegativeStatusAsEIO)
{
    expectStatusBecomesErrno<std::numeric_limits<int32_t>::min()>(EIO);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
