/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Verify hipFileHandleRegister() rejects a file that's open with O_APPEND,
 * whatever its access mode, with hipFileInvalidFileOpenFlag. Linux writes to
 * an O_APPEND file at its end rather than at the offset requested.
 */

#include "hipfile-warnings.h"
#include "hipfile.h"

#include "test-common.h"
#include "test-options.h"
#include "test-shared-fixtures.h"

#include <cerrno>
#include <fcntl.h>
#include <format>
#include <gtest/gtest.h>
#include <ostream>
#include <string>
#include <system_error>
#include <unistd.h>

extern SystemTestOptions test_env;

namespace {

// Opens the file that a file descriptor refers to again, with new flags, and
// closes it on destruction
class ReopenedFd {
public:
    ReopenedFd(int fd, int flags) : m_fd{open(std::format("/proc/self/fd/{}", fd).c_str(), flags | O_CLOEXEC)}
    {
        if (m_fd == -1) {
            throw std::system_error(errno, std::generic_category(), "open");
        }
    }

    ~ReopenedFd()
    {
        close(m_fd);
    }

    ReopenedFd(const ReopenedFd &)            = delete;
    ReopenedFd &operator=(const ReopenedFd &) = delete;

    int get() const noexcept
    {
        return m_fd;
    }

private:
    int m_fd;
};

hipFileError_t
register_fd(int fd, hipFileHandle_t &handle)
{
    hipFileDescr_t descr{};
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.handle.fd = fd;

    return hipFileHandleRegister(&handle, &descr);
}

struct AccessModeParam {
    int         mode;
    const char *name;
};

// Readable test parameter in gtest/ctest output
void
PrintTo(const AccessModeParam &param, std::ostream *os)
{
    *os << param.name;
}

}

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

struct HipFileOpenFlags : public DriverInit {};

struct HipFileOpenFlagsAccessMode : public DriverInit,
                                    public ::testing::WithParamInterface<AccessModeParam> {};

TEST_P(HipFileOpenFlagsAccessMode, AppendIsRejected)
{
    Tmpfile    tmpfile{test_env.ais_capable_dir};
    ReopenedFd fd{tmpfile.fd, GetParam().mode | O_APPEND};

    hipFileHandle_t handle{};
    EXPECT_EQ(register_fd(fd.get(), handle), HipFileOpError(hipFileInvalidFileOpenFlag));
}

INSTANTIATE_TEST_SUITE_P(, HipFileOpenFlagsAccessMode,
                         ::testing::Values(AccessModeParam{O_RDONLY, "ReadOnly"},
                                           AccessModeParam{O_WRONLY, "WriteOnly"},
                                           AccessModeParam{O_RDWR, "ReadWrite"}),
                         ::testing::PrintToStringParamName());

// Registration checks the file's current status flags, not the ones it was
// opened with
TEST_F(HipFileOpenFlags, AppendSetWithFcntlIsRejected)
{
    Tmpfile tmpfile{test_env.ais_capable_dir};
    int     flags{fcntl(tmpfile.fd, F_GETFL)};
    ASSERT_NE(flags, -1);
    ASSERT_EQ(fcntl(tmpfile.fd, F_SETFL, flags | O_APPEND), 0);

    hipFileHandle_t handle{};
    EXPECT_EQ(register_fd(tmpfile.fd, handle), HipFileOpError(hipFileInvalidFileOpenFlag));
}

TEST_F(HipFileOpenFlags, AppendClearedWithFcntlIsAccepted)
{
    Tmpfile    tmpfile{test_env.ais_capable_dir};
    ReopenedFd fd{tmpfile.fd, O_RDWR | O_APPEND};
    int        flags{fcntl(fd.get(), F_GETFL)};
    ASSERT_NE(flags, -1);
    ASSERT_EQ(fcntl(fd.get(), F_SETFL, flags & ~O_APPEND), 0);

    hipFileHandle_t handle{};
    ASSERT_EQ(register_fd(fd.get(), handle), HIPFILE_SUCCESS);
    hipFileHandleDeregister(handle);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
