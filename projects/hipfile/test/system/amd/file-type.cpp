/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/* Verify hipFileHandleRegister() rejects file descriptors that aren't regular
 * files or block devices with hipFileInvalidFileType, without opening them.
 * Registration used to reopen every fd through /proc/self/fd, which blocks
 * forever on a named pipe (FIFO) that has no writer.
 */

#include "hipfile-warnings.h"
#include "hipfile.h"

#include "test-common.h"
#include "test-options.h"
#include "test-shared-fixtures.h"

#include <array>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>

extern SystemTestOptions test_env;

namespace {

// Owns a file descriptor, closing it on destruction
class UniqueFd {
public:
    explicit UniqueFd(int fd) : m_fd{fd}
    {
        if (m_fd == -1) {
            throw std::system_error(errno, std::generic_category());
        }
    }

    ~UniqueFd()
    {
        close(m_fd);
    }

    UniqueFd(const UniqueFd &)            = delete;
    UniqueFd &operator=(const UniqueFd &) = delete;

    int get() const noexcept
    {
        return m_fd;
    }

private:
    int m_fd;
};

// Creates a FIFO in a new temporary directory, removing both on destruction
class TmpFifo {
public:
    explicit TmpFifo(const std::string &directory) : m_dir{directory + "/hipFile.XXXXXX"}
    {
        if (mkdtemp(m_dir.data()) == nullptr) {
            throw std::system_error(errno, std::generic_category(), "mkdtemp");
        }
        m_path = m_dir + "/fifo";
        if (mkfifo(m_path.c_str(), S_IRUSR | S_IWUSR) != 0) {
            int mkfifo_err{errno};
            rmdir(m_dir.c_str());
            throw std::system_error(mkfifo_err, std::generic_category(), "mkfifo");
        }
    }

    ~TmpFifo()
    {
        unlink(m_path.c_str());
        rmdir(m_dir.c_str());
    }

    TmpFifo(const TmpFifo &)            = delete;
    TmpFifo &operator=(const TmpFifo &) = delete;

    const std::string &path() const noexcept
    {
        return m_path;
    }

private:
    std::string m_dir;
    std::string m_path;
};

hipFileError_t
register_fd(int fd)
{
    hipFileDescr_t descr{};
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.handle.fd = fd;

    hipFileHandle_t handle{};
    return hipFileHandleRegister(&handle, &descr);
}

}

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

struct HipFileFileType : public DriverInit {};

// Opening a FIFO for reading blocks until it has a writer, so reopening this
// one would hang registration forever
TEST_F(HipFileFileType, FifoWithoutWriterIsRejected)
{
    TmpFifo fifo{test_env.ais_capable_dir};

    // Open without blocking, then clear O_NONBLOCK, so that the fd's flags are
    // just O_RDONLY, as if it had been opened after a writer that's now gone
    UniqueFd read_end{open(fifo.path().c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC)};
    ASSERT_EQ(fcntl(read_end.get(), F_SETFL, 0), 0);

    // If registration hangs, end the test rather than waiting for ctest's
    // timeout. Each test runs in its own process, so SIGALRM's default action
    // only ends this one.
    alarm(60);
    EXPECT_EQ(register_fd(read_end.get()), HipFileOpError(hipFileInvalidFileType));
    alarm(0);
}

TEST_F(HipFileFileType, PipeIsRejected)
{
    std::array<int, 2> fds{};
    ASSERT_EQ(pipe2(fds.data(), O_CLOEXEC), 0);
    UniqueFd read_end{fds[0]};
    UniqueFd write_end{fds[1]};

    EXPECT_EQ(register_fd(read_end.get()), HipFileOpError(hipFileInvalidFileType));
    EXPECT_EQ(register_fd(write_end.get()), HipFileOpError(hipFileInvalidFileType));
}

TEST_F(HipFileFileType, SocketIsRejected)
{
    std::array<int, 2> fds{};
    // Outside ASSERT_EQ(), which would expand glibc's self-referential SOCK_*
    // macros inside another macro, and trigger -Wdisabled-macro-expansion
    int rc{socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds.data())};
    ASSERT_EQ(rc, 0);
    UniqueFd sock0{fds[0]};
    UniqueFd sock1{fds[1]};

    EXPECT_EQ(register_fd(sock0.get()), HipFileOpError(hipFileInvalidFileType));
}

TEST_F(HipFileFileType, DirectoryIsRejected)
{
    UniqueFd dir{open(test_env.ais_capable_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC)};

    EXPECT_EQ(register_fd(dir.get()), HipFileOpError(hipFileInvalidFileType));
}

TEST_F(HipFileFileType, CharacterDeviceIsRejected)
{
    UniqueFd dev_null{open("/dev/null", O_RDWR | O_CLOEXEC)};

    EXPECT_EQ(register_fd(dev_null.get()), HipFileOpError(hipFileInvalidFileType));
}

TEST_F(HipFileFileType, RegularFileIsAccepted)
{
    Tmpfile tmpfile{test_env.ais_capable_dir};

    hipFileDescr_t descr{};
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.handle.fd = tmpfile.fd;

    hipFileHandle_t handle{};
    ASSERT_EQ(hipFileHandleRegister(&handle, &descr), HIPFILE_SUCCESS);
    hipFileHandleDeregister(handle);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
