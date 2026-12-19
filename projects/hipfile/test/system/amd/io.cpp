/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "configuration.h"
#include "context.h"
#include "direct-io-alignment.h"
#include "hipfile-literals.h"
#include "hipfile-warnings.h"
#include "hipfile.h"
#include "io-test.h"
#include "mhip.h"
#include "test-common.h"
#include "test-options.h"

#include <array>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <format>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>
#include <linux/stat.h>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

extern SystemTestOptions test_env;

using namespace hipFile;
using ::testing::NiceMock;
using ::testing::Throw;

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

struct HipFileIo : public testing::TestWithParam<IoTestParam> {

    Tmpfile              tmpfile;
    size_t               tmpfile_size;
    uint32_t             tmpfile_dio_offset_align{};
    hipFileHandle_t      tmpfile_handle{};
    void                *unregistered_device_buffer{};
    size_t               unregistered_device_buffer_size;
    std::vector<uint8_t> host_buffer;

    HipFileIo()
        : tmpfile{test_env.ais_capable_dir}, tmpfile_size{1_MiB},
          unregistered_device_buffer_size{tmpfile_size}, host_buffer(tmpfile_size)
    {
    }

protected:
    void setUpDirectIoAlignment()
    {
        struct statx stx {};
        ASSERT_EQ(0, statx(tmpfile.fd, "", AT_EMPTY_PATH, statxDioAlign, &stx));
        const auto alignments = directIoAlignment(stx);
#ifdef STATX_DIOALIGN
        if ((stx.stx_mask & STATX_DIOALIGN) != 0) {
            ASSERT_EQ(alignments.stx_dio_mem_align, stx.stx_dio_mem_align);
            ASSERT_EQ(alignments.stx_dio_offset_align, stx.stx_dio_offset_align);
        }
#endif
        tmpfile_dio_offset_align = alignments.stx_dio_offset_align;
        ASSERT_TRUE(std::has_single_bit(tmpfile_dio_offset_align));
    }

    void SetUp() override
    {
        ASSERT_NO_FATAL_FAILURE(setUpDirectIoAlignment());

        // Disable all backends
        Context<Configuration>::get()->fastpath(false);
        Context<Configuration>::get()->fallback(false);

        // Enable the desired backend
        switch (GetParam().backend) {
            case IoTestBackend::Fastpath:
                Context<Configuration>::get()->fastpath(true);
                break;

            case IoTestBackend::Fallback:
                Context<Configuration>::get()->fallback(true);
                break;

            default:
                FAIL() << "Unsupported IoTestBackend";
        }

        ASSERT_EQ(0, ftruncate(tmpfile.fd, static_cast<off_t>(tmpfile_size)));

        hipFileDescr_t descr{};
        descr.type      = hipFileHandleTypeOpaqueFD;
        descr.handle.fd = tmpfile.fd;

        ASSERT_EQ(HIPFILE_SUCCESS, hipFileHandleRegister(&tmpfile_handle, &descr));

        ASSERT_EQ(hipSuccess, hipMalloc(&unregistered_device_buffer, unregistered_device_buffer_size));

        if (GetParam().backend == IoTestBackend::Fastpath) {
            enforceFastpathGate(tmpfile_handle, unregistered_device_buffer);
        }
    }

    void TearDown() override
    {
        ASSERT_EQ(hipSuccess, hipFree(unregistered_device_buffer));

        hipFileHandleDeregister(tmpfile_handle);
    }
};

TEST_P(HipFileIo, ReadToUnregisteredBufferAtOffset)
{
    hoff_t io_buffer_offset{4096};
    size_t io_size{unregistered_device_buffer_size - static_cast<size_t>(io_buffer_offset)};

    ASSERT_EQ(io_size, hipFileRead(tmpfile_handle, unregistered_device_buffer, io_size, 0, io_buffer_offset));
}

TEST_P(HipFileIo, ReadToUnregisteredBufferAtOffsetReturnsErrorIfOverflow)
{
    hoff_t io_buffer_offset{4096};
    size_t io_size{unregistered_device_buffer_size};

    ASSERT_EQ(-hipFileInvalidValue,
              hipFileRead(tmpfile_handle, unregistered_device_buffer, io_size, 0, io_buffer_offset));
}

TEST_P(HipFileIo, readAtNegativeFileOffsetReturnsEINVAL)
{
    errno = 0;
    ASSERT_EQ(-1, pread(tmpfile.fd, host_buffer.data(), host_buffer.size(), -1));
    ASSERT_EQ(EINVAL, errno);

    errno = 0;
    ASSERT_EQ(
        -1, hipFileRead(tmpfile_handle, unregistered_device_buffer, unregistered_device_buffer_size, -1, 0));
    ASSERT_EQ(EINVAL, errno);
}

TEST_P(HipFileIo, writeAtNegativeFileOffsetReturnsEINVAL)
{
    errno = 0;
    ASSERT_EQ(-1, pwrite(tmpfile.fd, host_buffer.data(), host_buffer.size(), -1));
    ASSERT_EQ(EINVAL, errno);

    errno = 0;
    ASSERT_EQ(
        -1, hipFileWrite(tmpfile_handle, unregistered_device_buffer, unregistered_device_buffer_size, -1, 0));
    ASSERT_EQ(EINVAL, errno);
}

TEST_P(HipFileIo, readAtNegativeBufferOffsetReturnsEINVAL)
{
    errno = 0;
    ASSERT_EQ(
        -1, hipFileRead(tmpfile_handle, unregistered_device_buffer, unregistered_device_buffer_size, 0, -1));
    ASSERT_EQ(EINVAL, errno);
}

TEST_P(HipFileIo, writeAtNegativeBufferOffsetReturnsEINVAL)
{
    errno = 0;
    ASSERT_EQ(
        -1, hipFileWrite(tmpfile_handle, unregistered_device_buffer, unregistered_device_buffer_size, 0, -1));
    ASSERT_EQ(EINVAL, errno);
}

// Zero-sized IO tests require >= ROCm 7.14
#if HIP_VERSION_MAJOR > 7 || (HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR >= 14)
TEST_P(HipFileIo, zeroSizedReadAtAlignedFileOffsetReturnsZero)
{
    for (hoff_t offset = 0; offset < static_cast<hoff_t>(tmpfile_size); offset += tmpfile_dio_offset_align) {
        ASSERT_EQ(0, pread(tmpfile.fd, host_buffer.data(), 0, offset));
        ASSERT_EQ(0, hipFileRead(tmpfile_handle, unregistered_device_buffer, 0, offset, 0));
    }
}

TEST_P(HipFileIo, zeroSizedWriteAtAlignedFileOffsetReturnsZero)
{
    for (hoff_t offset = 0; offset < static_cast<hoff_t>(tmpfile_size); offset += tmpfile_dio_offset_align) {
        ASSERT_EQ(0, pwrite(tmpfile.fd, host_buffer.data(), 0, offset));
        ASSERT_EQ(0, hipFileWrite(tmpfile_handle, unregistered_device_buffer, 0, offset, 0));
    }
}

TEST_P(HipFileIo, zeroSizedReadAtAlignedOffsetBeyondEndOfFileReturnsZero)
{
    size_t aligned_eof{align_up(tmpfile_size + 1, tmpfile_dio_offset_align)};
    for (size_t i = 0; i < 10; i++) {
        hoff_t offset{static_cast<hoff_t>(aligned_eof * i)};
        ASSERT_EQ(0, pread(tmpfile.fd, host_buffer.data(), 0, offset));
        ASSERT_EQ(0, hipFileRead(tmpfile_handle, unregistered_device_buffer, 0, offset, 0));

        // ensure the file size has not increased
        struct stat st {};
        ASSERT_EQ(0, fstat(tmpfile.fd, &st));
        ASSERT_EQ(tmpfile_size, static_cast<size_t>(st.st_size));
    }
}

TEST_P(HipFileIo, zeroSizedWriteAtAlignedOffsetBeyondEndOfFileReturnsZero)
{
    size_t aligned_eof{align_up(tmpfile_size + 1, tmpfile_dio_offset_align)};
    for (size_t i = 0; i < 10; i++) {
        hoff_t offset{static_cast<hoff_t>(aligned_eof * i)};
        ASSERT_EQ(0, pwrite(tmpfile.fd, host_buffer.data(), 0, static_cast<off_t>(offset)));
        ASSERT_EQ(0, hipFileWrite(tmpfile_handle, unregistered_device_buffer, 0, offset, 0));

        // ensure the file size has not increased
        struct stat st {};
        ASSERT_EQ(0, fstat(tmpfile.fd, &st));
        ASSERT_EQ(tmpfile_size, static_cast<size_t>(st.st_size));
    }
}
#endif

TEST_P(HipFileIo, ValidReadDoesNotSetHipError)
{
    (void)hipGetLastError(); // Clear any set HIP Error.
    ASSERT_EQ(tmpfile_size, hipFileRead(tmpfile_handle, unregistered_device_buffer, tmpfile_size, 0, 0));
    ASSERT_EQ(hipSuccess, hipGetLastError());
}

TEST_P(HipFileIo, ValidWriteDoesNotSetHipError)
{
    (void)hipGetLastError(); // Clear any set HIP Error.
    ASSERT_EQ(tmpfile_size, hipFileWrite(tmpfile_handle, unregistered_device_buffer, tmpfile_size, 0, 0));
    ASSERT_EQ(hipSuccess, hipGetLastError());
}

INSTANTIATE_TEST_SUITE_P(, HipFileIo, testing::ValuesIn(io_test_params),
                         [](const testing::TestParamInfo<HipFileIo::ParamType> &param_info) {
                             return param_info.param.name;
                         });

struct HipFileIoHipInit : public testing::Test {

    Tmpfile         tmpfile;
    size_t          tmpfile_size;
    hipFileHandle_t tmpfile_handle;
    void           *registered_device_buffer;
    size_t          registered_device_buffer_size;

    HipFileIoHipInit()
        : tmpfile{test_env.ais_capable_dir}, tmpfile_size{1024 * 1024}, tmpfile_handle{nullptr},
          registered_device_buffer{nullptr}, registered_device_buffer_size{1024 * 1024}
    {
    }

    void SetUp() override
    {
        Context<Configuration>::get()->fastpath(true);
        Context<Configuration>::get()->fallback(false);

        ASSERT_EQ(0, ftruncate(tmpfile.fd, static_cast<off_t>(tmpfile_size)));

        hipFileDescr_t descr{};
        descr.type      = hipFileHandleTypeOpaqueFD;
        descr.handle.fd = tmpfile.fd;

        ASSERT_EQ(HIPFILE_SUCCESS, hipFileHandleRegister(&tmpfile_handle, &descr));
        ASSERT_EQ(hipSuccess, hipMalloc(&registered_device_buffer, registered_device_buffer_size));
        ASSERT_EQ(HIPFILE_SUCCESS,
                  hipFileBufRegister(registered_device_buffer, registered_device_buffer_size, 0));

        enforceFastpathGate(tmpfile_handle, registered_device_buffer);
    }

    void TearDown() override
    {
        ASSERT_EQ(HIPFILE_SUCCESS, hipFileBufDeregister(registered_device_buffer));
        ASSERT_EQ(hipSuccess, hipFree(registered_device_buffer));
        hipFileHandleDeregister(tmpfile_handle);
    }
};

TEST_F(HipFileIoHipInit, spawnedThreadReadRunsWithoutSegfault)
{
    size_t  io_size{registered_device_buffer_size};
    ssize_t res{};
    std::thread([&]() { res = hipFileRead(tmpfile_handle, registered_device_buffer, io_size, 0, 0); }).join();
    ASSERT_EQ(io_size, res);
}

TEST_F(HipFileIoHipInit, spawnedThreadWriteRunsWithoutSegfault)
{
    size_t  io_size{registered_device_buffer_size};
    ssize_t res{};
    std::thread([&]() {
        res = hipFileWrite(tmpfile_handle, registered_device_buffer, io_size, 0, 0);
    }).join();
    ASSERT_EQ(io_size, res);
}

// hipAmdFileRead/hipAmdFileWrite record their failures as the thread's last
// HIP error. These tests use the default backends (fastpath with fallback).
struct HipFileIoHipErrors : public testing::Test {

    Tmpfile tmpfile;
    size_t  io_size;
    void   *device_buffer;

    HipFileIoHipErrors() : tmpfile{test_env.ais_capable_dir}, io_size{1_MiB}, device_buffer{nullptr}
    {
    }

    void SetUp() override
    {
        Context<Configuration>::get()->fastpath(true);
        Context<Configuration>::get()->fallback(true);

        ASSERT_EQ(0, ftruncate(tmpfile.fd, static_cast<off_t>(io_size)));
        ASSERT_EQ(hipSuccess, hipMalloc(&device_buffer, io_size));
        // Clear any errors that might be set.
        (void)hipGetLastError();
    }

    void TearDown() override
    {
        ASSERT_EQ(hipSuccess, hipFree(device_buffer));
    }

    hipFileHandle_t registerFd(int fd)
    {
        hipFileDescr_t descr{};
        descr.type      = hipFileHandleTypeOpaqueFD;
        descr.handle.fd = fd;

        hipFileHandle_t handle{nullptr};
        EXPECT_EQ(HIPFILE_SUCCESS, hipFileHandleRegister(&handle, &descr));
        return handle;
    }
};

// The HIP Runtime only sets the HIP error value on a failed fastpath request
// on ROCm >= 10.3 (HIP 7.18).
#if HIP_VERSION_MAJOR > 7 || (HIP_VERSION_MAJOR == 7 && HIP_VERSION_MINOR >= 18)
// Writing to a read-only file should not be retried. The kernel reports EBADF,
// and the HIP Runtime sets a HIP error for the failed Fastpath request. errno
// describes the failure, so hipFile clears the HIP error.
TEST_F(HipFileIoHipErrors, FailedFastpathIoClearsHipError)
{
    // Re-open the tmpfile read-only
    int ro_fd{open(std::format("/proc/self/fd/{}", tmpfile.fd).c_str(), O_RDONLY)};
    ASSERT_NE(-1, ro_fd);
    hipFileHandle_t ro_handle{registerFd(ro_fd)};

    enforceFastpathGate(ro_handle, device_buffer);
    if (!IsSkipped() && !HasFatalFailure()) {
        errno = 0;
        // Use expect so test-specific cleanup will run.
        EXPECT_EQ(-1, hipFileWrite(ro_handle, device_buffer, io_size, 0, 0));
        EXPECT_EQ(EBADF, errno);
        EXPECT_EQ(hipSuccess, hipGetLastError());
    }

    hipFileHandleDeregister(ro_handle);
    close(ro_fd);
}

// The Async API should similarly clear the HIP runtime errors upon POSIX
// errors that can instead be reported. This is only visible to the
// caller thread when ran on the null stream.
TEST_F(HipFileIoHipErrors, FailedFastpathAsyncIoClearsHipError)
{
    // Re-open the tmpfile read-only
    int ro_fd{open(std::format("/proc/self/fd/{}", tmpfile.fd).c_str(), O_RDONLY)};
    ASSERT_NE(-1, ro_fd);
    hipFileHandle_t ro_handle{registerFd(ro_fd)};

    enforceFastpathGate(ro_handle, device_buffer);
    if (!IsSkipped() && !HasFatalFailure()) {
        size_t  size{io_size};
        hoff_t  file_offset{0};
        hoff_t  buffer_offset{0};
        ssize_t bytes_written{0};
        EXPECT_EQ(HIPFILE_SUCCESS, hipFileWriteAsync(ro_handle, device_buffer, &size, &file_offset,
                                                     &buffer_offset, &bytes_written, nullptr));
        EXPECT_EQ(hipSuccess, hipDeviceSynchronize());
        EXPECT_LT(bytes_written, 0);
        EXPECT_EQ(hipSuccess, hipGetLastError());
    }

    hipFileHandleDeregister(ro_handle);
    close(ro_fd);
}

// A HIP Runtime failure that does not come from the kernel returns
// -hipFileHipDriverError, and the HIP error is retrievable by the caller.
TEST_F(HipFileIoHipErrors, FailedHipRuntimeCallReturnsHipDriverError)
{
    Context<Configuration>::get()->fallback(false);

    hipFileHandle_t handle{registerFd(tmpfile.fd)};

    enforceFastpathGate(handle, device_buffer);
    if (!IsSkipped() && !HasFatalFailure()) {
        NiceMock<MHip> mhip;
        mhip.enable_passthrough();

        // Pass the real hipAmdFileWrite() a host address. The thunk cannot map
        // it to a GPU allocation, so the call fails before reaching the kernel.
        int not_device_memory{};
        EXPECT_CALL(mhip, hipAmdFileWrite)
            .WillOnce([&mhip, &not_device_memory](hipAmdFileHandle_t fh, void *, uint64_t size,
                                                  int64_t file_offset) {
                return mhip.Hip::hipAmdFileWrite(fh, &not_device_memory, size, file_offset);
            });

        // Use expect so test-specific cleanup will run.
        EXPECT_EQ(-hipFileHipDriverError, hipFileWrite(handle, device_buffer, io_size, 0, 0));
        EXPECT_NE(hipSuccess, hipGetLastError());
    }

    hipFileHandleDeregister(handle);
}

// A retryable Fastpath failure that the fallback recovers from does not leave
// a HIP error behind.
TEST_F(HipFileIoHipErrors, RecoveredFastpathIoClearsHipError)
{
    hipFileHandle_t handle{registerFd(tmpfile.fd)};

    enforceFastpathGate(handle, device_buffer);
    if (!IsSkipped() && !HasFatalFailure()) {
        NiceMock<MHip> mhip;
        mhip.enable_passthrough();

        // Make the real hipAmdFileWrite() fail, as above, so the HIP Runtime
        // sets a real HIP error. Then report a retryable error so the IO is
        // retried on the fallback.
        int not_device_memory{};
        EXPECT_CALL(mhip, hipAmdFileWrite)
            .WillOnce([&mhip, &not_device_memory](hipAmdFileHandle_t fh, void *, uint64_t size,
                                                  int64_t file_offset) -> uint64_t {
                EXPECT_THROW(mhip.Hip::hipAmdFileWrite(fh, &not_device_memory, size, file_offset),
                             Hip::RuntimeError);
                EXPECT_NE(hipSuccess, hipPeekAtLastError());
                throw std::system_error(ENODEV, std::generic_category());
            });

        // Use expect so test-specific cleanup will run.
        EXPECT_EQ(io_size, hipFileWrite(handle, device_buffer, io_size, 0, 0));
        EXPECT_EQ(hipSuccess, hipGetLastError());
    }

    hipFileHandleDeregister(handle);
}
#endif

// A fastpath IO that fails with ENOTTY (the GPU driver has no AIS ioctl) is
// retried on the fallback, and hipFile stops trying the fastpath.
struct HipFileIoFastpathENOTTY : public testing::Test {

    Tmpfile         tmpfile;
    size_t          io_size;
    hipFileHandle_t handle;
    void           *device_buffer;

    HipFileIoFastpathENOTTY()
        : tmpfile{test_env.ais_capable_dir}, io_size{1_MiB}, handle{nullptr}, device_buffer{nullptr}
    {
    }

    void SetUp() override
    {
        Context<Configuration>::get()->fastpath(true);
        Context<Configuration>::get()->fallback(true);

        ASSERT_EQ(0, ftruncate(tmpfile.fd, static_cast<off_t>(io_size)));
        ASSERT_EQ(hipSuccess, hipMalloc(&device_buffer, io_size));

        hipFileDescr_t descr{};
        descr.type      = hipFileHandleTypeOpaqueFD;
        descr.handle.fd = tmpfile.fd;
        ASSERT_EQ(HIPFILE_SUCCESS, hipFileHandleRegister(&handle, &descr));

        enforceFastpathGate(handle, device_buffer);
    }

    void TearDown() override
    {
        // The test disables the fastpath. Re-enable it for later tests.
        Context<Configuration>::get()->fastpath(true);

        hipFileHandleDeregister(handle);
        ASSERT_EQ(hipSuccess, hipFree(device_buffer));
    }
};

TEST_F(HipFileIoFastpathENOTTY, ReadDisablesFastpath)
{
    NiceMock<MHip> mhip;
    mhip.enable_passthrough();

    // Only the first read may try the fastpath.
    EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Throw(std::system_error(ENOTTY, std::generic_category())));

    ASSERT_EQ(io_size, hipFileRead(handle, device_buffer, io_size, 0, 0));
    ASSERT_FALSE(Context<Configuration>::get()->fastpath());
    ASSERT_EQ(io_size, hipFileRead(handle, device_buffer, io_size, 0, 0));
}

TEST_F(HipFileIoFastpathENOTTY, WriteDisablesFastpath)
{
    NiceMock<MHip> mhip;
    mhip.enable_passthrough();

    // Only the first write may try the fastpath.
    EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Throw(std::system_error(ENOTTY, std::generic_category())));

    ASSERT_EQ(io_size, hipFileWrite(handle, device_buffer, io_size, 0, 0));
    ASSERT_FALSE(Context<Configuration>::get()->fastpath());
    ASSERT_EQ(io_size, hipFileWrite(handle, device_buffer, io_size, 0, 0));
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
