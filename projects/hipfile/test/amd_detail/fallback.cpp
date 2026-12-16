/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "backend.h"
#include "backend/fallback.h"
#include "buffer.h"
#include "context.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "hipfile-span.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "io.h"
#include "mbuffer.h"
#include "mconfiguration.h"
#include "mfile.h"
#include "mhip.h"
#include "mmountinfo.h"
#include "mrocr.h"
#include "mstats.h"
#include "msys.h"
#include "rocr.h"
#include "state.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <syslog.h>
#include <system_error>
#include <sys/types.h>
#include <vector>

using namespace hipFile;
using namespace testing;
using namespace std;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

// Any nonzero hsa_status_t
static constexpr int rocr_error{1};

static void
expect_caller_on_device_zero(MHip &mhip)
{
    EXPECT_CALL(mhip, hipGetDevice).Times(AnyNumber()).WillRepeatedly(Return(0));
}

static void
expect_device_query(MHip &mhip, const int &current_device)
{
    EXPECT_CALL(mhip, hipGetDevice).Times(AnyNumber()).WillRepeatedly(Invoke([&current_device] {
        return current_device;
    }));
}

static void
expect_device_updates(MHip &mhip, int &current_device)
{
    EXPECT_CALL(mhip, hipSetDevice).Times(AnyNumber()).WillRepeatedly(Invoke([&current_device](int d) {
        current_device = d;
    }));
}

struct FallbackIo : public HipFileOpened {

    shared_ptr<IBuffer>  buffer{};
    std::vector<uint8_t> buffer_data{};
    shared_ptr<IFile>    file{};
    std::vector<uint8_t> file_data{};
    void                *nonnull_ptr{reinterpret_cast<void *>(0x1)};

    StrictMock<MHip>             mhip;
    StrictMock<MRocr>            mrocr;
    StrictMock<MSys>             msys;
    StrictMock<MLibMountHelper>  mlibmounthelper;
    StrictMock<MConfiguration>   mcfg{};
    StrictMock<MStatsCollection> mstats{};

    FallbackIo() : buffer_data(1024 * 1024)
    {
        expect_caller_on_device_zero(mhip);

        expect_buffer_registration(mhip, mcfg, hipMemoryTypeDevice);
        Context<DriverState>::get()->registerBuffer(buffer_data.data(), buffer_data.size(), 0);
        buffer = Context<DriverState>::get()->getRegisteredBuffer(buffer_data.data());

        expect_file_registration(msys, mlibmounthelper);
        file = Context<DriverState>::get()->getFile(Context<DriverState>::get()->registerFile(0xBADF00D));
    }

    virtual ~FallbackIo() override
    {
        buffer.reset();
        file.reset();
    }

    void fake_copy(void *dst, const void *src, size_t count)
    {
        std::ranges::copy(spanFromPointer(static_cast<const uint8_t *>(src), count),
                          spanFromPointer(static_cast<uint8_t *>(dst), count).begin());
    }
};

struct FallbackScoring : public testing::Test {
    const size_t                    io_size{2048};
    const hoff_t                    file_offset{4096};
    const hoff_t                    buffer_offset{1024};
    shared_ptr<StrictMock<MFile>>   mfile{make_shared<StrictMock<MFile>>()};
    shared_ptr<StrictMock<MBuffer>> mbuffer{make_shared<StrictMock<MBuffer>>()};

    StrictMock<MConfiguration> mcfg;
};

TEST_F(FallbackScoring, ScoreAcceptsIoTargetingDeviceMemory)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    EXPECT_CALL(*mbuffer, getType).WillOnce(Return(hipMemoryTypeDevice));

    ASSERT_EQ(Fallback().score(mfile, mbuffer, io_size, file_offset, buffer_offset), 0);
}

TEST_F(FallbackScoring, ScoreRejectsIoTargetingUnsupportedMemoryType)
{
    EXPECT_CALL(mcfg, fallback()).WillRepeatedly(Return(true));
    for (const auto memoryType : set_difference(KnownHipMemoryTypes, SupportedFastpathMemoryTypes)) {
        EXPECT_CALL(*mbuffer, getType).WillOnce(Return(memoryType));
        ASSERT_EQ(Fallback().score(mfile, mbuffer, io_size, file_offset, buffer_offset), -1);
    }
}

TEST_F(FallbackScoring, ScoreRejectsIoIfFallbackDisabled)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(false));
    ASSERT_EQ(Fallback().score(mfile, mbuffer, io_size, file_offset, buffer_offset), -1);
}

struct FallbackParam : ::testing::TestWithParam<IoType> {

    shared_ptr<IBuffer> buffer{};
    shared_ptr<IFile>   file{};

    StrictMock<MHip>             mhip{};
    StrictMock<MRocr>            mrocr{};
    StrictMock<MSys>             msys{};
    StrictMock<MLibMountHelper>  mlibmounthelper{};
    StrictMock<MConfiguration>   mcfg{};
    StrictMock<MStatsCollection> mstats{};
    StrictMock<MStatsServer>     mserver{};

    FallbackParam()
    {
        assert(hipFileDriverOpen() == HIPFILE_SUCCESS);

        expect_caller_on_device_zero(mhip);

        expect_buffer_registration(mhip, mcfg, hipMemoryTypeDevice);
        void *buf{reinterpret_cast<void *>(0xFEFEFEFE)};
        Context<DriverState>::get()->registerBuffer(buf, 4096, 0);
        buffer = Context<DriverState>::get()->getRegisteredBuffer(buf);

        expect_file_registration(msys, mlibmounthelper);
        file = Context<DriverState>::get()->getFile(Context<DriverState>::get()->registerFile(0xBADF00D));
    }

    ~FallbackParam() override
    {
        // Drop the references to the file & buffer so that they can be
        // deregistered in hipFileDriverClose()
        file.reset();
        buffer.reset();

        while (hipFileUseCount()) {
            assert(hipFileDriverClose() == HIPFILE_SUCCESS);
        }
    }

protected:
    void SetUp() override
    {
        io_type = GetParam();
    }

    IoType io_type{IoType::Read};
};

TEST_P(FallbackParam, FallbackIoRejectedIfBackendIsDisabled)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(false));
    ASSERT_THROW(Fallback().io(io_type, file, buffer, 0, 0, -1, 4096), BackendDisabled);
}

TEST_P(FallbackParam, FallbackIoThrowsOnNegativeBufferOffset)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    ASSERT_THROW(Fallback().io(io_type, file, buffer, 0, 0, -1, 4096), std::invalid_argument);
}

TEST_P(FallbackParam, FallbackIoThrowsIfBufferOffsetIsOutOfBounds)
{
    hoff_t buffer_offset{static_cast<hoff_t>(buffer->getLength())};

    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    ASSERT_THROW(Fallback().io(io_type, file, buffer, 0, 0, buffer_offset, 4096), std::invalid_argument);
}

TEST_P(FallbackParam, FallbackIoThrowsIfOpCouldOverrunBuffer)
{
    size_t size{10};
    hoff_t buffer_offset{static_cast<hoff_t>(buffer->getLength()) - 9};

    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    ASSERT_THROW(Fallback().io(io_type, file, buffer, size, 0, buffer_offset, 4096), std::invalid_argument);
}

TEST_P(FallbackParam, FallbackIoThrowsOnNegativeFileOffset)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    ASSERT_THROW(Fallback().io(io_type, file, buffer, 0, -1, 0, 4096), std::invalid_argument);
}

TEST_P(FallbackParam, FallbackIoTruncatesSizeToMAX_RW_COUNT)
{
    expect_buffer_registration(mhip, mcfg, hipMemoryTypeDevice);
    auto buf{reinterpret_cast<void *>(0xABABABAB)};
    Context<DriverState>::get()->registerBuffer(buf, hipFile::getMaxRwCount() + 1, 0);
    auto big_buffer{Context<DriverState>::get()->getRegisteredBuffer(buf)};

    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Return(reinterpret_cast<void *>(0xFEFEFEFE)));
    EXPECT_CALL(mstats, addIo).Times(1);
    switch (io_type) {
        case IoType::Read:
            EXPECT_CALL(msys, pread)
                .WillRepeatedly(testing::Invoke([](int, void *, size_t count, hoff_t) -> ssize_t {
                    return static_cast<ssize_t>(count);
                }));
            EXPECT_CALL(mrocr, hsa_memory_copy).WillRepeatedly(testing::Return());
            break;
        case IoType::Write:
            EXPECT_CALL(mrocr, hsa_memory_copy).WillRepeatedly(testing::Return());
            EXPECT_CALL(msys, pwrite)
                .WillRepeatedly(testing::Invoke([](int, void *, size_t count, hoff_t) -> ssize_t {
                    return static_cast<ssize_t>(count);
                }));
            EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
            break;
        default:
            FAIL();
    }

    EXPECT_CALL(msys, munmap);
    ASSERT_EQ(hipFile::getMaxRwCount(),
              Fallback().io(io_type, file, std::move(big_buffer), SIZE_MAX, 0, 0, 16 * 1024 * 1024));
}

TEST_P(FallbackParam, FallbackIoThrowsOnBounceBufferAllocationFailure)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Throw(std::system_error(ENOMEM, std::generic_category())));
    ASSERT_THROW(Fallback().io(io_type, file, buffer, 4096, 0, 0, 4096), std::system_error);
}

TEST_P(FallbackParam, FallbackIoAllocatesChunkSizedHostBounceBuffer)
{
    size_t chunk_size{1024 * 1024};
    auto   ptr{reinterpret_cast<void *>(0xFEFEFEFE)};

    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    EXPECT_CALL(msys, mmap(testing::_, chunk_size, testing::_, testing::_, testing::_, testing::_))
        .WillOnce(testing::Return(ptr));
    EXPECT_CALL(mstats, addIo).Times(1);
    switch (io_type) {
        case IoType::Read:
            EXPECT_CALL(msys, pread).WillOnce(testing::Return(0));
            break;
        case IoType::Write:
            EXPECT_CALL(mrocr, hsa_memory_copy);
            EXPECT_CALL(msys, pwrite).WillOnce(testing::Return(0));
            EXPECT_CALL(msys, fdatasync);
            break;
        default:
            FAIL();
    }
    EXPECT_CALL(msys, munmap(ptr, chunk_size));
    ASSERT_EQ(0, Fallback().io(io_type, file, buffer, 4096, 0, 0, chunk_size));
}

INSTANTIATE_TEST_SUITE_P(Fallback, FallbackParam, ::testing::Values(IoType::Read, IoType::Write));

struct FallbackWrite : public FallbackIo {

    ssize_t fake_pwrite(int fd, void *buf, size_t count, hoff_t offset)
    {
        (void)fd;

        if (offset < 0) {
            return -1;
        }

        if (count >= static_cast<size_t>(SSIZE_MAX) + 1) {
            return -1;
        }

        auto uoffset{static_cast<size_t>(offset)};
        if (file_data.size() < uoffset + count) {
            file_data.resize(uoffset + count);
        }

        std::ranges::copy(spanFromPointer(static_cast<const uint8_t *>(buf), count),
                          std::span{file_data}.subspan(uoffset).begin());

        return static_cast<ssize_t>(count);
    }

    void expect_fallback_write()
    {
        EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
        EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
        EXPECT_CALL(mrocr, hsa_memory_copy).WillRepeatedly(testing::Invoke(this, &FallbackWrite::fake_copy));
        EXPECT_CALL(msys, pwrite).WillRepeatedly(testing::Invoke(this, &FallbackWrite::fake_pwrite));
        EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
        EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
        EXPECT_CALL(mstats, addIo).Times(1);
    }

    // Test if the file contains the correct data
    bool file_contains_expected_data(hoff_t file_offset, hoff_t buffer_offset, size_t count)
    {
        return contains_expected_data(file_data, file_offset, buffer_data, buffer_offset, count);
    }

    void randomize_device_buffer()
    {
        rand_fill(buffer_data);
    }
};

TEST_F(FallbackWrite, FallbackWriteHandlesZeroSizedWrite)
{
    expect_fallback_write();
    ASSERT_EQ(0, Fallback().io(IoType::Write, file, buffer, 0, 0, 0));
}

TEST_F(FallbackWrite, FallbackWriteThrowsOnPwriteException)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mrocr, hsa_memory_copy);
    EXPECT_CALL(msys, pwrite).WillOnce(testing::Throw(std::system_error(EIO, std::generic_category())));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Write, file, buffer, buffer->getLength(), 0, 0), std::system_error);
}

TEST_F(FallbackWrite, FallbackWriteThrowsOnDeviceCopyFailure)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillOnce(testing::Throw(Rocr::RuntimeError(rocr_error)));
    EXPECT_CALL(msys, syslog(LOG_ERR, testing::_));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Write, file, buffer, buffer->getLength(), 0, 0), Rocr::RuntimeError);
}

TEST_F(FallbackWrite, FallbackWriteToEmptyFile)
{
    size_t size{64 * 1024};
    size_t chunk_size{4096};

    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, 0, 0, chunk_size));
    ASSERT_TRUE(file_contains_expected_data(0, 0, size));
}

TEST_F(FallbackWrite, FallbackWriteToEmptyFileAtFileOffset)
{
    size_t size{64 * 1024};
    size_t chunk_size{4096};
    hoff_t file_offset{1024};

    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, file_offset, 0, chunk_size));
    ASSERT_TRUE(file_contains_expected_data(file_offset, 0, size));
}

TEST_F(FallbackWrite, FallbackWriteToEmptyFileAtBufferOffset)
{
    size_t size{64 * 1024};
    size_t chunk_size{4096};
    hoff_t buffer_offset{1024};

    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, 0, buffer_offset, chunk_size));
    ASSERT_TRUE(file_contains_expected_data(0, buffer_offset, size));
}

TEST_F(FallbackWrite, FallbackWriteToEmptyFileAtBufferOffsetFileOffset)
{
    size_t size{64 * 1024};
    size_t chunk_size{4096};
    hoff_t buffer_offset{1024};
    hoff_t file_offset{512};

    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, file_offset, buffer_offset, chunk_size));
    ASSERT_TRUE(file_contains_expected_data(file_offset, buffer_offset, size));
}

TEST_F(FallbackWrite, FallbackWriteOverwriteEntireFile)
{
    file_data.resize(buffer->getLength());
    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(buffer->getLength(), Fallback().io(IoType::Write, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(file_contains_expected_data(0, 0, file_data.size()));
}

TEST_F(FallbackWrite, FallbackWriteToFileSubregion)
{
    size_t file_length{buffer->getLength() * 2};
    hoff_t file_offset{static_cast<hoff_t>(buffer->getLength() / 2)};
    file_data.resize(file_length);
    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(buffer->getLength(),
              Fallback().io(IoType::Write, file, buffer, buffer->getLength(), file_offset, 0));
    ASSERT_TRUE(file_contains_expected_data(file_offset, 0, buffer->getLength()));
}

TEST_F(FallbackWrite, FallbackWriteAppendNonEmptySmallFile)
{
    file_data.resize(64);
    size_t size{64 * 1024};
    hoff_t file_offset{64};

    randomize_device_buffer();
    expect_fallback_write();

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, file_offset, 0));
    ASSERT_TRUE(file_contains_expected_data(file_offset, 0, size));
}

// Each chunk is one copy from its part of the device buffer into the bounce buffer.
TEST_F(FallbackWrite, WriteCopiesEachChunkFromTheDeviceBuffer)
{
    const size_t chunk_size{4096};
    const size_t size{2 * chunk_size};
    const hoff_t buffer_offset{1024};
    randomize_device_buffer();

    void *bounce{nullptr};
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap)
        .WillOnce(testing::Invoke([&](void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
            bounce = ::mmap(addr, length, prot, flags, fd, offset);
            return bounce;
        }));
    const std::span device{buffer_data};
    {
        InSequence chunks;
        EXPECT_CALL(mrocr, hsa_memory_copy(testing::_, device.subspan(1024).data(), chunk_size))
            .WillOnce(testing::Invoke(this, &FallbackWrite::fake_copy));
        EXPECT_CALL(mrocr, hsa_memory_copy(testing::_, device.subspan(1024 + chunk_size).data(), chunk_size))
            .WillOnce(testing::Invoke([&](void *dst, const void *src, size_t count) {
                EXPECT_EQ(bounce, dst);
                fake_copy(dst, src, count);
            }));
    }
    EXPECT_CALL(msys, pwrite).WillRepeatedly(testing::Invoke(this, &FallbackWrite::fake_pwrite));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
    EXPECT_CALL(mstats, addIo).Times(1);

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, 0, buffer_offset, chunk_size));
    ASSERT_TRUE(file_contains_expected_data(0, buffer_offset, size));
}

struct FallbackRead : public FallbackIo {

    void init_file(size_t length)
    {
        auto file_data_size_before = file_data.size();
        file_data.resize(length);

        if (file_data.size() <= file_data_size_before) {
            return;
        }

        rand_fill(file_data);
    }

    ssize_t fake_pread(int fd, void *buf, size_t count, hoff_t offset)
    {
        (void)fd;

        if (offset < 0) {
            return -1;
        }

        auto uoffset{static_cast<size_t>(offset)};

        if (count >= static_cast<size_t>(SSIZE_MAX) + 1) {
            return -1;
        }

        if (file_data.size() < uoffset) {
            return 0;
        }

        if (file_data.size() < uoffset + count) {
            count = file_data.size() - uoffset;
        }

        std::ranges::copy(std::span{file_data}.subspan(uoffset, count),
                          spanFromPointer(static_cast<uint8_t *>(buf), count).begin());

        return static_cast<ssize_t>(count);
    }

    bool device_buffer_contains_expected_data(hoff_t file_offset, hoff_t buffer_offset, size_t count)
    {
        return contains_expected_data(buffer_data, buffer_offset, file_data, file_offset, count);
    }

    void expect_fallback_read()
    {
        EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
        EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
        EXPECT_CALL(msys, pread).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_pread));
        EXPECT_CALL(mrocr, hsa_memory_copy).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_copy));
        EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
        EXPECT_CALL(mstats, addIo).Times(1);
    }
};

TEST_F(FallbackRead, FallbackReadHandlesZeroSizedRead)
{
    expect_fallback_read();
    ASSERT_EQ(0, Fallback().io(IoType::Read, file, buffer, 0, 0, 0));
}

/// @brief Test reading from a region within the file
///
/// [SOF.....[....REGION....]....EOF]
TEST_F(FallbackRead, ReadFromRegionWithinFile)
{
    size_t file_length{buffer->getLength() * 3};
    init_file(file_length);

    size_t size{buffer->getLength() / 2};
    hoff_t buffer_offset{static_cast<hoff_t>(buffer->getLength() / 4)};
    hoff_t file_offset{static_cast<hoff_t>(buffer->getLength())};

    expect_fallback_read();
    ASSERT_EQ(Fallback().io(IoType::Read, file, buffer, size, file_offset, buffer_offset), size);
    ASSERT_TRUE(device_buffer_contains_expected_data(file_offset, buffer_offset, size));
}

TEST_F(FallbackRead, FallbackReadThrowsOnPreadException)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillOnce(testing::Throw(std::system_error(EIO, std::generic_category())));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);
    ASSERT_THROW(Fallback().io(IoType::Read, file, buffer, 4096, 0, 0), std::system_error);
}

TEST_F(FallbackRead, FallbackReadThrowsOnDeviceCopyFailure)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_pread));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillOnce(testing::Throw(Rocr::RuntimeError(rocr_error)));
    EXPECT_CALL(msys, syslog(LOG_ERR, testing::_));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Read, file, buffer, file_length, 0, 0), Rocr::RuntimeError);
}

TEST_F(FallbackRead, FallbackReadHandlesEmptyFile)
{
    const size_t file_length{0};
    init_file(file_length);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_pread));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadHandlesShortPreads)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread)
        .WillOnce(testing::Invoke([this](int fd, void *buf, size_t count, hoff_t offset) -> ssize_t {
            return this->fake_pread(fd, buf, count / 2, offset);
        }))
        .WillRepeatedly(testing::Invoke([this](int fd, void *buf, size_t count, hoff_t offset) -> ssize_t {
            return this->fake_pread(fd, buf, count, offset);
        }));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_copy));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadHandlesInterruptedPread)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread)
        .WillOnce(testing::Throw(std::system_error(EINTR, std::generic_category())))
        .WillRepeatedly(testing::Invoke([this](int fd, void *buf, size_t count, hoff_t offset) -> ssize_t {
            return this->fake_pread(fd, buf, count, offset);
        }));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_copy));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadHandlesFileSmallerThanBuffer)
{
    size_t file_length{buffer->getLength() / 2};
    init_file(file_length);

    expect_fallback_read();
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadHandlesFileSameSizeAsBuffer)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);

    expect_fallback_read();
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadHandlesFileLargerThanBuffer)
{
    size_t file_length{buffer->getLength() * 2};
    init_file(file_length);

    expect_fallback_read();
    ASSERT_EQ(buffer->getLength(), Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, buffer->getLength()));
}

TEST_F(FallbackRead, FallbackReadHandlesFileWithSizeMultipleOfChunkSize)
{
    size_t chunk_size{4096};
    size_t file_length{chunk_size};
    init_file(file_length);

    expect_fallback_read();
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, file_length, 0, 0, chunk_size));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadHandlesFilesWithSizeNotMultipleOfChunkSize)
{
    size_t chunk_size{4096};
    size_t file_length{chunk_size + 1};
    init_file(file_length);

    expect_fallback_read();
    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, file_length, 0, 0, chunk_size));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, FallbackReadWithNonZeroFileOffset)
{
    size_t file_length{buffer->getLength() * 3};
    init_file(file_length);
    hoff_t file_offset{static_cast<hoff_t>(buffer->getLength())};

    expect_fallback_read();
    ASSERT_EQ(buffer->getLength(),
              Fallback().io(IoType::Read, file, buffer, buffer->getLength(), file_offset, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(file_offset, 0, buffer->getLength()));
}

TEST_F(FallbackRead, FallbackReadToEofWithNonZeroFileOffset)
{
    size_t file_length{buffer->getLength() * 2};
    init_file(file_length);
    hoff_t file_offset{static_cast<hoff_t>(buffer->getLength())};

    expect_fallback_read();
    ASSERT_EQ(buffer->getLength(),
              Fallback().io(IoType::Read, file, buffer, buffer->getLength(), file_offset, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(file_offset, 0, buffer->getLength()));
}

TEST_F(FallbackRead, FallbackReadPastEofWithNonZeroFileOffset)
{
    size_t file_length{buffer->getLength() * 2};
    init_file(file_length);
    hoff_t file_offset{static_cast<hoff_t>(buffer->getLength()) + 1};

    expect_fallback_read();
    ASSERT_EQ(buffer->getLength() - 1,
              Fallback().io(IoType::Read, file, buffer, buffer->getLength(), file_offset, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(file_offset, 0, buffer->getLength() - 1));
}

TEST_F(FallbackRead, FallbackReadCanReadSingleByteAtEndOfFile)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);
    hoff_t file_offset{static_cast<hoff_t>(file_length) - 1};

    expect_fallback_read();
    ASSERT_EQ(1, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), file_offset, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(file_offset, 0, 1));
}

TEST_F(FallbackRead, FallbackReadEmptyFileWithNonZeroFileOffset)
{
    size_t file_length{0};
    init_file(file_length);
    hoff_t file_offset{static_cast<hoff_t>(buffer->getLength())};

    expect_fallback_read();
    ASSERT_EQ(0, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), file_offset, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, 0));
}

TEST_F(FallbackRead, FallbackReadWithNonZeroBufferOffset)
{
    size_t file_length{buffer->getLength() * 2};
    init_file(file_length);
    hoff_t buffer_offset{static_cast<hoff_t>(1)};

    expect_fallback_read();
    ASSERT_EQ(buffer->getLength() - 1,
              Fallback().io(IoType::Read, file, buffer, buffer->getLength() - 1, 0, buffer_offset));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, buffer_offset, buffer->getLength() - 1));
}

TEST_F(FallbackRead, FallbackReadCanReadIntoLastByteOfBuffer)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);
    hoff_t buffer_offset{static_cast<hoff_t>(buffer->getLength() - 1)};

    expect_fallback_read();
    ASSERT_EQ(1, Fallback().io(IoType::Read, file, buffer, 1, 0, buffer_offset));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, buffer_offset, 1));
}

TEST_F(FallbackRead, FallbackReadWithNonZeroBufferOffsetAndFileOffset)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);
    hoff_t file_offset{74};
    hoff_t buffer_offset{97};
    size_t read_size{buffer->getLength() / 2};

    expect_fallback_read();
    ASSERT_EQ(read_size, Fallback().io(IoType::Read, file, buffer, read_size, file_offset, buffer_offset));
    ASSERT_TRUE(device_buffer_contains_expected_data(file_offset, buffer_offset, read_size));
}

// Each chunk is one copy from the bounce buffer into its part of the device buffer, of only the bytes
// that were read.
TEST_F(FallbackRead, ReadCopiesEachChunkIntoTheDeviceBuffer)
{
    const size_t chunk_size{4096};
    const size_t file_length{chunk_size + 1000};
    const hoff_t buffer_offset{1024};
    init_file(file_length);

    void *bounce{nullptr};
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap)
        .WillOnce(testing::Invoke([&](void *addr, size_t length, int prot, int flags, int fd, off_t offset) {
            bounce = ::mmap(addr, length, prot, flags, fd, offset);
            return bounce;
        }));
    EXPECT_CALL(msys, pread).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_pread));
    const std::span device{buffer_data};
    {
        InSequence chunks;
        EXPECT_CALL(mrocr, hsa_memory_copy(device.subspan(1024).data(), testing::_, chunk_size))
            .WillOnce(testing::Invoke(this, &FallbackRead::fake_copy));
        EXPECT_CALL(mrocr, hsa_memory_copy(device.subspan(1024 + chunk_size).data(), testing::_, 1000))
            .WillOnce(testing::Invoke([&](void *dst, const void *src, size_t count) {
                EXPECT_EQ(bounce, src);
                fake_copy(dst, src, count);
            }));
    }
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    ASSERT_EQ(file_length,
              Fallback().io(IoType::Read, file, buffer, 2 * chunk_size, 0, buffer_offset, chunk_size));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, buffer_offset, file_length));
}

// Exercises the device-switch scope guard in _io_impl: when the buffer's GPU differs from the
// caller's current device, hipSetDevice must switch before the copies and restore afterwards,
// including when a copy throws.
struct FallbackDeviceSwitch : public FallbackIo {

    static constexpr int    kCallerDevice{0};
    static constexpr int    kBufferDevice{3};
    static constexpr size_t kIoSize{4096};

    shared_ptr<IBuffer>  other_device_buffer{};
    std::vector<uint8_t> other_device_buffer_data{};
    int                  current_device{kCallerDevice};

    FallbackDeviceSwitch() : other_device_buffer_data(64 * 1024)
    {
        expect_device_query(mhip, current_device);

        // Register a buffer whose GPU id differs from the caller's current device (0).
        hipPointerAttribute_t attrs{};
        attrs.type   = hipMemoryTypeDevice;
        attrs.device = kBufferDevice;
        HipMemAddressRange range{reinterpret_cast<void *>(0x1), UINT64_MAX - 1};
        EXPECT_CALL(mhip, hipPointerGetAttributes).WillOnce(testing::Return(attrs));
        EXPECT_CALL(mhip, hipMemGetAddressRange).WillOnce(testing::Return(range));
        EXPECT_CALL(mcfg, host()).WillOnce(testing::Return(false));

        Context<DriverState>::get()->registerBuffer(other_device_buffer_data.data(),
                                                    other_device_buffer_data.size(), 0);
        other_device_buffer =
            Context<DriverState>::get()->getRegisteredBuffer(other_device_buffer_data.data());
    }

    ~FallbackDeviceSwitch() override
    {
        other_device_buffer.reset();
    }
};

TEST_F(FallbackDeviceSwitch, WriteSwitchesToBufferDeviceBeforeCopyAndRestoresAfter)
{
    expect_device_updates(mhip, current_device);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillOnce(testing::InvokeWithoutArgs([this] {
        EXPECT_EQ(kBufferDevice, current_device);
    }));
    EXPECT_CALL(msys, pwrite).WillOnce(testing::Return(static_cast<ssize_t>(kIoSize)));
    EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    Fallback fallback;
    ASSERT_EQ(kIoSize, fallback.io(IoType::Write, file, other_device_buffer, kIoSize, 0, 0, kIoSize));
    EXPECT_EQ(kCallerDevice, current_device);
}

TEST_F(FallbackDeviceSwitch, ReadSwitchesToBufferDeviceBeforeCopyAndRestoresAfter)
{
    expect_device_updates(mhip, current_device);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillOnce(testing::Return(static_cast<ssize_t>(kIoSize)));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillOnce(testing::InvokeWithoutArgs([this] {
        EXPECT_EQ(kBufferDevice, current_device);
    }));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    Fallback fallback;
    ASSERT_EQ(kIoSize, fallback.io(IoType::Read, file, other_device_buffer, kIoSize, 0, 0, kIoSize));
    EXPECT_EQ(kCallerDevice, current_device);
}

TEST_F(FallbackDeviceSwitch, RestoresCallerDeviceWhenCopyThrows)
{
    expect_device_updates(mhip, current_device);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mrocr, hsa_memory_copy).WillOnce(testing::InvokeWithoutArgs([this] {
        EXPECT_EQ(kBufferDevice, current_device);
        throw Rocr::RuntimeError(rocr_error);
    }));
    EXPECT_CALL(msys, syslog(LOG_ERR, testing::_));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    Fallback fallback;
    ASSERT_THROW(fallback.io(IoType::Write, file, other_device_buffer, kIoSize, 0, 0, kIoSize),
                 Rocr::RuntimeError);
    EXPECT_EQ(kCallerDevice, current_device);
}

TEST_F(FallbackDeviceSwitch, DoesNotSwitchWhenBufferIsOnCallerDevice)
{
    // `buffer` (from FallbackIo) lives on device 0, the same as the caller's current device, so
    // the guard must not call hipSetDevice at all. StrictMock<MHip> fails if it does.
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mrocr, hsa_memory_copy);
    EXPECT_CALL(msys, pwrite).WillOnce(testing::Return(static_cast<ssize_t>(kIoSize)));
    EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    ASSERT_EQ(kIoSize, Fallback().io(IoType::Write, file, buffer, kIoSize, 0, 0, kIoSize));
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
