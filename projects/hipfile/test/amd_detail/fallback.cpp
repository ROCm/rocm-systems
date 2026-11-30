/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "backend.h"
#include "backend/fallback-file-io.h"
#include "backend/fallback.h"
#include "buffer.h"
#include "context.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "io.h"
#include "mbuffer.h"
#include "mconfiguration.h"
#include "mfile.h"
#include "mhip.h"
#include "mmountinfo.h"
#include "mstats.h"
#include "msys.h"
#include "state.h"

#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <hip/driver_types.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <sys/mman.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace hipFile;
using namespace testing;
using namespace std;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

// Fills vector with random data
static void
rand_fill(std::vector<uint8_t> &v)
{
    // *Quickly* fill the vector with data. Reading from /dev/urandom is
    // faster than C++'s prngs and C's rand.
    auto fd{open("/dev/urandom", O_RDONLY)};
    if (fd == -1) {
        throw std::runtime_error("Can't open /dev/urandom");
    }
    size_t total_bytes_read{0};
    while (total_bytes_read < v.size()) {
        auto bytes_read{read(fd, v.data() + total_bytes_read, v.size() - total_bytes_read)};
        if (bytes_read == -1) {
            throw std::runtime_error("Can't read from /dev/urandom");
        }
        total_bytes_read += static_cast<size_t>(bytes_read);
    }
    if (close(fd) == -1) {
        throw std::runtime_error("Can't close /dev/urandom");
    }
}

// Checks that count bytes in buffer starting at buffer_offset, match count
// bytes in expected starting at expected offset. Also ensure that all other
// bytes in buffer are zero.
static bool
contains_expected_data(std::vector<uint8_t> &buffer, hoff_t buffer_offset, std::vector<uint8_t> &expected,
                       hoff_t expected_offset, size_t count)
{
    if (buffer_offset < 0 || buffer.size() < static_cast<size_t>(buffer_offset) + count) {
        throw std::invalid_argument("out of bounds: buffer");
    }

    if (expected_offset < 0 || expected.size() < static_cast<size_t>(expected_offset) + count) {
        throw std::invalid_argument("out of bounds: expected");
    }

    for (hoff_t i{0}; i < buffer_offset; i++) {
        if (buffer.data()[i] != 0) {
            return false;
        }
    }

    if (count > 0 && memcmp(buffer.data() + buffer_offset, expected.data() + expected_offset, count)) {
        return false;
    }

    for (size_t i{static_cast<size_t>(buffer_offset) + count}; i < buffer.size(); i++) {
        if (buffer.data()[i] != 0) {
            return false;
        }
    }

    return true;
}

static void
expect_bounce_stream_pool(MHip &mhip, MConfiguration &mcfg)
{
    EXPECT_CALL(mhip, hipGetDevice).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(mhip, hipDeviceGetStreamPriorityRange)
        .Times(AnyNumber())
        .WillRepeatedly(Return(HipStreamPriorityRange{1, -1}));
    EXPECT_CALL(mhip, hipStreamCreateWithPriority)
        .Times(AnyNumber())
        .WillRepeatedly(Return(reinterpret_cast<hipStream_t>(0x1234)));
    EXPECT_CALL(mhip, hipStreamDestroy).Times(AnyNumber());
    EXPECT_CALL(mcfg, deviceStreamPoolSize()).WillRepeatedly(Return(32));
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
    StrictMock<MSys>             msys;
    StrictMock<MLibMountHelper>  mlibmounthelper;
    StrictMock<MConfiguration>   mcfg{};
    StrictMock<MStatsCollection> mstats{};

    FallbackIo() : buffer_data(1024 * 1024)
    {
        expect_bounce_stream_pool(mhip, mcfg);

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

    hipError_t fake_hipMemcpy(void *dst, const void *src, size_t count, hipMemcpyKind kind,
                              hipStream_t stream)
    {
        (void)kind;
        (void)stream;
        memcpy(dst, src, count);
        return hipSuccess;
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
    StrictMock<MSys>             msys{};
    StrictMock<MLibMountHelper>  mlibmounthelper{};
    StrictMock<MConfiguration>   mcfg{};
    StrictMock<MStatsCollection> mstats{};
    StrictMock<MStatsServer>     mserver{};

    FallbackParam()
    {
        assert(hipFileDriverOpen() == HIPFILE_SUCCESS);

        expect_bounce_stream_pool(mhip, mcfg);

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
            EXPECT_CALL(mhip, hipMemcpyWithStream).WillRepeatedly(testing::Return());
            EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
            break;
        case IoType::Write:
            EXPECT_CALL(mhip, hipMemcpyWithStream).WillRepeatedly(testing::Return());
            EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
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
            EXPECT_CALL(mhip, hipMemcpyWithStream);
            EXPECT_CALL(mhip, hipStreamSynchronize);
            EXPECT_CALL(msys, pwrite).WillOnce(testing::Return(0));
            EXPECT_CALL(msys, fdatasync);
            break;
        default:
            FAIL();
    }
    EXPECT_CALL(msys, munmap(ptr, chunk_size));
    ASSERT_EQ(0, Fallback().io(io_type, file, buffer, 4096, 0, 0, chunk_size));
}

TEST_P(FallbackParam, AlignedChunkThenUnalignedShortIoRemainder)
{
    auto mock_file = std::make_shared<NiceMock<MFile>>();
    ON_CALL(*mock_file, bufferedFd).WillByDefault(Return(3));
    ON_CALL(*mock_file, unbufferedFd).WillByDefault(Return(4));
    ON_CALL(*mock_file, dioMemAlign).WillByDefault(Return(4096));
    ON_CALL(*mock_file, dioOffsetAlign).WillByDefault(Return(512));
    alignas(4096) std::array<unsigned char, 512> staging{};
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(Return(staging.data()));
    EXPECT_CALL(msys, munmap);
    EXPECT_CALL(mstats, addIo);
    EXPECT_CALL(mhip, hipMemcpyWithStream).Times(2);
    EXPECT_CALL(mhip, hipStreamSynchronize).Times(2);
    if (io_type == IoType::Read) {
        InSequence seq;
        EXPECT_CALL(msys, pread(4, staging.data(), 512, 512)).WillOnce(Return(1));
        EXPECT_CALL(msys, pread(3, staging.data(), 511, 513)).WillOnce(Return(511));
    }
    else {
        InSequence seq;
        EXPECT_CALL(msys, pwrite(4, staging.data(), 512, 512)).WillOnce(Return(1));
        EXPECT_CALL(msys, fdatasync(4));
        EXPECT_CALL(msys, pwrite(3, staging.data(), 511, 513)).WillOnce(Return(511));
        EXPECT_CALL(msys, fdatasync(3));
    }
    // The GPU offset does not participate in the disk transfer.
    EXPECT_EQ(Fallback().io(io_type, mock_file, buffer, 512, 512, 1, 512), 512);
}

TEST_P(FallbackParam, RejectsOverflowingFileRange)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(Return(true));
    EXPECT_THROW(Fallback().io(io_type, file, buffer, 512, std::numeric_limits<hoff_t>::max(), 0),
                 std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(Fallback, FallbackParam, ::testing::Values(IoType::Read, IoType::Write));

struct FallbackFileIoTest : public Test {
    NiceMock<MFile>  file;
    StrictMock<MSys> sys;
    alignas(4096) std::array<unsigned char, 1024> data{};
    FallbackFileIoTest()
    {
        ON_CALL(file, bufferedFd).WillByDefault(Return(3));
        ON_CALL(file, unbufferedFd).WillByDefault(Return(4));
        ON_CALL(file, dioMemAlign).WillByDefault(Return(4096));
        ON_CALL(file, dioOffsetAlign).WillByDefault(Return(512));
    }
};

TEST_F(FallbackFileIoTest, UsesBufferedFdWhenAnyDirectIoRequirementIsMissing)
{
    auto expect_buffered = [&](void *ptr, size_t count, hoff_t offset) {
        EXPECT_CALL(sys, pread(3, ptr, count, offset)).WillOnce(Return(0));
        EXPECT_EQ(FallbackFileIo(sys, file).transfer(IoType::Read, ptr, count, offset), 0);
    };
    expect_buffered(&data[1], 512, 0);
    expect_buffered(data.data(), 511, 0);
    expect_buffered(data.data(), 512, 1);
    expect_buffered(data.data(), 0, 0);
    ON_CALL(file, dioMemAlign).WillByDefault(Return(0));
    expect_buffered(data.data(), 512, 0);
    ON_CALL(file, dioMemAlign).WillByDefault(Return(4096));
    ON_CALL(file, dioOffsetAlign).WillByDefault(Return(0));
    expect_buffered(data.data(), 512, 0);
    ON_CALL(file, dioOffsetAlign).WillByDefault(Return(512));
    ON_CALL(file, unbufferedFd).WillByDefault(Return(std::nullopt));
    expect_buffered(data.data(), 512, 0);
}

TEST_F(FallbackFileIoTest, RejectedDirectWriteUsesBufferedFdForRemainder)
{
    for (int error : std::array{EINVAL, EOPNOTSUPP}) {
        InSequence     seq;
        FallbackFileIo io{sys, file};
        EXPECT_CALL(sys, pwrite(4, data.data(), 512, 0))
            .WillOnce(Throw(std::system_error(error, std::generic_category())));
        EXPECT_CALL(sys, pwrite(3, data.data(), 512, 0)).WillOnce(Return(512));
        EXPECT_CALL(sys, fdatasync(3));
        EXPECT_CALL(sys, pwrite(3, data.data(), 512, 512)).WillOnce(Return(512));
        EXPECT_CALL(sys, fdatasync(3));
        EXPECT_EQ(io.transfer(IoType::Write, data.data(), 512, 0), 512);
        EXPECT_EQ(io.transfer(IoType::Write, data.data(), 512, 512), 512);
    }
}

TEST_F(FallbackFileIoTest, PropagatesDiskAndSyncErrorsWithoutReplayingWrite)
{
    FallbackFileIo io{sys, file};
    InSequence     seq;
    EXPECT_CALL(sys, pwrite(4, data.data(), 512, 0))
        .WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    EXPECT_THROW(io.transfer(IoType::Write, data.data(), 512, 0), std::system_error);
    EXPECT_CALL(sys, pwrite(4, data.data(), 512, 0)).WillOnce(Return(512));
    EXPECT_CALL(sys, fdatasync(4)).WillOnce(Throw(std::system_error(EINVAL, std::generic_category())));
    EXPECT_THROW(io.transfer(IoType::Write, data.data(), 512, 0), std::system_error);
}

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

        if (count > 0)
            memcpy(file_data.data() + uoffset, buf, count);

        return static_cast<ssize_t>(count);
    }

    void expect_fallback_write()
    {
        EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
        EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
        EXPECT_CALL(mhip, hipMemcpyWithStream)
            .WillRepeatedly(testing::Invoke(this, &FallbackWrite::fake_hipMemcpy));
        EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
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
    EXPECT_CALL(mhip, hipMemcpyWithStream);
    EXPECT_CALL(mhip, hipStreamSynchronize);
    EXPECT_CALL(msys, pwrite).WillOnce(testing::Throw(std::system_error(EIO, std::generic_category())));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Write, file, buffer, buffer->getLength(), 0, 0), std::system_error);
}

TEST_F(FallbackWrite, FallbackWriteThrowsOnHipmemcpyFailure)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mhip, hipMemcpyWithStream).WillOnce(testing::Throw(Hip::RuntimeError(hipErrorUnknown)));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Write, file, buffer, buffer->getLength(), 0, 0), Hip::RuntimeError);
}

TEST_F(FallbackWrite, FallbackWriteThrowsOnHipStreamSynchronizeError)
{
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mhip, hipMemcpyWithStream);
    EXPECT_CALL(mhip, hipStreamSynchronize).WillOnce(testing::Throw(Hip::RuntimeError(hipErrorUnknown)));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Write, file, buffer, buffer->getLength(), 0, 0), Hip::RuntimeError);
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

TEST_F(FallbackWrite, WriteCopiesAndSynchronizesOnPooledStream)
{
    size_t size{4096};
    auto   stream = reinterpret_cast<hipStream_t>(0xBEEF);
    randomize_device_buffer();

    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillRepeatedly(testing::Return(stream));
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mhip, hipMemcpyWithStream(testing::_, testing::_, testing::_, hipMemcpyDeviceToHost, stream))
        .WillRepeatedly(testing::Invoke(this, &FallbackWrite::fake_hipMemcpy));
    EXPECT_CALL(mhip, hipStreamSynchronize(stream)).WillRepeatedly(testing::Return());
    EXPECT_CALL(msys, pwrite).WillRepeatedly(testing::Invoke(this, &FallbackWrite::fake_pwrite));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
    EXPECT_CALL(mstats, addIo).Times(1);

    ASSERT_EQ(size, Fallback().io(IoType::Write, file, buffer, size, 0, 0, size));
    ASSERT_TRUE(file_contains_expected_data(0, 0, size));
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

        if (count > 0)
            memcpy(buf, file_data.data() + uoffset, count);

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
        EXPECT_CALL(mhip, hipMemcpyWithStream)
            .WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_hipMemcpy));
        EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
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

TEST_F(FallbackRead, FallbackReadThrowsOnHipmemcpyFailure)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);

    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_pread));
    EXPECT_CALL(mhip, hipMemcpyWithStream).WillOnce(testing::Throw(Hip::RuntimeError(hipErrorUnknown)));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    ASSERT_THROW(Fallback().io(IoType::Read, file, buffer, file_length, 0, 0), Hip::RuntimeError);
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
    EXPECT_CALL(mhip, hipMemcpyWithStream)
        .WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_hipMemcpy));
    EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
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
    EXPECT_CALL(mhip, hipMemcpyWithStream)
        .WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_hipMemcpy));
    EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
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

TEST_F(FallbackRead, ReadCopiesAndSynchronizesOnPooledStream)
{
    size_t file_length{buffer->getLength()};
    init_file(file_length);
    auto stream = reinterpret_cast<hipStream_t>(0xBEEF);

    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillRepeatedly(testing::Return(stream));
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_pread));
    EXPECT_CALL(mhip, hipMemcpyWithStream(testing::_, testing::_, testing::_, hipMemcpyHostToDevice, stream))
        .WillRepeatedly(testing::Invoke(this, &FallbackRead::fake_hipMemcpy));
    EXPECT_CALL(mhip, hipStreamSynchronize(stream)).WillRepeatedly(testing::Return());
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    ASSERT_EQ(file_length, Fallback().io(IoType::Read, file, buffer, buffer->getLength(), 0, 0));
    ASSERT_TRUE(device_buffer_contains_expected_data(0, 0, file_length));
}

TEST_F(FallbackRead, PooledStreamSurvivesDriverTeardownDuringInFlightRead)
{
    size_t io_size{4096};
    auto   stream = reinterpret_cast<hipStream_t>(0xBEEF);

    std::atomic<bool>  stream_live{false};
    std::promise<void> pread_entered;
    std::promise<void> resume_pread;
    auto               pread_entered_fut = pread_entered.get_future();
    auto               resume_pread_fut  = resume_pread.get_future();

    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillRepeatedly(testing::InvokeWithoutArgs([&]() -> hipStream_t {
            stream_live = true;
            return stream;
        }));
    EXPECT_CALL(mhip, hipStreamDestroy).WillRepeatedly(testing::Invoke([&](hipStream_t) {
        stream_live = false;
    }));
    EXPECT_CALL(mcfg, fallback()).WillRepeatedly(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(msys, pread).WillOnce(testing::Invoke([&](int, void *, size_t count, hoff_t) -> ssize_t {
        pread_entered.set_value();
        resume_pread_fut.wait();
        return static_cast<ssize_t>(count);
    }));
    EXPECT_CALL(mhip, hipMemcpyWithStream)
        .WillOnce(testing::Invoke([&](void *, const void *, size_t, hipMemcpyKind, hipStream_t) {
            EXPECT_TRUE(stream_live.load());
        }));
    EXPECT_CALL(mhip, hipStreamSynchronize).WillRepeatedly(testing::Return());
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    Fallback    fallback;
    ssize_t     result{0};
    std::thread io_thread([&] { result = fallback.io(IoType::Read, file, buffer, io_size, 0, 0, io_size); });

    pread_entered_fut.wait();
    fallback.driver_state_teardown();
    resume_pread.set_value();
    io_thread.join();

    EXPECT_EQ(static_cast<ssize_t>(io_size), result);
    EXPECT_FALSE(stream_live.load());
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
    EXPECT_CALL(mhip, hipMemcpyWithStream).WillOnce(testing::InvokeWithoutArgs([this] {
        EXPECT_EQ(kBufferDevice, current_device);
    }));
    EXPECT_CALL(mhip, hipStreamSynchronize);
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
    EXPECT_CALL(mhip, hipMemcpyWithStream).WillOnce(testing::InvokeWithoutArgs([this] {
        EXPECT_EQ(kBufferDevice, current_device);
    }));
    EXPECT_CALL(mhip, hipStreamSynchronize);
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
    EXPECT_CALL(mhip, hipMemcpyWithStream).WillOnce(testing::InvokeWithoutArgs([this] {
        EXPECT_EQ(kBufferDevice, current_device);
        throw Hip::RuntimeError(hipErrorUnknown);
    }));
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, error).Times(1);

    Fallback fallback;
    ASSERT_THROW(fallback.io(IoType::Write, file, other_device_buffer, kIoSize, 0, 0, kIoSize),
                 Hip::RuntimeError);
    EXPECT_EQ(kCallerDevice, current_device);
}

TEST_F(FallbackDeviceSwitch, DoesNotSwitchWhenBufferIsOnCallerDevice)
{
    // `buffer` (from FallbackIo) lives on device 0, the same as the caller's current device, so
    // the guard must not call hipSetDevice at all. StrictMock<MHip> fails if it does.
    EXPECT_CALL(mcfg, fallback()).WillOnce(testing::Return(true));
    EXPECT_CALL(msys, mmap).WillOnce(testing::Invoke(::mmap));
    EXPECT_CALL(mhip, hipMemcpyWithStream);
    EXPECT_CALL(mhip, hipStreamSynchronize);
    EXPECT_CALL(msys, pwrite).WillOnce(testing::Return(static_cast<ssize_t>(kIoSize)));
    EXPECT_CALL(msys, fdatasync).Times(AnyNumber());
    EXPECT_CALL(msys, munmap).WillOnce(testing::Invoke(::munmap));
    EXPECT_CALL(mstats, addIo).Times(1);

    ASSERT_EQ(kIoSize, Fallback().io(IoType::Write, file, buffer, kIoSize, 0, 0, kIoSize));
}

struct BounceStreamPoolTest : public testing::Test {
    StrictMock<MHip>           mhip{};
    StrictMock<MSys>           msys{};
    StrictMock<MConfiguration> mcfg{};

    int       current_device{0};
    uintptr_t next_handle{0x1000};
    size_t    pool_size{4};

    BounceStreamPoolTest()
    {
        expect_device_query(mhip, current_device);
        expect_device_updates(mhip, current_device);
        EXPECT_CALL(mhip, hipDeviceGetStreamPriorityRange)
            .Times(AnyNumber())
            .WillRepeatedly(testing::Return(HipStreamPriorityRange{1, -1}));
        EXPECT_CALL(mhip, hipStreamDestroy).Times(AnyNumber());
        EXPECT_CALL(mcfg, deviceStreamPoolSize()).WillRepeatedly(testing::Return(pool_size));
    }

    hipStream_t make_handle()
    {
        return reinterpret_cast<hipStream_t>(next_handle++);
    }
};

TEST_F(BounceStreamPoolTest, LazilyCreatesNonBlockingStreamOnFirstUse)
{
    auto handle = reinterpret_cast<hipStream_t>(0x1234);
    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillOnce(testing::Return(handle));

    BounceStreamPool pool;
    EXPECT_EQ(handle, pool.getStream(0)->stream);
}

TEST_F(BounceStreamPoolTest, CreatesStreamsAtGreatestPriority)
{
    EXPECT_CALL(mhip, hipDeviceGetStreamPriorityRange)
        .WillOnce(testing::Return(HipStreamPriorityRange{3, -7}));
    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, -7))
        .WillOnce(testing::Return(make_handle()));

    BounceStreamPool pool;
    pool.getStream(0);
}

TEST_F(BounceStreamPoolTest, CreatesOneStreamPerRingSlotOverAFullRotation)
{
    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .Times(static_cast<int>(pool_size))
        .WillRepeatedly(testing::InvokeWithoutArgs([this] { return make_handle(); }));

    BounceStreamPool         pool;
    std::vector<hipStream_t> streams;
    std::vector<hipStream_t> expected;
    for (size_t i = 0; i < pool_size; ++i) {
        streams.push_back(pool.getStream(0)->stream);
        expected.push_back(reinterpret_cast<hipStream_t>(0x1000 + i));
    }

    EXPECT_EQ(expected, streams);
}

TEST_F(BounceStreamPoolTest, ReusesStreamsInOrderAfterFullRotation)
{
    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .Times(static_cast<int>(pool_size))
        .WillRepeatedly(testing::InvokeWithoutArgs([this] { return make_handle(); }));

    BounceStreamPool         pool;
    std::vector<hipStream_t> first_pass;
    std::vector<hipStream_t> second_pass;
    for (size_t i = 0; i < pool_size; ++i) {
        first_pass.push_back(pool.getStream(0)->stream);
    }
    for (size_t i = 0; i < pool_size; ++i) {
        second_pass.push_back(pool.getStream(0)->stream);
    }

    EXPECT_EQ(first_pass, second_pass);
}

TEST_F(BounceStreamPoolTest, MaintainsSeparateRingsPerDevice)
{
    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillRepeatedly(testing::InvokeWithoutArgs([this] { return make_handle(); }));

    BounceStreamPool pool;

    // Fill device 0's ring completely before touching device 1.
    std::vector<hipStream_t> dev0_streams;
    for (size_t i = 0; i < pool_size; ++i) {
        dev0_streams.push_back(pool.getStream(0)->stream);
    }

    // Now fill device 1's ring; it must create its own new streams, not share
    // device 0's.
    std::vector<hipStream_t> dev1_streams;
    for (size_t i = 0; i < pool_size; ++i) {
        dev1_streams.push_back(pool.getStream(1)->stream);
    }

    for (auto s0 : dev0_streams) {
        for (auto s1 : dev1_streams) {
            EXPECT_NE(s0, s1);
        }
    }

    // After wrapping, each device returns its own first stream, not the other
    // device's.
    EXPECT_EQ(dev0_streams[0], pool.getStream(0)->stream);
    EXPECT_EQ(dev1_streams[0], pool.getStream(1)->stream);
}

TEST_F(BounceStreamPoolTest, CreatesStreamOnRequestedDeviceThenRestoresCaller)
{
    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillOnce(testing::InvokeWithoutArgs([this] {
            EXPECT_EQ(5, current_device);
            return make_handle();
        }));

    BounceStreamPool pool;
    pool.getStream(5);
    EXPECT_EQ(0, current_device);
}

TEST_F(BounceStreamPoolTest, ClearDestroysOnlyCreatedStreamsThenResetsPool)
{
    std::vector<hipStream_t> created;
    std::vector<hipStream_t> destroyed;

    EXPECT_CALL(mhip, hipStreamCreateWithPriority(hipStreamNonBlocking, testing::_))
        .WillRepeatedly(testing::InvokeWithoutArgs([&] {
            auto stream = make_handle();
            created.push_back(stream);
            return stream;
        }));
    EXPECT_CALL(mhip, hipStreamDestroy).WillRepeatedly(testing::Invoke([&](hipStream_t stream) {
        destroyed.push_back(stream);
    }));

    BounceStreamPool pool;
    pool.getStream(0);
    pool.getStream(0);
    pool.getStream(0);
    ASSERT_EQ(3u, created.size());

    pool.clear();

    EXPECT_EQ(created, destroyed);

    created.clear();
    pool.getStream(0);
    EXPECT_EQ(1u, created.size());
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
