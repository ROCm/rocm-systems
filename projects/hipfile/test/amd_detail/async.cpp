/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "async.h"
#include "backend.h"
#include "backend/asyncop-fallback.h"
#include "backend/fallback.h"
#include "backend/fastpath.h"
#include "context.h"
#include "file.h"
#include "hipfile.h"
#include "hipfile-literals.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "hip.h"
#include "io.h"
#include "masyncmonitor.h"
#include "mbackend.h"
#include "mbuffer.h"
#include "mconfiguration.h"
#include "mfile.h"
#include "mhip.h"
#include "mstate.h"
#include "mstats.h"
#include "mstream.h"
#include "msys.h"
#include "state.h"
#include "util.h"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <syslog.h>
#include <system_error>
#include <sys/types.h>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>

using namespace std::chrono_literals;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

using namespace hipFile;
using std::shared_ptr;
using namespace testing;

static std::shared_ptr<void>
make_shared_void(std::size_t num_bytes)
{
    return std::static_pointer_cast<void>(std::make_shared<std::byte[]>(num_bytes));
}

struct HipFileAsyncOp : public Test {
    HipFileAsyncOp()
        : buffer{std::make_shared<StrictMock<MBuffer>>()}, file{std::make_shared<StrictMock<MFile>>()},
          stream{std::make_shared<StrictMock<MStream>>()}
    {
        EXPECT_CALL(*stream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*stream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*stream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*stream, pageAligned).Times(AnyNumber()).WillRepeatedly(Return(false));

        EXPECT_CALL(*buffer, getBuffer)
            .Times(AnyNumber())
            .WillRepeatedly(Return(reinterpret_cast<hipStream_t>(0xFEFEFEFE)));
    }
    StrictMock<MHip>    mhip;
    StrictMock<MSys>    msys;
    shared_ptr<MBuffer> buffer;
    shared_ptr<MFile>   file;
    shared_ptr<MStream> stream;
};

static auto
hipfileFlagsPowerSet()
{
    return Combine(Values(0, HIPFILE_STREAM_FIXED_BUF_OFFSET), Values(0, HIPFILE_STREAM_FIXED_FILE_OFFSET),
                   Values(0, HIPFILE_STREAM_FIXED_FILE_SIZE), Values(0, HIPFILE_STREAM_PAGE_ALIGNED_INPUTS));
}

struct HipFileAsyncOpStreamParams
    : public HipFileAsyncOp,
      public WithParamInterface<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>> {
    HipFileAsyncOpStreamParams() : HipFileAsyncOp{}
    {
        auto params            = GetParam();
        bool fixed_buf_offset  = std::get<0>(params) > 0;
        bool fixed_file_offset = std::get<1>(params) > 0;
        bool fixed_file_size   = std::get<2>(params) > 0;
        bool page_aligned      = std::get<3>(params) > 0;
        flags  = std::get<0>(params) | std::get<1>(params) | std::get<2>(params) | std::get<3>(params);
        stream = std::make_shared<StrictMock<MStream>>();
        EXPECT_CALL(*stream, getHipStream)
            .Times(AnyNumber())
            .WillRepeatedly(Return(reinterpret_cast<hipStream_t>(0xDEADBEEF)));
        EXPECT_CALL(*stream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(fixed_buf_offset));
        EXPECT_CALL(*stream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(fixed_file_offset));
        EXPECT_CALL(*stream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(fixed_file_size));
        EXPECT_CALL(*stream, pageAligned).Times(AnyNumber()).WillRepeatedly(Return(page_aligned));
    }
    unsigned flags;
};

TEST_P(HipFileAsyncOpStreamParams, asyncOp_construction_has_correct_variants)
{
    size_t  size              = 100;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op = std::make_shared<AsyncOp>(IoType::Read, file, buffer, stream, &size, &file_offset,
                                           &buffer_offset, &bytes_transferred);

    // Unfixed flags will be pointers
    if (flags & HIPFILE_STREAM_FIXED_BUF_OFFSET) {
        EXPECT_NO_THROW(std::get<const hoff_t>(op->buffer_offset));
    }
    else {
        EXPECT_NO_THROW(std::get<hoff_t *>(op->buffer_offset));
    }
    if (flags & HIPFILE_STREAM_FIXED_FILE_OFFSET) {
        EXPECT_NO_THROW(std::get<const hoff_t>(op->file_offset));
    }
    else {
        EXPECT_NO_THROW(std::get<hoff_t *>(op->file_offset));
    }
    if (flags & HIPFILE_STREAM_FIXED_FILE_SIZE) {
        EXPECT_NO_THROW(std::get<size_t>(op->size));
    }
    else {
        EXPECT_NO_THROW(std::get<size_t *>(op->size));
    }
}
INSTANTIATE_TEST_SUITE_P(StreamSuite, HipFileAsyncOpStreamParams, hipfileFlagsPowerSet());

TEST_F(HipFileAsyncOp, AsyncOpFallback_new_uses_pinned_host_memory)
{
    size_t  size              = 100;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op_data           = make_shared_void(sizeof(AsyncOpFallback));
    auto    bounce_buffer     = make_shared_void(size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data.get()));
    EXPECT_CALL(*stream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferDevPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferSize).WillOnce(Return(size));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data.get())));
    auto op = std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback{
        IoType::Read, file, buffer, stream, &size, &file_offset, &buffer_offset, &bytes_transferred});
}

TEST_F(HipFileAsyncOp, AsyncOpFallbackLimitsMaxIoSize)
{
    size_t  size              = 4_GiB;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op_data           = make_shared_void(sizeof(AsyncOpFallback));
    auto    bounce_buffer     = make_shared_void(1_KiB);
    EXPECT_CALL(mhip, hipHostMalloc(sizeof(AsyncOpFallback), _)).WillOnce(Return(op_data.get()));
    EXPECT_CALL(*stream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferDevPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferSize).WillOnce(Return(1_KiB));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data.get())));
    auto op = std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback{
        IoType::Read, file, buffer, stream, &size, &file_offset, &buffer_offset, &bytes_transferred});
    ASSERT_EQ(op->submitted_size, hipFile::getMaxRwCount());
}

TEST_F(HipFileAsyncOp, AsyncOpLimitsFixedIoSize)
{
    size_t  size              = 4_GiB;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op_data           = make_shared_void(sizeof(AsyncOpFallback));
    auto    bounce_buffer     = make_shared_void(1_KiB);
    EXPECT_CALL(mhip, hipHostMalloc(sizeof(AsyncOpFallback), _)).WillOnce(Return(op_data.get()));
    EXPECT_CALL(*stream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferDevPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferSize).WillOnce(Return(1_KiB));
    EXPECT_CALL(*stream, fixedIOSize).WillOnce(Return(true));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data.get())));
    auto op = std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback{
        IoType::Read, file, buffer, stream, &size, &file_offset, &buffer_offset, &bytes_transferred});
    ASSERT_EQ(op->submitted_size, hipFile::getMaxRwCount());
    ASSERT_EQ(std::get<size_t>(op->size), hipFile::getMaxRwCount());
}

TEST_F(HipFileAsyncOp, AsyncOpFallback_new_failure_throws_bad_alloc)
{
    size_t  size              = 100;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op_data           = make_shared_void(sizeof(AsyncOpFallback));
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Throw(Hip::RuntimeError(hipErrorOutOfMemory)));
    EXPECT_THROW(std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback{IoType::Read, file, buffer, stream,
                                                                      &size, &file_offset, &buffer_offset,
                                                                      &bytes_transferred}),
                 std::bad_alloc);
}

TEST_F(HipFileAsyncOp, AsyncOpFallback_delete_failure_calls_syslog)
{
    size_t  size              = 100;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op_data           = make_shared_void(sizeof(AsyncOpFallback));
    auto    bounce_buffer     = make_shared_void(size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data.get()));
    EXPECT_CALL(*stream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferDevPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*stream, asyncBufferSize).WillOnce(Return(size));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data.get())))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidValue)));
    EXPECT_CALL(msys, syslog);
    auto op = std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback{
        IoType::Read, file, buffer, stream, &size, &file_offset, &buffer_offset, &bytes_transferred});
}

struct HipFileAsyncOpFallbackMethods : public HipFileAsyncOp {
    HipFileAsyncOpFallbackMethods() : bounce_buffer{make_shared_void(size)}
    {
        //  make_shared uses placement new, which will not use hipHostMalloc/hipHostFree for
        //  AsyncOpFallback. The bounce buffer is now owned by Stream.
        EXPECT_CALL(*stream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
        EXPECT_CALL(*stream, asyncBufferDevPtr).WillOnce(Return(bounce_buffer_dev_ptr));
        EXPECT_CALL(*stream, asyncBufferSize).WillOnce(Return(size));
        op = std::make_shared<AsyncOpFallback>(IoType::Read, file, buffer, stream, &size, &file_offset,
                                               &buffer_offset, &bytes_transferred);
    }
    ~HipFileAsyncOpFallbackMethods() override              = default;
    void                            *bounce_buffer_dev_ptr = reinterpret_cast<void *>(0xDECDECDE);
    size_t                           size                  = 100;
    hoff_t                           file_offset           = 0;
    hoff_t                           buffer_offset         = 0;
    ssize_t                          bytes_transferred     = 0;
    std::shared_ptr<void>            bounce_buffer;
    std::shared_ptr<AsyncOpFallback> op;
};

TEST_F(HipFileAsyncOpFallbackMethods, bounceBufferHostPtr_returns_pointer)
{
    ASSERT_EQ(op->bounce_buffer_host_ptr, bounce_buffer.get());
}

TEST_F(HipFileAsyncOpFallbackMethods, devPtr_calls_hipHostGetDevicePointer)
{
    void *addr = reinterpret_cast<void *>(0xABACADBA);
    EXPECT_CALL(mhip, hipHostGetDevicePointer).WillOnce(Return(addr));
    ASSERT_EQ(op->devPtr(), addr);
}

struct HipFileAsyncMonitor : HipFileAsyncOp {
    AsyncMonitor monitor;
};

TEST_F(HipFileAsyncMonitor, addOp_and_completeOp_with_valid_params_works)
{
    size_t  size              = 100;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op = std::make_shared<AsyncOp>(IoType::Read, file, buffer, stream, &size, &file_offset,
                                           &buffer_offset, &bytes_transferred);

    monitor.addOp(op);
    EXPECT_NO_THROW(monitor.completeOp(op.get()));
}

TEST_F(HipFileAsyncMonitor, completeOp_with_invalid_op_throws)
{
    EXPECT_THROW(monitor.completeOp(reinterpret_cast<AsyncOp *>(0xDEADBEEF)), std::invalid_argument);
}

TEST_F(HipFileAsyncMonitor, addOp_without_completeOp_prints_error_on_AsyncMonitor_destruction)
{
    size_t  size              = 100;
    hoff_t  file_offset       = 0;
    hoff_t  buffer_offset     = 0;
    ssize_t bytes_transferred = 0;
    auto    op = std::make_unique<AsyncOp>(IoType::Read, file, buffer, stream, &size, &file_offset,
                                           &buffer_offset, &bytes_transferred);
    monitor.addOp(std::move(op));
    EXPECT_CALL(msys, syslog);
}

HIPFILE_WARN_NO_EXIT_DTOR_OFF
struct AsyncIoFunction {
    hipFileError_t (*function)(hipFileHandle_t, void *, size_t *, hoff_t *, hoff_t *, ssize_t *, hipStream_t);
    std::string name;
};
static std::array<AsyncIoFunction, 2> asyncIOFns{
    {{hipFileReadAsync, "hipFileReadAsync"}, {hipFileWriteAsync, "hipFileWriteAsync"}}};
HIPFILE_WARN_NO_EXIT_DTOR_ON

struct HipFileReadWriteAsync : public HipFileOpened, public ::testing::WithParamInterface<AsyncIoFunction> {
    void SetUp() override
    {
        nonnull_void   = reinterpret_cast<void *>(1);
        nonnull_size   = reinterpret_cast<size_t *>(1);
        nonnull_offset = reinterpret_cast<hoff_t *>(1);
        nonnull_ssize  = reinterpret_cast<ssize_t *>(1);
        nonnull_stream = reinterpret_cast<hipStream_t>(0x1000);
        io_op          = GetParam().function;
        name           = GetParam().name;
    }
    StrictMock<MHip> mhip;
    StrictMock<MSys> msys;
    void            *nonnull_void;
    size_t          *nonnull_size;
    ssize_t         *nonnull_ssize;
    hoff_t          *nonnull_offset;
    hipStream_t      nonnull_stream;
    hipFileError_t (*io_op)(hipFileHandle_t, void *, size_t *, hoff_t *, hoff_t *, ssize_t *, hipStream_t);
    std::string name;
};

TEST_P(HipFileReadWriteAsync, nullSizeReturnsError)
{
    ASSERT_EQ(io_op(nonnull_void, nonnull_void, nullptr, nonnull_offset, nonnull_offset, nonnull_ssize,
                    nonnull_stream),
              HipFileOpError(hipFileInvalidValue));
}

TEST_P(HipFileReadWriteAsync, nullFileOffsetReturnsError)
{
    ASSERT_EQ(io_op(nonnull_void, nonnull_void, nonnull_size, nullptr, nonnull_offset, nonnull_ssize,
                    nonnull_stream),
              HipFileOpError(hipFileInvalidValue));
}

TEST_P(HipFileReadWriteAsync, nullBufferOffsetReturnsError)
{
    ASSERT_EQ(io_op(nonnull_void, nonnull_void, nonnull_size, nonnull_offset, nullptr, nonnull_ssize,
                    nonnull_stream),
              HipFileOpError(hipFileInvalidValue));
}

TEST_P(HipFileReadWriteAsync, nullBytesTransferredReturnsError)
{
    ASSERT_EQ(io_op(nonnull_void, nonnull_void, nonnull_size, nonnull_offset, nonnull_offset, nullptr,
                    nonnull_stream),
              HipFileOpError(hipFileInvalidValue));
}

TEST_P(HipFileReadWriteAsync, unregisteredFileReturnsError)
{
    size_t  size          = 1;
    hoff_t  file_offset   = 0;
    hoff_t  buffer_offset = 0;
    ssize_t bytes_written = 0;

    ASSERT_EQ(io_op(nonnull_void, nonnull_void, &size, &file_offset, &buffer_offset, &bytes_written,
                    nonnull_stream),
              HipFileOpError(hipFileHandleNotRegistered));
}

TEST_P(HipFileReadWriteAsync, badAllocReturnsHipErrorOutOfMemory)
{
    MDriverState driver;
    EXPECT_CALL(driver, getRefCount).WillOnce(Throw(std::bad_alloc()));
    ASSERT_EQ(io_op(nonnull_void, nonnull_void, nonnull_size, nonnull_offset, nonnull_offset, nullptr,
                    nonnull_stream),
              HipFileHipError(hipErrorOutOfMemory));
}

INSTANTIATE_TEST_SUITE_P(HipFileAsyncSuite, HipFileReadWriteAsync, ::testing::ValuesIn(asyncIOFns),
                         [](const testing::TestParamInfo<HipFileReadWriteAsync::ParamType> &param_info) {
                             return param_info.param.name;
                         });

// Async IO on a default stream runs synchronously and never builds a stream object.
struct HipFileAsyncDefaultStream : public ::testing::TestWithParam<hipStream_t> {
    HipFileAsyncDefaultStream()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mbackend{std::make_shared<StrictMock<MBackend>>()}
    {
        EXPECT_CALL(mds, getRefCount).Times(AnyNumber()).WillRepeatedly(Return(1));
        EXPECT_CALL(mds, getBackends)
            .Times(AnyNumber())
            .WillRepeatedly(Return(std::vector<std::shared_ptr<Backend>>{mbackend}));
        EXPECT_CALL(mds, getFileBufferAndStream).Times(0);
        EXPECT_CALL(*mbuffer, getType).Times(AnyNumber()).WillRepeatedly(Return(hipMemoryTypeDevice));
        EXPECT_CALL(*mbuffer, getLength).Times(AnyNumber()).WillRepeatedly(Return(4096));
        EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    }
    void expectLookup()
    {
        EXPECT_CALL(mds, getFileAndBuffer(fh, buf)).WillOnce(Return(file_buffer_pair{mfile, mbuffer}));
    }
    // hipStreamLegacy isn't a stream object, so its device must come from the current device.
    void expectStreamDevice(int device)
    {
        if (GetParam() == hipStreamLegacy) {
            EXPECT_CALL(mhip, hipGetDevice).WillOnce(Return(device));
        }
        else {
            EXPECT_CALL(mhip, hipStreamGetDevice(GetParam())).WillOnce(Return(device));
        }
    }
    hipFileError_t read()
    {
        return hipFileReadAsync(fh, buf, &size, &file_offset, &buffer_offset, &bytes, GetParam());
    }

    StrictMock<MHip>                      mhip;
    StrictMock<MDriverState>              mds;
    std::shared_ptr<StrictMock<MFile>>    mfile;
    std::shared_ptr<StrictMock<MBuffer>>  mbuffer;
    std::shared_ptr<StrictMock<MBackend>> mbackend;
    hipFileHandle_t                       fh{reinterpret_cast<hipFileHandle_t>(0xBADF00D)};
    void                                 *buf{reinterpret_cast<void *>(0xDEADBEEF)};
    size_t                                size{512};
    hoff_t                                file_offset{0};
    hoff_t                                buffer_offset{0};
    ssize_t                               bytes{-1};
};

TEST_P(HipFileAsyncDefaultStream, runsTransferBeforeReturning)
{
    expectLookup();
    expectStreamDevice(0);
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipStreamSynchronize(GetParam()));
        EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
        EXPECT_CALL(*mbackend, io(IoType::Read, Eq(mfile), Eq(mbuffer), 512, 0, 0)).WillOnce(Return(512));
    }
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
    ASSERT_EQ(bytes, 512);
}

TEST_P(HipFileAsyncDefaultStream, failedTransferIsReportedInBytesTransferred)
{
    expectLookup();
    expectStreamDevice(0);
    EXPECT_CALL(mhip, hipStreamSynchronize(GetParam()));
    EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
    EXPECT_CALL(*mbackend, io).WillOnce(Throw(std::runtime_error("IO failed")));
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
    ASSERT_EQ(bytes, -hipFileInternalError);
}

TEST_P(HipFileAsyncDefaultStream, parametersAreReadAfterTheStreamIsSynchronized)
{
    expectLookup();
    expectStreamDevice(0);
    // Stands in for work queued on the stream earlier that sets the transfer's parameters.
    EXPECT_CALL(mhip, hipStreamSynchronize(GetParam())).WillOnce([this](hipStream_t) {
        size          = 256;
        file_offset   = 1024;
        buffer_offset = 2048;
    });
    EXPECT_CALL(*mbackend, score(_, _, 256, 1024, 2048)).WillOnce(Return(1));
    EXPECT_CALL(*mbackend, io(IoType::Read, Eq(mfile), Eq(mbuffer), 256, 1024, 2048)).WillOnce(Return(256));
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
    ASSERT_EQ(bytes, 256);
}

// The submitted size is an upper bound on every path: it can be lowered before the transfer runs, but
// not raised, even when the buffer has room.
TEST_P(HipFileAsyncDefaultStream, sizeRaisedByEarlierWorkFailsTheTransfer)
{
    expectLookup();
    expectStreamDevice(0);
    EXPECT_CALL(mhip, hipStreamSynchronize(GetParam())).WillOnce([this](hipStream_t) { size = 1024; });
    // No IO: mbackend is a strict mock.
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
    ASSERT_EQ(bytes, -hipFileInvalidValue);
}

TEST_P(HipFileAsyncDefaultStream, parametersMadeInvalidByEarlierWorkFailTheTransfer)
{
    expectLookup();
    expectStreamDevice(0);
    EXPECT_CALL(mhip, hipStreamSynchronize(GetParam())).WillOnce([this](hipStream_t) {
        buffer_offset = 4096;
    });
    // No IO: mbackend is a strict mock.
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
    ASSERT_EQ(bytes, -hipFileInvalidValue);
}

TEST_P(HipFileAsyncDefaultStream, invalidRegionReturnsErrorWithoutRunning)
{
    expectLookup();
    buffer_offset = 4096;
    ASSERT_EQ(read(), HipFileOpError(hipFileInvalidValue));
    ASSERT_EQ(bytes, -1);
}

TEST_P(HipFileAsyncDefaultStream, bufferOnAnotherDeviceReturnsError)
{
    expectLookup();
    expectStreamDevice(1);
    ASSERT_EQ(read(), HipFileOpError(hipFileInvalidValue));
    ASSERT_EQ(bytes, -1);
}

TEST_P(HipFileAsyncDefaultStream, hostBufferReturnsAsyncNotSupported)
{
    expectLookup();
    EXPECT_CALL(*mbuffer, getType).WillRepeatedly(Return(hipMemoryTypeHost));
    ASSERT_EQ(read(), HipFileOpError(hipFileAsyncNotSupported));
    ASSERT_EQ(bytes, -1);
}

INSTANTIATE_TEST_SUITE_P(HipFileAsyncDefaultStreamSuite, HipFileAsyncDefaultStream,
                         Values(static_cast<hipStream_t>(nullptr), hipStreamPerThread, hipStreamLegacy));

TEST(HipFileAsyncHostBuffer, hostBufferOnOrdinaryStreamReturnsAsyncNotSupported)
{
    StrictMock<MDriverState> mds;
    auto                     mfile   = std::make_shared<StrictMock<MFile>>();
    auto                     mbuffer = std::make_shared<StrictMock<MBuffer>>();
    auto                     mstream = std::make_shared<StrictMock<MStream>>();
    hipFileHandle_t          fh{reinterpret_cast<hipFileHandle_t>(0xBADF00D)};
    void                    *buf{reinterpret_cast<void *>(0xDEADBEEF)};
    hipStream_t              hip_stream{reinterpret_cast<hipStream_t>(0x1000)};
    size_t                   size{512};
    hoff_t                   offset{0};
    ssize_t                  bytes{-1};

    EXPECT_CALL(mds, getRefCount).Times(AnyNumber()).WillRepeatedly(Return(1));
    EXPECT_CALL(mds, getBackends).Times(AnyNumber());
    EXPECT_CALL(mds, getFileBufferAndStream(fh, buf, hip_stream))
        .WillOnce(Return(file_buffer_stream_tuple{mfile, mbuffer, mstream}));
    EXPECT_CALL(*mbuffer, getType).WillOnce(Return(hipMemoryTypeHost));
    ASSERT_EQ(hipFileWriteAsync(fh, buf, &size, &offset, &offset, &bytes, hip_stream),
              HipFileOpError(hipFileAsyncNotSupported));
    ASSERT_EQ(bytes, -1);
}

// What hipFileReadAsync() and hipFileWriteAsync() set up around queuing a transfer on an ordinary stream.
struct HipFileAsyncSubmit : public ::testing::Test {
    HipFileAsyncSubmit()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mstream{std::make_shared<StrictMock<MStream>>()}, mbackend{std::make_shared<StrictMock<MBackend>>()}
    {
        EXPECT_CALL(mds, getRefCount).Times(AnyNumber()).WillRepeatedly(Return(1));
        EXPECT_CALL(mds, getBackends).WillOnce(Return(std::vector<std::shared_ptr<Backend>>{mbackend}));
        EXPECT_CALL(mds, getFileBufferAndStream(fh, buf, hip_stream))
            .WillOnce(Return(file_buffer_stream_tuple{mfile, mbuffer, mstream}));
        EXPECT_CALL(*mbuffer, getType).WillOnce(Return(hipMemoryTypeDevice));
        EXPECT_CALL(*mbuffer, getLength).Times(AnyNumber()).WillRepeatedly(Return(4096));
        EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
        EXPECT_CALL(*mstream, getLock).WillOnce([this] {
            return std::unique_lock<std::mutex>{stream_mutex};
        });
    }
    void expectDevices(int stream_device, int current_device)
    {
        EXPECT_CALL(*mstream, getHipDevice).WillRepeatedly(Return(stream_device));
        EXPECT_CALL(mhip, hipGetDevice).WillRepeatedly(Return(current_device));
    }
    hipFileError_t read()
    {
        return hipFileReadAsync(fh, buf, &size, &offset, &offset, &bytes, hip_stream);
    }

    StrictMock<MHip>                      mhip;
    StrictMock<MDriverState>              mds;
    std::shared_ptr<StrictMock<MFile>>    mfile;
    std::shared_ptr<StrictMock<MBuffer>>  mbuffer;
    std::shared_ptr<StrictMock<MStream>>  mstream;
    std::shared_ptr<StrictMock<MBackend>> mbackend;
    hipFileHandle_t                       fh{reinterpret_cast<hipFileHandle_t>(0xBADF00D)};
    void                                 *buf{reinterpret_cast<void *>(0xDEADBEEF)};
    hipStream_t                           hip_stream{reinterpret_cast<hipStream_t>(0x1000)};
    size_t                                size{512};
    hoff_t                                offset{0};
    ssize_t                               bytes{-1};
    std::mutex                            stream_mutex;
};

// The stream's lock is held while a transfer is queued, so its stages can't interleave with another's.
TEST_F(HipFileAsyncSubmit, streamLockIsHeldWhileTheTransferIsQueued)
{
    expectDevices(0, 0);
    EXPECT_CALL(*mbackend, async_io).WillOnce([this](auto...) {
        // try_lock() from another thread fails only while the lock is held.
        bool        locked{false};
        std::thread prober{[&] {
            locked = !stream_mutex.try_lock();
            if (!locked) {
                stream_mutex.unlock();
            }
        }};
        prober.join();
        EXPECT_TRUE(locked);
    });
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
}

// HIP launches kernels only on the current device, so the stream's device is current while the transfer
// is queued, and the caller's device is put back afterward.
TEST_F(HipFileAsyncSubmit, streamsDeviceIsCurrentWhileTheTransferIsQueued)
{
    expectDevices(1, 0);
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipSetDevice(1));
        EXPECT_CALL(*mbackend, async_io);
        EXPECT_CALL(mhip, hipSetDevice(0));
    }
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
}

TEST_F(HipFileAsyncSubmit, callersDeviceIsRestoredWhenQueuingFails)
{
    expectDevices(1, 0);
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipSetDevice(1));
        EXPECT_CALL(*mbackend, async_io).WillOnce(Throw(std::invalid_argument("bad region")));
        EXPECT_CALL(mhip, hipSetDevice(0));
    }
    ASSERT_EQ(read(), HipFileOpError(hipFileInvalidValue));
}

TEST_F(HipFileAsyncSubmit, deviceIsNotSwitchedWhenTheStreamsDeviceIsCurrent)
{
    expectDevices(0, 0);
    EXPECT_CALL(mhip, hipSetDevice).Times(0);
    EXPECT_CALL(*mbackend, async_io);
    ASSERT_EQ(read(), HIPFILE_SUCCESS);
}

struct FallbackAsyncIO : public HipFileOpened, public ::testing::WithParamInterface<IoType> {
    FallbackAsyncIO()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mstream{std::make_shared<StrictMock<MStream>>()}, io_type{IoType::Read}, size{1024 * 1024},
          file_offset{0}, buffer_offset{0}, bytes_written{0}
    {
    }
    void SetUp() override
    {
        io_type = GetParam();
    }
    StrictMock<MHip>                     mhip;
    StrictMock<MSys>                     msys;
    std::shared_ptr<StrictMock<MFile>>   mfile;
    std::shared_ptr<StrictMock<MBuffer>> mbuffer;
    std::shared_ptr<StrictMock<MStream>> mstream;
    IoType                               io_type;
    size_t                               size;
    hoff_t                               file_offset;
    hoff_t                               buffer_offset;
    ssize_t                              bytes_written;
};

TEST_P(FallbackAsyncIO, bufferOffsetNegativeReturnsError)
{
    buffer_offset = -1;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 std::invalid_argument);
}

TEST_P(FallbackAsyncIO, bufferOffsetTooLargeReturnsError)
{
    buffer_offset = 1024 * 1024;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(buffer_offset));
    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 std::invalid_argument);
}

TEST_P(FallbackAsyncIO, sizeTooLargeReturnsError)
{
    size = 1024 * 1024 + 1;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 std::invalid_argument);
}

TEST_P(FallbackAsyncIO, paramsValidUsesLimitedSize)
{
    size = 4_GiB;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(2_GiB));
    // Use GPU mismatch to exit function early. These functions are only called because the size was limited
    // and now does not exceed the buffer size.
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(1));
    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 std::invalid_argument);
}

TEST_P(FallbackAsyncIO, fileOffsetNegativeReturnsError)
{
    file_offset = -1;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 std::invalid_argument);
}

TEST_P(FallbackAsyncIO, mismatchingGpuIdsThrows)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(1));
    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 std::invalid_argument);
}

TEST_P(FallbackAsyncIO, attemptToQueueCleanupOnStreamSubmissionFailure)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(*mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(false));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(false));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(false));

    auto op_data = malloc(sizeof(AsyncOpFallback));
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    auto bounce_buffer = make_shared_void(size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(reinterpret_cast<void *>(0xDEBBBBBB)));
    // asyncBufferSize is called once by async_io to compute chunk_count, and once in the constructor
    EXPECT_CALL(*mstream, asyncBufferSize).Times(2).WillRepeatedly(Return(size));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    EXPECT_CALL(mhip, hipLaunchHostFunc).WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 Hip::RuntimeError);
    // Call to allow destruction of the op; bounce buffer is owned by mstream, free it here
    async_io_cleanup(op_data);
    // Sleep to allow cleanup thread to destruct op
    std::this_thread::sleep_for(500ms);
}

TEST_P(FallbackAsyncIO, multipleChunksAreQueued)
{
    size               = 1_MiB;
    size_t chunk_size  = 256_KiB;
    int    chunk_count = 4;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(*mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    // All params fixed so no bind_params host function is enqueued.
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));

    auto op_data = malloc(sizeof(AsyncOpFallback));
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    auto bounce_buffer = make_shared_void(chunk_size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(reinterpret_cast<void *>(0xDEBBBBBB)));
    // asyncBufferSize is called once by async_io to compute chunk_count, and once in the constructor
    EXPECT_CALL(*mstream, asyncBufferSize).Times(2).WillRepeatedly(Return(chunk_size));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    // The bounce buffer is asked for with the transfer's size, so that an unregistered stream pins no more
    // than the transfer needs.
    EXPECT_CALL(*mstream, ensureAsyncBuffer(size));
    // Each chunk enqueues a cpu copy, a memcpy kernel, and an advance; cleanup runs once at the end.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cpu_copy), _)).Times(chunk_count);
    // The mock stream has no signal slot, so a blocking host function holds the stream for each chunk.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _)).Times(chunk_count);
    EXPECT_CALL(mhip, hipLaunchKernel).Times(chunk_count);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_advance), _)).Times(chunk_count);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_written,
                        mstream);
    // The last of these stages is the one that flushes a write.
    ASSERT_EQ(static_cast<AsyncOpFallback *>(op_data)->chunks_left, static_cast<size_t>(chunk_count));
    // The enqueued host functions are mocked and never run; free the op manually.
    // Bounce buffer is owned by mstream, free it here.
    async_io_cleanup(op_data);
    // Sleep to allow cleanup thread to destruct op
    std::this_thread::sleep_for(500ms);
}

TEST_P(FallbackAsyncIO, failoverEnqueuesGateAndPreservesOutput)
{
    auto failover      = std::make_shared<AsyncFailoverState>();
    size               = 1_MiB;
    size_t chunk_size  = 256_KiB;
    int    chunk_count = 4;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(*mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));

    auto op_data = malloc(sizeof(AsyncOpFallback));
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    auto bounce_buffer = make_shared_void(chunk_size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(reinterpret_cast<void *>(0xDEBBBBBB)));
    EXPECT_CALL(*mstream, asyncBufferSize).Times(2).WillRepeatedly(Return(chunk_size));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    // The gate is enqueued first, ahead of the per-chunk work and cleanup.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_failover_gate), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cpu_copy), _)).Times(chunk_count);
    // The mock stream has no signal slot, so a blocking host function holds the stream for each chunk.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _)).Times(chunk_count);
    EXPECT_CALL(mhip, hipLaunchKernel).Times(chunk_count);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_advance), _)).Times(chunk_count);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    // The primary owns the output in the failover path; the fallback must not reset it.
    bytes_written = 4242;
    Fallback().enqueueAsyncIo(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_written,
                              mstream, failover);
    ASSERT_EQ(bytes_written, 4242);
    async_io_cleanup(op_data);
    std::this_thread::sleep_for(500ms);
}

TEST_P(FallbackAsyncIO, failoverPartialEnqueueRethrows)
{
    auto failover = std::make_shared<AsyncFailoverState>();
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(*mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));

    auto op_data = malloc(sizeof(AsyncOpFallback));
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    auto bounce_buffer = make_shared_void(size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(reinterpret_cast<void *>(0xDEBBBBBB)));
    EXPECT_CALL(*mstream, asyncBufferSize).Times(2).WillRepeatedly(Return(size));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    // Fail the gate (the first host function) to simulate a partially submitted fallback; cleanup is
    // still enqueued from the catch, but the sequence must not be marked committed.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_failover_gate), _))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    EXPECT_THROW(Fallback().enqueueAsyncIo(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                           &bytes_written, mstream, failover),
                 Hip::RuntimeError);
    async_io_cleanup(op_data);
    std::this_thread::sleep_for(500ms);
}

// What a zero-byte request needs from the mocks: an op, but no bounce buffer and no file IO stages.
static void *
expectZeroByteOp(StrictMock<MHip> &mhip, StrictMock<MBuffer> &mbuffer, StrictMock<MStream> &mstream)
{
    auto op_data = malloc(sizeof(AsyncOpFallback));
    EXPECT_CALL(mbuffer, getLength).WillOnce(Return(1024 * 1024));
    EXPECT_CALL(mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(mstream, getHipStream).Times(AnyNumber());
    EXPECT_CALL(mstream, ensureAsyncBuffer).Times(0);
    EXPECT_CALL(mstream, ensureSignalSlot).Times(0);
    EXPECT_CALL(mstream, asyncBufferHostPtr).WillOnce(Return(nullptr));
    EXPECT_CALL(mstream, asyncBufferDevPtr).WillOnce(Return(nullptr));
    EXPECT_CALL(mstream, asyncBufferSize).WillOnce(Return(0));
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(mhip, hipLaunchKernel).Times(0);
    return op_data;
}

// A zero-byte request is still queued, so that its result is published at its place in the stream, after
// whatever earlier work on the stream wrote to the same result.
TEST_P(FallbackAsyncIO, zeroByteResultIsPublishedInStreamOrder)
{
    size = 0;
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    auto op_data = expectZeroByteOp(mhip, *mbuffer, *mstream);
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    // The cleanup stage is the whole chain.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_written,
                        mstream);

    // An earlier transfer on the stream that shares the result finishes and writes its own count.
    bytes_written = 4096;
    // Then this request's cleanup stage runs.
    async_io_cleanup(op_data);
    ASSERT_EQ(bytes_written, 0);
    std::this_thread::sleep_for(500ms);
}

// With a size that isn't fixed at submission, a request that was zero bytes then can't grow later.
TEST_P(FallbackAsyncIO, zeroByteRequestRejectsALargerSizeSetLater)
{
    size = 0;
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(false));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    auto op_data = expectZeroByteOp(mhip, *mbuffer, *mstream);
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_bind_params), _));
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    }

    Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_written,
                        mstream);

    size = 4096;
    async_io_bind_params(op_data);
    async_io_cleanup(op_data);
    ASSERT_EQ(bytes_written, -hipFileInvalidValue);
    std::this_thread::sleep_for(500ms);
}

TEST_P(FallbackAsyncIO, chunkFileIoHoldsStreamOnWaitValue)
{
    uint64_t slot{0};
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(*mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, signalSlot).Times(AnyNumber()).WillRepeatedly(Return(&slot));

    auto op_data = malloc(sizeof(AsyncOpFallback));
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    auto bounce_buffer = make_shared_void(size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(reinterpret_cast<void *>(0xDEBBBBBB)));
    EXPECT_CALL(*mstream, asyncBufferSize).Times(2).WillRepeatedly(Return(size));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    {
        // The wait value directly follows the host function that starts the file IO, so the stream
        // can't reach the next stage until the pool has finished it.
        ::testing::InSequence seq;
        if (io_type == IoType::Write) {
            EXPECT_CALL(mhip, hipLaunchKernel);
        }
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cpu_copy), _));
        EXPECT_CALL(*mstream, nextSignalTarget).WillOnce(Return(5));
        EXPECT_CALL(mhip, hipStreamWaitValue64(_, &slot, 5, hipStreamWaitValueGte, UINT64_MAX));
        if (io_type == IoType::Read) {
            EXPECT_CALL(mhip, hipLaunchKernel);
        }
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_advance), _));
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    }

    Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_written,
                        mstream);
    async_io_cleanup(op_data);
    std::this_thread::sleep_for(500ms);
}

TEST_P(FallbackAsyncIO, partialEnqueueAbandonsOp)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
    EXPECT_CALL(*mbuffer, getBuffer).WillOnce(Return(reinterpret_cast<hipStream_t>(0xBADBADBB)));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
    EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));

    auto op_data = malloc(sizeof(AsyncOpFallback));
    // NOLINTNEXTLINE(clang-analyzer-unix.Malloc): freed via mocked hipHostFree on cleanup
    ASSERT_NE(op_data, nullptr);
    auto bounce_buffer = make_shared_void(size);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data));
    EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
    EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(reinterpret_cast<void *>(0xDEBBBBBB)));
    EXPECT_CALL(*mstream, asyncBufferSize).Times(2).WillRepeatedly(Return(size));
    EXPECT_CALL(mhip, hipHostGetDevicePointer(Eq(op_data), _))
        .WillOnce(Return(reinterpret_cast<void *>(0xDE000000)));
    EXPECT_CALL(mhip, hipHostFree(Eq(op_data))).WillOnce([](void *ptr) { free(ptr); });
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillOnce(Return(1024));
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    // The file IO host function is queued, then a later stage fails.
    EXPECT_CALL(mhip, hipLaunchKernel).Times(AnyNumber());
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cpu_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_advance), _))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    EXPECT_THROW(Fallback().async_io(io_type, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_written, mstream),
                 Hip::RuntimeError);

    // The stages that were queued still run, but they do no IO and don't write to the caller's memory.
    // msys and mfile are strict mocks, so any file IO here fails the test.
    bytes_written = 4242;
    async_io_cpu_copy(op_data);
    async_io_join(op_data);
    async_io_cleanup(op_data);
    ASSERT_EQ(bytes_written, 4242);
    std::this_thread::sleep_for(500ms);
}

INSTANTIATE_TEST_SUITE_P(FallbackAsyncIOSuite, FallbackAsyncIO,
                         ::testing::Values(IoType::Read, IoType::Write));

struct AsyncIoOp : public ::testing::Test {

    AsyncIoOp()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mstream{std::make_shared<StrictMock<MStream>>()}
    {
    }
    void SetUp() override
    {
        op_data       = make_shared_void(sizeof(AsyncOpFallback));
        bounce_buffer = make_shared_void(size);
        EXPECT_CALL(mhip, hipHostMalloc).WillOnce(Return(op_data.get()));
        EXPECT_CALL(*mstream, asyncBufferHostPtr).WillOnce(Return(bounce_buffer.get()));
        EXPECT_CALL(*mstream, asyncBufferDevPtr).WillOnce(Return(bounce_buffer.get()));
        EXPECT_CALL(*mstream, asyncBufferSize).WillOnce(Return(size));
        EXPECT_CALL(mhip, hipHostFree(Eq(op_data.get())));
        EXPECT_CALL(*mstream, fixedBufferOffset)
            .Times(AnyNumber())
            .WillRepeatedly(Return(fixed_buffer_offset));
        EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(fixed_file_offset));
        EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(fixed_io_size));
        EXPECT_CALL(*mstream, pageAligned).Times(AnyNumber()).WillRepeatedly(Return(true));
        EXPECT_CALL(*mbuffer, getBuffer).Times(AnyNumber());
        // What the stats record of a transfer reads.
        EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
        EXPECT_CALL(*mfile, dioOffsetAlign).Times(AnyNumber());
        EXPECT_CALL(*mfile, dioMemAlign).Times(AnyNumber());
        op = std::shared_ptr<AsyncOpFallback>(new AsyncOpFallback(
            io_type, mfile, mbuffer, mstream, &size, &file_offset, &buffer_offset, &bytes_transferred));
    }
    StrictMock<MHip>                      mhip;
    StrictMock<MSys>                      msys;
    ::testing::NiceMock<MStatsCollection> mstats;
    StrictMock<MAsyncMonitor>             masync_monitor;
    std::shared_ptr<StrictMock<MFile>>    mfile;
    std::shared_ptr<StrictMock<MBuffer>>  mbuffer;
    std::shared_ptr<StrictMock<MStream>>  mstream;
    IoType                                io_type             = IoType::Read;
    size_t                                size                = 1_MiB;
    hoff_t                                file_offset         = 0;
    hoff_t                                buffer_offset       = 0;
    ssize_t                               bytes_transferred   = 0;
    bool                                  fixed_buffer_offset = false;
    bool                                  fixed_file_offset   = false;
    bool                                  fixed_io_size       = false;
    std::shared_ptr<void>                 op_data;
    std::shared_ptr<void>                 bounce_buffer;
    std::shared_ptr<AsyncOpFallback>      op;
};

TEST_F(AsyncIoOp, bindIncreasingSizeReturnsError)
{
    size += 1;
    async_io_bind_params(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInvalidValue);
}

TEST_F(AsyncIoOp, bindInvalidRegionReturnsError)
{
    buffer_offset = 1;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    async_io_bind_params(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInvalidValue);
}

TEST_F(AsyncIoOp, bindAllParamsAreFixedAfter)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    async_io_bind_params(op.get());
    auto current_buffer_offset = std::get<const hoff_t>(op->buffer_offset);
    (void)current_buffer_offset;
    auto current_file_offset = std::get<const hoff_t>(op->file_offset);
    (void)current_file_offset;
    auto current_io_size = std::get<size_t>(op->size);
    (void)current_io_size;
}

TEST_F(AsyncIoOp, failoverGateArmsWhenNeeded)
{
    op->failover                   = std::make_shared<AsyncFailoverState>();
    op->failover->fallback_needed  = true;
    op->bytes_transferred_internal = -1;
    op->write_result               = false;
    async_failover_gate(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, 0);
    ASSERT_TRUE(op->write_result);
}

TEST_F(AsyncIoOp, failoverGateSkipsWhenFallbackNotNeeded)
{
    op->failover                   = std::make_shared<AsyncFailoverState>();
    op->failover->fallback_needed  = false;
    op->bytes_transferred_internal = -1;
    op->write_result               = false;
    async_failover_gate(op.get());
    ASSERT_LT(op->bytes_transferred_internal, 0);
    ASSERT_FALSE(op->write_result);
}

// The HIP runtime calls the file IO stage, so nothing may escape from it, and it must still release the
// stream. Here the size was never bound, which makes both the stats record and the IO throw.
TEST_F(AsyncIoOp, cpuCopyContainsFailuresAndFailsTheTransfer)
{
    ASSERT_TRUE(std::holds_alternative<size_t *>(op->size));
    EXPECT_NO_THROW(async_io_cpu_copy(op.get()));
    ASSERT_LT(op->bytes_transferred_internal, 0);
    ASSERT_TRUE(op->join());
}

TEST_F(AsyncIoOp, bindLeavesAbandonedOpUnbound)
{
    op->abandon();
    async_io_bind_params(op.get());
    ASSERT_LT(op->bytes_transferred_internal, 0);
    ASSERT_TRUE(std::holds_alternative<size_t *>(op->size));
}

TEST_F(AsyncIoOp, failoverGateStaysClosedWhenAbandoned)
{
    op->failover                   = std::make_shared<AsyncFailoverState>();
    op->failover->fallback_needed  = true;
    op->bytes_transferred_internal = -1;
    op->write_result               = false;
    op->abandon();
    async_failover_gate(op.get());
    ASSERT_LT(op->bytes_transferred_internal, 0);
    ASSERT_FALSE(op->write_result);
}

TEST_F(AsyncIoOp, advanceSkipsAbandonedOp)
{
    op->chunk_bytes_copied = 100;
    op->abandon();
    async_io_advance(op.get());
    ASSERT_LT(op->bytes_transferred_internal, 0);
}

struct AsyncIoOpCleanup : public AsyncIoOp {
    void SetUp() override
    {
        fixed_buffer_offset = true;
        fixed_file_offset   = true;
        fixed_io_size       = true;
        AsyncIoOp::SetUp();
    }
};

TEST_F(AsyncIoOpCleanup, cleanupBytesTransferredIsUpdated)
{
    op->bytes_transferred_internal = 1000;
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, *op->bytes_transferred);
}

TEST_F(AsyncIoOpCleanup, cleanupInvalidOpSetsError)
{
    op->bytes_transferred_internal = 1000;
    EXPECT_CALL(masync_monitor, completeOp).WillOnce(Throw(std::invalid_argument("error")));
    async_io_cleanup(op.get());
    ASSERT_EQ(*op->bytes_transferred, -hipFileInternalError);
}

// The HIP runtime calls the cleanup stage, so nothing may escape from it.
TEST_F(AsyncIoOpCleanup, cleanupReportsAnyCompletionFailureAsAnError)
{
    op->bytes_transferred_internal = 1000;
    EXPECT_CALL(masync_monitor, completeOp).WillOnce(Throw(std::bad_alloc()));
    EXPECT_NO_THROW(async_io_cleanup(op.get()));
    ASSERT_EQ(*op->bytes_transferred, -hipFileInternalError);
}

TEST_F(AsyncIoOpCleanup, cleanupSkipsResultWriteWhenWriteResultFalse)
{
    op->bytes_transferred_internal = 1000;
    op->write_result               = false;
    *op->bytes_transferred         = 555;
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_EQ(*op->bytes_transferred, 555);
}

TEST_F(AsyncIoOpCleanup, cleanupSkipsErrorWriteWhenWriteResultFalse)
{
    op->bytes_transferred_internal = 1000;
    op->write_result               = false;
    *op->bytes_transferred         = 555;
    EXPECT_CALL(masync_monitor, completeOp).WillOnce(Throw(std::invalid_argument("error")));
    async_io_cleanup(op.get());
    ASSERT_EQ(*op->bytes_transferred, 555);
}

TEST_F(AsyncIoOpCleanup, cleanupSkipsResultWriteWhenNotCommitted)
{
    // An armed but only partially enqueued fallback: write_result is set but committed never is, so the
    // primary's result must be left in place.
    op->bytes_transferred_internal = 1000;
    op->write_result               = true;
    op->committed                  = false;
    *op->bytes_transferred         = 555;
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_EQ(*op->bytes_transferred, 555);
}

struct AsyncIoOpLimitedSize : public AsyncIoOp {
    void SetUp() override
    {
        size = hipFile::getMaxRwCount() + 1;
        AsyncIoOp::SetUp();
    }
};

TEST_F(AsyncIoOpLimitedSize, bindLimitsSize)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(hipFile::getMaxRwCount()));
    async_io_bind_params(op.get());
    ASSERT_EQ(std::get<size_t>(op->size), hipFile::getMaxRwCount());
}

struct AsyncIoOpBindParams {
    IoType io_type;
    bool   fixed_buffer_offset;
    bool   fixed_file_offset;
    bool   fixed_io_size;
};

struct AsyncIoOpWithParams : public AsyncIoOp, public ::testing::WithParamInterface<AsyncIoOpBindParams> {
    void SetUp() override
    {
        auto [_io_type, _fixed_buffer_offset, _fixed_file_offset, _fixed_io_size] = GetParam();
        io_type                                                                   = _io_type;
        fixed_buffer_offset                                                       = _fixed_buffer_offset;
        fixed_file_offset                                                         = _fixed_file_offset;
        fixed_io_size                                                             = _fixed_io_size;
        AsyncIoOp::SetUp();
    }
};

TEST_P(AsyncIoOpWithParams, cpuCopyWillReturnEarlyOnPreviousError)
{
    op->bytes_transferred_internal = -1;
    // No other mocks will be called
    async_io_cpu_copy(op.get());
}

TEST_P(AsyncIoOpWithParams, cpuIOReturnsFullSize)
{
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread).WillOnce(Return(size));
    }
    else {
        op->chunk_bytes_copied = size;
        EXPECT_CALL(msys, pwrite).WillOnce(Return(size));
    }
    EXPECT_CALL(*mfile, bufferedFd);
    async_io_cpu_copy(op.get());
    ASSERT_EQ(op->chunk_bytes_copied, size);
}

TEST_P(AsyncIoOpWithParams, cpuCopyReadPreadPwriteErrorReturnsError)
{
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread).WillOnce(Throw(std::system_error(3, std::generic_category())));
    }
    else {
        op->chunk_bytes_copied = size;
        EXPECT_CALL(msys, pwrite).WillOnce(Throw(std::system_error(3, std::generic_category())));
    }
    EXPECT_CALL(*mfile, bufferedFd);
    async_io_cpu_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -1);
}

TEST_P(AsyncIoOpWithParams, cpuCopyReadPreadPwriteRetriesOnEINTR)
{
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread)
            .WillOnce(Throw(std::system_error(EINTR, std::generic_category())))
            .WillOnce(Return(size));
    }
    else {
        op->chunk_bytes_copied = size;
        EXPECT_CALL(msys, pwrite)
            .WillOnce(Throw(std::system_error(EINTR, std::generic_category())))
            .WillOnce(Return(size));
    }
    EXPECT_CALL(*mfile, bufferedFd).Times(2);
    async_io_cpu_copy(op.get());

    ASSERT_EQ(op->chunk_bytes_copied, size);
}

INSTANTIATE_TEST_SUITE_P(AsyncIoOpWithParamsSuite, AsyncIoOpWithParams,
                         ::testing::Values(AsyncIoOpBindParams{IoType::Read, true, true, true},
                                           AsyncIoOpBindParams{IoType::Write, true, true, true}));

TEST_P(AsyncIoOpWithParams, cpuCopySkipsAbandonedOp)
{
    op->size.emplace<size_t>(size);
    op->file_offset.emplace<const hoff_t>(file_offset);
    op->abandon();
    // No file IO: msys and mfile are strict mocks.
    async_io_cpu_copy(op.get());
    ASSERT_LT(op->bytes_transferred_internal, 0);
}

TEST_P(AsyncIoOpWithParams, cpuCopyFailsTheTransferWhenPoolRejectsTask)
{
    op->chunk_bytes_copied = size;
    EXPECT_CALL(masync_monitor, runTask).WillOnce(Throw(std::bad_alloc())).RetiresOnSaturation();
    // No file IO: msys is a strict mock.
    async_io_cpu_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_TRUE(op->join());
}

TEST_P(AsyncIoOpWithParams, cpuCopyDoesFileIoOnThePool)
{
    op->size.emplace<size_t>(size);
    op->file_offset.emplace<const hoff_t>(file_offset);
    op->chunk_bytes_copied = size;

    std::function<void()> pool_task;
    EXPECT_CALL(masync_monitor, runTask)
        .WillOnce([&pool_task](auto task) { pool_task = std::move(task); })
        .RetiresOnSaturation();
    // The host function only hands the IO to the pool. msys is a strict mock, so IO here fails the test.
    async_io_cpu_copy(op.get());
    ASSERT_TRUE(pool_task);

    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread).WillOnce(Return(size));
    }
    else {
        EXPECT_CALL(msys, pwrite).WillOnce(Return(size));
    }
    EXPECT_CALL(*mfile, bufferedFd);
    pool_task();
    ASSERT_TRUE(op->join());
    ASSERT_EQ(op->chunk_bytes_copied, size);
}

// A write is flushed once, by its last file IO stage, before that stage releases the stream.
TEST_P(AsyncIoOpWithParams, writeIsFlushedOnceAfterItsLastChunk)
{
    const size_t chunk     = size / 2;
    op->bounce_buffer_size = chunk;
    op->chunks_left        = 2;
    EXPECT_CALL(*mfile, bufferedFd).Times(AnyNumber());
    {
        ::testing::InSequence seq;
        if (io_type == IoType::Read) {
            EXPECT_CALL(msys, pread).Times(2).WillRepeatedly(Return(chunk));
        }
        else {
            EXPECT_CALL(msys, pwrite).Times(2).WillRepeatedly(Return(chunk));
            EXPECT_CALL(msys, fdatasync);
        }
    }
    for (int i{0}; i < 2; ++i) {
        op->chunk_bytes_copied = chunk;
        async_io_cpu_copy(op.get());
        async_io_advance(op.get());
    }
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(size));
}

TEST_P(AsyncIoOpWithParams, failedFlushFailsTheWrite)
{
    if (io_type == IoType::Read) {
        return;
    }
    op->chunks_left        = 1;
    op->chunk_bytes_copied = size;
    EXPECT_CALL(*mfile, bufferedFd).Times(AnyNumber());
    EXPECT_CALL(msys, pwrite).WillOnce(Return(size));
    EXPECT_CALL(msys, fdatasync).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    async_io_cpu_copy(op.get());
    ASSERT_LT(op->bytes_transferred_internal, 0);
}

TEST_P(AsyncIoOpWithParams, interruptedFlushIsRetried)
{
    if (io_type == IoType::Read) {
        return;
    }
    op->chunks_left        = 1;
    op->chunk_bytes_copied = size;
    EXPECT_CALL(*mfile, bufferedFd).Times(AnyNumber());
    EXPECT_CALL(msys, pwrite).WillOnce(Return(size));
    EXPECT_CALL(msys, fdatasync)
        .WillOnce(Throw(std::system_error(EINTR, std::generic_category())))
        .WillOnce(Return());
    async_io_cpu_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, 0);
    ASSERT_EQ(op->chunk_bytes_copied, size);
}

// The staged fallback path is one transfer to the stats, however many chunks it takes.
TEST_P(AsyncIoOpWithParams, transferIsCountedOnceInStats)
{
    const size_t chunk     = size / 2;
    op->bounce_buffer_size = chunk;
    EXPECT_CALL(*mfile, bufferedFd).Times(2);
    EXPECT_CALL(mstats, addIo(io_type, StatsBackend::Fallback, size, _, _, 0));
    EXPECT_CALL(mstats, error).Times(0);
    for (int i{0}; i < 2; ++i) {
        if (io_type == IoType::Read) {
            EXPECT_CALL(msys, pread).WillOnce(Return(chunk)).RetiresOnSaturation();
        }
        else {
            op->chunk_bytes_copied = chunk;
            EXPECT_CALL(msys, pwrite).WillOnce(Return(chunk)).RetiresOnSaturation();
        }
        async_io_cpu_copy(op.get());
        async_io_advance(op.get());
    }
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_EQ(bytes_transferred, static_cast<ssize_t>(size));
}

TEST_P(AsyncIoOpWithParams, failedTransferIsCountedAsOneError)
{
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    else {
        op->chunk_bytes_copied = size;
        EXPECT_CALL(msys, pwrite).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    EXPECT_CALL(*mfile, bufferedFd);
    EXPECT_CALL(mstats, addIo).Times(0);
    EXPECT_CALL(mstats, error(io_type, StatsBackend::Fallback, size, 0));
    async_io_cpu_copy(op.get());
    async_io_advance(op.get());
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_LT(bytes_transferred, 0);
}

// A fallback op queued behind a fastpath transfer that succeeded never runs, so it isn't a transfer.
TEST_P(AsyncIoOpWithParams, unusedFailoverOpIsNotCountedInStats)
{
    op->failover                   = std::make_shared<AsyncFailoverState>();
    op->bytes_transferred_internal = -1;
    op->write_result               = false;
    EXPECT_CALL(mstats, addIo).Times(0);
    EXPECT_CALL(mstats, error).Times(0);
    async_failover_gate(op.get());
    async_io_cpu_copy(op.get());
    async_io_advance(op.get());
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
}

struct AsyncIoOpSignalSlot : public AsyncIoOpWithParams {
    void SetUp() override
    {
        EXPECT_CALL(*mstream, signalSlot).Times(AnyNumber()).WillRepeatedly(Return(&slot));
        AsyncIoOpWithParams::SetUp();
        op->size.emplace<size_t>(size);
        op->file_offset.emplace<const hoff_t>(file_offset);
        op->chunk_bytes_copied = size;
    }
    uint64_t slot{0};
};

TEST_P(AsyncIoOpSignalSlot, cpuCopyReleasesStreamAfterIo)
{
    auto check_not_released = [this](auto...) {
        EXPECT_EQ(slot, 0U);
        return size;
    };
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread).WillOnce(check_not_released);
    }
    else {
        EXPECT_CALL(msys, pwrite).WillOnce(check_not_released);
    }
    EXPECT_CALL(*mfile, bufferedFd);
    async_io_cpu_copy(op.get());
    ASSERT_EQ(slot, 1U);
}

TEST_P(AsyncIoOpSignalSlot, cpuCopyReleasesStreamWhenSkippedAfterError)
{
    op->bytes_transferred_internal = -1;
    async_io_cpu_copy(op.get());
    ASSERT_EQ(slot, 1U);
}

TEST_P(AsyncIoOpSignalSlot, cpuCopyReleasesStreamWhenAbandoned)
{
    op->abandon();
    async_io_cpu_copy(op.get());
    ASSERT_EQ(slot, 1U);
}

TEST_P(AsyncIoOpSignalSlot, cpuCopyReleasesStreamWhenIoFails)
{
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    else {
        EXPECT_CALL(msys, pwrite).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    EXPECT_CALL(*mfile, bufferedFd);
    async_io_cpu_copy(op.get());
    ASSERT_EQ(slot, 1U);
    ASSERT_LT(op->bytes_transferred_internal, 0);
}

INSTANTIATE_TEST_SUITE_P(AsyncIoOpSignalSlotSuite, AsyncIoOpSignalSlot,
                         ::testing::Values(AsyncIoOpBindParams{IoType::Read, true, true, true},
                                           AsyncIoOpBindParams{IoType::Write, true, true, true}));

struct AsyncIoCpuCopyChunkParams {
    IoType io_type;
    size_t io_size;         // Total size of the op
    size_t chunk_size;      // op->chunk_size (async buffer size)
    size_t bytes_completed; // op->bytes_transferred_internal at entry (offset already transferred)
    size_t expected_chunk;  // Bytes this single cpu_copy call should transfer
};

struct AsyncIoOpChunked : public AsyncIoOp, public ::testing::WithParamInterface<AsyncIoCpuCopyChunkParams> {
    void SetUp() override
    {
        auto params         = GetParam();
        io_type             = params.io_type;
        size                = params.io_size;
        fixed_buffer_offset = true;
        fixed_file_offset   = true;
        fixed_io_size       = true;
        AsyncIoOp::SetUp();
        op->bounce_buffer_size         = params.chunk_size;
        op->bytes_transferred_internal = static_cast<ssize_t>(params.bytes_completed);
        // The write path consumes the chunk length the kernel publishes before cpu_copy runs.
        if (io_type == IoType::Write) {
            op->chunk_bytes_copied = params.expected_chunk;
        }
    }
};

// cpu_copy transfers only the current chunk of a larger IO, at the file offset implied by the bytes
// already completed, and reports the chunk length back through chunk_bytes_copied.
TEST_P(AsyncIoOpChunked, cpuCopyTransfersSingleChunkOfLargerIo)
{
    auto        params          = GetParam();
    void       *bounce_host     = op->bounce_buffer_host_ptr;
    const off_t expected_offset = file_offset + static_cast<off_t>(params.bytes_completed);
    EXPECT_CALL(*mfile, bufferedFd).WillOnce(Return(7));
    if (io_type == IoType::Read) {
        EXPECT_CALL(msys, pread(Eq(7), Eq(bounce_host), Eq(params.expected_chunk), Eq(expected_offset)))
            .WillOnce(Return(params.expected_chunk));
    }
    else {
        EXPECT_CALL(msys, pwrite(Eq(7), Eq(bounce_host), Eq(params.expected_chunk), Eq(expected_offset)))
            .WillOnce(Return(params.expected_chunk));
    }
    async_io_cpu_copy(op.get());
    ASSERT_EQ(op->chunk_bytes_copied, params.expected_chunk);
}

INSTANTIATE_TEST_SUITE_P(
    AsyncIoOpChunkedSuite, AsyncIoOpChunked,
    ::testing::Values(
        // Read: first, middle, and clamped-tail chunks of a 1 MiB IO with a 256 KiB buffer
        AsyncIoCpuCopyChunkParams{IoType::Read, 1_MiB, 256_KiB, 0, 256_KiB},
        AsyncIoCpuCopyChunkParams{IoType::Read, 1_MiB, 256_KiB, 512_KiB, 256_KiB},
        AsyncIoCpuCopyChunkParams{IoType::Read, 1_MiB, 256_KiB, 896_KiB, 128_KiB},
        // Write: middle and clamped-tail chunks; the length comes from chunk_bytes_copied
        AsyncIoCpuCopyChunkParams{IoType::Write, 1_MiB, 256_KiB, 512_KiB, 256_KiB},
        AsyncIoCpuCopyChunkParams{IoType::Write, 1_MiB, 256_KiB, 896_KiB, 128_KiB}),
    [](const testing::TestParamInfo<AsyncIoOpChunked::ParamType> &param_info) {
        const auto &p    = param_info.param;
        std::string name = p.io_type == IoType::Read ? "Read" : "Write";
        name += "_chunk" + std::to_string(p.chunk_size);
        name += "_at" + std::to_string(p.bytes_completed);
        return name;
    });

struct FastpathAsyncIO : public HipFileOpened {
    FastpathAsyncIO()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mstream{std::make_shared<StrictMock<MStream>>()}, size{1024 * 1024}, file_offset{0},
          buffer_offset{0}, bytes_transferred{0}
    {
    }
    void SetUpStreamFlags()
    {
        EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*mstream, pageAligned).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*mbuffer, getBuffer)
            .Times(AnyNumber())
            .WillRepeatedly(Return(reinterpret_cast<hipStream_t>(0xFEFEFEFE)));
    }
    StrictMock<MHip>                     mhip;
    StrictMock<MSys>                     msys;
    std::shared_ptr<StrictMock<MFile>>   mfile;
    std::shared_ptr<StrictMock<MBuffer>> mbuffer;
    std::shared_ptr<StrictMock<MStream>> mstream;
    size_t                               size;
    hoff_t                               file_offset;
    hoff_t                               buffer_offset;
    ssize_t                              bytes_transferred;
};

TEST_F(FastpathAsyncIO, bufferOffsetNegativeThrows)
{
    buffer_offset = -1;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 std::invalid_argument);
}

TEST_F(FastpathAsyncIO, bufferOffsetTooLargeThrows)
{
    buffer_offset = static_cast<hoff_t>(size);
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 std::invalid_argument);
}

TEST_F(FastpathAsyncIO, fileOffsetNegativeThrows)
{
    file_offset = -1;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 std::invalid_argument);
}

TEST_F(FastpathAsyncIO, mismatchingGpuIdsThrows)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(1));
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 std::invalid_argument);
}

TEST_F(FastpathAsyncIO, validParamsEnqueuesCopyAndCleanup)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(2);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_transferred,
                        mstream);
}

TEST_F(FastpathAsyncIO, zeroSizeEnqueuesCopyAndCleanup)
{
    size = 0;
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1024));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(2);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_transferred,
                        mstream);
}

TEST_F(FastpathAsyncIO, attemptToQueueCleanupOnStreamSubmissionFailure)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 Hip::RuntimeError);
}

TEST_F(FastpathAsyncIO, syslogCalledWhenCleanupEnqueueAlsoFails)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(msys, syslog);
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 Hip::RuntimeError);
}

TEST_F(FastpathAsyncIO, orchestratorEnqueuesFallbackWhenScoreNonNegative)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    auto                      m_fallback = std::make_shared<StrictMock<MBackend>>();
    Fastpath                  fastpath;
    fastpath.register_fallback_backend(m_fallback);

    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(2);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    EXPECT_CALL(*m_fallback, score).WillOnce(Return(0));
    EXPECT_CALL(*m_fallback, enqueueAsyncIo);

    fastpath.async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_transferred,
                      mstream);
}

TEST_F(FastpathAsyncIO, orchestratorSkipsFallbackWhenScoreNegative)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    auto                      m_fallback = std::make_shared<StrictMock<MBackend>>();
    Fastpath                  fastpath;
    fastpath.register_fallback_backend(m_fallback);

    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(2);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    // Fallback refuses the IO, so no fallback jobs are enqueued.
    EXPECT_CALL(*m_fallback, score).WillOnce(Return(-1));

    fastpath.async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_transferred,
                      mstream);
}

TEST_F(FastpathAsyncIO, orchestratorSwallowsFallbackEnqueueFailure)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    auto                      m_fallback = std::make_shared<StrictMock<MBackend>>();
    Fastpath                  fastpath;
    fastpath.register_fallback_backend(m_fallback);

    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(2);
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));

    // The primary jobs are already queued, so a failed fallback enqueue is logged
    // and swallowed rather than propagated.
    EXPECT_CALL(*m_fallback, score).WillOnce(Return(0));
    EXPECT_CALL(*m_fallback, enqueueAsyncIo).WillOnce(Throw(std::runtime_error("boom")));
    EXPECT_CALL(msys, syslog);

    ASSERT_NO_THROW(fastpath.async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                      &bytes_transferred, mstream));
}

TEST_F(FastpathAsyncIO, ioHoldsStreamOnWaitValue)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    uint64_t                  slot{0};
    EXPECT_CALL(*mstream, signalSlot).Times(AnyNumber()).WillRepeatedly(Return(&slot));
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp);
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
        EXPECT_CALL(*mstream, nextSignalTarget).WillOnce(Return(3));
        EXPECT_CALL(mhip, hipStreamWaitValue64(_, &slot, 3, hipStreamWaitValueGte, UINT64_MAX));
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    }
    Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset, &bytes_transferred,
                        mstream);
}

TEST_F(FastpathAsyncIO, partialEnqueueAbandonsOp)
{
    SetUpStreamFlags();
    StrictMock<MAsyncMonitor> masync_monitor;
    std::shared_ptr<AsyncOp>  op;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mbuffer, getGpuId).WillOnce(Return(0));
    EXPECT_CALL(*mstream, getHipDevice).WillOnce(Return(0));
    EXPECT_CALL(masync_monitor, addOp).WillOnce([&op](auto added) { op = std::move(added); });
    EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber());
    // The IO host function is queued, but the stream can't be held for it.
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_fastpath_copy), _));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _))
        .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_cleanup), _));
    EXPECT_THROW(Fastpath().async_io(IoType::Read, mfile, mbuffer, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred, mstream),
                 Hip::RuntimeError);
    ASSERT_NE(op, nullptr);

    // The stages that were queued still run, but they do no IO and don't write to the caller's memory.
    // mhip and mfile are strict mocks, so any IO here fails the test.
    bytes_transferred = 4242;
    async_fastpath_copy(op.get());
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_EQ(bytes_transferred, 4242);
}

struct AsyncFastpathCopyParams {
    IoType io_type;
    bool   fixed_buffer_offset;
    bool   fixed_file_offset;
    bool   fixed_io_size;
};

struct AsyncFastpathCopyOp : public ::testing::Test,
                             public ::testing::WithParamInterface<AsyncFastpathCopyParams> {
    AsyncFastpathCopyOp()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mstream{std::make_shared<StrictMock<MStream>>()}
    {
    }
    void SetUp() override
    {
        auto [_io_type, _fixed_buffer_offset, _fixed_file_offset, _fixed_io_size] = GetParam();
        io_type                                                                   = _io_type;
        fixed_buffer_offset                                                       = _fixed_buffer_offset;
        fixed_file_offset                                                         = _fixed_file_offset;
        fixed_io_size                                                             = _fixed_io_size;

        EXPECT_CALL(*mstream, fixedBufferOffset)
            .Times(AnyNumber())
            .WillRepeatedly(Return(fixed_buffer_offset));
        EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(fixed_file_offset));
        EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(fixed_io_size));
        EXPECT_CALL(*mstream, pageAligned).Times(AnyNumber()).WillRepeatedly(Return(false));
        EXPECT_CALL(*mbuffer, getBuffer)
            .Times(AnyNumber())
            .WillRepeatedly(Return(reinterpret_cast<hipStream_t>(0xFEFEFEFE)));
        EXPECT_CALL(mhip, hipInit).Times(AnyNumber());
        // The IO runs on the buffer's device, which by default is already the current one.
        EXPECT_CALL(mhip, hipGetDevice).Times(AnyNumber()).WillRepeatedly(Return(0));
        EXPECT_CALL(*mbuffer, getGpuId).Times(AnyNumber()).WillRepeatedly(Return(0));
        ON_CALL(mconfig, fastpath()).WillByDefault(Return(true));

        op = std::make_shared<AsyncOp>(io_type, mfile, mbuffer, mstream, &size, &file_offset, &buffer_offset,
                                       &bytes_transferred);
    }
    void expectIo(::testing::Action<uint64_t(hipAmdFileHandle_t, void *, uint64_t, int64_t)> action)
    {
        EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
        EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
        if (io_type == IoType::Read) {
            EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(action);
        }
        else {
            EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(action);
        }
    }
    StrictMock<MHip>                      mhip;
    StrictMock<MSys>                      msys;
    ::testing::NiceMock<MConfiguration>   mconfig;
    ::testing::NiceMock<MStatsCollection> mstats;
    StrictMock<MAsyncMonitor>             masync_monitor;
    std::shared_ptr<StrictMock<MFile>>    mfile;
    std::shared_ptr<StrictMock<MBuffer>>  mbuffer;
    std::shared_ptr<StrictMock<MStream>>  mstream;
    IoType                                io_type             = IoType::Read;
    size_t                                size                = 1_MiB;
    hoff_t                                file_offset         = 0;
    hoff_t                                buffer_offset       = 0;
    ssize_t                               bytes_transferred   = 0;
    bool                                  fixed_buffer_offset = false;
    bool                                  fixed_file_offset   = false;
    bool                                  fixed_io_size       = false;
    std::shared_ptr<AsyncOp>              op;
};

TEST_P(AsyncFastpathCopyOp, invalidRegionSetsError)
{
    // Overwrite the buffer_offset variant directly so both fixed and non-fixed
    // cases present the invalid value when async_fastpath_copy runs.
    op->buffer_offset.emplace<const hoff_t>(static_cast<hoff_t>(size));
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInvalidValue);
}

TEST_P(AsyncFastpathCopyOp, ioReturnsFullSize)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Return(size));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Return(size));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(size));
}

TEST_P(AsyncFastpathCopyOp, hipExceptionSetsError)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Throw(Hip::RuntimeError(hipErrorUnknown)));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Throw(Hip::RuntimeError(hipErrorUnknown)));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
}

TEST_P(AsyncFastpathCopyOp, sizeClampedToMaxRwCount)
{
    // Submit the op with the large size, so that it is within what the op was submitted for.
    size = hipFile::getMaxRwCount() + 1;
    op   = std::make_shared<AsyncOp>(io_type, mfile, mbuffer, mstream, &size, &file_offset, &buffer_offset,
                                     &bytes_transferred);
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(hipFile::getMaxRwCount() + 1));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead(_, _, Eq(hipFile::getMaxRwCount()), _))
            .WillOnce(Return(hipFile::getMaxRwCount()));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite(_, _, Eq(hipFile::getMaxRwCount()), _))
            .WillOnce(Return(hipFile::getMaxRwCount()));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(hipFile::getMaxRwCount()));
}

TEST_P(AsyncFastpathCopyOp, eligibleSystemErrorSetsFallbackNeeded)
{
    // The failed IO leaves a HIP error on the thread that ran it, which is cleared by getting it.
    EXPECT_CALL(mhip, hipGetLastError).WillOnce(Return(hipErrorUnknown));
    op->failover = std::make_shared<AsyncFailoverState>();
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Throw(std::system_error(ENODEV, std::generic_category())));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite)
            .WillOnce(Throw(std::system_error(EREMOTEIO, std::generic_category())));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_TRUE(op->failover->fallback_needed);
}

TEST_P(AsyncFastpathCopyOp, ineligibleSystemErrorLeavesFallbackNotNeeded)
{
    // The failed IO leaves a HIP error on the thread that ran it, which is cleared by getting it.
    EXPECT_CALL(mhip, hipGetLastError).WillOnce(Return(hipErrorUnknown));
    op->failover = std::make_shared<AsyncFailoverState>();
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_FALSE(op->failover->fallback_needed);
}

TEST_P(AsyncFastpathCopyOp, successLeavesFallbackNotNeeded)
{
    op->failover = std::make_shared<AsyncFailoverState>();
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Return(size));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Return(size));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(size));
    ASSERT_FALSE(op->failover->fallback_needed);
}

TEST_P(AsyncFastpathCopyOp, ioRunsOnThePoolWithParamsBoundOnTheStream)
{
    const size_t submitted_size        = size;
    const hoff_t submitted_file_offset = 4096;
    file_offset                        = submitted_file_offset;
    if (fixed_file_offset) {
        op->file_offset.emplace<const hoff_t>(submitted_file_offset);
    }

    std::function<void()> pool_task;
    EXPECT_CALL(masync_monitor, runTask)
        .WillOnce([&pool_task](auto task) { pool_task = std::move(task); })
        .RetiresOnSaturation();
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    // The host function only binds the parameters and hands the IO to the pool. mhip is a strict mock,
    // so IO here fails the test.
    async_fastpath_copy(op.get());
    ASSERT_TRUE(pool_task);

    // The pool must use what the host function bound, not what the caller's variables hold now.
    size        = 512;
    file_offset = 0;
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead(_, _, submitted_size, submitted_file_offset))
            .WillOnce(Return(submitted_size));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite(_, _, submitted_size, submitted_file_offset))
            .WillOnce(Return(submitted_size));
    }
    pool_task();
    ASSERT_TRUE(op->join());
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(submitted_size));
}

// The submitted size is an upper bound on the fastpath too: it can be lowered before the transfer runs,
// but not raised, even when the buffer has room.
TEST_P(AsyncFastpathCopyOp, sizeRaisedAfterSubmissionFailsTheTransfer)
{
    if (fixed_io_size) {
        return;
    }
    size *= 2;
    // No IO and no buffer lookup: mhip, mfile, and mbuffer are strict mocks.
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInvalidValue);
    ASSERT_TRUE(op->join());
}

TEST_P(AsyncFastpathCopyOp, sizeLoweredAfterSubmissionIsUsed)
{
    if (fixed_io_size) {
        return;
    }
    const size_t lowered = size / 2;
    size                 = lowered;
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(1_MiB));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead(_, _, lowered, _)).WillOnce(Return(lowered));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite(_, _, lowered, _)).WillOnce(Return(lowered));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(lowered));
}

// The fastpath work makes HIP calls, which a host function must not. If it can't be handed to the pool,
// the transfer fails without any of them.
TEST_P(AsyncFastpathCopyOp, noHipCallsInTheHostFunctionWhenPoolRejectsTask)
{
    EXPECT_CALL(masync_monitor, runTask).WillOnce(Throw(std::bad_alloc())).RetiresOnSaturation();
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(mhip, hipInit).Times(0);
    EXPECT_CALL(mhip, hipGetDevice).Times(0);
    // No IO either: hipAmdFileRead and hipAmdFileWrite have no expectation on the strict mock.
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_TRUE(op->join());
}

TEST_P(AsyncFastpathCopyOp, abandonedOpDoesNoIo)
{
    op->abandon();
    // No IO and no reads of the caller's parameters: mhip, mfile, and mbuffer are strict mocks.
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
}

TEST_P(AsyncFastpathCopyOp, ioRunsOnTheBuffersDevice)
{
    EXPECT_CALL(*mbuffer, getGpuId).WillRepeatedly(Return(1));
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipSetDevice(1));
        if (io_type == IoType::Read) {
            EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Return(size));
        }
        else {
            EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Return(size));
        }
        EXPECT_CALL(mhip, hipSetDevice(0));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, static_cast<ssize_t>(size));
}

TEST_P(AsyncFastpathCopyOp, missingAisIoctlDisablesFastpathAndRequestsFallback)
{
    // The failed IO leaves a HIP error on the thread that ran it, which is cleared by getting it.
    EXPECT_CALL(mhip, hipGetLastError).WillOnce(Return(hipErrorUnknown));
    op->failover = std::make_shared<AsyncFailoverState>();
    expectIo(Throw(std::system_error(ENOTTY, std::generic_category())));
    EXPECT_CALL(mconfig, fastpath(false));
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_TRUE(op->failover->fallback_needed);
}

TEST_P(AsyncFastpathCopyOp, otherErrorsLeaveFastpathEnabled)
{
    // The failed IO leaves a HIP error on the thread that ran it, which is cleared by getting it.
    EXPECT_CALL(mhip, hipGetLastError).WillOnce(Return(hipErrorUnknown));
    expectIo(Throw(std::system_error(EIO, std::generic_category())));
    EXPECT_CALL(mconfig, fastpath(false)).Times(0);
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
}

TEST_P(AsyncFastpathCopyOp, disabledFastpathRequestsFallbackWithoutIo)
{
    op->failover = std::make_shared<AsyncFailoverState>();
    EXPECT_CALL(mconfig, fastpath()).WillRepeatedly(Return(false));
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    // No IO: mhip and mfile are strict mocks.
    async_fastpath_copy(op.get());
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_TRUE(op->failover->fallback_needed);
}

TEST_P(AsyncFastpathCopyOp, transferIsCountedInStats)
{
    expectIo(Return(size));
    EXPECT_CALL(mstats, addIo(io_type, StatsBackend::Fastpath, size, _, _, 0));
    EXPECT_CALL(mstats, error).Times(0);
    async_fastpath_copy(op.get());
}

TEST_P(AsyncFastpathCopyOp, failedTransferIsCountedAsError)
{
    // The failed IO leaves a HIP error on the thread that ran it, which is cleared by getting it.
    EXPECT_CALL(mhip, hipGetLastError).WillOnce(Return(hipErrorUnknown));
    expectIo(Throw(std::system_error(EIO, std::generic_category())));
    EXPECT_CALL(mstats, addIo).Times(0);
    EXPECT_CALL(mstats, error(io_type, StatsBackend::Fastpath, size, 0));
    async_fastpath_copy(op.get());
}

struct AsyncFastpathCopyOpSignalSlot : public AsyncFastpathCopyOp {
    void SetUp() override
    {
        EXPECT_CALL(*mstream, signalSlot).Times(AnyNumber()).WillRepeatedly(Return(&slot));
        AsyncFastpathCopyOp::SetUp();
    }
    uint64_t slot{0};
};

TEST_P(AsyncFastpathCopyOpSignalSlot, releasesStreamAfterIo)
{
    auto check_not_released = [this](auto...) {
        EXPECT_EQ(slot, 0U);
        return size;
    };
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(check_not_released);
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(check_not_released);
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(slot, 1U);
}

TEST_P(AsyncFastpathCopyOpSignalSlot, releasesStreamWhenIoFails)
{
    // The failed IO leaves a HIP error on the thread that ran it, which is cleared by getting it.
    EXPECT_CALL(mhip, hipGetLastError).WillOnce(Return(hipErrorUnknown));
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    EXPECT_CALL(*mfile, unbufferedFd).WillOnce(Return(42));
    if (io_type == IoType::Read) {
        EXPECT_CALL(mhip, hipAmdFileRead).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    else {
        EXPECT_CALL(mhip, hipAmdFileWrite).WillOnce(Throw(std::system_error(EIO, std::generic_category())));
    }
    async_fastpath_copy(op.get());
    ASSERT_EQ(slot, 1U);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
}

TEST_P(AsyncFastpathCopyOpSignalSlot, releasesStreamWhenRegionIsInvalid)
{
    op->buffer_offset.emplace<const hoff_t>(static_cast<hoff_t>(size));
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Return(size));
    async_fastpath_copy(op.get());
    ASSERT_EQ(slot, 1U);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInvalidValue);
}

// The HIP runtime calls this stage, so nothing may escape from it, and it must still release the stream.
TEST_P(AsyncFastpathCopyOpSignalSlot, releasesStreamWhenBindingThrows)
{
    EXPECT_CALL(*mbuffer, getLength).WillOnce(Throw(std::runtime_error("lookup failed")));
    EXPECT_NO_THROW(async_fastpath_copy(op.get()));
    ASSERT_EQ(slot, 1U);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
}

TEST_P(AsyncFastpathCopyOpSignalSlot, releasesStreamWhenAbandoned)
{
    op->abandon();
    async_fastpath_copy(op.get());
    ASSERT_EQ(slot, 1U);
}

INSTANTIATE_TEST_SUITE_P(AsyncFastpathCopyOpSignalSlotSuite, AsyncFastpathCopyOpSignalSlot,
                         ::testing::Values(AsyncFastpathCopyParams{IoType::Read, true, true, true},
                                           AsyncFastpathCopyParams{IoType::Write, false, false, false}));

INSTANTIATE_TEST_SUITE_P(AsyncFastpathCopyOpSuite, AsyncFastpathCopyOp,
                         ::testing::Values(AsyncFastpathCopyParams{IoType::Read, true, true, true},
                                           AsyncFastpathCopyParams{IoType::Write, true, true, true},
                                           AsyncFastpathCopyParams{IoType::Read, false, false, false},
                                           AsyncFastpathCopyParams{IoType::Write, false, false, false}));

struct AsyncOffload : public ::testing::Test {
    AsyncOffload()
        : mfile{std::make_shared<StrictMock<MFile>>()}, mbuffer{std::make_shared<StrictMock<MBuffer>>()},
          mstream{std::make_shared<StrictMock<MStream>>()}
    {
        EXPECT_CALL(*mstream, fixedBufferOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
        EXPECT_CALL(*mstream, fixedFileOffset).Times(AnyNumber()).WillRepeatedly(Return(true));
        EXPECT_CALL(*mstream, fixedIOSize).Times(AnyNumber()).WillRepeatedly(Return(true));
        EXPECT_CALL(*mstream, getHipStream).Times(AnyNumber()).WillRepeatedly(Return(hip_stream));
    }
    void makeOp(uint64_t *signal_slot)
    {
        EXPECT_CALL(*mstream, signalSlot).Times(AnyNumber()).WillRepeatedly(Return(signal_slot));
        op = std::make_shared<AsyncOp>(IoType::Read, mfile, mbuffer, mstream, &size, &file_offset,
                                       &buffer_offset, &bytes_transferred);
    }
    // Makes the next offloaded task wait in `held` until the test runs it.
    void holdNextTask()
    {
        EXPECT_CALL(masync_monitor, runTask)
            .WillOnce([this](auto task) { held = std::move(task); })
            .RetiresOnSaturation();
    }
    static void work(AsyncOp *op)
    {
        op->bytes_transferred_internal = 42;
    }
    [[noreturn]] static void throwingWork(AsyncOp *)
    {
        throw std::runtime_error("work failed");
    }
    static void hostFn(void *)
    {
    }

    StrictMock<MHip>                     mhip;
    StrictMock<MSys>                     msys;
    StrictMock<MAsyncMonitor>            masync_monitor;
    std::shared_ptr<StrictMock<MFile>>   mfile;
    std::shared_ptr<StrictMock<MBuffer>> mbuffer;
    std::shared_ptr<StrictMock<MStream>> mstream;
    hipStream_t                          hip_stream{reinterpret_cast<hipStream_t>(0xDEADBEEF)};
    size_t                               size{1_MiB};
    hoff_t                               file_offset{0};
    hoff_t                               buffer_offset{0};
    ssize_t                              bytes_transferred{0};
    uint64_t                             slot{0};
    std::function<void()>                held;
    std::shared_ptr<AsyncOp>             op;
};

TEST_F(AsyncOffload, offloadRunsWorkThenBumpsSlot)
{
    makeOp(&slot);
    op->offload(work);
    ASSERT_EQ(op->bytes_transferred_internal, 42);
    ASSERT_EQ(slot, 1U);
    ASSERT_TRUE(op->join());
}

TEST_F(AsyncOffload, offloadWithoutSlotRunsWork)
{
    makeOp(nullptr);
    op->offload(work);
    ASSERT_EQ(op->bytes_transferred_internal, 42);
    ASSERT_TRUE(op->join());
}

TEST_F(AsyncOffload, offloadWithoutWorkOnlyBumpsSlot)
{
    makeOp(&slot);
    EXPECT_CALL(masync_monitor, runTask).Times(0);
    op->offload(nullptr);
    ASSERT_EQ(op->bytes_transferred_internal, 0);
    ASSERT_EQ(slot, 1U);
}

// offload() runs in a host function, which must not make HIP calls. The work may make them, so when it
// can't be handed to the pool it isn't run at all.
TEST_F(AsyncOffload, workIsNotRunWhenPoolRejectsTask)
{
    makeOp(&slot);
    EXPECT_CALL(masync_monitor, runTask).WillOnce(Throw(std::bad_alloc()));
    op->offload(work);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    // The stream is released, and nothing is left for a later host function to wait for.
    ASSERT_EQ(slot, 1U);
    ASSERT_TRUE(op->join());
    AsyncCallback callback{*op};
    ASSERT_TRUE(callback.live());
}

TEST_F(AsyncOffload, throwingWorkSetsErrorAndStillReleasesStream)
{
    makeOp(&slot);
    op->offload(throwingWork);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_EQ(slot, 1U);
    ASSERT_TRUE(op->join());
}

TEST_F(AsyncOffload, everyOffloadBumpsSlotOnce)
{
    makeOp(&slot);
    op->offload(work);
    op->offload(nullptr);
    op->offload(work);
    ASSERT_EQ(slot, 3U);
}

TEST_F(AsyncOffload, abandonedOpRunsNoWorkButReleasesStream)
{
    makeOp(&slot);
    op->abandon();
    EXPECT_CALL(masync_monitor, runTask).Times(0);
    op->offload(work);
    // Abandoning marks the op failed, which is what its copy kernels check.
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_EQ(slot, 1U);
    ASSERT_FALSE(op->join());
}

TEST_F(AsyncOffload, joinWaitsForPoolTask)
{
    makeOp(&slot);
    holdNextTask();
    op->offload(work);
    ASSERT_TRUE(held);

    std::atomic<bool> joined{false};
    std::thread       joiner{[&] {
        (void)op->join();
        joined = true;
    }};
    std::this_thread::sleep_for(100ms);
    EXPECT_FALSE(joined);
    EXPECT_EQ(slot, 0U);

    held();
    joiner.join();
    ASSERT_TRUE(joined);
    ASSERT_EQ(op->bytes_transferred_internal, 42);
    ASSERT_EQ(slot, 1U);
}

TEST_F(AsyncOffload, joinHostFunctionWaitsForPoolTask)
{
    makeOp(nullptr);
    holdNextTask();
    op->offload(work);

    std::atomic<bool> joined{false};
    std::thread       joiner{[&] {
        async_io_join(op.get());
        joined = true;
    }};
    std::this_thread::sleep_for(100ms);
    EXPECT_FALSE(joined);

    held();
    joiner.join();
    ASSERT_EQ(op->bytes_transferred_internal, 42);
}

TEST_F(AsyncOffload, abandonWaitsForPoolTaskAndStopsLaterWork)
{
    makeOp(&slot);
    holdNextTask();
    op->offload(work);

    std::atomic<bool> abandoned{false};
    std::thread       abandoner{[&] {
        op->abandon();
        abandoned = true;
    }};
    std::this_thread::sleep_for(100ms);
    EXPECT_FALSE(abandoned);

    // A task that was queued but hadn't started its work skips it, and still releases the stream.
    held();
    abandoner.join();
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_EQ(slot, 1U);

    op->offload(work);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
    ASSERT_EQ(slot, 2U);
}

TEST_F(AsyncOffload, offloadWaitsForPreviousPoolTask)
{
    makeOp(&slot);
    holdNextTask();
    op->offload(work);

    std::atomic<bool> second_started{false};
    std::thread       second{[&] {
        op->offload(nullptr);
        second_started = true;
    }};
    std::this_thread::sleep_for(100ms);
    // A stage with no work doesn't wait: it only releases the stream.
    EXPECT_TRUE(second_started);
    second.join();

    std::atomic<bool> third_started{false};
    std::thread       third{[&] {
        op->offload(work);
        third_started = true;
    }};
    std::this_thread::sleep_for(100ms);
    EXPECT_FALSE(third_started);

    held();
    third.join();
    ASSERT_EQ(slot, 3U);
}

TEST_F(AsyncOffload, enqueueOffloadHoldsStreamOnWaitValue)
{
    makeOp(&slot);
    int arg{};
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipLaunchHostFunc(hip_stream, Eq(&hostFn), &arg));
        EXPECT_CALL(*mstream, nextSignalTarget).WillOnce(Return(7));
        EXPECT_CALL(mhip, hipStreamWaitValue64(hip_stream, &slot, 7, hipStreamWaitValueGte, UINT64_MAX));
    }
    op->enqueueOffload(hostFn, &arg);
}

TEST_F(AsyncOffload, enqueueOffloadBlocksInHostFunctionWithoutSlot)
{
    makeOp(nullptr);
    int arg{};
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipLaunchHostFunc(hip_stream, Eq(&hostFn), &arg));
        EXPECT_CALL(mhip, hipLaunchHostFunc(hip_stream, Eq(&async_io_join), op.get()));
    }
    EXPECT_CALL(*mstream, nextSignalTarget).Times(0);
    op->enqueueOffload(hostFn, &arg);
}

TEST_F(AsyncOffload, enqueueOffloadBlocksInHostFunctionWhenWaitValueFails)
{
    makeOp(&slot);
    int arg{};
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipLaunchHostFunc(hip_stream, Eq(&hostFn), &arg));
        EXPECT_CALL(*mstream, nextSignalTarget).WillOnce(Return(1));
        EXPECT_CALL(mhip, hipStreamWaitValue64).WillOnce(Throw(Hip::RuntimeError(hipErrorNotSupported)));
        // The degraded path is logged, since it makes transfers on the stream run one at a time.
        EXPECT_CALL(msys, syslog(LOG_WARNING, _));
        EXPECT_CALL(mhip, hipLaunchHostFunc(hip_stream, Eq(&async_io_join), op.get()));
    }
    op->enqueueOffload(hostFn, &arg);
}

TEST_F(AsyncOffload, enqueueOffloadReservesNoTargetWhenHostFunctionIsNotQueued)
{
    makeOp(&slot);
    EXPECT_CALL(mhip, hipLaunchHostFunc).WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    EXPECT_CALL(*mstream, nextSignalTarget).Times(0);
    ASSERT_THROW(op->enqueueOffload(hostFn, nullptr), Hip::RuntimeError);
}

TEST_F(AsyncOffload, enqueueOffloadThrowsWhenStreamCannotBeHeld)
{
    makeOp(nullptr);
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&hostFn), _));
        EXPECT_CALL(mhip, hipLaunchHostFunc(_, Eq(&async_io_join), _))
            .WillOnce(Throw(Hip::RuntimeError(hipErrorInvalidHandle)));
    }
    ASSERT_THROW(op->enqueueOffload(hostFn, nullptr), Hip::RuntimeError);
    // The host function is queued with nothing to hold the stream, so its work must never start.
    ASSERT_FALSE(op->join());
    EXPECT_CALL(masync_monitor, runTask).Times(0);
    op->offload(work);
    ASSERT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
}

// A pool task must never wait for the submission to finish. The submitting thread can be blocked in
// HIP behind a device synchronize, which waits for the stream, which waits for the task.
TEST_F(AsyncOffload, poolWorkDoesNotWaitForTheSubmittingThread)
{
    makeOp(&slot);
    std::thread worker;
    EXPECT_CALL(masync_monitor, runTask).WillOnce([&worker](auto task) {
        worker = std::thread{std::move(task)};
    });
    // Nothing tells the op that its submission has finished.
    op->offload(work);
    worker.join();
    ASSERT_EQ(op->bytes_transferred_internal, 42);
    ASSERT_EQ(slot, 1U);
}

// An abandoned op must be marked failed before its stream is released: the stream may reach a copy kernel
// next, and the kernel only does nothing if it sees the failure. These tests hold abandon() back with a
// running host function, so the marker they see can only have come from the release path.
struct AsyncOffloadAbandonRace : public AsyncOffload {
    // Starts abandon() on another thread and waits until it has set the flag and is waiting.
    void startAbandon()
    {
        abandoner = std::thread{[this] {
            op->abandon();
            abandon_returned = true;
        }};
        std::this_thread::sleep_for(100ms);
        ASSERT_FALSE(abandon_returned);
    }
    void TearDown() override
    {
        if (abandoner.joinable()) {
            abandoner.join();
        }
    }
    std::thread       abandoner;
    std::atomic<bool> abandon_returned{false};
};

TEST_F(AsyncOffloadAbandonRace, queuedTaskMarksFailureBeforeReleasingTheStream)
{
    makeOp(&slot);
    {
        AsyncCallback host_function{*op};
        holdNextTask();
        op->offload(work);
        startAbandon();

        // The task skips its work. By the time it has released the stream, the op is marked failed.
        held();
        EXPECT_EQ(slot, 1U);
        EXPECT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
        EXPECT_FALSE(abandon_returned);
    }
    abandoner.join();
}

TEST_F(AsyncOffloadAbandonRace, taskAbandonedDuringItsWorkMarksFailureBeforeReleasingTheStream)
{
    static std::atomic<bool> in_work;
    static std::atomic<bool> finish_work;
    in_work     = false;
    finish_work = false;
    makeOp(&slot);
    std::thread worker;
    {
        AsyncCallback host_function{*op};
        EXPECT_CALL(masync_monitor, runTask).WillOnce([&worker](auto task) {
            worker = std::thread{std::move(task)};
        });
        op->offload([](AsyncOp *running_op) {
            in_work = true;
            while (!finish_work) {
                std::this_thread::sleep_for(1ms);
            }
            running_op->bytes_transferred_internal = 42;
        });
        while (!in_work) {
            std::this_thread::sleep_for(1ms);
        }
        startAbandon();

        finish_work = true;
        worker.join();
        EXPECT_EQ(slot, 1U);
        EXPECT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
        EXPECT_FALSE(abandon_returned);
    }
    abandoner.join();
}

TEST_F(AsyncOffloadAbandonRace, stageWithoutWorkMarksFailureBeforeReleasingTheStream)
{
    makeOp(&slot);
    op->bytes_transferred_internal = 4096;
    {
        AsyncCallback host_function{*op};
        startAbandon();

        op->offload(nullptr);
        EXPECT_EQ(slot, 1U);
        EXPECT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
        EXPECT_FALSE(abandon_returned);
    }
    abandoner.join();
}

TEST_F(AsyncOffloadAbandonRace, stageWithWorkMarksFailureBeforeReleasingTheStream)
{
    makeOp(&slot);
    op->bytes_transferred_internal = 4096;
    {
        AsyncCallback host_function{*op};
        startAbandon();

        EXPECT_CALL(masync_monitor, runTask).Times(0);
        op->offload(work);
        EXPECT_EQ(slot, 1U);
        EXPECT_EQ(op->bytes_transferred_internal, -hipFileInternalError);
        EXPECT_FALSE(abandon_returned);
    }
    abandoner.join();
}

// A stage of an op that wasn't abandoned leaves its result alone when it has no work to do.
TEST_F(AsyncOffload, stageWithoutWorkKeepsTheResultOfALiveOp)
{
    makeOp(&slot);
    op->bytes_transferred_internal = 4096;
    op->offload(nullptr);
    ASSERT_EQ(slot, 1U);
    ASSERT_EQ(op->bytes_transferred_internal, 4096);
}

// A host function may be reading or writing the caller's memory, so a failed submission must not
// return to the caller while one is running.
TEST_F(AsyncOffload, abandonWaitsForRunningHostFunction)
{
    makeOp(nullptr);
    std::atomic<bool> in_callback{false};
    std::atomic<bool> finish_callback{false};
    std::thread       host_function{[&] {
        AsyncCallback callback{*op};
        EXPECT_TRUE(callback.live());
        in_callback = true;
        while (!finish_callback) {
            std::this_thread::sleep_for(1ms);
        }
    }};
    while (!in_callback) {
        std::this_thread::sleep_for(1ms);
    }

    std::atomic<bool> abandoned{false};
    std::thread       abandoner{[&] {
        op->abandon();
        abandoned = true;
    }};
    std::this_thread::sleep_for(100ms);
    EXPECT_FALSE(abandoned);

    finish_callback = true;
    host_function.join();
    abandoner.join();
    ASSERT_TRUE(abandoned);
}

TEST_F(AsyncOffload, hostFunctionOfAnAbandonedOpIsNotLive)
{
    makeOp(nullptr);
    op->abandon();
    AsyncCallback callback{*op};
    ASSERT_FALSE(callback.live());
}

TEST_F(AsyncOffload, hostFunctionWaitsForPoolTask)
{
    makeOp(nullptr);
    holdNextTask();
    op->offload(work);

    std::atomic<bool> entered{false};
    std::thread       host_function{[&] {
        AsyncCallback callback{*op};
        entered = true;
    }};
    std::this_thread::sleep_for(100ms);
    EXPECT_FALSE(entered);

    held();
    host_function.join();
    ASSERT_EQ(op->bytes_transferred_internal, 42);
}

TEST_F(AsyncOffload, cleanupLeavesCallerMemoryAloneWhenAbandoned)
{
    makeOp(nullptr);
    op->bytes_transferred_internal = 1000;
    op->abandon();
    EXPECT_CALL(masync_monitor, completeOp);
    async_io_cleanup(op.get());
    ASSERT_EQ(bytes_transferred, 0);
}

TEST(HipFileAsyncMonitorPool, runTaskRunsEveryTaskBeforeDestruction)
{
    constexpr int    n_tasks{200};
    std::atomic<int> ran{0};
    {
        AsyncMonitor monitor;
        for (int i{0}; i < n_tasks; ++i) {
            monitor.runTask([&ran] { ran.fetch_add(1); });
        }
    }
    ASSERT_EQ(ran.load(), n_tasks);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
