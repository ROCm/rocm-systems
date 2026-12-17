/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * These tests are integration-level tests against the hipFile API.
 * They should test that the various hipFile modules are compatible with
 * one another. Running IO is not intended to be guaranteed to run here.
 *
 * All tests in this file are expected to pass on a CPU-only node.
 */

#include "backend.h"
#include "batch/batch.h"
#include "context.h"
#include "file.h"
#include "hip.h"
#include "hipfile.h"
#include "hipfile-private.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "invalid-enum.h"
#include "io.h"
#include "mbackend.h"
#include "mbatch.h"
#include "mbuffer.h"
#include "mfile.h"
#include "mhip.h"
#include "mmountinfo.h"
#include "mstate.h"
#include "mstats.h"
#include "msys.h"
#include "state.h"
#include "stats.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <format>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/types.h>
#include <syslog.h>
#include <system_error>
#include <type_traits>
#include <vector>

using namespace hipFile;
using namespace std;
using namespace testing;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

struct HipFileUnit : public HipFileUnopened {
    StrictMock<MDriverState>             mock_state;
    std::shared_ptr<StrictMock<MBuffer>> batch_buffer;
    std::shared_ptr<StrictMock<MFile>>   batch_file;
    int                                  batch_cookie{};

    void SetUp() override
    {
        setUpBatchMocks();
    }

    /// @brief Create the registered buffer and file that batch parameters refer to.
    ///
    /// The buffer is one byte long, so any non-zero offset or size greater
    /// than one is out of range.
    void setUpBatchMocks()
    {
        batch_buffer = std::make_shared<StrictMock<MBuffer>>();
        EXPECT_CALL(*batch_buffer, getBuffer).WillRepeatedly(Return(reinterpret_cast<void *>(0x123)));
        EXPECT_CALL(*batch_buffer, getLength).WillRepeatedly(Return(1));

        batch_file = std::make_shared<StrictMock<MFile>>();
        EXPECT_CALL(*batch_file, handle).WillRepeatedly(Return(batch_file.get()));
    }

    /// @brief Build a valid batch parameter referring to the fixture mocks.
    hipFileIOParams_t makeBatchParam()
    {
        hipFileIOParams_t param{};
        param.u.batch.devPtr_base = batch_buffer->getBuffer();
        param.u.batch.size        = 1;
        param.fh                  = batch_file->handle();
        param.mode                = hipFileBatch;
        param.opcode              = hipFileBatchRead;
        param.cookie              = &batch_cookie;
        return param;
    }

    void expectBatchLookup(const hipFileIOParams_t &param)
    {
        EXPECT_CALL(mock_state, getFileAndBuffer(param.fh, param.u.batch.devPtr_base))
            .WillOnce(Return(file_buffer_pair{batch_file, batch_buffer}));
    }

    /// @brief Create a mock batch context with the given capacity.
    static std::shared_ptr<StrictMock<MBatchContext>>
    makeBatchContext(unsigned capacity = IBatchContext::MAX_SIZE)
    {
        auto context = std::make_shared<StrictMock<MBatchContext>>();
        EXPECT_CALL(*context, getCapacity).WillRepeatedly(Return(capacity));
        return context;
    }

    /// @brief Match a span that views exactly the same events as expected.
    static auto viewsEvents(std::span<hipFileIOEvents_t> expected)
    {
        return Truly([expected](std::span<hipFileIOEvents_t> events) {
            return events.data() == expected.data() && events.size() == expected.size();
        });
    }
};

TEST_F(HipFileUnit, TestHipFileBatchIOSetupSuccess)
{
    hipFileBatchHandle_t b_handle          = nullptr;
    hipFileBatchHandle_t expected_b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);

    EXPECT_CALL(mock_state, createBatchContext).WillOnce(Return(expected_b_handle));

    auto result = hipFileBatchIOSetUp(&b_handle, 1);
    EXPECT_EQ(result, HIPFILE_SUCCESS);
    EXPECT_EQ(b_handle, expected_b_handle);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSetupBadArgument)
{
    hipFileBatchHandle_t b_handle = nullptr;

    EXPECT_CALL(mock_state, createBatchContext).WillOnce(Throw(std::invalid_argument("")));

    auto result = hipFileBatchIOSetUp(&b_handle, 0);
    EXPECT_EQ(result, HIPFILE_INVALID_VALUE);
    EXPECT_EQ(b_handle, nullptr);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSetupNullptrHandle)
{
    auto result = hipFileBatchIOSetUp(nullptr, 1);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitSuccess)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).WillOnce([this](BatchOperations ops) {
        ASSERT_EQ(ops.size(), 1);
        EXPECT_EQ(ops[0]->event().cookie, &batch_cookie);
        EXPECT_EQ(ops[0]->event().status, hipFileWaiting);
    });

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_SUCCESS);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitBadHandle)
{
    hipFileBatchHandle_t                       b_handle = nullptr;
    hipFileIOParams_t                          io_param;
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Throw(InvalidBatchHandle()));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto           result          = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    hipFileError_t expected_result = {hipFileInvalidValue, hipSuccess};
    ASSERT_EQ(result, expected_result);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitBadArgument)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).WillOnce(Throw(std::invalid_argument("")));

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitBatchFull)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).WillOnce(Throw(BatchFull()));

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HipFileOpError(hipFileBatchFull));
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitAtCapacity)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::array<hipFileIOParams_t, 2>           io_params{io_param, io_param};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext(io_params.size());

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer(io_param.fh, io_param.u.batch.devPtr_base))
        .Times(2)
        .WillRepeatedly(Return(file_buffer_pair{batch_file, batch_buffer}));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).WillOnce([](BatchOperations ops) {
        EXPECT_EQ(ops.size(), 2);
    });

    auto result = hipFileBatchIOSubmit(b_handle, io_params.size(), io_params.data(), 0);
    ASSERT_EQ(result, HIPFILE_SUCCESS);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitReadsEveryRequestInOrder)
{
    hipFileBatchHandle_t             b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    std::array<int, 3>               cookies{};
    std::array<hipFileIOParams_t, 3> io_params{makeBatchParam(), makeBatchParam(), makeBatchParam()};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    for (size_t i = 0; i < io_params.size(); i++) {
        io_params[i].cookie = &cookies[i];
    }

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer(batch_file->handle(), batch_buffer->getBuffer()))
        .Times(io_params.size())
        .WillRepeatedly(Return(file_buffer_pair{batch_file, batch_buffer}));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).WillOnce([&cookies](BatchOperations ops) {
        ASSERT_EQ(ops.size(), cookies.size());
        for (size_t i = 0; i < ops.size(); i++) {
            EXPECT_EQ(ops[i]->event().cookie, &cookies[i]);
        }
    });

    auto result = hipFileBatchIOSubmit(b_handle, io_params.size(), io_params.data(), 0);
    ASSERT_EQ(result, HIPFILE_SUCCESS);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitExceedsCapacity)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::array<hipFileIOParams_t, 2>           io_params{io_param, io_param};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext(io_params.size() - 1);

    // The submission is rejected before any request is read.
    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer).Times(0);
    EXPECT_CALL(*mock_b_context, submitOperations).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, io_params.size(), io_params.data(), 0);
    ASSERT_EQ(result, HipFileOpError(hipFileBatchFull));
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitInvalidOperation)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    io_param.u.batch.file_offset                              = -1;

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitNegativeBufferOffset)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    io_param.u.batch.devPtr_offset                            = -1;

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitBufferOffsetTooLarge)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    // The mocked buffer is one byte long, so any offset is past its end.
    io_param.u.batch.devPtr_offset = 1;

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitIOSizeTooLarge)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    // The mocked buffer is one byte long.
    io_param.u.batch.size = 2;

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitInvalidOpcode)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    io_param.opcode = invalidEnum<hipFileOpcode_t>(maxEnum<hipFileOpcode_t>());

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitInvalidMode)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    io_param.mode = invalidEnum<hipFileBatchMode_t>(maxEnum<hipFileBatchMode_t>());

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    expectBatchLookup(io_param);
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitInvalidSecondOperationDoesNotSubmit)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::array<hipFileIOParams_t, 2>           io_params{io_param, io_param};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();
    io_params[1].u.batch.file_offset                          = -1;

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer(io_param.fh, io_param.u.batch.devPtr_base))
        .Times(2)
        .WillRepeatedly(Return(file_buffer_pair{batch_file, batch_buffer}));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, io_params.size(), io_params.data(), 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitFileNotRegistered)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer(io_param.fh, io_param.u.batch.devPtr_base))
        .WillOnce(Throw(FileNotRegistered()));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HipFileOpError(hipFileHandleNotRegistered));
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitDriverNotInitialized)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer(io_param.fh, io_param.u.batch.devPtr_base))
        .WillOnce(Throw(DriverNotInitialized()));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HipFileOpError(hipFileDriverNotInitialized));
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitInvalidMemoryType)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t                          io_param = makeBatchParam();
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(mock_state, getFileAndBuffer(io_param.fh, io_param.u.batch.devPtr_base))
        .WillOnce(Throw(InvalidMemoryType()));
    EXPECT_CALL(*mock_b_context, submitOperations(_)).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 1, &io_param, 0);
    ASSERT_EQ(result, HipFileOpError(hipFileHipMemoryTypeInvalid));
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitNullptrParams)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = makeBatchContext();

    // With a nullptr iocbp, the API must reject the call before
    // ever reaching the batch context (avoids dereferencing the nullptr).
    EXPECT_CALL(mock_state, getBatchContext).Times(0);
    EXPECT_CALL(*mock_b_context, submitOperations).Times(0);

    auto           result          = hipFileBatchIOSubmit(b_handle, 1, nullptr, 0);
    hipFileError_t expected_result = {hipFileInvalidValue, hipSuccess};
    ASSERT_EQ(result, expected_result);
}

TEST_F(HipFileUnit, TestHipFileBatchIOSubmitZeroRequests)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOParams_t    io_param;

    EXPECT_CALL(mock_state, getBatchContext).Times(0);

    auto result = hipFileBatchIOSubmit(b_handle, 0, &io_param, 0);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusUnknownHandle)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned                                   nr       = 1;
    hipFileIOEvents_t                          event{};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Throw(InvalidBatchHandle()));
    EXPECT_CALL(*mock_b_context, getStatus).Times(0);

    auto result = hipFileBatchIOGetStatus(b_handle, 1, &nr, &event, nullptr);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusNullNumEvents)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    hipFileIOEvents_t    event{};

    EXPECT_CALL(mock_state, getBatchContext).Times(0);

    auto result = hipFileBatchIOGetStatus(b_handle, 0, nullptr, &event, nullptr);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusNullEventsWithCapacity)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned             nr       = 1;

    EXPECT_CALL(mock_state, getBatchContext).Times(0);

    auto result = hipFileBatchIOGetStatus(b_handle, 0, &nr, nullptr, nullptr);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusZeroCapacityWithMinimum)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned             nr       = 0;
    hipFileIOEvents_t    event{};

    EXPECT_CALL(mock_state, getBatchContext).Times(0);

    auto result = hipFileBatchIOGetStatus(b_handle, 1, &nr, &event, nullptr);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusMinimumExceedsCapacity)
{
    hipFileBatchHandle_t             b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned                         nr       = 1;
    std::array<hipFileIOEvents_t, 1> events{};

    EXPECT_CALL(mock_state, getBatchContext).Times(0);

    auto result = hipFileBatchIOGetStatus(b_handle, 2, &nr, events.data(), nullptr);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusSuccess)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned                                   nr       = 2;
    std::array<hipFileIOEvents_t, 2>           events{};
    struct timespec                            timeout {};
    BatchDeadline                              deadline;
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    // The span must view the caller's whole buffer, and nr must come from the return value
    EXPECT_CALL(*mock_b_context, getStatus(1, viewsEvents(events), _))
        .WillOnce(DoAll(SaveArg<2>(&deadline),
                        Invoke([](unsigned, std::span<hipFileIOEvents_t> io_events, BatchDeadline) {
                            io_events[0].status = hipFileComplete;
                            io_events[0].ret    = 7;
                            return 1U;
                        })));

    const auto before = std::chrono::steady_clock::now();
    auto       result = hipFileBatchIOGetStatus(b_handle, 1, &nr, events.data(), &timeout);
    const auto after  = std::chrono::steady_clock::now();
    ASSERT_EQ(result, HIPFILE_SUCCESS);
    ASSERT_EQ(nr, 1);
    ASSERT_EQ(events[0].status, hipFileComplete);
    ASSERT_EQ(events[0].ret, 7);

    // A zero timeout becomes a deadline that has already elapsed by the time it is waited on.
    ASSERT_TRUE(deadline.has_value());
    ASSERT_GE(*deadline, before);
    ASSERT_LE(*deadline, after);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusNullTimeoutHasNoDeadline)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned                                   nr       = 1;
    hipFileIOEvents_t                          event{};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, getStatus(1, viewsEvents(std::span{&event, 1}), Eq(BatchDeadline{})))
        .WillOnce(Return(0));

    auto result = hipFileBatchIOGetStatus(b_handle, 1, &nr, &event, nullptr);
    ASSERT_EQ(result, HIPFILE_SUCCESS);
    ASSERT_EQ(nr, 0);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusInvalidTimeout)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned             nr       = 1;
    hipFileIOEvents_t    event{};
    struct timespec      timeout {
        0, -1
    };
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, getStatus).Times(0);

    auto result = hipFileBatchIOGetStatus(b_handle, 1, &nr, &event, &timeout);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusBadArgument)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned                                   nr       = 1;
    hipFileIOEvents_t                          event{};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, getStatus).WillOnce(Throw(std::invalid_argument("")));

    auto result = hipFileBatchIOGetStatus(b_handle, 1, &nr, &event, nullptr);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOGetStatusUnexpectedException)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    unsigned                                   nr       = 1;
    hipFileIOEvents_t                          event{};
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, getStatus).WillOnce(Throw(std::runtime_error("test error")));

    auto result = hipFileBatchIOGetStatus(b_handle, 1, &nr, &event, nullptr);
    ASSERT_EQ(result, HipFileOpError(hipFileInternalError));
}

TEST_F(HipFileUnit, TestHipFileBatchIOCancelUnknownHandle)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Throw(InvalidBatchHandle()));
    EXPECT_CALL(*mock_b_context, cancelOperations).Times(0);

    auto result = hipFileBatchIOCancel(b_handle);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOCancelSuccess)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, cancelOperations);

    auto result = hipFileBatchIOCancel(b_handle);
    ASSERT_EQ(result, HIPFILE_SUCCESS);
}

TEST_F(HipFileUnit, TestHipFileBatchIOCancelBadArgument)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, cancelOperations).WillOnce(Throw(std::invalid_argument("")));

    auto result = hipFileBatchIOCancel(b_handle);
    ASSERT_EQ(result, HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileUnit, TestHipFileBatchIOCancelUnexpectedException)
{
    hipFileBatchHandle_t                       b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);
    std::shared_ptr<StrictMock<MBatchContext>> mock_b_context = std::make_shared<StrictMock<MBatchContext>>();

    EXPECT_CALL(mock_state, getBatchContext(b_handle)).WillOnce(Return(mock_b_context));
    EXPECT_CALL(*mock_b_context, cancelOperations).WillOnce(Throw(std::runtime_error("test error")));

    auto result = hipFileBatchIOCancel(b_handle);
    ASSERT_EQ(result, HipFileOpError(hipFileInternalError));
}

TEST_F(HipFileUnit, TestHipFileBatchIODestroySuccess)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);

    EXPECT_CALL(mock_state, destroyBatchContext(b_handle));

    ASSERT_NO_THROW(hipFileBatchIODestroy(b_handle));
}

TEST_F(HipFileUnit, TestHipFileBatchIODestroyUnknownHandle)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);

    EXPECT_CALL(mock_state, destroyBatchContext(b_handle)).WillOnce(Throw(InvalidBatchHandle()));

    ASSERT_NO_THROW(hipFileBatchIODestroy(b_handle));
}

TEST_F(HipFileUnit, TestHipFileBatchIODestroyBadArgument)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);

    EXPECT_CALL(mock_state, destroyBatchContext(b_handle)).WillOnce(Throw(std::invalid_argument("")));

    ASSERT_NO_THROW(hipFileBatchIODestroy(b_handle));
}

TEST_F(HipFileUnit, TestHipFileBatchIODestroyUnexpectedException)
{
    hipFileBatchHandle_t b_handle = reinterpret_cast<hipFileBatchHandle_t>(0x12345678);

    EXPECT_CALL(mock_state, destroyBatchContext(b_handle)).WillOnce(Throw(std::runtime_error("test error")));

    ASSERT_NO_THROW(hipFileBatchIODestroy(b_handle));
}

/// @brief Test hipFileIO function
struct HipFileIoParam : public TestWithParam<IoType> {
    hipFileHandle_t                  file_handle{};
    void                            *bufptr{reinterpret_cast<void *>(0xDEC0DE)};
    size_t                           buflen{4096};
    const void                      *unreg_bufptr{reinterpret_cast<void *>(0xFACEFEED)};
    shared_ptr<StrictMock<MBackend>> mbackend{make_shared<StrictMock<MBackend>>()};
    vector<shared_ptr<Backend>>      mbackends{mbackend};
    vector<hipMemoryType>            unsupported_memory_types;

    HipFileIoParam()
    {
        {
            StrictMock<MSys>            msys;
            StrictMock<MLibMountHelper> mlmh;
            expect_file_registration(msys, mlmh);
            file_handle = Context<DriverState>::get()->registerFile(0x0BADCAFE);
        }

        {
            StrictMock<MHip> mhip;
            expect_buffer_registration(mhip, hipMemoryTypeDevice);
            Context<DriverState>::get()->registerBuffer(bufptr, buflen, 0);
        }

        vector supported_memory_types = set_union(SupportedFastpathMemoryTypes, SupportedHostMemoryTypes);
        unsupported_memory_types      = set_difference(KnownHipMemoryTypes, supported_memory_types);
    }
};

TEST_P(HipFileIoParam, HipFileIoHandlesHipPointerGetAttributesError)
{
    StrictMock<MHip> mhip;
    EXPECT_CALL(mhip, hipPointerGetAttributes).WillOnce(testing::Throw(Hip::RuntimeError(hipErrorUnknown)));
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, unreg_bufptr, 0, 0, 0, mbackends), -hipFileHipDriverError);
}

TEST_P(HipFileIoParam, HipFileIoHandlesUnsupportedHipMemoryType)
{
    for (const auto memoryType : unsupported_memory_types) {
        StrictMock<MHip>      mhip;
        hipPointerAttribute_t attrs{};
        attrs.type = memoryType;
        EXPECT_CALL(mhip, hipPointerGetAttributes).WillOnce(testing::Return(attrs));
        ASSERT_EQ(hipFileIo(GetParam(), file_handle, unreg_bufptr, 0, 0, 0, mbackends),
                  -static_cast<ssize_t>(hipFileHipMemoryTypeInvalid));
    }
}

TEST_P(HipFileIoParam, HipFileIoHandlesInvalidFileHandle)
{
    auto invalid_handle{reinterpret_cast<hipFileHandle_t>(0xdeadbeef)};
    ASSERT_EQ(hipFileIo(GetParam(), invalid_handle, bufptr, 0, 0, 0, mbackends), -hipFileHandleNotRegistered);
}

TEST_P(HipFileIoParam, HipFileIoHandlesSysRuntimeError)
{
    EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
    EXPECT_CALL(*mbackend, io).WillOnce(Throw(std::system_error(EBADFD, std::generic_category())));
    errno = 0;
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, bufptr, buflen, 0, 0, mbackends), -1);
    ASSERT_EQ(errno, EBADFD);
}

TEST_P(HipFileIoParam, HipFileIoHandlesHipRuntimeError)
{
    EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
    EXPECT_CALL(*mbackend, io).WillOnce(Throw(Hip::RuntimeError(hipErrorUnknown)));
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, bufptr, buflen, 0, 0, mbackends), -hipFileHipDriverError);
}

TEST_P(HipFileIoParam, HipFileIoHandlesInvalidArgumentError)
{
    EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
    EXPECT_CALL(*mbackend, io).WillOnce(Throw(std::invalid_argument("")));
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, bufptr, buflen, 0, 0, mbackends), -hipFileInvalidValue);
}

TEST_P(HipFileIoParam, HipFileIoHandlesBackendDisabled)
{
    EXPECT_CALL(*mbackend, score).WillOnce(Return(1));
    EXPECT_CALL(*mbackend, io).WillOnce(Throw(BackendDisabled()));
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, bufptr, buflen, 0, 0, mbackends), -hipFileInternalError);
}

// The backend is a StrictMock with no expectations, so scoring it fails the test
TEST_P(HipFileIoParam, HipFileIoRejectsBufferOffsetPastTheBufferWithoutScoring)
{
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, bufptr, 1, 0, static_cast<hoff_t>(buflen), mbackends),
              -hipFileInvalidValue);
}

TEST_P(HipFileIoParam, HipFileIoRejectsSizePastTheBufferWithoutScoring)
{
    ASSERT_EQ(hipFileIo(GetParam(), file_handle, bufptr, buflen, 0, 1, mbackends), -hipFileInvalidValue);
}

INSTANTIATE_TEST_SUITE_P(HipFileIo, HipFileIoParam, Values(IoType::Read, IoType::Write));

struct HipFileIoBackendSelectionParam : public ::testing::TestWithParam<IoType> {

    IoType                                io_type;
    hipFileHandle_t                       handle;
    void                                 *buffer;
    size_t                                io_size;
    hoff_t                                file_offset;
    hoff_t                                buffer_offset;
    int                                   flags;
    size_t                                buffer_length;
    std::shared_ptr<StrictMock<MFile>>    mfile;
    std::shared_ptr<StrictMock<MBuffer>>  mbuffer;
    std::shared_ptr<StrictMock<MBackend>> mbe1;
    std::shared_ptr<StrictMock<MBackend>> mbe2;
    std::shared_ptr<StrictMock<MBackend>> mbe3;
    StrictMock<MDriverState>              mds;

    HipFileIoBackendSelectionParam()
        : io_type{GetParam()}, handle{reinterpret_cast<hipFileHandle_t>(0xBADF00D)},
          buffer{reinterpret_cast<void *>(0xDEADBEEF)}, io_size{1024}, file_offset{32}, buffer_offset{64},
          flags{0}, buffer_length{4096}, mfile{std::make_shared<StrictMock<MFile>>()},
          mbuffer{std::make_shared<StrictMock<MBuffer>>()}, mbe1{std::make_shared<StrictMock<MBackend>>()},
          mbe2{std::make_shared<StrictMock<MBackend>>()}, mbe3{std::make_shared<StrictMock<MBackend>>()}
    {
        EXPECT_CALL(*mbuffer, getLength).WillRepeatedly(Return(buffer_length));
    }
};

TEST_P(HipFileIoBackendSelectionParam, HipFileIoThrowsIfThereAreNoBackends)
{
    auto backends{std::vector<std::shared_ptr<Backend>>()};

    EXPECT_CALL(mds, getFileAndBuffer(handle, buffer)).WillOnce(Return(file_buffer_pair{mfile, mbuffer}));
    EXPECT_CALL(mds, getBackends).WillOnce(Return(std::move(backends)));

    switch (io_type) {
        case IoType::Read:
            ASSERT_EQ(hipFileRead(handle, buffer, io_size, file_offset, buffer_offset),
                      -hipFileInternalError);
            break;
        case IoType::Write:
            ASSERT_EQ(hipFileWrite(handle, buffer, io_size, file_offset, buffer_offset),
                      -hipFileInternalError);
            break;
        default:
            FAIL() << "Unhandled IO Type";
    }
}

TEST_P(HipFileIoBackendSelectionParam, HipFileIoThrowsIfAllBackendsRejectTheIO)
{
    std::vector<std::shared_ptr<Backend>> backends{mbe1, mbe2, mbe3};

    EXPECT_CALL(mds, getFileAndBuffer(handle, buffer)).WillOnce(Return(file_buffer_pair{mfile, mbuffer}));
    EXPECT_CALL(mds, getBackends).WillOnce(Return(std::move(backends)));
    EXPECT_CALL(*mbe1, score(Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
        .WillOnce(Return(-1));
    EXPECT_CALL(*mbe2, score(Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
        .WillOnce(Return(-1));
    EXPECT_CALL(*mbe3, score(Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
        .WillOnce(Return(-1));

    switch (io_type) {
        case IoType::Read:
            ASSERT_EQ(hipFileRead(handle, buffer, io_size, file_offset, buffer_offset),
                      -hipFileInternalError);
            break;
        case IoType::Write:
            ASSERT_EQ(hipFileWrite(handle, buffer, io_size, file_offset, buffer_offset),
                      -hipFileInternalError);
            break;
        default:
            FAIL() << "Unhandled IO Type";
    }
}

TEST_P(HipFileIoBackendSelectionParam, HipFileIoIssuesIoToHighestScoringBackend)
{
    std::vector<std::shared_ptr<Backend>> backends{mbe1, mbe2, mbe3};

    EXPECT_CALL(mds, getFileAndBuffer(handle, buffer)).WillOnce(Return(file_buffer_pair{mfile, mbuffer}));
    EXPECT_CALL(mds, getBackends).WillOnce(Return(std::move(backends)));
    EXPECT_CALL(*mbe1, score(Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
        .WillOnce(Return(0));
    EXPECT_CALL(*mbe2, score(Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
        .WillOnce(Return(2));
    EXPECT_CALL(*mbe3, score(Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
        .WillOnce(Return(1));

    switch (io_type) {
        case IoType::Read:
            EXPECT_CALL(*mbe2,
                        io(Eq(IoType::Read), Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
                .WillOnce(Return(io_size));
            ASSERT_EQ(hipFileRead(handle, buffer, io_size, file_offset, buffer_offset), io_size);
            break;
        case IoType::Write:
            EXPECT_CALL(*mbe2,
                        io(Eq(IoType::Write), Eq(mfile), Eq(mbuffer), io_size, file_offset, buffer_offset))
                .WillOnce(Return(io_size));
            ASSERT_EQ(hipFileWrite(handle, buffer, io_size, file_offset, buffer_offset), io_size);
            break;
        default:
            FAIL() << "Unhandled IO Type";
    }
}

// The backends are StrictMocks with no expectations, so scoring them fails the test
TEST_P(HipFileIoBackendSelectionParam, HipFileIoRejectsIoPastTheBufferWithoutScoring)
{
    std::vector<std::shared_ptr<Backend>> backends{mbe1, mbe2, mbe3};
    const hoff_t                          past_the_end{static_cast<hoff_t>(buffer_length)};

    EXPECT_CALL(mds, getFileAndBuffer(handle, buffer)).WillOnce(Return(file_buffer_pair{mfile, mbuffer}));
    EXPECT_CALL(mds, getBackends).WillOnce(Return(std::move(backends)));

    switch (io_type) {
        case IoType::Read:
            ASSERT_EQ(hipFileRead(handle, buffer, io_size, file_offset, past_the_end), -hipFileInvalidValue);
            break;
        case IoType::Write:
            ASSERT_EQ(hipFileWrite(handle, buffer, io_size, file_offset, past_the_end), -hipFileInvalidValue);
            break;
        default:
            FAIL() << "Unhandled IO Type";
    }
}

// The backends cap an IO at MAX_RW_COUNT before checking it against the
// buffer, so an IO that only fits after the cap still reaches them.
TEST_P(HipFileIoBackendSelectionParam, HipFileIoScoresIoThatFitsTheBufferAfterTheCap)
{
    std::vector<std::shared_ptr<Backend>> backends{mbe1};
    const size_t                          capped_size{getMaxRwCount()};
    const size_t                          large_size{capped_size + 1};

    EXPECT_CALL(*mbuffer, getLength).WillRepeatedly(Return(static_cast<size_t>(buffer_offset) + capped_size));
    EXPECT_CALL(mds, getFileAndBuffer(handle, buffer)).WillOnce(Return(file_buffer_pair{mfile, mbuffer}));
    EXPECT_CALL(mds, getBackends).WillOnce(Return(std::move(backends)));
    EXPECT_CALL(*mbe1, score(Eq(mfile), Eq(mbuffer), large_size, file_offset, buffer_offset))
        .WillOnce(Return(-1));

    switch (io_type) {
        case IoType::Read:
            ASSERT_EQ(hipFileRead(handle, buffer, large_size, file_offset, buffer_offset),
                      -hipFileInternalError);
            break;
        case IoType::Write:
            ASSERT_EQ(hipFileWrite(handle, buffer, large_size, file_offset, buffer_offset),
                      -hipFileInternalError);
            break;
        default:
            FAIL() << "Unhandled IO Type";
    }
}

INSTANTIATE_TEST_SUITE_P(HipFileIoBackendSelection, HipFileIoBackendSelectionParam,
                         ::testing::Values(IoType::Read, IoType::Write));

// ***********************************************************************
//  hipFileGetOpErrorString tests
// ***********************************************************************

TEST(HipFileGetOpErrorString, KnownStatusesHaveTheirOwnStrings)
{
    EXPECT_STREQ(hipFileGetOpErrorString(hipFileSuccess), "hipFile success");
    EXPECT_STREQ(hipFileGetOpErrorString(hipFileInvalidValue), "One or more arguments have an invalid value");
    EXPECT_STREQ(hipFileGetOpErrorString(hipFileAsyncNotSupported), "hipFile async IO is not supported");
}

// Values between the smallest and largest enumerators are inside the enum's
// range of values, so C++ can convert them to the enum. Values outside the
// range are tested in api_trace.cpp, without converting them.
TEST(HipFileGetOpErrorString, StatusesBetweenEnumeratorsAreUnknown)
{
    using status_int_t = std::underlying_type_t<hipFileOpError_t>;

    const std::array<status_int_t, 2> statuses{
        static_cast<status_int_t>(hipFileSuccess) + 1,
        static_cast<status_int_t>(HIPFILE_BASE_ERR) - 1,
    };
    for (const auto status : statuses) {
        EXPECT_STREQ(hipFileGetOpErrorString(invalidEnum<hipFileOpError_t>(status)), "Unknown hipFile error")
            << "status " << status;
    }
}

// ***********************************************************************
//  hipFileGetStatsL1 tests
// ***********************************************************************

struct HipFileGetStatsL1 : public HipFileUnopened {
    Stats                    stats{};
    StrictMock<MStatsServer> mstats{};

    void SetUp() override
    {
        EXPECT_CALL(mstats, getStats).WillRepeatedly(testing::Return(&stats));
        stats.setLevel(StatsLevel::Basic);
    }
};

TEST_F(HipFileGetStatsL1, NullptrReturnsInvalidValue)
{
    EXPECT_EQ(hipFileGetStatsL1(nullptr), HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileGetStatsL1, NullStatsServerReturnsInternalError)
{
    EXPECT_CALL(mstats, getStats).WillRepeatedly(testing::Return(nullptr));
    hipFileStatsLevel1_t out{};
    EXPECT_EQ(hipFileGetStatsL1(&out), HipFileOpError(hipFileInternalError));
}

TEST_F(HipFileGetStatsL1, ZeroWhenNoActivity)
{
    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.read_bytes, 0u);
    EXPECT_EQ(out.write_bytes, 0u);
    EXPECT_EQ(out.read_ops.ok, 0u);
    EXPECT_EQ(out.write_ops.ok, 0u);
}

TEST_F(HipFileGetStatsL1, AggregatesReadBytesAcrossGpusAndBackends)
{
    // GPU 0 fastpath: 100 bytes, 1 op, 1000us
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 100;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        1;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioTimeUs[static_cast<size_t>(IoType::Read)].buckets[0] =
        1000;
    // GPU 1 fallback: 200 bytes, 2 ops, 2000us
    stats.getPerGpuStats(1, StatsBackend::Fallback)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 200;
    stats.getPerGpuStats(1, StatsBackend::Fallback)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        2;
    stats.getPerGpuStats(1, StatsBackend::Fallback)->ioTimeUs[static_cast<size_t>(IoType::Read)].buckets[0] =
        2000;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.read_bytes, 300u);
    EXPECT_EQ(out.read_ops.ok, 3u);
    EXPECT_EQ(out.read_lat_sum_us, 3000u);
}

TEST_F(HipFileGetStatsL1, AggregatesWriteBytesAcrossGpusAndBackends)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Write)]
        .buckets[0] = 512;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Write)].buckets[0] =
        4;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioTimeUs[static_cast<size_t>(IoType::Write)].buckets[0] =
        4000;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.write_bytes, 512u);
    EXPECT_EQ(out.write_ops.ok, 4u);
    EXPECT_EQ(out.write_lat_sum_us, 4000u);
}

TEST_F(HipFileGetStatsL1, AggregatesErrorCounts)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->errorCount[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 3;
    stats.getPerGpuStats(1, StatsBackend::Fallback)
        ->errorCount[static_cast<size_t>(IoType::Write)]
        .buckets[0] = 5;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.read_ops.err, 3u);
    EXPECT_EQ(out.write_ops.err, 5u);
}

TEST_F(HipFileGetStatsL1, PopulatesRegistrationCounters)
{
    stats.getFileRegistrations()   = 7;
    stats.getBufferRegistrations() = 11;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.hdl_register_ops.ok, 7u);
    EXPECT_EQ(out.buf_register_ops.ok, 11u);
}

TEST_F(HipFileGetStatsL1, DerivesAverageLatency)
{
    // 2 reads totalling 200us -> avg 100us
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        2;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioTimeUs[static_cast<size_t>(IoType::Read)].buckets[0] =
        200;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.read_lat_avg_us, 100u);
    EXPECT_EQ(out.write_lat_avg_us, 0u);
}

TEST_F(HipFileGetStatsL1, DerivesBandwidthFromBusyTimeNotLatency)
{
    // 1e6 bytes over 1e6 us of wall-clock busy time -> 1e6 bytes/sec. The summed
    // latency is deliberately half the busy time (as if two IOs overlapped); using
    // it would wrongly report 2e6 bytes/sec. Bandwidth must use the busy time.
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 1000000;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        2;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioTimeUs[static_cast<size_t>(IoType::Read)].buckets[0] =
        2000000;
    stats.busyByType(IoType::Read)->busyUs = 1000000;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.read_bw_bytes_per_sec, 1000000u);
}

TEST_F(HipFileGetStatsL1, ZeroLatencySumLeavesAverageAndBandwidthZero)
{
    // bytes recorded but no time -> no divide-by-zero
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 1000;

    hipFileStatsLevel1_t out{};
    ASSERT_EQ(hipFileGetStatsL1(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.read_lat_avg_us, 0u);
    EXPECT_EQ(out.read_bw_bytes_per_sec, 0u);
}

// ***********************************************************************
//  hipFileGetStatsL2 tests
// ***********************************************************************

struct HipFileGetStatsL2 : public HipFileUnopened {
    Stats                    stats{};
    StrictMock<MStatsServer> mstats{};

    void SetUp() override
    {
        EXPECT_CALL(mstats, getStats).WillRepeatedly(testing::Return(&stats));
        stats.setLevel(StatsLevel::Basic);
    }
};

TEST_F(HipFileGetStatsL2, NullptrReturnsInvalidValue)
{
    EXPECT_EQ(hipFileGetStatsL2(nullptr), HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileGetStatsL2, PopulatesL1BasicFields)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 256;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        1;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioTimeUs[static_cast<size_t>(IoType::Read)].buckets[0] =
        500;

    hipFileStatsLevel2_t out{};
    ASSERT_EQ(hipFileGetStatsL2(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.basic.read_bytes, 256u);
    EXPECT_EQ(out.basic.read_ops.ok, 1u);
    EXPECT_EQ(out.basic.read_lat_sum_us, 500u);
}

TEST_F(HipFileGetStatsL2, SizeHistogramsAreZeroFilled)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 1024;

    hipFileStatsLevel2_t out{};
    ASSERT_EQ(hipFileGetStatsL2(&out), HIPFILE_SUCCESS);
    const std::span read_hist{out.read_size_kb_hist};
    const std::span write_hist{out.write_size_kb_hist};
    for (size_t i = 0; i < read_hist.size(); ++i) {
        EXPECT_EQ(read_hist[i], 0u) << "read_size_kb_hist[" << i << "] should be zero";
    }
    for (size_t i = 0; i < write_hist.size(); ++i) {
        EXPECT_EQ(write_hist[i], 0u) << "write_size_kb_hist[" << i << "] should be zero";
    }
}

// ***********************************************************************
//  hipFileGetStatsL3 tests
// ***********************************************************************

struct HipFileGetStatsL3 : public HipFileUnopened {
    Stats                    stats{};
    StrictMock<MStatsServer> mstats{};
    StrictMock<MHip>         mhip{};

    void SetUp() override
    {
        EXPECT_CALL(mstats, getStats).WillRepeatedly(testing::Return(&stats));
        EXPECT_CALL(mhip, hipDeviceGetUuid).WillRepeatedly(testing::Return(hipUUID{}));
        stats.setLevel(StatsLevel::Basic);
    }
};

TEST_F(HipFileGetStatsL3, NullptrReturnsInvalidValue)
{
    EXPECT_EQ(hipFileGetStatsL3(nullptr), HIPFILE_INVALID_VALUE);
}

TEST_F(HipFileGetStatsL3, NullStatsServerReturnsInternalError)
{
    EXPECT_CALL(mstats, getStats).WillRepeatedly(testing::Return(nullptr));
    hipFileStatsLevel3_t out{};
    EXPECT_EQ(hipFileGetStatsL3(&out), HipFileOpError(hipFileInternalError));
}

TEST_F(HipFileGetStatsL3, ZeroWhenNoActivity)
{
    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.num_gpus, 0u);
    EXPECT_EQ(out.detailed.basic.read_bytes, 0u);
}

TEST_F(HipFileGetStatsL3, PopulatesDetailedL2Fields)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Write)]
        .buckets[0] = 128;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Write)].buckets[0] =
        1;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.detailed.basic.write_bytes, 128u);
}

TEST_F(HipFileGetStatsL3, CountsActiveGpus)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;
    stats.getPerGpuStats(2, StatsBackend::Fallback)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.num_gpus, 2u);
}

TEST_F(HipFileGetStatsL3, PerGpuReadBytesAggregatesBothBackends)
{
    // GPU 0: fastpath 100 bytes, fallback 50 bytes
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0]                                        = 100;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;
    stats.getPerGpuStats(0, StatsBackend::Fallback)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 50;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.per_gpu_stats[0].read_bytes, 150u);
}

TEST_F(HipFileGetStatsL3, LastGpuFillsLastPerGpuEntry)
{
    constexpr size_t lastGpu{HIPFILE_MAX_GPUS - 1};
    stats.getPerGpuStats(lastGpu, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0]                                              = 100;
    stats.getPerGpuStats(lastGpu, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.num_gpus, 1u);
    EXPECT_EQ(out.per_gpu_stats[lastGpu].read_bytes, 100u);
}

TEST_F(HipFileGetStatsL3, FastpathMapsToNvfsAndFallbackMapsToPosix)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        3;
    stats.getPerGpuStats(0, StatsBackend::Fallback)->ioCount[static_cast<size_t>(IoType::Read)].buckets[0] =
        7;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.per_gpu_stats[0].n_nvfs_reads, 3u);
    EXPECT_EQ(out.per_gpu_stats[0].n_posix_reads, 7u);
    EXPECT_EQ(out.per_gpu_stats[0].n_total_reads, 10u);
}

TEST_F(HipFileGetStatsL3, PerGpuUuidPopulated)
{
    hipUUID         uuid{};
    const std::span uuid_bytes{uuid.bytes};
    for (size_t i{}; i < uuid_bytes.size(); ++i) {
        uuid_bytes[i] = static_cast<char>(i + 1);
    }
    EXPECT_CALL(mhip, hipDeviceGetUuid(2)).WillOnce(testing::Return(uuid));

    stats.getPerGpuStats(2, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_TRUE(std::ranges::equal(out.per_gpu_stats[2].uuid, uuid.bytes));
}

TEST_F(HipFileGetStatsL3, PerGpuUuidZeroFilledOnHipError)
{
    const StrictMock<MSys> msys{};

    EXPECT_CALL(mhip, hipDeviceGetUuid(0)).WillOnce(testing::Throw(Hip::RuntimeError{hipErrorInvalidDevice}));
    EXPECT_CALL(
        msys, syslog(LOG_WARNING,
                     AllOf(HasSubstr("UUID of GPU 0"),
                           HasSubstr(std::format("HIP error {}", static_cast<int>(hipErrorInvalidDevice))))));

    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_TRUE(std::ranges::all_of(out.per_gpu_stats[0].uuid, [](char c) { return c == 0; }));
}

TEST_F(HipFileGetStatsL3, PerGpuUnalignedCountsPopulated)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->unalignedCount[static_cast<size_t>(IoType::Read)]  = 4;
    stats.getPerGpuStats(0, StatsBackend::Fallback)->unalignedCount[static_cast<size_t>(IoType::Write)] = 6;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse                                              = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.per_gpu_stats[0].n_unaligned_reads, 4u);
    EXPECT_EQ(out.per_gpu_stats[0].n_unaligned_writes, 6u);
}

TEST_F(HipFileGetStatsL3, PerGpuErrorCountsPopulated)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->errorCount[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 2;
    stats.getPerGpuStats(0, StatsBackend::Fallback)
        ->errorCount[static_cast<size_t>(IoType::Write)]
        .buckets[0]                                        = 9;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.per_gpu_stats[0].n_reads_err, 2u);
    EXPECT_EQ(out.per_gpu_stats[0].n_writes_err, 9u);
}

TEST_F(HipFileGetStatsL3, PerGpuBandwidthDerivedFromBusyTime)
{
    // 1e6 bytes over 1e6 us of this GPU's wall-clock busy time -> 1e6 bytes/sec.
    // The summed latency is twice the busy time (overlapping IO); bandwidth must
    // use the busy time, not the latency.
    stats.getPerGpuStats(0, StatsBackend::Fastpath)
        ->ioSizeBytes[static_cast<size_t>(IoType::Read)]
        .buckets[0] = 1000000;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->ioTimeUs[static_cast<size_t>(IoType::Read)].buckets[0] =
        2000000;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;
    stats.busyByGpuType(0, IoType::Read)->busyUs           = 1000000;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.per_gpu_stats[0].read_bw_bytes_per_sec, 1000000u);
    // The duration field keeps carrying the summed latency.
    EXPECT_EQ(out.per_gpu_stats[0].read_duration_us, 2000000u);
}

TEST_F(HipFileGetStatsL3, InactiveGpuSlotIsZero)
{
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    // GPU 1 was never used — its slot must be zeroed
    EXPECT_EQ(out.per_gpu_stats[1].read_bytes, 0u);
    EXPECT_EQ(out.per_gpu_stats[1].n_total_reads, 0u);
}

TEST_F(HipFileGetStatsL3, BufferRegistrationsReportedOnActiveGpu)
{
    stats.getBufferRegistrations()                         = 5;
    stats.getPerGpuStats(0, StatsBackend::Fastpath)->inUse = 1;

    hipFileStatsLevel3_t out{};
    ASSERT_EQ(hipFileGetStatsL3(&out), HIPFILE_SUCCESS);
    EXPECT_EQ(out.per_gpu_stats[0].n_mmap, 5u);
    EXPECT_EQ(out.per_gpu_stats[0].n_mmap_ok, 5u);
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
