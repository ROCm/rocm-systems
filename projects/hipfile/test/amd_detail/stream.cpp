/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

#include "context.h"
#include "hipfile.h"
#include "hipfile-test.h"
#include "hipfile-warnings.h"
#include "mconfiguration.h"
#include "mhip.h"
#include "msys.h"
#include "state.h"
#include "stream.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <memory>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

using namespace hipFile;

using ::testing::StrictMock;

// Put tests inside the macros to suppress the global constructor
// warnings
HIPFILE_WARN_NO_GLOBAL_CTOR_OFF

static auto
hipFileFlagsPowerSet()
{
    return ::testing::Combine(::testing::Values(0, HIPFILE_STREAM_FIXED_BUF_OFFSET),
                              ::testing::Values(0, HIPFILE_STREAM_FIXED_FILE_OFFSET),
                              ::testing::Values(0, HIPFILE_STREAM_FIXED_FILE_SIZE),
                              ::testing::Values(0, HIPFILE_STREAM_PAGE_ALIGNED_INPUTS));
}

static void
expectStreamBuffer(StrictMock<MConfiguration> &mconfig, StrictMock<MHip> &mhip)
{
    EXPECT_CALL(mconfig, asyncBufferSize)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(1 << 20));
    EXPECT_CALL(mhip, hipHostMalloc)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(reinterpret_cast<void *>(0x1234)));
    EXPECT_CALL(mhip, hipHostGetDevicePointer)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(reinterpret_cast<void *>(0x5678)));
    EXPECT_CALL(mhip, hipHostFree).Times(::testing::AnyNumber());
    EXPECT_CALL(mhip, hipDeviceGetAttribute(hipDeviceAttributeCanUseStreamWaitValue, ::testing::_))
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(0));
}

struct HipFileStream : public ::testing::Test {
    HipFileStream()
    {
        nonnull_stream = reinterpret_cast<hipStream_t>(0x1000);
        expectStreamBuffer(mconfig, mhip);
    }
    // Registers a stream the way DriverState::registerStream() does. A default stream is never registered.
    void registerStream(hipStream_t hip_stream, uint32_t flags)
    {
        if (auto stream = StreamMap::makeRegisteredStream(hip_stream, flags)) {
            stream_map.registerStream(std::move(stream));
        }
    }

    StrictMock<MConfiguration> mconfig;
    StrictMock<MHip>           mhip;
    StrictMock<MSys>           msys;
    hipStream_t                nonnull_stream;
    StreamMap                  stream_map;
};

struct HipFileStreamValidParams
    : public HipFileStream,
      public ::testing::WithParamInterface<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>> {
protected:
    HipFileStreamValidParams() : HipFileStream{}
    {
        auto params = GetParam();
        flags       = std::get<0>(params) | std::get<1>(params) | std::get<2>(params) | std::get<3>(params);
    }
    unsigned flags;
};

TEST_P(HipFileStreamValidParams, register_stream_valid_flags_internal)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    registerStream(nonnull_stream, flags);
    auto stream = stream_map.getStream(nonnull_stream);
    ASSERT_EQ(stream->getHipStream(), nonnull_stream);
}

INSTANTIATE_TEST_SUITE_P(StreamSuite, HipFileStreamValidParams, hipFileFlagsPowerSet());

TEST_F(HipFileStream, get_stream_with_unregistered_stream_works)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    auto stream = stream_map.getStream(nonnull_stream);
    ASSERT_EQ(nonnull_stream, stream->getHipStream());
}

TEST_F(HipFileStream, register_with_invalid_flags_throws)
{
    ASSERT_THROW(registerStream(nonnull_stream, HIPFILE_STREAM_FLAGS_MASK + 1), std::invalid_argument);
}

TEST_F(HipFileStream, register_twice_throws)
{
    EXPECT_CALL(mhip, hipStreamGetDevice).Times(2);
    registerStream(nonnull_stream, 0);
    ASSERT_THROW(registerStream(nonnull_stream, 0), std::invalid_argument);
}

TEST_F(HipFileStream, deregister_with_registered_stream_works)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    registerStream(nonnull_stream, 0);
    stream_map.deregisterStream(nonnull_stream);
}

TEST_F(HipFileStream, deregister_twice_throws)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    registerStream(nonnull_stream, 0);
    stream_map.deregisterStream(nonnull_stream);
    ASSERT_THROW(stream_map.deregisterStream(nonnull_stream), std::invalid_argument);
}

TEST_F(HipFileStream, deregister_with_unregistered_stream_throws)
{
    ASSERT_THROW(stream_map.deregisterStream(nonnull_stream), std::invalid_argument);
}

TEST_F(HipFileStream, register_default_stream_is_noop)
{
    EXPECT_CALL(mhip, hipStreamGetDevice).Times(0);
    EXPECT_CALL(mhip, hipHostMalloc).Times(0);
    for (auto hip_stream : {static_cast<hipStream_t>(nullptr), hipStreamPerThread, hipStreamLegacy}) {
        // A registered stream can't be registered twice, so a second call that succeeds registered nothing.
        registerStream(hip_stream, 0);
        registerStream(hip_stream, 0);
    }
}

TEST_F(HipFileStream, deregister_default_stream_is_noop)
{
    for (auto hip_stream : {static_cast<hipStream_t>(nullptr), hipStreamPerThread, hipStreamLegacy}) {
        stream_map.deregisterStream(hip_stream);
    }
}

// hipStreamLegacy is a handle value, not a stream object, and hipStreamGetDevice() dereferences it.
TEST_F(HipFileStream, legacy_stream_uses_current_device_without_stream_lookup)
{
    EXPECT_CALL(mhip, hipStreamGetDevice).Times(0);
    EXPECT_CALL(mhip, hipGetDevice).WillOnce(::testing::Return(3));
    auto stream = stream_map.getStream(hipStreamLegacy);
    EXPECT_EQ(stream->getHipStream(), hipStreamLegacy);
    EXPECT_EQ(stream->getHipDevice(), 3);
}

TEST_F(HipFileStream, register_buffer_alloc_fails_throws)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(::testing::Return(nullptr));
    ASSERT_THROW(registerStream(nonnull_stream, 0), std::runtime_error);
}

struct HipFileStreamSignalSlot : public HipFileStream {
    void expectWaitValueCapable(int stream_device, int current_device)
    {
        EXPECT_CALL(mhip, hipStreamGetDevice).WillOnce(::testing::Return(stream_device));
        EXPECT_CALL(mhip, hipDeviceGetAttribute(hipDeviceAttributeCanUseStreamWaitValue, stream_device))
            .WillOnce(::testing::Return(1));
        EXPECT_CALL(mhip, hipGetDevice).WillRepeatedly(::testing::Return(current_device));
    }
    uint64_t slot{0xFFFF};
};

TEST_F(HipFileStreamSignalSlot, registered_stream_on_capable_device_gets_zeroed_slot)
{
    expectWaitValueCapable(0, 0);
    EXPECT_CALL(mhip, hipExtMallocWithFlags(sizeof(uint64_t), hipMallocSignalMemory))
        .WillOnce(::testing::Return(&slot));
    registerStream(nonnull_stream, 0);
    auto stream = stream_map.getStream(nonnull_stream);
    ASSERT_EQ(stream->signalSlot(), &slot);
    ASSERT_EQ(slot, 0U);

    EXPECT_CALL(mhip, hipFree(&slot));
    stream_map.deregisterStream(nonnull_stream);
    stream.reset();
}

TEST_F(HipFileStreamSignalSlot, slot_is_allocated_and_freed_on_the_streams_device)
{
    expectWaitValueCapable(1, 0);
    {
        ::testing::InSequence seq;
        EXPECT_CALL(mhip, hipSetDevice(1));
        EXPECT_CALL(mhip, hipExtMallocWithFlags).WillOnce(::testing::Return(&slot));
        EXPECT_CALL(mhip, hipSetDevice(0));
        EXPECT_CALL(mhip, hipSetDevice(1));
        EXPECT_CALL(mhip, hipFree(&slot));
        EXPECT_CALL(mhip, hipSetDevice(0));
    }
    registerStream(nonnull_stream, 0);
    stream_map.deregisterStream(nonnull_stream);
}

TEST_F(HipFileStreamSignalSlot, registered_stream_on_incapable_device_has_no_slot)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    registerStream(nonnull_stream, 0);
    ASSERT_EQ(stream_map.getStream(nonnull_stream)->signalSlot(), nullptr);
}

TEST_F(HipFileStreamSignalSlot, unregistered_stream_has_no_slot)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipDeviceGetAttribute).Times(0);
    ASSERT_EQ(stream_map.getStream(nonnull_stream)->signalSlot(), nullptr);
}

TEST_F(HipFileStreamSignalSlot, slot_alloc_failure_throws_and_frees_buffer)
{
    expectWaitValueCapable(0, 0);
    EXPECT_CALL(mhip, hipExtMallocWithFlags)
        .WillOnce(::testing::Throw(Hip::RuntimeError(hipErrorOutOfMemory)));
    EXPECT_CALL(mhip, hipHostFree).Times(1);
    ASSERT_THROW(registerStream(nonnull_stream, 0), Hip::RuntimeError);
}

TEST_F(HipFileStreamSignalSlot, slot_free_failure_logs)
{
    expectWaitValueCapable(0, 0);
    EXPECT_CALL(mhip, hipExtMallocWithFlags).WillOnce(::testing::Return(&slot));
    registerStream(nonnull_stream, 0);
    EXPECT_CALL(mhip, hipFree).WillOnce(::testing::Throw(Hip::RuntimeError(hipErrorInvalidValue)));
    EXPECT_CALL(msys, syslog);
    stream_map.deregisterStream(nonnull_stream);
}

TEST_F(HipFileStreamSignalSlot, signal_targets_count_up_from_one)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    registerStream(nonnull_stream, 0);
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    ASSERT_EQ(stream->nextSignalTarget(), 1U);
    ASSERT_EQ(stream->nextSignalTarget(), 2U);
}

TEST(HipFileStreamDestructor, buffer_free_failure_logs)
{
    StrictMock<MConfiguration> mconfig;
    StrictMock<MHip>           mhip;
    StrictMock<MSys>           msys;
    EXPECT_CALL(mconfig, asyncBufferSize)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(1 << 20));
    EXPECT_CALL(mhip, hipHostMalloc)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(reinterpret_cast<void *>(0x1234)));
    EXPECT_CALL(mhip, hipHostGetDevicePointer)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Return(reinterpret_cast<void *>(0x5678)));
    EXPECT_CALL(mhip, hipHostFree)
        .Times(::testing::AnyNumber())
        .WillRepeatedly(::testing::Throw(Hip::RuntimeError(hipErrorInvalidValue)));
    EXPECT_CALL(mhip, hipDeviceGetAttribute).WillRepeatedly(::testing::Return(0));
    EXPECT_CALL(msys, syslog);
    {
        StreamMap stream_map;
        EXPECT_CALL(mhip, hipStreamGetDevice);
        stream_map.registerStream(StreamMap::makeRegisteredStream(reinterpret_cast<hipStream_t>(0x1000), 0));
        stream_map.deregisterStream(reinterpret_cast<hipStream_t>(0x1000));
    }
}

TEST(HipFileStreamDestructor, destructor_with_streams_in_use_logs)
{
    StrictMock<MConfiguration> mconfig;
    StrictMock<MHip>           mhip;
    StrictMock<MSys>           msys;
    std::shared_ptr<IStream>   stream;
    expectStreamBuffer(mconfig, mhip);
    {
        StreamMap stream_map;
        EXPECT_CALL(mhip, hipStreamGetDevice);
        stream_map.registerStream(StreamMap::makeRegisteredStream(reinterpret_cast<hipStream_t>(0x1000), 0));
        EXPECT_CALL(msys, syslog);
        stream = stream_map.getStream(reinterpret_cast<hipStream_t>(0x1000));
    }
}

struct HipFileStreamExternal : public HipFileOpened {
    HipFileStreamExternal()
    {
        nonnull_stream = reinterpret_cast<hipStream_t>(0x1000);
        expectStreamBuffer(mconfig, mhip);
    }
    StrictMock<MConfiguration> mconfig;
    StrictMock<MHip>           mhip;
    StrictMock<MSys>           msys;
    hipStream_t                nonnull_stream;
};

TEST_F(HipFileStreamExternal, register_and_deregister_with_valid_stream_works)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    ASSERT_EQ(hipFileStreamRegister(nonnull_stream, 0), HIPFILE_SUCCESS);
    ASSERT_EQ(hipFileStreamDeregister(nonnull_stream), HIPFILE_SUCCESS);
}

TEST_F(HipFileStreamExternal, deregister_exception_returns_error)
{
    ASSERT_EQ(hipFileStreamDeregister(nonnull_stream), HipFileOpError(hipFileInvalidValue));
}

TEST_F(HipFileStreamExternal, register_and_deregister_default_stream_succeed)
{
    for (auto hip_stream : {static_cast<hipStream_t>(nullptr), hipStreamPerThread, hipStreamLegacy}) {
        ASSERT_EQ(hipFileStreamRegister(hip_stream, 0), HIPFILE_SUCCESS);
        ASSERT_EQ(hipFileStreamDeregister(hip_stream), HIPFILE_SUCCESS);
    }
}

// Waits up to a few seconds for flag to become true, without blocking forever if it never does
static bool
waitFor(const std::atomic<bool> &flag)
{
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!flag && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return flag;
}

TEST_F(HipFileStreamExternal, register_stream_with_invalid_flags_returns_invalid_value)
{
    ASSERT_EQ(hipFileStreamRegister(nonnull_stream, HIPFILE_STREAM_FLAGS_MASK + 1),
              HipFileOpError(hipFileInvalidValue));
    ASSERT_EQ(hipFileStreamDeregister(nonnull_stream), HipFileOpError(hipFileInvalidValue));
}

TEST_F(HipFileStreamExternal, register_stream_does_not_hold_state_lock_across_hip_calls)
{
    // Another thread takes the state lock while registration is in a HIP call
    std::atomic<bool> locked{false};
    bool              locked_during_hip_call{false};
    std::thread       other;
    EXPECT_CALL(mhip, hipStreamGetDevice(nonnull_stream)).WillOnce([&](hipStream_t) {
        other = std::thread{[&] {
            (void)Context<DriverState>::get()->getRefCount();
            locked = true;
        }};
        // If registration holds the state lock, the other thread can't take it until registration finishes
        locked_during_hip_call = waitFor(locked);
        return 0;
    });
    EXPECT_EQ(hipFileStreamRegister(nonnull_stream, 0), HIPFILE_SUCCESS);
    if (other.joinable()) {
        other.join();
    }
    EXPECT_TRUE(locked_during_hip_call);
    EXPECT_EQ(hipFileStreamDeregister(nonnull_stream), HIPFILE_SUCCESS);
}

TEST_F(HipFileStreamExternal, concurrent_register_of_one_stream_registers_it_once)
{
    // Hold both registrations in a HIP call until both are in one, so both build a stream
    std::atomic<int>  n_building{0};
    std::atomic<bool> both_building{false};
    std::atomic<int>  n_overlapped{0};
    EXPECT_CALL(mhip, hipStreamGetDevice(nonnull_stream)).Times(2).WillRepeatedly([&](hipStream_t) {
        if (++n_building == 2) {
            both_building = true;
        }
        if (waitFor(both_building)) {
            n_overlapped++;
        }
        return 0;
    });

    std::array<hipFileError_t, 2> results{};
    {
        std::array<std::thread, 2> threads;
        for (size_t i = 0; i < threads.size(); i++) {
            threads.at(i) = std::thread{[&, i] { results.at(i) = hipFileStreamRegister(nonnull_stream, 0); }};
        }
        for (auto &t : threads) {
            t.join();
        }
    }
    EXPECT_EQ(n_overlapped, 2);
    EXPECT_EQ(std::ranges::count(results, HIPFILE_SUCCESS), 1);
    EXPECT_EQ(std::ranges::count(results, HipFileOpError(hipFileInvalidValue)), 1);

    EXPECT_EQ(hipFileStreamDeregister(nonnull_stream), HIPFILE_SUCCESS);
    EXPECT_EQ(hipFileStreamDeregister(nonnull_stream), HipFileOpError(hipFileInvalidValue));
}

HIPFILE_WARN_NO_GLOBAL_CTOR_ON
