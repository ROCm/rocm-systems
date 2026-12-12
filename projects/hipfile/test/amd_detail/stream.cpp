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
#include <cstdlib>
#include <future>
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
        if (auto stream = stream_map.makeRegisteredStream(hip_stream, flags)) {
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

// Registration allocates nothing, so deregistering a stream that never did async IO has nothing to free
// and can't synchronize the device.
TEST_F(HipFileStream, register_and_deregister_allocate_and_free_nothing)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc).Times(0);
    EXPECT_CALL(mhip, hipHostFree).Times(0);
    EXPECT_CALL(mhip, hipDeviceGetAttribute).Times(0);
    registerStream(nonnull_stream, 0);
    auto stream = stream_map.getStream(nonnull_stream);
    ASSERT_EQ(stream->asyncBufferHostPtr(), nullptr);
    ASSERT_EQ(stream->signalSlot(), nullptr);
    stream_map.deregisterStream(nonnull_stream);
}

TEST_F(HipFileStream, async_buffer_is_allocated_once_on_first_use)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(::testing::Return(reinterpret_cast<void *>(0x1234)));
    EXPECT_CALL(mhip, hipHostFree(reinterpret_cast<void *>(0x1234)));
    auto stream = stream_map.getStream(nonnull_stream);
    {
        auto lock = stream->getLock();
        stream->ensureAsyncBuffer(1 << 20);
        stream->ensureAsyncBuffer(1 << 20);
    }
    ASSERT_EQ(stream->asyncBufferHostPtr(), reinterpret_cast<void *>(0x1234));
    ASSERT_EQ(stream->asyncBufferDevPtr(), reinterpret_cast<void *>(0x5678));
    ASSERT_EQ(stream->asyncBufferSize(), 1U << 20);
}

// A buffer that was allocated but couldn't be mapped must not be left on the stream: it has no size, so
// the next transfer would divide by zero working out its chunk count.
TEST_F(HipFileStream, async_buffer_mapping_failure_is_retried)
{
    void *first  = reinterpret_cast<void *>(0x1234);
    void *second = reinterpret_cast<void *>(0x4321);
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(::testing::Return(first)).WillOnce(::testing::Return(second));
    EXPECT_CALL(mhip, hipHostGetDevicePointer)
        .WillOnce(::testing::Throw(Hip::RuntimeError(hipErrorInvalidValue)))
        .WillOnce(::testing::Return(reinterpret_cast<void *>(0x5678)));
    EXPECT_CALL(mhip, hipHostFree(first));
    EXPECT_CALL(mhip, hipHostFree(second));
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    ASSERT_THROW(stream->ensureAsyncBuffer(1 << 20), Hip::RuntimeError);
    ASSERT_EQ(stream->asyncBufferHostPtr(), nullptr);
    ASSERT_EQ(stream->asyncBufferSize(), 0U);

    stream->ensureAsyncBuffer(1 << 20);
    ASSERT_EQ(stream->asyncBufferHostPtr(), second);
    ASSERT_EQ(stream->asyncBufferSize(), 1U << 20);
}

// A stream object for an unregistered stream serves one transfer, and its buffer stays pinned until that
// transfer is freed. Sizing it to the transfer keeps many small transfers in flight from each pinning a
// full-size buffer.
TEST_F(HipFileStream, unregistered_stream_buffer_is_sized_to_the_transfer)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc(64 << 10, ::testing::_))
        .WillOnce(::testing::Return(reinterpret_cast<void *>(0x1234)));
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    stream->ensureAsyncBuffer(64 << 10);
    ASSERT_EQ(stream->asyncBufferSize(), 64U << 10);
}

TEST_F(HipFileStream, unregistered_stream_buffer_is_capped_at_the_configured_size)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc(1 << 20, ::testing::_))
        .WillOnce(::testing::Return(reinterpret_cast<void *>(0x1234)));
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    stream->ensureAsyncBuffer(64 << 20);
    ASSERT_EQ(stream->asyncBufferSize(), 1U << 20);
}

// A registered stream's buffer is shared by every transfer on the stream, so it has the configured size
// whatever the first transfer's size is.
TEST_F(HipFileStream, registered_stream_buffer_has_the_configured_size)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc(1 << 20, ::testing::_))
        .WillOnce(::testing::Return(reinterpret_cast<void *>(0x1234)));
    registerStream(nonnull_stream, 0);
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    stream->ensureAsyncBuffer(4096);
    ASSERT_EQ(stream->asyncBufferSize(), 1U << 20);
}

TEST_F(HipFileStream, async_buffer_alloc_failure_throws)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(::testing::Return(nullptr));
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    ASSERT_THROW(stream->ensureAsyncBuffer(1 << 20), std::runtime_error);
}

// Every stream object for one HIP stream shares the submission lock, so the stages of two transfers on
// that stream can't interleave whether or not the stream is registered.
struct HipFileStreamSubmitLock : public HipFileStream {
    HipFileStreamSubmitLock()
    {
        EXPECT_CALL(mhip, hipStreamGetDevice).Times(::testing::AnyNumber());
    }
    // True if `stream`'s lock can't be taken while `held` is locked.
    static bool sharesLock(IStream &held, IStream &stream)
    {
        std::atomic<bool> locked{false};
        std::thread       other;
        {
            auto lock = held.getLock();
            other     = std::thread{[&] {
                auto other_lock = stream.getLock();
                locked          = true;
            }};
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
            if (locked) {
                other.join();
                return false;
            }
        }
        other.join();
        return true;
    }
    hipStream_t other_stream{reinterpret_cast<hipStream_t>(0x2000)};
};

TEST_F(HipFileStreamSubmitLock, unregistered_lookups_of_one_stream_share_the_lock)
{
    auto first  = stream_map.getStream(nonnull_stream);
    auto second = stream_map.getStream(nonnull_stream);
    ASSERT_NE(first, second);
    ASSERT_TRUE(sharesLock(*first, *second));
}

TEST_F(HipFileStreamSubmitLock, registration_does_not_change_the_lock)
{
    auto unregistered = stream_map.getStream(nonnull_stream);
    registerStream(nonnull_stream, 0);
    auto registered = stream_map.getStream(nonnull_stream);
    stream_map.deregisterStream(nonnull_stream);
    auto after = stream_map.getStream(nonnull_stream);
    ASSERT_TRUE(sharesLock(*unregistered, *registered));
    ASSERT_TRUE(sharesLock(*registered, *after));
}

TEST_F(HipFileStreamSubmitLock, different_streams_have_different_locks)
{
    auto first  = stream_map.getStream(nonnull_stream);
    auto second = stream_map.getStream(other_stream);
    ASSERT_FALSE(sharesLock(*first, *second));
}

TEST_F(HipFileStreamSubmitLock, lock_table_survives_many_short_lived_streams)
{
    // More streams than the table keeps before it prunes the ones that are gone.
    for (uintptr_t handle = 0x10000; handle < 0x10000 + 1000; ++handle) {
        auto stream = stream_map.getStream(reinterpret_cast<hipStream_t>(handle));
        auto lock   = stream->getLock();
    }
    auto first  = stream_map.getStream(nonnull_stream);
    auto second = stream_map.getStream(nonnull_stream);
    ASSERT_TRUE(sharesLock(*first, *second));
}

struct HipFileStreamSignalSlot : public HipFileStream {
    void expectWaitValueCapable(int stream_device, int current_device)
    {
        EXPECT_CALL(mhip, hipStreamGetDevice).WillOnce(::testing::Return(stream_device));
        EXPECT_CALL(mhip, hipDeviceGetAttribute(hipDeviceAttributeCanUseStreamWaitValue, stream_device))
            .WillOnce(::testing::Return(1));
        EXPECT_CALL(mhip, hipGetDevice).WillRepeatedly(::testing::Return(current_device));
    }
    std::shared_ptr<IStream> registerAndPrepare()
    {
        registerStream(nonnull_stream, 0);
        auto stream = stream_map.getStream(nonnull_stream);
        auto lock   = stream->getLock();
        stream->ensureSignalSlot();
        return stream;
    }
    uint64_t slot{0xFFFF};
};

TEST_F(HipFileStreamSignalSlot, registered_stream_on_capable_device_gets_zeroed_slot_on_first_use)
{
    expectWaitValueCapable(0, 0);
    EXPECT_CALL(mhip, hipExtMallocWithFlags(sizeof(uint64_t), hipMallocSignalMemory))
        .WillOnce(::testing::Return(&slot));
    auto stream = registerAndPrepare();
    ASSERT_EQ(stream->signalSlot(), &slot);
    ASSERT_EQ(slot, 0U);

    // A second transfer reuses the slot and doesn't ask the device again.
    {
        auto lock = stream->getLock();
        stream->ensureSignalSlot();
    }
    ASSERT_EQ(stream->signalSlot(), &slot);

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
    auto stream = registerAndPrepare();
    stream_map.deregisterStream(nonnull_stream);
    stream.reset();
}

TEST_F(HipFileStreamSignalSlot, registered_stream_on_incapable_device_has_no_slot)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    // The device is asked once, not for every transfer.
    EXPECT_CALL(mhip, hipDeviceGetAttribute(hipDeviceAttributeCanUseStreamWaitValue, ::testing::_))
        .WillOnce(::testing::Return(0));
    auto stream = registerAndPrepare();
    {
        auto lock = stream->getLock();
        stream->ensureSignalSlot();
    }
    ASSERT_EQ(stream->signalSlot(), nullptr);
}

TEST_F(HipFileStreamSignalSlot, unregistered_stream_has_no_slot)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipDeviceGetAttribute).Times(0);
    auto stream = stream_map.getStream(nonnull_stream);
    auto lock   = stream->getLock();
    stream->ensureSignalSlot();
    ASSERT_EQ(stream->signalSlot(), nullptr);
}

TEST_F(HipFileStreamSignalSlot, slot_alloc_failure_throws_and_is_retried)
{
    EXPECT_CALL(mhip, hipStreamGetDevice);
    EXPECT_CALL(mhip, hipGetDevice).WillRepeatedly(::testing::Return(0));
    EXPECT_CALL(mhip, hipDeviceGetAttribute(hipDeviceAttributeCanUseStreamWaitValue, ::testing::_))
        .Times(2)
        .WillRepeatedly(::testing::Return(1));
    EXPECT_CALL(mhip, hipExtMallocWithFlags)
        .WillOnce(::testing::Throw(Hip::RuntimeError(hipErrorOutOfMemory)))
        .WillOnce(::testing::Return(&slot));
    registerStream(nonnull_stream, 0);
    auto stream = stream_map.getStream(nonnull_stream);
    {
        auto lock = stream->getLock();
        ASSERT_THROW(stream->ensureSignalSlot(), Hip::RuntimeError);
        ASSERT_EQ(stream->signalSlot(), nullptr);
        stream->ensureSignalSlot();
    }
    ASSERT_EQ(stream->signalSlot(), &slot);
    EXPECT_CALL(mhip, hipFree(&slot));
    stream_map.deregisterStream(nonnull_stream);
    stream.reset();
}

TEST_F(HipFileStreamSignalSlot, slot_free_failure_logs)
{
    expectWaitValueCapable(0, 0);
    EXPECT_CALL(mhip, hipExtMallocWithFlags).WillOnce(::testing::Return(&slot));
    auto stream = registerAndPrepare();
    EXPECT_CALL(mhip, hipFree).WillOnce(::testing::Throw(Hip::RuntimeError(hipErrorInvalidValue)));
    EXPECT_CALL(msys, syslog);
    stream_map.deregisterStream(nonnull_stream);
    stream.reset();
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
    EXPECT_CALL(mhip, hipHostMalloc).WillOnce(::testing::Return(reinterpret_cast<void *>(0x1234)));
    EXPECT_CALL(mhip, hipHostGetDevicePointer).WillOnce(::testing::Return(reinterpret_cast<void *>(0x5678)));
    EXPECT_CALL(mhip, hipHostFree).WillOnce(::testing::Throw(Hip::RuntimeError(hipErrorInvalidValue)));
    EXPECT_CALL(msys, syslog);
    {
        StreamMap stream_map;
        EXPECT_CALL(mhip, hipStreamGetDevice);
        stream_map.registerStream(stream_map.makeRegisteredStream(reinterpret_cast<hipStream_t>(0x1000), 0));
        {
            auto stream = stream_map.getStream(reinterpret_cast<hipStream_t>(0x1000));
            auto lock   = stream->getLock();
            stream->ensureAsyncBuffer(1 << 20);
        }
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
        stream_map.registerStream(stream_map.makeRegisteredStream(reinterpret_cast<hipStream_t>(0x1000), 0));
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

// Freeing a stream's buffers synchronizes the device, which waits for host functions on other streams.
// One of those may be in a hipFile call that needs the driver state lock, so the buffers must be freed
// after deregistration has let go of it.
TEST_F(HipFileStreamExternal, deregister_frees_buffers_without_the_state_lock)
{
    EXPECT_CALL(mhip, hipStreamGetDevice).Times(::testing::AnyNumber());
    ASSERT_EQ(hipFileStreamRegister(nonnull_stream, 0), HIPFILE_SUCCESS);
    {
        auto stream = Context<DriverState>::get()->getStream(nonnull_stream);
        auto lock   = stream->getLock();
        stream->ensureAsyncBuffer(1 << 20);
    }

    bool freed_without_lock{false};
    EXPECT_CALL(mhip, hipHostFree).WillOnce([&freed_without_lock](void *) {
        // Another thread can take the state lock only if this one isn't holding it.
        auto use_count     = std::async(std::launch::async, [] { return hipFileUseCount(); });
        freed_without_lock = use_count.wait_for(std::chrono::seconds{5}) == std::future_status::ready;
        if (!freed_without_lock) {
            // The other thread is stuck behind this one. Don't wait for it in the future's destructor.
            std::abort();
        }
    });
    ASSERT_EQ(hipFileStreamDeregister(nonnull_stream), HIPFILE_SUCCESS);
    ASSERT_TRUE(freed_without_lock);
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
