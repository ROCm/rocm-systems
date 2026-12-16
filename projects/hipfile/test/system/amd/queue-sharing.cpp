/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// Probes how HIP streams that share hardware queues affect fallback IO. Each test parks streams the way an
// application or hipFile's own async path does, starts work that needs a queue, and reports whether it
// finished while the streams were still parked. A test that fails has found a hang; it releases the parked
// streams after its deadline, so it still ends.

#include "configuration.h"
#include "context.h"
#include "../hipfile-data-ops.h"
#include "hipfile-literals.h"
#include "hipfile-warnings.h"
#include "hipfile.h"
#include "test-common.h"
#include "test-options.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <future>
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>
#include <iostream>
#include <memory>
#include <string>
#include <sys/types.h>
#include <system_error>
#include <thread>
#include <tuple>
#include <vector>

using namespace hipFile;

HIPFILE_WARN_NO_GLOBAL_CTOR_OFF
extern SystemTestOptions test_env;

namespace {

constexpr std::chrono::seconds      hang_deadline{10};
constexpr std::chrono::milliseconds poll_interval{10};

// CLR's default for GPU_MAX_HW_QUEUES, the number of hardware queues it pools per priority.
constexpr size_t default_max_hw_queues{4};

std::string
envOrUnset(const char *name)
{
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read before the test starts any thread
    const char *text = std::getenv(name);
    return text != nullptr ? text : "<unset>";
}

// Twice CLR's queue limit, so every pooled hardware queue ends up holding a parked stream.
size_t
parkedStreamCount()
{
    size_t            max_queues = default_max_hw_queues;
    const std::string text       = envOrUnset("GPU_MAX_HW_QUEUES");
    size_t            parsed{};
    const char       *last{std::to_address(text.end())};
    auto [end, error] = std::from_chars(text.data(), last, parsed);
    if (error == std::errc{} && end == last && parsed > 0) {
        max_queues = parsed;
    }
    return 2 * max_queues;
}

void
logRuntimeSettings()
{
    std::cout << std::format("DEBUG_HIP_IGNORE_STREAM_PRIORITY={} GPU_MAX_HW_QUEUES={} "
                             "DEBUG_HIP_DYNAMIC_QUEUES={} parked streams={}\n",
                             envOrUnset("DEBUG_HIP_IGNORE_STREAM_PRIORITY"), envOrUnset("GPU_MAX_HW_QUEUES"),
                             envOrUnset("DEBUG_HIP_DYNAMIC_QUEUES"), parkedStreamCount());
}

bool
deviceHasStreamWaitValue()
{
    int attr = 0;
    return hipDeviceGetAttribute(&attr, hipDeviceAttributeCanUseStreamWaitValue, 0) == hipSuccess &&
           attr == 1;
}

enum class ParkKind {
    WaitValue,    // A wait value that isn't satisfied, as hipFile's gated async path queues
    HostFunction, // A host function that doesn't return, as hipFile's blocking async path queues
};

void
blockUntilReleased(void *released)
{
    static_cast<std::atomic<bool> *>(released)->wait(false, std::memory_order_acquire);
}

// Streams that stay busy until release(). Releasing never needs a hardware queue.
class ParkedStreams {
public:
    ParkedStreams()                                 = default;
    ParkedStreams(const ParkedStreams &)            = delete;
    ParkedStreams &operator=(const ParkedStreams &) = delete;
    ParkedStreams(ParkedStreams &&)                 = delete;
    ParkedStreams &operator=(ParkedStreams &&)      = delete;

    ~ParkedStreams()
    {
        release();
        for (hipStream_t stream : streams) {
            EXPECT_EQ(hipStreamSynchronize(stream), hipSuccess);
            EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
        }
        if (gate != nullptr) {
            EXPECT_EQ(hipFree(gate), hipSuccess);
        }
    }

    void park(size_t count, unsigned int stream_flags, ParkKind kind)
    {
        for (size_t i = 0; i < count; ++i) {
            hipStream_t stream{};
            ASSERT_EQ(hipStreamCreateWithFlags(&stream, stream_flags), hipSuccess);
            streams.push_back(stream);
            ASSERT_NO_FATAL_FAILURE(hold(stream, kind));
        }
    }

    // Parks a stream the caller owns and destroys.
    void hold(hipStream_t stream, ParkKind kind)
    {
        if (kind == ParkKind::HostFunction) {
            ASSERT_EQ(hipLaunchHostFunc(stream, blockUntilReleased, &released), hipSuccess);
            return;
        }
        if (gate == nullptr) {
            ASSERT_EQ(hipExtMallocWithFlags(reinterpret_cast<void **>(&gate), sizeof(uint64_t),
                                            hipMallocSignalMemory),
                      hipSuccess);
            *gate = 0;
        }
        ASSERT_EQ(hipStreamWaitValue64(stream, gate, 1, hipStreamWaitValueGte), hipSuccess);
    }

    void release()
    {
        if (gate != nullptr) {
            std::atomic_ref<uint64_t>{*gate}.store(1, std::memory_order_release);
        }
        released.store(true, std::memory_order_release);
        released.notify_all();
    }

private:
    std::vector<hipStream_t> streams;
    uint64_t                *gate{nullptr};
    std::atomic<bool>        released{false};
};

// True if every stream ran everything queued on it before the deadline.
bool
streamsDrainBeforeDeadline(const std::vector<hipStream_t> &streams)
{
    const auto deadline = std::chrono::steady_clock::now() + hang_deadline;
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::ranges::all_of(streams,
                                [](hipStream_t stream) { return hipStreamQuery(stream) == hipSuccess; })) {
            return true;
        }
        std::this_thread::sleep_for(poll_interval);
    }
    return false;
}

template <typename T>
bool
finishesBeforeDeadline(const std::future<T> &result)
{
    return result.wait_for(hang_deadline) == std::future_status::ready;
}

enum class CopyStream {
    Normal,           // Non-blocking, default priority
    GreatestPriority, // Non-blocking, at the priority hipFile's bounce streams use
    CuMask,           // Created with a full CU mask, which CLR gives a hardware queue outside its pool
};

std::string
copyStreamName(CopyStream kind)
{
    switch (kind) {
        case CopyStream::Normal:
            return "Normal";
        case CopyStream::GreatestPriority:
            return "GreatestPriority";
        case CopyStream::CuMask:
            return "CuMask";
        default:
            return "Unknown";
    }
}

void
createCopyStream(CopyStream kind, hipStream_t *stream)
{
    switch (kind) {
        case CopyStream::Normal:
            ASSERT_EQ(hipStreamCreateWithFlags(stream, hipStreamNonBlocking), hipSuccess);
            break;
        case CopyStream::GreatestPriority: {
            int least{};
            int greatest{};
            ASSERT_EQ(hipDeviceGetStreamPriorityRange(&least, &greatest), hipSuccess);
            ASSERT_EQ(hipStreamCreateWithPriority(stream, hipStreamNonBlocking, greatest), hipSuccess);
            break;
        }
        case CopyStream::CuMask: {
            // The null stream reports the device's full mask. Words past the device's CU count stay zero.
            constexpr uint32_t    max_mask_words{64};
            std::vector<uint32_t> mask(max_mask_words, 0);
            ASSERT_EQ(hipExtStreamGetCUMask(nullptr, max_mask_words, mask.data()), hipSuccess);
            while (!mask.empty() && mask.back() == 0) {
                mask.pop_back();
            }
            ASSERT_FALSE(mask.empty());
            ASSERT_EQ(hipExtStreamCreateWithCUMask(stream, static_cast<uint32_t>(mask.size()), mask.data()),
                      hipSuccess);
            break;
        }
        default:
            FAIL() << "Unsupported CopyStream";
    }
}

// A host-to-device then device-to-host copy of pageable memory on a stream, as a fallback IO does.
hipError_t
copyBothWays(hipStream_t stream, void *device, std::vector<uint8_t> &host)
{
    hipError_t err = hipMemcpyWithStream(device, host.data(), host.size(), hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return err;
    }
    err = hipStreamSynchronize(stream);
    if (err != hipSuccess) {
        return err;
    }
    err = hipMemcpyWithStream(host.data(), device, host.size(), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return err;
    }
    return hipStreamSynchronize(stream);
}

struct DeviceMemory {
    explicit DeviceMemory(size_t size)
    {
        EXPECT_EQ(hipMalloc(&ptr, size), hipSuccess);
    }
    DeviceMemory(const DeviceMemory &)            = delete;
    DeviceMemory &operator=(const DeviceMemory &) = delete;
    DeviceMemory(DeviceMemory &&)                 = delete;
    DeviceMemory &operator=(DeviceMemory &&)      = delete;
    ~DeviceMemory()
    {
        EXPECT_EQ(hipFree(ptr), hipSuccess);
    }
    void *ptr{nullptr};
};

}

// HIP only, no hipFile: does a copy on an idle stream finish while every pooled hardware queue holds a
// parked stream?
class HipCopyWithParkedQueues : public ::testing::TestWithParam<std::tuple<CopyStream, ParkKind, size_t>> {
public:
    void SetUp() override
    {
        logRuntimeSettings();
        if (std::get<1>(GetParam()) == ParkKind::WaitValue && !deviceHasStreamWaitValue()) {
            GTEST_SKIP() << "Device doesn't support stream wait values";
        }
    }
};

TEST_P(HipCopyWithParkedQueues, copyFinishesWhileStreamsAreParked)
{
    const auto [stream_kind, park_kind, size] = GetParam();
    DeviceMemory         device{size};
    std::vector<uint8_t> host(size, 0x5a);
    hipStream_t          copy_stream{};
    ASSERT_NO_FATAL_FAILURE(createCopyStream(stream_kind, &copy_stream));

    ParkedStreams parked;
    ASSERT_NO_FATAL_FAILURE(parked.park(parkedStreamCount(), hipStreamNonBlocking, park_kind));

    auto copy = std::async(std::launch::async, [&]() { return copyBothWays(copy_stream, device.ptr, host); });
    const bool finished = finishesBeforeDeadline(copy);
    parked.release();

    EXPECT_EQ(copy.get(), hipSuccess);
    EXPECT_TRUE(finished) << "The copy waited for the parked streams";
    EXPECT_EQ(hipStreamDestroy(copy_stream), hipSuccess);
}

INSTANTIATE_TEST_SUITE_P(QueueSharing, HipCopyWithParkedQueues,
                         ::testing::Combine(::testing::Values(CopyStream::Normal,
                                                              CopyStream::GreatestPriority,
                                                              CopyStream::CuMask),
                                            ::testing::Values(ParkKind::WaitValue, ParkKind::HostFunction),
                                            ::testing::Values(4_KiB, 16_MiB)),
                         [](const testing::TestParamInfo<HipCopyWithParkedQueues::ParamType> &param_info) {
                             return std::format("{}_{}_{}", copyStreamName(std::get<0>(param_info.param)),
                                                std::get<1>(param_info.param) == ParkKind::WaitValue
                                                    ? "WaitValue"
                                                    : "HostFunction",
                                                std::get<2>(param_info.param));
                         });

// HIP only: a copy stream that is blocking, as a CU-mask stream always is, waits for the null stream,
// which waits for every other blocking stream. One parked blocking stream and one null-stream call are
// then enough to hold the copy, with hardware queues to spare.
class HipCopyBehindNullStream : public ::testing::TestWithParam<CopyStream> {
public:
    void SetUp() override
    {
        logRuntimeSettings();
        if (!deviceHasStreamWaitValue()) {
            GTEST_SKIP() << "Device doesn't support stream wait values";
        }
    }
};

TEST_P(HipCopyBehindNullStream, copyFinishesWhileNullStreamWaitsOnParkedBlockingStream)
{
    constexpr size_t               size{4_KiB};
    constexpr std::chrono::seconds null_stream_head_start{1};
    DeviceMemory                   device{size};
    DeviceMemory                   null_stream_device{size};
    std::vector<uint8_t>           host(size, 0x5a);
    std::vector<uint8_t>           null_stream_host(size, 0xa5);
    hipStream_t                    copy_stream{};
    ASSERT_NO_FATAL_FAILURE(createCopyStream(GetParam(), &copy_stream));

    ParkedStreams parked;
    ASSERT_NO_FATAL_FAILURE(parked.park(1, hipStreamDefault, ParkKind::WaitValue));

    auto null_stream_copy = std::async(std::launch::async, [&]() {
        return hipMemcpy(null_stream_device.ptr, null_stream_host.data(), size, hipMemcpyHostToDevice);
    });
    std::this_thread::sleep_for(null_stream_head_start);

    auto copy = std::async(std::launch::async, [&]() { return copyBothWays(copy_stream, device.ptr, host); });
    const bool finished = finishesBeforeDeadline(copy);
    parked.release();

    EXPECT_EQ(copy.get(), hipSuccess);
    EXPECT_EQ(null_stream_copy.get(), hipSuccess);
    EXPECT_TRUE(finished) << "The copy waited for the null stream";
    EXPECT_EQ(hipStreamDestroy(copy_stream), hipSuccess);
}

INSTANTIATE_TEST_SUITE_P(QueueSharing, HipCopyBehindNullStream,
                         ::testing::Values(CopyStream::Normal, CopyStream::CuMask),
                         [](const testing::TestParamInfo<HipCopyBehindNullStream::ParamType> &param_info) {
                             return copyStreamName(param_info.param);
                         });

enum class IoDirection {
    Read,
    Write,
};

// hipFile fallback IO. CLR copies of GPU_FORCE_BLIT_COPY_SIZE (16 KiB) or less with a blit kernel on the
// stream's hardware queue and larger ones with SDMA, so each test runs at a size on either side.
class FallbackQueueSharing : public ::testing::TestWithParam<std::tuple<IoDirection, size_t>> {
public:
    FallbackQueueSharing() : tf{test_env.ais_capable_dir}
    {
    }

    void SetUp() override
    {
        logRuntimeSettings();
        if (!deviceHasStreamWaitValue()) {
            GTEST_SKIP() << "Device doesn't support stream wait values";
        }
        direction = std::get<0>(GetParam());
        io_size   = std::get<1>(GetParam());
        ASSERT_EQ(hipFileDriverOpen(), HIPFILE_SUCCESS);
        driver_open = true;
        Context<Configuration>::get()->fastpath(false);
        Context<Configuration>::get()->fallback(true);
    }

    void TearDown() override
    {
        if (!driver_open) {
            return;
        }
        Context<Configuration>::get()->fastpath(true);
        if (dev_ptr != nullptr) {
            EXPECT_EQ(hipFree(dev_ptr), hipSuccess);
        }
    }

    // One region of io_size per IO, in both the file and the device buffer.
    void prepareRegions(size_t io_count)
    {
        total_size = io_count * io_size;
        ASSERT_EQ(hipMalloc(&dev_ptr, total_size), hipSuccess);
        if (direction == IoDirection::Read) {
            HipFileDataOps::zeroMemoryRegion(dev_ptr, 0, total_size);
            HipFileDataOps::randomizeFileRegion(tf.fd, total_size);
        }
        else {
            HipFileDataOps::zeroFileRegion(tf.fd, total_size);
            HipFileDataOps::randomizeMemoryRegion(dev_ptr, 0, total_size);
        }
        ASSERT_EQ(hipFileBufRegister(dev_ptr, total_size, 0), HIPFILE_SUCCESS);
        hipFileDescr_t d{hipFileHandleTypeOpaqueFD, {tf.fd}, nullptr};
        ASSERT_EQ(hipFileHandleRegister(&fh, &d), HIPFILE_SUCCESS);
    }

    Tmpfile         tf;
    hipFileHandle_t fh{};
    void           *dev_ptr{nullptr};
    IoDirection     direction{IoDirection::Read};
    size_t          io_size{0};
    size_t          total_size{0};
    bool            driver_open{false};
};

// No async path involved: only the bounce copy needs a queue, and the application has parked them all.
TEST_P(FallbackQueueSharing, synchronousIoFinishesWhileStreamsAreParked)
{
    ASSERT_NO_FATAL_FAILURE(prepareRegions(1));
    ParkedStreams parked;
    ASSERT_NO_FATAL_FAILURE(parked.park(parkedStreamCount(), hipStreamNonBlocking, ParkKind::WaitValue));

    auto       io       = std::async(std::launch::async, [&]() {
        return direction == IoDirection::Read ? hipFileRead(fh, dev_ptr, io_size, 0, 0)
                                                          : hipFileWrite(fh, dev_ptr, io_size, 0, 0);
    });
    const bool finished = finishesBeforeDeadline(io);
    parked.release();

    EXPECT_EQ(io.get(), io_size);
    EXPECT_TRUE(finished) << "The IO waited for the parked streams";
    HipFileDataOps::assertFileAndMemoryRegionsMatch(dev_ptr, 0, tf.fd, 0, io_size);
}

// Nothing but hipFile parks a stream here. Each registered stream gets one async IO and is gated on it,
// so every pooled queue holds a gated stream while the bounce copies for those same IOs look for a queue.
// The streams are held until all the IOs are queued, so that the IOs start together.
TEST_P(FallbackQueueSharing, concurrentAsyncIoOnManyStreamsFinishes)
{
    const size_t stream_count = parkedStreamCount();
    ASSERT_NO_FATAL_FAILURE(prepareRegions(stream_count));

    std::vector<hipStream_t> streams(stream_count);
    std::vector<size_t>      sizes(stream_count, io_size);
    std::vector<hoff_t>      file_offsets(stream_count);
    std::vector<hoff_t>      buffer_offsets(stream_count);
    std::vector<ssize_t>     transferred(stream_count, 0);
    ParkedStreams            held;
    for (size_t i = 0; i < stream_count; ++i) {
        file_offsets.at(i)   = static_cast<hoff_t>(i * io_size);
        buffer_offsets.at(i) = static_cast<hoff_t>(i * io_size);
        ASSERT_EQ(hipStreamCreateWithFlags(&streams.at(i), hipStreamNonBlocking), hipSuccess);
        ASSERT_EQ(hipFileStreamRegister(streams.at(i), 0xf), HIPFILE_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(held.hold(streams.at(i), ParkKind::WaitValue));
    }
    for (size_t i = 0; i < stream_count; ++i) {
        const auto submit = direction == IoDirection::Read ? hipFileReadAsync : hipFileWriteAsync;
        ASSERT_EQ(submit(fh, dev_ptr, &sizes.at(i), &file_offsets.at(i), &buffer_offsets.at(i),
                         &transferred.at(i), streams.at(i)),
                  HIPFILE_SUCCESS);
    }
    held.release();

    if (!streamsDrainBeforeDeadline(streams)) {
        // hipFile's own gates hold the streams, so nothing here can release them.
        std::cout << "FAILED: the async IOs deadlocked; exiting without cleaning up\n" << std::flush;
        std::_Exit(EXIT_FAILURE);
    }

    for (size_t i = 0; i < stream_count; ++i) {
        EXPECT_EQ(transferred.at(i), io_size);
        EXPECT_EQ(hipFileStreamDeregister(streams.at(i)), HIPFILE_SUCCESS);
        EXPECT_EQ(hipStreamDestroy(streams.at(i)), hipSuccess);
    }
    HipFileDataOps::assertFileAndMemoryRegionsMatch(dev_ptr, 0, tf.fd, 0, total_size);
}

INSTANTIATE_TEST_SUITE_P(QueueSharing, FallbackQueueSharing,
                         ::testing::Combine(::testing::Values(IoDirection::Read, IoDirection::Write),
                                            ::testing::Values(4_KiB, 1_MiB)),
                         [](const testing::TestParamInfo<FallbackQueueSharing::ParamType> &param_info) {
                             return std::format("{}_{}",
                                                std::get<0>(param_info.param) == IoDirection::Read ? "Read"
                                                                                                   : "Write",
                                                std::get<1>(param_info.param));
                         });
