/* Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 */

// CLR pools hardware queues, so HIP streams share them, and a stream parked on a wait value holds up every
// other stream on its queue. Fallback IO must not need one of those queues: these tests park a stream on
// every pooled queue, as an application or hipFile's own async path does, and check that fallback IO still
// finishes.

#include "configuration.h"
#include "context.h"
#include "../hipfile-data-ops.h"
#include "hipfile-literals.h"
#include "hipfile-span.h"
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
#include <span>
#include <string>
#include <string_view>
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

// On gfx90a, streams parked on CLR's default wait values stall every other kernel in the process, the
// fallback copy included, unless CLR waits in the command processor (GPU_STREAMOPS_CP_WAIT=1).
bool
parkedStreamsStallKernels()
{
    hipDeviceProp_t props{};
    if (hipGetDeviceProperties(&props, 0) != hipSuccess) {
        return false;
    }
    const std::string_view arch = cStringView(std::span<const char>{props.gcnArchName});
    return arch.starts_with("gfx90a") && envOrUnset("GPU_STREAMOPS_CP_WAIT") != "1";
}

// Streams parked on a wait value until release(). Releasing never needs a hardware queue.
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

    void park(size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            hipStream_t stream{};
            ASSERT_EQ(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), hipSuccess);
            streams.push_back(stream);
            ASSERT_NO_FATAL_FAILURE(hold(stream));
        }
    }

    // Parks a stream the caller owns and destroys.
    void hold(hipStream_t stream)
    {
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
    }

private:
    std::vector<hipStream_t> streams;
    uint64_t                *gate{nullptr};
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

}

enum class IoDirection {
    Read,
    Write,
};

// On a HIP stream, CLR copies GPU_FORCE_BLIT_COPY_SIZE (16 KiB) or less with a blit kernel on the stream's
// hardware queue and larger sizes with SDMA, so each test runs at a size on either side.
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
    if (parkedStreamsStallKernels()) {
        GTEST_SKIP() << "On gfx90a, streams parked on wait values stall the fallback copy (known issue)";
    }
    ASSERT_NO_FATAL_FAILURE(prepareRegions(1));
    ParkedStreams parked;
    ASSERT_NO_FATAL_FAILURE(parked.park(parkedStreamCount()));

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
        ASSERT_NO_FATAL_FAILURE(held.hold(streams.at(i)));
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
