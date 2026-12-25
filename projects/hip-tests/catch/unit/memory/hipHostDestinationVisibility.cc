/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/*
 * Regression tests for transfers into host memory that the host cannot see yet when the next
 * kernel on the stream runs.
 *
 * Each round poisons the host bytes, enqueues the transfer and then a kernel that stores a counter
 * to a host flag, and compares the host bytes as soon as the flag arrives, before synchronizing.
 * The transfer is ahead of the kernel on the stream, so its bytes must be in host memory by then.
 * On GPUs with a single L2, a transfer kernel that ends with an agent-scope release leaves its
 * stores in L2 and nearly every round fails. GPUs whose release writes L2 back pass either way.
 */

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>
#include <resource_guards.hh>

#include <algorithm>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr int kRounds = 8;
constexpr unsigned char kPoison = 0xEE;
constexpr unsigned char kFillValue = 0x5A;

// A release here would write L2 back and hide a late transfer, so the store is relaxed
__global__ void BumpFlag(unsigned* counter, unsigned* flag) {
  const unsigned value = *counter + 1;
  *counter = value;
  __scoped_atomic_store_n(flag, value, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
}

// Never equal to kPoison
std::vector<unsigned char> MakePattern(size_t size) {
  std::vector<unsigned char> pattern(size);
  for (size_t i = 0; i < size; ++i) {
    pattern[i] = static_cast<unsigned char>(1 + i % 199);
  }
  return pattern;
}

std::string Hex(unsigned char value) {
  std::ostringstream text;
  text << "0x" << std::hex << std::setw(2) << std::setfill('0') << int{value};
  return text.str();
}

// One-line cause for a round whose bytes, read when the flag arrived, differ from expected
std::string DescribeStaleRound(int round, const std::vector<unsigned char>& expected,
                               const std::vector<unsigned char>& at_flag,
                               const std::vector<unsigned char>& after_sync) {
  const size_t first =
      std::mismatch(at_flag.begin(), at_flag.end(), expected.begin()).first - at_flag.begin();
  size_t count = 0;
  bool out_of_bounds = false;
  for (size_t i = 0; i < expected.size(); ++i) {
    count += at_flag[i] != expected[i];
    out_of_bounds |= expected[i] == kPoison && at_flag[i] != kPoison;
  }

  std::ostringstream report;
  report << "Round " << round + 1 << "/" << kRounds << ": byte " << first << " read "
         << Hex(at_flag[first]) << ", expected " << Hex(expected[first]) << " (" << count << "/"
         << expected.size() << " wrong). ";
  if (out_of_bounds) {
    report << "Write past the destination.";
  } else if (after_sync != expected) {
    report << "Still wrong after sync: bad data.";
  } else {
    report << "Correct after sync: writes not host-visible when the next kernel ran "
              "(no system-scope release/flush, or the kernel did not wait for the transfer).";
  }
  return report.str();
}

class VisibilityChecker {
 public:
  VisibilityChecker()
      : stream_guard_(Streams::created),
        counter_(LinearAllocs::hipMalloc, sizeof(unsigned)),
        flag_(LinearAllocs::hipHostMalloc, sizeof(unsigned)) {
    HIP_CHECK(hipMemset(counter_.ptr(), 0, sizeof(unsigned)));
    *flag_.host_ptr() = 0;
  }

  // Fails with an explanation if host[0, expected.size()) differs from expected when the flag
  // arrives. With use_graph, transfer and flag are captured once.
  void CheckVisibleToNextKernel(bool use_graph, unsigned char* host,
                                const std::vector<unsigned char>& expected,
                                const std::function<void(hipStream_t)>& transfer) {
    const hipStream_t stream = stream_guard_.stream();
    hipGraphExec_t graph_exec = nullptr;
    if (use_graph) {
      hipGraph_t graph = nullptr;
      HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
      Enqueue(stream, transfer);
      HIP_CHECK(hipStreamEndCapture(stream, &graph));
      HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
      HIP_CHECK(hipGraphDestroy(graph));
    }

    std::string report;
    for (int round = 0; round < kRounds && report.empty(); ++round) {
      std::memset(host, kPoison, expected.size());
      if (use_graph) {
        HIP_CHECK(hipGraphLaunch(graph_exec, stream));
      } else {
        Enqueue(stream, transfer);
        // Submits dispatches whose doorbell was batched (Windows, WSL), without a system release
        const hipError_t status = hipStreamQuery(stream);
        REQUIRE((status == hipSuccess || status == hipErrorNotReady));
      }
      ++flag_value_;
      while (__atomic_load_n(flag_.host_ptr(), __ATOMIC_ACQUIRE) != flag_value_) {
      }
      // Late bytes keep landing, so the check reads a snapshot taken before synchronizing
      const std::vector<unsigned char> at_flag(host, host + expected.size());
      HIP_CHECK(hipStreamSynchronize(stream));
      if (at_flag != expected) {
        const std::vector<unsigned char> after_sync(host, host + expected.size());
        report = DescribeStaleRound(round, expected, at_flag, after_sync);
      }
    }

    if (graph_exec != nullptr) {
      HIP_CHECK(hipGraphExecDestroy(graph_exec));
    }
    if (!report.empty()) {
      FAIL(report);
    }
  }

 private:
  void Enqueue(hipStream_t stream, const std::function<void(hipStream_t)>& transfer) {
    transfer(stream);
    BumpFlag<<<1, 1, 0, stream>>>(counter_.ptr(), flag_.host_ptr());
    HIP_CHECK(hipGetLastError());
  }

  StreamGuard stream_guard_;
  LinearAllocGuard<unsigned> counter_;
  LinearAllocGuard<unsigned> flag_;
  unsigned flag_value_ = 0;
};

// Up to 16 KiB takes the shader copy by default; the larger sizes check the other engines.
constexpr size_t kLinearSizes[] = {1,     3,     15,    16,    17,            255,        4095,
                                   4096,  16383, 16384, 16385, 64 * 1024 + 3, 1024 * 1024};
constexpr size_t kMaxLinearOffset = 1;
// Poisoned bytes after each destination catch writes past its end
constexpr size_t kGuardBytes = 64;
constexpr size_t kLinearCapacity = 1024 * 1024 + kMaxLinearOffset + kGuardBytes;
}  // namespace

// Offsets 0 and 1 select 16-byte and 4-byte stores, and the odd sizes cover the trailing bytes.
HIP_TEST_CASE(Unit_hipMemcpyAsync_Regression_DeviceToHost_VisibleToNextKernel) {
  const LinearAllocs host_type =
      GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::mallocAndRegister);
  const bool use_graph = GENERATE(false, true);

  VisibilityChecker checker;
  LinearAllocGuard<unsigned char> device(LinearAllocs::hipMalloc, kLinearCapacity);
  LinearAllocGuard<unsigned char> host(host_type, kLinearCapacity);
  const std::vector<unsigned char> pattern = MakePattern(kLinearCapacity);
  HIP_CHECK(hipMemcpy(device.ptr(), pattern.data(), kLinearCapacity, hipMemcpyHostToDevice));

  for (const size_t offset : {size_t{0}, kMaxLinearOffset}) {
    for (const size_t size : kLinearSizes) {
      std::vector<unsigned char> expected(offset + size + kGuardBytes, kPoison);
      std::copy_n(pattern.begin() + offset, size, expected.begin() + offset);
      unsigned char* const dst = host.host_ptr() + offset;
      const unsigned char* const src = device.ptr() + offset;
      INFO(to_string(host_type) << (use_graph ? ", graph" : ", stream") << ", " << size
                                << " bytes at offset " << offset);
      checker.CheckVisibleToNextKernel(use_graph, host.host_ptr(), expected, [=](hipStream_t s) {
        HIP_CHECK(hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToHost, s));
      });
    }
  }
}

// Every copy stays on the shader: an SDMA copy in the batch would write L2 back before it runs.
HIP_TEST_CASE(Unit_hipMemcpyBatchAsync_Regression_DeviceToHost_VisibleToNextKernel) {
  const bool use_graph = GENERATE(false, true);
  const std::pair<size_t, size_t> offset_and_size[] = {
      {1, 1}, {3, 17}, {0, 256}, {4, 1000}, {1, 4095}, {0, 4096}, {0, 16384}, {1, 16383}};

  std::vector<std::pair<size_t, size_t>> ranges;
  size_t capacity = 0;
  for (const auto& [offset, size] : offset_and_size) {
    ranges.emplace_back(capacity + offset, size);
    capacity += (offset + size + 63) / 64 * 64;
  }
  capacity += kGuardBytes;

  VisibilityChecker checker;
  LinearAllocGuard<unsigned char> device(LinearAllocs::hipMalloc, capacity);
  LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, capacity);
  const std::vector<unsigned char> pattern = MakePattern(capacity);
  HIP_CHECK(hipMemcpy(device.ptr(), pattern.data(), capacity, hipMemcpyHostToDevice));

  std::vector<void*> dsts;
  std::vector<void*> srcs;
  std::vector<size_t> sizes;
  std::vector<unsigned char> expected(capacity, kPoison);
  for (const auto& [start, size] : ranges) {
    dsts.push_back(host.host_ptr() + start);
    srcs.push_back(device.ptr() + start);
    sizes.push_back(size);
    std::copy_n(pattern.begin() + start, size, expected.begin() + start);
  }

  hipMemcpyAttributes attr{hipMemcpySrcAccessOrderStream, {}, {}, 0};
  size_t attr_index = 0;
  INFO((use_graph ? "graph" : "stream"));
  checker.CheckVisibleToNextKernel(use_graph, host.host_ptr(), expected, [&](hipStream_t s) {
    HIP_CHECK(hipMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), sizes.size(), &attr,
                                  &attr_index, 1, nullptr, s));
  });
}

HIP_TEST_CASE(Unit_hipMemsetAsync_Regression_HostMemory_VisibleToNextKernel) {
  const LinearAllocs host_type =
      GENERATE(LinearAllocs::hipHostMalloc, LinearAllocs::mallocAndRegister);
  const bool use_graph = GENERATE(false, true);

  VisibilityChecker checker;
  LinearAllocGuard<unsigned char> host(host_type, kLinearCapacity);

  for (const size_t offset : {size_t{0}, kMaxLinearOffset}) {
    for (const size_t size : kLinearSizes) {
      std::vector<unsigned char> expected(offset + size + kGuardBytes, kPoison);
      std::fill_n(expected.begin() + offset, size, kFillValue);
      unsigned char* const dst = host.host_ptr() + offset;
      INFO(to_string(host_type) << (use_graph ? ", graph" : ", stream") << ", " << size
                                << " bytes at offset " << offset);
      checker.CheckVisibleToNextKernel(use_graph, host.host_ptr(), expected, [=](hipStream_t s) {
        HIP_CHECK(hipMemsetAsync(dst, kFillValue, size, s));
      });
    }
  }
}

namespace {
struct Shape {
  size_t width;
  size_t pitch;
  size_t height;
  size_t depth;
};

std::vector<unsigned char> PitchedImage(const Shape& shape,
                                        const std::vector<unsigned char>& data) {
  std::vector<unsigned char> image(shape.pitch * shape.height * shape.depth, kPoison);
  for (size_t row = 0; row < shape.height * shape.depth; ++row) {
    std::copy_n(data.begin() + row * shape.pitch, shape.width, image.begin() + row * shape.pitch);
  }
  return image;
}

// A pitch that is not a multiple of 4 with many rows keeps 2D copies on the shader; the last
// shape takes SDMA.
constexpr Shape kShapes[] = {{3, 5, 300, 1}, {7, 9, 1000, 1}, {64, 128, 64, 1}};
}  // namespace

HIP_TEST_CASE(Unit_hipMemcpy2DAsync_Regression_DeviceToHost_VisibleToNextKernel) {
  const bool use_graph = GENERATE(false, true);
  VisibilityChecker checker;

  for (const Shape& shape : kShapes) {
    const size_t bytes = shape.pitch * shape.height;
    LinearAllocGuard<unsigned char> device(LinearAllocs::hipMalloc, bytes);
    LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, bytes);
    const std::vector<unsigned char> pattern = MakePattern(bytes);
    HIP_CHECK(hipMemcpy(device.ptr(), pattern.data(), bytes, hipMemcpyHostToDevice));

    unsigned char* const dst = host.host_ptr();
    const unsigned char* const src = device.ptr();
    INFO((use_graph ? "graph, " : "stream, ") << shape.width << " x " << shape.height
                                              << ", pitch " << shape.pitch);
    checker.CheckVisibleToNextKernel(
        use_graph, dst, PitchedImage(shape, pattern), [=](hipStream_t s) {
          HIP_CHECK(hipMemcpy2DAsync(dst, shape.pitch, src, shape.pitch, shape.width,
                                     shape.height, hipMemcpyDeviceToHost, s));
        });
  }
}

HIP_TEST_CASE(Unit_hipMemset2DAsync_Regression_HostMemory_VisibleToNextKernel) {
  VisibilityChecker checker;

  for (const Shape& shape : kShapes) {
    const size_t bytes = shape.pitch * shape.height;
    LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, bytes);
    unsigned char* const dst = host.host_ptr();
    INFO(shape.width << " x " << shape.height << ", pitch " << shape.pitch);
    checker.CheckVisibleToNextKernel(
        false, dst, PitchedImage(shape, std::vector<unsigned char>(bytes, kFillValue)),
        [=](hipStream_t s) {
          HIP_CHECK(
              hipMemset2DAsync(dst, shape.pitch, kFillValue, shape.width, shape.height, s));
        });
  }
}

HIP_TEST_CASE(Unit_hipMemset3DAsync_Regression_HostMemory_VisibleToNextKernel) {
  constexpr Shape kVolumes[] = {{3, 5, 20, 4}, {64, 128, 8, 8}};
  VisibilityChecker checker;

  for (const Shape& shape : kVolumes) {
    const size_t bytes = shape.pitch * shape.height * shape.depth;
    LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, bytes);
    unsigned char* const dst = host.host_ptr();
    INFO(shape.width << " x " << shape.height << " x " << shape.depth << ", pitch "
                     << shape.pitch);
    checker.CheckVisibleToNextKernel(
        false, dst, PitchedImage(shape, std::vector<unsigned char>(bytes, kFillValue)),
        [=](hipStream_t s) {
          HIP_CHECK(hipMemset3DAsync(
              make_hipPitchedPtr(dst, shape.pitch, shape.width, shape.height), kFillValue,
              make_hipExtent(shape.width, shape.height, shape.depth), s));
        });
  }
}

HIP_TEST_CASE(Unit_hipMemcpy2DFromArrayAsync_Regression_ToHost_VisibleToNextKernel) {
  CHECK_IMAGE_SUPPORT

  constexpr size_t kWidth = 64;
  constexpr size_t kHeight = 64;
  VisibilityChecker checker;
  ArrayAllocGuard<unsigned char> array(make_hipExtent(kWidth, kHeight, 0));
  LinearAllocGuard<unsigned char> host(LinearAllocs::hipHostMalloc, kWidth * kHeight);
  const std::vector<unsigned char> pattern = MakePattern(kWidth * kHeight);
  HIP_CHECK(hipMemcpy2DToArray(array.ptr(), 0, 0, pattern.data(), kWidth, kWidth, kHeight,
                               hipMemcpyHostToDevice));

  unsigned char* const dst = host.host_ptr();
  const hipArray_t src = array.ptr();
  checker.CheckVisibleToNextKernel(false, dst, pattern, [=](hipStream_t s) {
    HIP_CHECK(hipMemcpy2DFromArrayAsync(dst, kWidth, src, 0, 0, kWidth, kHeight,
                                        hipMemcpyDeviceToHost, s));
  });
}
