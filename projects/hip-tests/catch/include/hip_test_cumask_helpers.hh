/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <hip_test_common.hh>
#include <resource_guards.hh>
#include "hip_test_cumask_topology.hh"

#include <algorithm>
#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace HipTest::CuMask {

/// Include the last partial wave of each block when indexing, allocating and reading samples.
__host__ __device__ inline size_t WavesPerBlock(size_t threads, uint32_t width) {
  return (threads + width - 1) / width;
}

}  // namespace HipTest::CuMask

namespace HipTest {

/// Pass this view by value to one launch. Its storage belongs to the validator.
struct CuMaskDeviceView {
  dim3 grid, block;
  uint32_t* data;
  enum { WaveWidth, CuSelector, FirstSmid };  // First two words describe the kernel.
};

/// Call before divergence in a custom kernel. Only lane zero of each wave records its SMID.
__device__ inline void RecordWaveSmid(CuMaskDeviceView view) {
#if HT_AMD && defined(__HIP__)
  const uint32_t width = warpSize;
  const auto thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  if (thread % width != 0) {
    return;
  }
  // A mismatched launch leaves the buffer unwritten and cannot overrun it.
  if (gridDim.x != view.grid.x || gridDim.y != view.grid.y || gridDim.z != view.grid.z ||
      blockDim.x != view.block.x || blockDim.y != view.block.y || blockDim.z != view.block.z) {
    return;
  }
  const size_t block =
      blockIdx.x + size_t{gridDim.x} * (blockIdx.y + size_t{gridDim.y} * blockIdx.z);
  const auto threads = blockDim.x * blockDim.y * blockDim.z;
  const auto waves = CuMask::WavesPerBlock(threads, width);
  // Record the compiled wave width because it can differ from the device default.
  if (block == 0 && thread == 0) {
    view.data[view.WaveWidth] = width;
#if defined(__GFX11__) && defined(__AMDGCN_CUMODE__)
    view.data[view.CuSelector] = 1;
#else
    view.data[view.CuSelector] = 0;
#endif
  }
  view.data[view.FirstSmid + block * waves + thread / width] = __smid();
#else
  static_cast<void>(view);
#endif
}

namespace CuMask {

// Both the recording buffer and the stream must belong to the cached device.
inline void CheckStreamDevice(int id, [[maybe_unused]] hipStream_t stream) {
  int current = -1;
  HIP_CHECK(hipGetDevice(&current));
  REQUIRE(current == id);
#if HT_AMD && defined(__HIP__)
  // Implicit streams belong to the current device. The legacy handle is a sentinel.
  if (stream == nullptr || stream == hipStreamLegacy) {
    return;
  }
  hipDevice_t owner{};
  HIP_CHECK(hipStreamGetDevice(stream, &owner));
  REQUIRE(owner == id);
#endif
}

struct WaveBuffer {
  LinearAllocGuard<uint32_t> data;
  hipStream_t stream = nullptr;
  size_t blocks = 0, threads = 0;
  size_t bytes = 0;  // Pending read size. The allocation can be larger after reuse.
  bool pending() const { return bytes != 0; }
};

// =================================================================================================
// Bound the product before each multiplication to avoid overflowing the allocation size.
inline size_t CheckedVolume(dim3 shape, size_t limit) {
  size_t size = 1;
  for (auto dim : {shape.x, shape.y, shape.z}) {
    REQUIRE(dim > 0);
    REQUIRE(size <= limit / dim);
    size *= dim;
  }
  return size;
}

// =================================================================================================
/// Reserve one sample per wave and reset the active region on the launch stream.
inline CuMaskDeviceView PrepareWaveBuffer(int device_id, WaveBuffer& buf, dim3 grid, dim3 block,
                                          hipStream_t stream) {
  REQUIRE_FALSE(buf.pending());
  CheckStreamDevice(device_id, stream);
  buf.stream = stream;
  buf.threads = CheckedVolume(block, 1024);
  // Reserve for wave32 even when the kernel may launch with wave64.
  const auto waves = WavesPerBlock(buf.threads, 32);
  const auto limit = SIZE_MAX / sizeof(uint32_t) - CuMaskDeviceView::FirstSmid;
  buf.blocks = CheckedVolume(grid, limit / waves);
  buf.bytes = (CuMaskDeviceView::FirstSmid + buf.blocks * waves) * sizeof(uint32_t);
  if (buf.bytes > buf.data.size_bytes()) {
    buf.data = LinearAllocGuard<uint32_t>(LinearAllocs::hipMalloc, buf.bytes);
  }
  // UINT32_MAX is outside every supported SMID layout and marks an unwritten wave.
  HIP_CHECK(hipMemsetAsync(buf.data.ptr(), 0xff, buf.bytes, stream));
  return {grid, block, buf.data.ptr()};
}

// =================================================================================================
#if HT_AMD && defined(__HIP__)
template <typename View> __global__ void CuMaskProbeKernel(View view) { RecordWaveSmid(view); }

// =================================================================================================
inline void LaunchCuMaskProbe(CuMaskDeviceView view, hipStream_t stream) {
  CuMaskProbeKernel<<<view.grid, view.block, 0, stream>>>(view);
  HIP_CHECK(hipGetLastError());
}
#else
inline void LaunchCuMaskProbe(CuMaskDeviceView, hipStream_t) {
  HIP_SKIP_TEST("CU mask validation requires HIP compilation for AMD");
}
#endif

// Iteration skips the two metadata words and yields only raw wave SMIDs.
struct Samples {
  std::vector<uint32_t> words;
  bool hasCuSelector() const { return words[CuMaskDeviceView::CuSelector] != 0; }
  auto begin() const { return words.begin() + CuMaskDeviceView::FirstSmid; }
  auto end() const { return words.end(); }
};

// =================================================================================================
/// Use the recorded wave width to exclude spare wave32 slots from a wave64 launch.
inline Samples ReadWaveSmids(int device_id, WaveBuffer& buf) {
  REQUIRE(buf.pending());
  CheckStreamDevice(device_id, buf.stream);
  const auto bytes = buf.bytes;
  std::vector<uint32_t> words(bytes / sizeof(uint32_t));
  HIP_CHECK(hipMemcpyAsync(words.data(), buf.data.ptr(), bytes, hipMemcpyDeviceToHost, buf.stream));
  HIP_CHECK(hipStreamSynchronize(buf.stream));
  buf.bytes = 0;
  const auto width = words[CuMaskDeviceView::WaveWidth];
  INFO("Missing wave metadata or mismatched kernel launch dimensions");
  REQUIRE((width == 32 || width == 64));
  REQUIRE(words[CuMaskDeviceView::CuSelector] <= 1);
  const auto count = buf.blocks * WavesPerBlock(buf.threads, width);
  words.resize(CuMaskDeviceView::FirstSmid + count);
  return {std::move(words)};
}

struct CuMaskTopology {
  std::string arch;
  Configuration config;
  LogicalBits bits;
};

/// Return the current device ID only when an unrestricted ROCr queue is available for discovery.
inline int CheckCuMaskEnvironment() {
  if (ActiveBackend() != Backend::kRocr) {
    HIP_SKIP_TEST("CU mask validation requires ROCr");
  }
  const auto skip = TestContext::getEnvVar("HIP_SKIP_CU_MASK_ENFORCEMENT");
  if (!skip.empty() && skip != "0") {
    HIP_SKIP_TEST("HIP_SKIP_CU_MASK_ENFORCEMENT is set");
  }
  if (!TestContext::getEnvVar("HSA_CU_MASK").empty() ||
      !TestContext::getEnvVar("ROC_GLOBAL_CU_MASK").empty()) {
    HIP_SKIP_TEST("HSA_CU_MASK or ROC_GLOBAL_CU_MASK restricts topology discovery");
  }
  int device_id = -1;
  HIP_CHECK(hipGetDevice(&device_id));
  return device_id;
}

// =================================================================================================
/// Accept only architectures and execution modes with a known HIP mask mapping.
inline Configuration CheckCuMaskSupport(const std::string& arch) {
  if (HT_WIN && arch != "gfx1201") {
    HIP_SKIP_TEST("Windows ROCr CU mask ordering has only been verified on gfx1201");
  }
  // Match CLR's default and boolean flag parser. Native WGP targets have their own mapping.
  const char* flag = std::getenv("GPU_ENABLE_WGP_MODE");
  const bool clr_wgp = !flag || std::string_view(flag) == "true" || std::atoi(flag) != 0;
  const auto config = configuration(arch, clr_wgp);
  if (!config) {
    HIP_SKIP_TEST("Unsupported CU mask mapping for " << arch << ", CLR WGP=" << clr_wgp);
  }
  return *config;
}

// =================================================================================================
/// Merge one unrestricted probe into the physical slots and XCCs seen across attempts.
inline bool AccumulateActiveSlots(Target target, const Samples& samples, std::set<Slot>& active,
                                  std::set<uint32_t>& xccs) {
  for (auto smid : samples) {
    if (smid == UINT32_MAX) {
      FAIL("Unwritten wave in topology discovery");
    }
    const auto slot = DecodeSmid(target, smid, samples.hasCuSelector());
    if (!slot) {
      return false;
    }
    if (active.insert(*slot).second) {
      xccs.insert(slot->xcc);
    }
  }
  return true;
}

// =================================================================================================
/// Discover active slots on the unrestricted default stream so the tested mask cannot
/// influence the mapping. Accumulate samples across larger grids when the device is busy.
inline void DiscoverLogicalBits(int device_id, CuMaskTopology& topology, uint32_t units,
                                uint32_t expected_xccs) {
  std::set<Slot> active;
  std::set<uint32_t> xccs;
  WaveBuffer buf;
  unsigned attempts = 0;
  constexpr uint32_t max_blocks = 32768;
  for (auto blocks = std::clamp(units, 32u, 256u) * 4;;
       blocks = std::min(blocks * 2, max_blocks)) {
    ++attempts;
    const auto view = PrepareWaveBuffer(device_id, buf, blocks, 256, nullptr);
    LaunchCuMaskProbe(view, nullptr);
    const auto samples = ReadWaveSmids(device_id, buf);
    if (!AccumulateActiveSlots(topology.config.target, samples, active, xccs)) {
      break;
    }
    if (active.size() == units && xccs.size() == expected_xccs) {
      if (auto bits = BuildLogicalBitMap(active, units)) {
        topology.bits = std::move(*bits);
        return;
      }
      break;
    }
    if (active.size() > units || xccs.size() > expected_xccs || blocks == max_blocks) {
      break;
    }
  }
  HIP_SKIP_TEST(topology.arch << " incomplete or ambiguous topology after " << attempts
                              << " attempts, logical units expected " << units << ", discovered "
                              << active.size() << ", XCCs expected " << expected_xccs
                              << ", discovered " << xccs.size());
}

// =================================================================================================
/// Read the HIP-visible unit and XCC counts before probing an allowlisted target.
inline CuMaskTopology DiscoverTopology([[maybe_unused]] int device_id) {
#if HT_AMD && defined(__HIP__)
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDeviceProperties(&props, device_id));
  std::string arch = props.gcnArchName;
  arch = arch.substr(0, arch.find(':'));
  CuMaskTopology topology{arch, CheckCuMaskSupport(arch), {}};
  int xccs = 0;
  HIP_CHECK(hipDeviceGetAttribute(&xccs, hipDeviceAttributeNumberOfXccs, device_id));
  if (xccs <= 0 || props.multiProcessorCount <= 0) {
    HIP_SKIP_TEST(arch << " has no usable HIP logical-unit or XCC count");
  }
  // HIP already reports logical WGPs on WGP targets.
  DiscoverLogicalBits(device_id, topology, props.multiProcessorCount, xccs);
  return topology;
#else
  HIP_SKIP_TEST("CU mask validation requires HIP compilation for AMD");
  return {};
#endif
}

// =================================================================================================
/// Cache only complete maps. A skipped discovery leaves the device eligible for a retry.
inline const CuMaskTopology& GetOrDiscoverTopology(int device_id) {
  static std::map<int, CuMaskTopology> cache;
  const auto it = cache.find(device_id);
  if (it != cache.end()) {
    return it->second;
  }
  return cache.emplace(device_id, DiscoverTopology(device_id)).first->second;
}

// =================================================================================================
// The final word may contain padding above the last HIP-visible unit.
inline void CheckMaskSizeAndPadding(const Mask& mask, size_t units) {
  REQUIRE(mask.size() == (units + 31) / 32);
  if (units % 32) {
    REQUIRE((mask.back() >> (units % 32)) == 0);
  }
}

// Keep the first offending wave so the test can report exactly where execution escaped.
struct WavePlacement {
  Mask cu_mask_encountered;
  bool valid;
  uint32_t smid = UINT32_MAX;
  std::optional<uint32_t> logical_bit = std::nullopt;
};

// =================================================================================================
/// Decode one dispatch and stop at the first missing, unmappable or forbidden wave.
inline WavePlacement CheckWavePlacement(const CuMaskTopology& topology,
                                         const Mask& cu_mask_expected, const Samples& samples) {
  Mask cu_mask_encountered(cu_mask_expected.size());
  if (samples.words.size() <= CuMaskDeviceView::FirstSmid) {
    return {std::move(cu_mask_encountered), false};
  }
  for (const auto smid : samples) {
    const auto bit =
        unwrap_smid(topology.config.target, topology.bits, smid, samples.hasCuSelector());
    if (!bit) {
      return {std::move(cu_mask_encountered), false, smid};
    }
    set_bit(cu_mask_encountered, *bit);
    // Only the word containing this wave's logical bit changed.
    const auto i = *bit / 32;
    if ((cu_mask_encountered[i] & ~cu_mask_expected[i]) != 0) {
      return {std::move(cu_mask_encountered), false, smid, bit};
    }
  }
  return {std::move(cu_mask_encountered), true};
}

// =================================================================================================
/// Report the first placement failure. Any nonempty subset of the requested mask passes.
inline Mask ValidateWavePlacement(const CuMaskTopology& topology, const Mask& cu_mask_expected,
                                  const Samples& samples) {
  auto result = CheckWavePlacement(topology, cu_mask_expected, samples);
  if (!result.valid) {
    INFO(topology.arch << " (" << mode_name(topology.config.mode) << ")");
    const auto smid = result.smid;
    const auto& cu_mask_encountered = result.cu_mask_encountered;
    CAPTURE(smid, cu_mask_expected, cu_mask_encountered);
    if (!result.logical_bit) {
      FAIL("Empty recording, unwritten wave or unmappable SMID");
    }
    const auto logical_bit = *result.logical_bit;
    CAPTURE(logical_bit);
    REQUIRE(result.valid);
  }
  return std::move(result.cu_mask_encountered);
}

}  // namespace CuMask

// =================================================================================================
/// Count distinct logical units visited over the dispatch. This does not measure occupancy.
inline size_t CountUniqueUnits(const CuMask::Mask& mask) {
  size_t count = 0;
  for (auto word : mask) {
    count += std::bitset<32>(word).count();
  }
  return count;
}

}  // namespace HipTest
