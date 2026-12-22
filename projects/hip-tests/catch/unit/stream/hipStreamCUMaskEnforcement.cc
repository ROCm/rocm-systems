/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "stream_cu_mask_validation.hh"

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>

#if HT_AMD

namespace {

using namespace StreamCuMask;

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kAuditBlocks = 1024;
constexpr uint32_t kMaxDiscoveryBlocks = 32768;
constexpr uint32_t kMinWaveSize = 32;
constexpr size_t kSampleHeaderWords = 2;
constexpr uint32_t kUnwritten = UINT32_MAX;

__global__ void record_smids(uint32_t* output) {
  const auto wave_size = warpSize;
  if (threadIdx.x % wave_size != 0) return;
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    output[0] = wave_size;
#if defined(__GFX11__) && defined(__AMDGCN_CUMODE__)
    output[1] = 1;
#else
    output[1] = 0;
#endif
  }
  const auto wave = (blockIdx.x * blockDim.x + threadIdx.x) / wave_size;
  output[kSampleHeaderWords + wave] = __smid();
}

struct SmidSamples {
  const uint32_t* smids;
  size_t count;
  bool has_cu_selector;

  const uint32_t* begin() const { return smids; }
  const uint32_t* end() const { return smids + count; }
};

class SmidProbe {
 public:
  SmidSamples launch(hipStream_t stream, uint32_t blocks) {
    const size_t words = kSampleHeaderWords + blocks * (kBlockSize / kMinWaveSize);
    const size_t bytes = words * sizeof(uint32_t);
    if (words > host_.size()) {
      host_.resize(words);
      device_ = LinearAllocGuard<uint32_t>(LinearAllocs::hipMalloc, bytes);
    }
    HIP_CHECK(hipMemsetAsync(device_.ptr(), 0xFF, bytes, stream));
    record_smids<<<blocks, kBlockSize, 0, stream>>>(device_.ptr());
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(host_.data(), device_.ptr(), bytes, hipMemcpyDeviceToHost));
    // The kernel's wave size can differ from the device's preferred wave size.
    const auto wave_size = host_[0];
    CAPTURE(wave_size);
    REQUIRE((wave_size == 32 || wave_size == 64));
    REQUIRE(host_[1] <= 1);
    return {host_.data() + kSampleHeaderWords, blocks * (kBlockSize / wave_size), host_[1] != 0};
  }

 private:
  LinearAllocGuard<uint32_t> device_;
  std::vector<uint32_t> host_;
};

class MaskedStream {
 public:
  explicit MaskedStream(Mask requested) : cu_mask_expected(std::move(requested)) {
    HIP_CHECK(hipExtStreamCreateWithCUMask(&stream, cu_mask_expected.size(),
                                          cu_mask_expected.data()));
  }

  ~MaskedStream() {
    if (stream) static_cast<void>(hipStreamDestroy(stream));
  }

  MaskedStream(const MaskedStream&) = delete;
  MaskedStream& operator=(const MaskedStream&) = delete;

  const Mask cu_mask_expected;
  hipStream_t stream = nullptr;
};

std::string print_mask(const Mask& mask) {
  std::ostringstream out;
  out << "0x" << std::hex << std::setfill('0');
  for (auto word = mask.rbegin(); word != mask.rend(); ++word) {
    out << std::setw(8) << *word;
  }
  return out.str();
}

void validate_launch(SmidProbe& probe, const MaskedStream& masked, Target target,
                     const LogicalBits& logical_bits) {
  const auto& cu_mask_expected = masked.cu_mask_expected;
  Mask cu_mask_encountered(cu_mask_expected.size());
  const auto observations = probe.launch(masked.stream, kAuditBlocks);
  REQUIRE(observations.count != 0);

  for (const auto smid : observations) {
    const auto bit = unwrap_smid(target, logical_bits, smid, observations.has_cu_selector);
    if (!bit) {
      CAPTURE(smid, print_mask(cu_mask_expected), print_mask(cu_mask_encountered));
      INFO("The SMID was unwritten or has no logical bit in the unrestricted mapping");
      REQUIRE(bit.has_value());
    }

    set_bit(cu_mask_encountered, *bit);
    const auto word = *bit / 32;
    // All earlier words have already passed. Check the modified word immediately.
    const auto outside = unexpected_bits(cu_mask_encountered[word], cu_mask_expected[word]);
    if (outside) {
      CAPTURE(smid, *bit, print_mask(cu_mask_expected), print_mask(cu_mask_encountered));
      REQUIRE(outside == 0);
    }
  }
  REQUIRE(compare(cu_mask_encountered, cu_mask_expected) != Match::Empty);
}

struct Discovery {
  std::optional<LogicalBits> logical_bits;
  size_t logical_count;
  size_t xcc_count;
  unsigned attempts;
};

Discovery discover(SmidProbe& probe, Target target, uint32_t logical_count, uint32_t xcc_count) {
  std::set<Slot> active;
  std::set<uint32_t> xccs;
  unsigned attempts = 0;
  // Small grids suffice on an idle GPU. Accumulate coverage across increasingly
  // large grids when other processes occupy part of the device.
  for (auto blocks = std::clamp(logical_count, 32u, 256u) * 4;;
       blocks = std::min(blocks * 2, kMaxDiscoveryBlocks)) {
    ++attempts;
    const auto observations = probe.launch(nullptr, blocks);
    REQUIRE(observations.count != 0);
    bool decodable = true;
    for (const auto smid : observations) {
      if (smid == kUnwritten) {
        INFO("Unwritten wave sample in unrestricted discovery");
        REQUIRE(smid != kUnwritten);
      }
      const auto slot = decode_smid(target, smid, observations.has_cu_selector);
      if (!slot) {
        decodable = false;
        continue;
      }
      active.insert(*slot);
      xccs.insert(slot->xcc);
    }
    if (!decodable || active.size() > logical_count || xccs.size() > xcc_count) break;
    if (active.size() == logical_count && xccs.size() == xcc_count) {
      return {build_logical_bits(active, logical_count), active.size(), xccs.size(), attempts};
    }
    if (blocks == kMaxDiscoveryBlocks) break;
  }
  return {std::nullopt, active.size(), xccs.size(), attempts};
}

enum class Pattern { Single, Half, Quarter, Sparse, Disjoint };

Mask range_mask(uint32_t count, uint32_t first, uint32_t length) {
  Mask mask((count + 31) / 32);
  for (uint32_t bit = first; bit < first + length; ++bit) set_bit(mask, bit);
  return mask;
}

bool env_set(const char* name) {
  const auto* value = std::getenv(name);
  return value && *value;
}

void test_mask(Pattern pattern, uint32_t minimum) {
#if !defined(__linux__)
  HIP_SKIP_TEST("SMID mapping requires Linux KFD");
#endif
  if (HipTest::ActiveBackend() != HipTest::Backend::kRocr) {
    HIP_SKIP_TEST("SMID mapping requires the ROCr backend");
  }
  if (env_set("HIP_SKIP_CU_MASK_ENFORCEMENT") &&
      std::string_view(std::getenv("HIP_SKIP_CU_MASK_ENFORCEMENT")) != "0") {
    HIP_SKIP_TEST("CU mask enforcement disabled by HIP_SKIP_CU_MASK_ENFORCEMENT");
  }
  if (env_set("ROC_GLOBAL_CU_MASK") || env_set("HSA_CU_MASK")) {
    HIP_SKIP_TEST("ROC_GLOBAL_CU_MASK or HSA_CU_MASK can restrict the discovery and test queues");
  }

  int device = 0;
  hipDeviceProp_t props{};
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  const auto target = std::string_view(props.gcnArchName).substr(
      0, std::string_view(props.gcnArchName).find(':'));
  // Match CLR's release flag parser and default in rocsettings.cpp and flags.hpp.
  const auto* wgp_flag = std::getenv("GPU_ENABLE_WGP_MODE");
  const bool clr_wgp = !wgp_flag || std::string_view(wgp_flag) == "true" ||
                       std::atoi(wgp_flag) != 0;
  const auto config = configuration(target, clr_wgp);
  if (!config) {
    HIP_SKIP_TEST("No verified KFD mapping for " << target << " with GPU_ENABLE_WGP_MODE="
                                               << clr_wgp);
  }
  const auto mode = mode_name(config->mode);
  CAPTURE(target, mode);
  REQUIRE(props.multiProcessorCount > 0);
  // CLR already reports WGPs in multiProcessorCount when it expands paired
  // masks. gfx125x KFD exposes native WGP mask bits and needs no expansion.
  const auto count = static_cast<uint32_t>(props.multiProcessorCount);
  if (count < minimum) {
    HIP_SKIP_TEST(target << " (" << mode << ") has too few logical units for this mask");
  }

  int xcc_count = 0;
  HIP_CHECK(hipDeviceGetAttribute(&xcc_count, hipDeviceAttributeNumberOfXccs, device));
  if (xcc_count <= 0) {
    HIP_SKIP_TEST(target << " (" << mode << "): HIP reported " << xcc_count << " XCCs");
  }

  SmidProbe probe;
  // Catch runs these cases serially. Cache only complete maps for the process.
  static std::map<int, LogicalBits> topology_by_device;
  auto topology = topology_by_device.find(device);
  if (topology == topology_by_device.end()) {
    auto discovery = discover(probe, config->target, count, xcc_count);
    if (!discovery.logical_bits) {
      HIP_SKIP_TEST(target << " (" << mode << "): no complete, unambiguous topology after "
                          << discovery.attempts << " discovery attempts. Logical units: expected "
                          << count << ", discovered " << discovery.logical_count
                          << "; XCCs: expected " << xcc_count << ", discovered "
                          << discovery.xcc_count);
    }
    topology = topology_by_device.emplace(device, std::move(*discovery.logical_bits)).first;
  }

  auto validate = [&](const MaskedStream& stream) {
    validate_launch(probe, stream, config->target, topology->second);
  };
  const auto quarter = count / 4;
  switch (pattern) {
    case Pattern::Single: validate(MaskedStream(range_mask(count, 0, 1))); break;
    case Pattern::Half: validate(MaskedStream(range_mask(count, 0, count / 2))); break;
    case Pattern::Quarter: validate(MaskedStream(range_mask(count, 0, quarter))); break;
    case Pattern::Sparse: {
      auto mask = range_mask(count, 0, 1);
      set_bit(mask, 31);
      set_bit(mask, 32);
      validate(MaskedStream(std::move(mask)));
      break;
    }
    case Pattern::Disjoint: {
      const MaskedStream first(range_mask(count, 0, quarter));
      const MaskedStream last(range_mask(count, count - quarter, quarter));
      validate(first);
      validate(last);
      break;
    }
  }
}

}  // namespace

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_SingleBitExecution) {
  test_mask(Pattern::Single, 1);
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_HalfMaskExecution) {
  test_mask(Pattern::Half, 2);
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_QuarterMaskExecution) {
  test_mask(Pattern::Quarter, 4);
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_SparseMaskExecution) {
  test_mask(Pattern::Sparse, 33);
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_DisjointMaskExecution) {
  test_mask(Pattern::Disjoint, 4);
}

#endif  // HT_AMD
