/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "stream_cu_mask_validation.hh"

#include <hip_test_common.hh>
#include <resource_guards.hh>

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>

#if HT_AMD

namespace {

using namespace StreamCuMask;

constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kBlocks = 1024;
constexpr uint32_t kThreads = kBlockSize * kBlocks;
constexpr uint32_t kUnwritten = UINT32_MAX;

struct Observation {
  uint32_t smid;
  uint32_t has_cu_selector;
};

__global__ void record_smids(Observation* output) {
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
#if defined(__GFX11__) && defined(__AMDGCN_CUMODE__)
  output[tid] = {__smid(), 1};
#else
  output[tid] = {__smid(), 0};
#endif
}

class SmidProbe {
 public:
  const std::vector<Observation>& launch(hipStream_t stream) {
    HIP_CHECK(hipMemsetAsync(device_.ptr(), 0xFF, kThreads * sizeof(Observation), stream));
    record_smids<<<kBlocks, kBlockSize, 0, stream>>>(device_.ptr());
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipMemcpy(host_.data(), device_.ptr(), kThreads * sizeof(Observation),
                        hipMemcpyDeviceToHost));
    return host_;
  }

 private:
  LinearAllocGuard<Observation> device_{LinearAllocs::hipMalloc, kThreads * sizeof(Observation)};
  std::vector<Observation> host_ = std::vector<Observation>(kThreads);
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
  const auto& observations = probe.launch(masked.stream);
  REQUIRE_FALSE(observations.empty());

  for (const auto& observation : observations) {
    const auto bit = unwrap_smid(target, logical_bits, observation.smid,
                                 observation.has_cu_selector != 0);
    if (!bit) {
      CAPTURE(observation.smid, print_mask(cu_mask_expected), print_mask(cu_mask_encountered));
      INFO("The SMID was unwritten or has no logical bit in the unrestricted mapping");
      REQUIRE(bit.has_value());
    }

    set_bit(cu_mask_encountered, *bit);
    const auto word = *bit / 32;
    // All earlier words have already passed. Check the modified word immediately.
    const auto outside = unexpected_bits(cu_mask_encountered[word], cu_mask_expected[word]);
    if (outside) {
      CAPTURE(observation.smid, *bit, print_mask(cu_mask_expected), print_mask(cu_mask_encountered));
      REQUIRE(outside == 0);
    }
  }

  const auto result = compare(cu_mask_encountered, cu_mask_expected);
  REQUIRE(result != Match::Empty);
  if (result == Match::Subset) {
    WARN("Scheduler used " << print_mask(cu_mask_encountered) << " of requested "
                           << print_mask(cu_mask_expected));
  }
}

std::optional<LogicalBits> discover(SmidProbe& probe, Target target, uint32_t logical_count) {
  std::set<Slot> active;
  for (int pass = 0; pass < 8; ++pass) {
    const auto& observations = probe.launch(nullptr);
    REQUIRE_FALSE(observations.empty());
    for (const auto& observation : observations) {
      if (observation.smid == kUnwritten) {
        INFO("Unwritten SMID in unrestricted discovery");
        REQUIRE(observation.smid != kUnwritten);
      }
      const auto slot = decode_smid(target, observation.smid, observation.has_cu_selector != 0);
      if (!slot) return std::nullopt;
      active.insert(*slot);
    }
    if (active.size() >= logical_count) break;
  }
  return build_logical_bits(active, logical_count);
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
  if (!std::filesystem::exists("/dev/kfd")) {
    HIP_SKIP_TEST("SMID mapping requires Linux KFD (/dev/kfd)");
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

  SmidProbe probe;
  const auto logical_bits = discover(probe, config->target, count);
  if (!logical_bits) {
    HIP_SKIP_TEST(target << " (" << mode << "): unrestricted discovery did not establish a "
                        << "complete, unambiguous mapping of " << count << " logical units");
  }

  auto validate = [&](const MaskedStream& stream) {
    validate_launch(probe, stream, config->target, *logical_bits);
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
