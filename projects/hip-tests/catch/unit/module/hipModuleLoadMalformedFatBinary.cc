/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>
#include <hip_test_defgroups.hh>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr char kBundleMagic[] = "__CLANG_OFFLOAD_BUNDLE__";
constexpr uint64_t kOutOfBoundsOffset = 0xFFFFFFF0ULL;
constexpr uint64_t kCodeObjectSize = 0x1000ULL;
constexpr size_t kComgrHeaderWindow = 4096;

void AppendUint64LE(std::vector<uint8_t>& bytes, uint64_t value) {
  for (unsigned int i = 0; i < sizeof(value); ++i) {
    bytes.push_back(static_cast<uint8_t>(value >> (i * 8)));
  }
}

void AppendBundleEntry(std::vector<uint8_t>& bytes, const std::string& id, uint64_t offset,
                       uint64_t size) {
  AppendUint64LE(bytes, offset);
  AppendUint64LE(bytes, size);
  AppendUint64LE(bytes, static_cast<uint64_t>(id.size()));
  bytes.insert(bytes.end(), id.begin(), id.end());
}

std::vector<uint8_t> BuildBundle(uint64_t offset, uint64_t size) {
  static const std::array<std::string, 4> kBundleIds = {
      "hip-spirv64-amd-amdhsa--amdgcnspirv",
      "hip-spirv64-amd-amdhsa-unknown-amdgcnspirv",
      "hipv4-spirv64-amd-amdhsa--amdgcnspirv",
      "hipv4-spirv64-amd-amdhsa-unknown-amdgcnspirv",
  };

  std::vector<uint8_t> bytes;
  bytes.insert(bytes.end(), kBundleMagic, kBundleMagic + sizeof(kBundleMagic) - 1);
  AppendUint64LE(bytes, static_cast<uint64_t>(kBundleIds.size()));
  for (const auto& id : kBundleIds) {
    AppendBundleEntry(bytes, id, offset, size);
  }
  return bytes;
}

class ScopedBundleFile {
 public:
  explicit ScopedBundleFile(const std::vector<uint8_t>& bytes) {
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("hipModuleLoadMalformedFatBinary_" + std::to_string(timestamp) + "_" +
             std::to_string(reinterpret_cast<uintptr_t>(bytes.data())) + ".code");

    std::ofstream file(path_, std::ios::binary | std::ios::trunc);
    REQUIRE(file.is_open());
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    REQUIRE(file.good());
  }

  ~ScopedBundleFile() {
    std::error_code error;
    std::filesystem::remove(path_, error);
  }

  std::string path() const { return path_.string(); }

 private:
  std::filesystem::path path_;
};

void ExpectFileLoadRejected(const std::vector<uint8_t>& bundle) {
  const ScopedBundleFile file(bundle);
  const std::string path = file.path();
  hipModule_t module = nullptr;
  HIP_CHECK_ERROR(hipModuleLoad(&module, path.c_str()), hipErrorInvalidImage);
}

#if defined(__linux__)
uint64_t ReadUint64LE(const std::vector<uint8_t>& bytes, size_t pos) {
  uint64_t value = 0;
  for (unsigned int i = 0; i < sizeof(value); ++i) {
    value |= static_cast<uint64_t>(bytes[pos + i]) << (i * 8);
  }
  return value;
}

// Returns the first ELF code object of an uncompressed offload bundle file
std::vector<uint8_t> ReadFirstCodeObject(const char* bundle_path) {
  std::ifstream file(bundle_path, std::ios::binary);
  REQUIRE(file.is_open());
  const std::vector<uint8_t> bundle((std::istreambuf_iterator<char>(file)),
                                    std::istreambuf_iterator<char>());
  constexpr size_t kMagicSize = sizeof(kBundleMagic) - 1;
  constexpr size_t kEntryFixedSize = 3 * sizeof(uint64_t);
  REQUIRE(bundle.size() > kMagicSize + sizeof(uint64_t));
  REQUIRE(std::string(bundle.begin(), bundle.begin() + kMagicSize) == kBundleMagic);

  const uint64_t entries = ReadUint64LE(bundle, kMagicSize);
  size_t pos = kMagicSize + sizeof(uint64_t);
  for (uint64_t i = 0; i < entries; ++i) {
    REQUIRE(pos + kEntryFixedSize <= bundle.size());
    const uint64_t offset = ReadUint64LE(bundle, pos);
    const uint64_t size = ReadUint64LE(bundle, pos + sizeof(uint64_t));
    const uint64_t id_size = ReadUint64LE(bundle, pos + 2 * sizeof(uint64_t));
    REQUIRE(offset <= bundle.size());
    REQUIRE(size <= bundle.size() - offset);
    if (size > 4 && bundle[offset] == 0x7f && bundle[offset + 1] == 'E' &&
        bundle[offset + 2] == 'L' && bundle[offset + 3] == 'F') {
      return std::vector<uint8_t>(bundle.begin() + offset, bundle.begin() + offset + size);
    }
    pos += kEntryFixedSize + id_size;
  }
  return {};
}

// The directory iterator holds one descriptor itself: the same one in every count
int CountOpenFds() {
  return static_cast<int>(std::distance(std::filesystem::directory_iterator("/proc/self/fd"),
                                        std::filesystem::directory_iterator{}));
}
#endif

}  // namespace

#if defined(__linux__)
/**
 * Test Description
 * ------------------------
 *  - Loads a code object file (a plain ELF, not an offload bundle) built for another GPU many
 *    times. Every load must fail with hipErrorNoBinaryForGpu and must not leave a file
 *    descriptor open.
 * Test source
 * ------------------------
 *  - unit/module/hipModuleLoadMalformedFatBinary.cc
 */
HIP_TEST_CASE(Unit_hipModuleLoad_Negative_NoFdLeakOnFailedLoad) {
  HIP_CHECK(hipFree(nullptr));

  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  const std::string arch(prop.gcnArchName);
  if (arch.rfind("gfx900", 0) == 0 || arch.rfind("gfx906", 0) == 0) {
    HIP_SKIP_TEST("Fixture is built for gfx900/gfx906; current device matches it");
    return;
  }

  // fatbin_mismatch_module.code has code objects for gfx900 and gfx906 only
  const std::vector<uint8_t> code_object = ReadFirstCodeObject("fatbin_mismatch_module.code");
  REQUIRE(!code_object.empty());
  const ScopedBundleFile file(code_object);
  const std::string path = file.path();

  hipModule_t module = nullptr;
  HIP_CHECK_ERROR(hipModuleLoad(&module, path.c_str()), hipErrorNoBinaryForGpu);

  const int baseline = CountOpenFds();
  constexpr int kIterations = 32;
  for (int i = 0; i < kIterations; ++i) {
    HIP_CHECK_ERROR(hipModuleLoad(&module, path.c_str()), hipErrorNoBinaryForGpu);
  }
  const int after = CountOpenFds();
  INFO("Open FDs before: " << baseline << ", after " << kIterations
                           << " failed loads: " << after);
  REQUIRE(after == baseline);
}
#endif

HIP_TEST_CASE(Unit_hipModuleLoad_Negative_MalformedFatBinaryBounds) {
  HIP_CHECK(hipFree(nullptr));

  // hipModuleLoadData is not checked here: it has no length parameter, so a
  // malformed image on that path is undefined behavior.
  SECTION("code object offset is outside the readable image") {
    ExpectFileLoadRejected(BuildBundle(kOutOfBoundsOffset, kCodeObjectSize));
  }

  SECTION("code object size crosses the mapped file boundary") {
    auto bundle = BuildBundle(kComgrHeaderWindow - 1, 2);
    REQUIRE(bundle.size() < kComgrHeaderWindow);
    bundle.resize(kComgrHeaderWindow);
    ExpectFileLoadRejected(bundle);
  }
}
