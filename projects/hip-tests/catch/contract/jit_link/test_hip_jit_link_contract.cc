/*
 * Copyright Advanced Micro Devices, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime_api.h>
#include <hip_test_common.hh>

// BACKEND-DIFF: The JIT linker lifecycle (hipLinkCreate/hipLinkAddData/
// hipLinkAddFile/hipLinkComplete/hipLinkDestroy) and the hipJitInputSpirv input
// type are AMD-only in this tree; the NVIDIA backend does not expose them, so
// this whole translation unit builds only on AMD. Parity would require NVIDIA to
// surface an equivalent JIT-link API (CUDA's cuLink* family) through HIP.
#if HT_NVIDIA
// @asserts: hipLinkCreate - NVIDIA backend does not expose this API family; the contract is skipped until backend parity exists
HIP_TEST_CASE(Contract_JitLink_HipLinkCreate_NvidiaUnsupported_IsSkipped) {
  HIP_SKIP_TEST("The HIP JIT-linker lifecycle APIs are not exposed by the NVIDIA backend.");
}
#endif  // HT_NVIDIA

#if HT_AMD
namespace {
constexpr uint32_t kDummyInput = 0x12345678;
constexpr char kMissingFile[] = "hip-contract-test-missing.spv";

hipLinkState_t CreateLinkState() {
  hipLinkState_t state = nullptr;
  HIP_CHECK(hipLinkCreate(0, nullptr, nullptr, &state));
  REQUIRE(state != nullptr);
  return state;
}
}  // namespace

// @asserts: hipLinkCreate - rejects a null output state pointer
HIP_TEST_CASE(Contract_JitLink_HipLinkCreate_NullState_IsRejected) {
  REQUIRE(hipLinkCreate(0, nullptr, nullptr, nullptr) != hipSuccess);
}

// @asserts: hipLinkCreate - a created link state round-trips through hipLinkDestroy without error
HIP_TEST_CASE(Contract_JitLink_HipLinkCreate_Destroy_RoundTrips) {
  hipLinkState_t state = CreateLinkState();

  HIP_CHECK(hipLinkDestroy(state));
}

// @asserts: hipLinkDestroy - rejects a null link state handle
HIP_TEST_CASE(Contract_JitLink_HipLinkDestroy_InvalidHandle_IsRejected) {
  REQUIRE(hipLinkDestroy(nullptr) != hipSuccess);
}

// @asserts: hipLinkComplete - rejects null output image and size pointers
HIP_TEST_CASE(Contract_JitLink_HipLinkComplete_NullOutputs_AreRejected) {
  hipLinkState_t state = CreateLinkState();

  REQUIRE(hipLinkComplete(state, nullptr, nullptr) != hipSuccess);

  HIP_CHECK(hipLinkDestroy(state));
}

// @asserts: hipLinkAddData - rejects a null/invalid image and a malformed input of a valid type
HIP_TEST_CASE(Contract_JitLink_HipLinkAddData_InvalidImage_IsRejected) {
  hipLinkState_t state = CreateLinkState();

  REQUIRE(hipLinkAddData(state, hipJitInputSpirv, nullptr, 0, "invalid", 0, nullptr, nullptr) !=
          hipSuccess);
  REQUIRE(hipLinkAddData(state, hipJitInputPtx, const_cast<uint32_t*>(&kDummyInput),
                         sizeof(kDummyInput), "ptx", 0, nullptr, nullptr) != hipSuccess);

  HIP_CHECK(hipLinkDestroy(state));
}

// @asserts: hipLinkAddData - rejects hipJitInputSpirv input with a malformed SPIR-V header
HIP_TEST_CASE(Contract_JitLink_HipLinkAddData_MalformedSpirv_IsRejected) {
  hipLinkState_t state = CreateLinkState();

  // Valid magic and version, nonzero reserved schema word
  const uint32_t header[] = {0x07230203, 0x00010000, 0, 1, 1};
  REQUIRE(hipLinkAddData(state, hipJitInputSpirv, const_cast<uint32_t*>(header), sizeof(header),
                         "malformed", 0, nullptr, nullptr) != hipSuccess);
  (void)hipGetLastError();

  HIP_CHECK(hipLinkDestroy(state));
}

// @asserts: hipLinkAddFile - rejects adding a file with an unsupported input type / missing file
HIP_TEST_CASE(Contract_JitLink_HipLinkAddFile_InvalidInputType_IsRejected) {
  hipLinkState_t state = CreateLinkState();

  REQUIRE(hipLinkAddFile(state, hipJitInputFatBinary, kMissingFile, 0, nullptr, nullptr) !=
          hipSuccess);

  HIP_CHECK(hipLinkDestroy(state));
}
#endif  // HT_AMD
