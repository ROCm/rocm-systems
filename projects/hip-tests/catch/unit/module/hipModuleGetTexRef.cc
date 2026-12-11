/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_module_common.hh"

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>

// CUDA exposes legacy texture-reference APIs only before CUDA 12.
#if defined(__HIP_PLATFORM_AMD__) || CUDA_VERSION < CUDA_12000

static hipModule_t GetModule() {
  HIP_CHECK(hipFree(nullptr));
  static const auto mg = ModuleGuard::LoadModule("get_tex_ref_module.code");
  return mg.module();
}

HIP_TEST_CASE(Unit_hipModuleGetTexRef_Positive_Basic) {
  CHECK_IMAGE_SUPPORT
  hipTexRef tex_ref = nullptr;
  HIP_CHECK(hipModuleGetTexRef(&tex_ref, GetModule(), "tex"));
  REQUIRE(tex_ref != nullptr);
}

// CUDA 12 introduced library APIs after NVIDIA stopped exposing legacy texture-reference APIs, so
// no NVIDIA toolkit version supports this combination.
#if HT_AMD
// Per-device texture-reference bindings for library-owned modules are deferred to a follow-up.
HIP_TEST_CASE(Unit_hipModuleGetTexRef_LibraryModuleUnsupported) {
  hipLibrary_t library = nullptr;
  HIP_CHECK(hipLibraryLoadFromFile(&library, "get_tex_ref_module.code", nullptr, nullptr, 0,
                                   nullptr, nullptr, 0));
  hipModule_t module = nullptr;
  HIP_CHECK(hipLibraryGetModule(&module, library));
  hipTexRef ref = nullptr;
  HIP_CHECK_ERROR(hipModuleGetTexRef(&ref, module, "tex"), hipErrorNotSupported);
  HIP_CHECK(hipLibraryUnload(library));
  (void)hipGetLastError();
}
#endif

HIP_TEST_CASE(Unit_hipModuleGetTexRef_Negative_Parameters) {
  CHECK_IMAGE_SUPPORT
  hipModule_t module = GetModule();
  hipTexRef tex_ref = nullptr;

  SECTION("texRef == nullptr") {
    HIP_CHECK_ERROR(hipModuleGetTexRef(nullptr, module, "tex"), hipErrorInvalidValue);
  }

  SECTION("name == nullptr") {
    HIP_CHECK_ERROR(hipModuleGetTexRef(&tex_ref, module, nullptr), hipErrorInvalidValue);
  }

  SECTION("name == non existent texture") {
    HIP_CHECK_ERROR(hipModuleGetTexRef(&tex_ref, module, "non_existent_texture"), hipErrorNotFound);
  }
}

HIP_TEST_CASE(Unit_hipModuleGetTexRef_Negative_Hmod_Is_Nullptr) {
  CHECK_IMAGE_SUPPORT
  hipTexRef tex_ref = nullptr;

  CTX_CREATE();
  HIP_CHECK_ERROR(hipModuleGetTexRef(&tex_ref, nullptr, "tex"), hipErrorInvalidResourceHandle);
  CTX_DESTROY();
}

HIP_TEST_CASE(Unit_hipModuleGetTexRef_Negative_Name_Is_Empty_String) {
  CHECK_IMAGE_SUPPORT
  hipModule_t module = GetModule();
  hipTexRef tex_ref = nullptr;

  HIP_CHECK_ERROR(hipModuleGetTexRef(&tex_ref, module, ""), hipErrorInvalidValue);
}

#endif
