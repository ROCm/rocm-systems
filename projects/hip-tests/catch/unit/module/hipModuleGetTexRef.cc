/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "hip_module_common.hh"

#include <hip_test_common.hh>
#include <hip/hip_runtime_api.h>

#if defined(__HIP_PLATFORM_AMD__) || CUDA_VERSION < CUDA_12000

static hipModule_t GetModule() {
  HIP_CHECK(hipFree(nullptr));
  static const auto mg = ModuleGuard::LoadModule("get_tex_ref_module.code");
  return mg.module();
}

HIP_TEST_CASE(Unit_hipModuleGetTexRef_Positive_Basic) {
  CHECK_IMAGE_SUPPORT
  int load_device = 0;
  HIP_CHECK(hipGetDevice(&load_device));
  hipTexRef tex_ref = nullptr;
  HIP_CHECK(hipModuleGetTexRef(&tex_ref, GetModule(), "tex"));
  REQUIRE(tex_ref != nullptr);

  int device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count > 1) {
    HIP_CHECK(hipSetDevice((load_device + 1) % device_count));
    if (HipTest::isImageSupported()) {
      hipTexRef tex_ref_after_switch = nullptr;
      HIP_CHECK(hipModuleGetTexRef(&tex_ref_after_switch, GetModule(), "tex"));
      REQUIRE(tex_ref_after_switch == tex_ref);
    }
    HIP_CHECK(hipSetDevice(load_device));
  }
}

#if HT_AMD
HIP_TEST_CASE(Unit_hipModuleGetTexRef_CrossDeviceImageSupport) {
  const int device_count = HipTest::getDeviceCount();
  if (device_count < 2) {
    HIP_SKIP_TEST(HipTest::SkipReason::kFewerThanTwoGpus);
  }

  int load_device = 0;
  HIP_CHECK(hipGetDevice(&load_device));
  const bool supports_images = HipTest::isImageSupported();
  const auto module = ModuleGuard::LoadModule("get_tex_ref_module.code");

  for (int device = 0; device < device_count; ++device) {
    if (device == load_device) {
      continue;
    }

    INFO("module device: " << load_device << ", current device: " << device);
    HIP_CHECK(hipSetDevice(device));
    hipTexRef tex_ref = nullptr;
    const auto status = hipModuleGetTexRef(&tex_ref, module.module(), "tex");
    HIP_CHECK(hipSetDevice(load_device));

    if (supports_images) {
      HIP_CHECK(status);
      REQUIRE(tex_ref != nullptr);
    } else {
      HIP_CHECK_ERROR(status, hipErrorNotSupported);
      (void)hipGetLastError();
    }
  }
}

HIP_TEST_CASE(Unit_hipModuleGetTexRef_LibraryModulesHaveSeparateBindings) {
  std::vector<int> devices;
  const int device_count = HipTest::getDeviceCount();
  for (int device = 0; device < device_count && devices.size() < 2; ++device) {
    int supports_images = 0;
    HIP_CHECK(hipDeviceGetAttribute(&supports_images, hipDeviceAttributeImageSupport, device));
    if (supports_images != 0) {
      devices.push_back(device);
    }
  }
  if (devices.size() < 2) {
    HIP_SKIP_TEST("Requires two GPUs with image support.");
  }

  int original_device = 0;
  HIP_CHECK(hipGetDevice(&original_device));
  HIP_CHECK(hipSetDevice(devices[0]));
  hipLibrary_t library = nullptr;
  HIP_CHECK(hipLibraryLoadFromFile(&library, "get_tex_ref_module.code", nullptr, nullptr, 0,
                                   nullptr, nullptr, 0));
  hipModule_t modules[2]{};
  hipTexRef refs[2]{};
  void* buffers[2]{};
  for (size_t i = 0; i < devices.size(); ++i) {
    HIP_CHECK(hipSetDevice(devices[i]));
    HIP_CHECK(hipLibraryGetModule(&modules[i], library));
    HIP_CHECK(hipModuleGetTexRef(&refs[i], modules[i], "tex"));
    HIP_CHECK(hipMalloc(&buffers[i], sizeof(float)));
    size_t offset = 0;
    HIP_CHECK(hipTexRefSetAddress(&offset, refs[i], buffers[i], sizeof(float)));
  }
  REQUIRE(refs[0] != refs[1]);

  hipTexRef first_ref = nullptr;
  HIP_CHECK(hipModuleGetTexRef(&first_ref, modules[0], "tex"));
  REQUIRE(first_ref == refs[0]);
  size_t offset = 0;
  HIP_CHECK_ERROR(hipTexRefSetAddress(&offset, first_ref, buffers[1], sizeof(float)),
                  hipErrorInvalidDevice);
  (void)hipGetLastError();

  // Verify that each binding reached its own module's symbol.
  for (size_t i = 0; i < devices.size(); ++i) {
    HIP_CHECK(hipSetDevice(devices[i]));
    hipDeviceptr_t symbol = nullptr;
    size_t size = 0;
    HIP_CHECK(hipModuleGetGlobal(&symbol, &size, modules[i], "tex"));
    textureReference bound{};
    REQUIRE(size == sizeof(bound));
    HIP_CHECK(hipMemcpy(&bound, symbol, size, hipMemcpyDeviceToHost));
    REQUIRE(bound.textureObject == refs[i]->textureObject);
  }
  HIP_CHECK(hipLibraryUnload(library));
  for (size_t i = 0; i < devices.size(); ++i) {
    HIP_CHECK(hipSetDevice(devices[i]));
    HIP_CHECK(hipFree(buffers[i]));
  }
  HIP_CHECK(hipSetDevice(original_device));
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
