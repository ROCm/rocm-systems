/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_temp_path.hh>
#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <random>
#include <vector>
#include <string>

static constexpr const char* SPIRV_FILE = "addKernel.spv";
static constexpr const char* SPIRV_BUNDLED_FILE = "addKernel-bundle.spv";
static constexpr int ARRAY_SIZE = 1;
static constexpr int REF_VALUE = 5;

#if HT_AMD
static constexpr uint32_t kSpirvMagic = 0x07230203;
static constexpr uint32_t kSpirvVersion10 = 0x00010000;

static std::vector<char> SpirvWords(std::initializer_list<uint32_t> words) {
  std::vector<char> bytes(words.size() * sizeof(uint32_t));
  std::memcpy(bytes.data(), words.begin(), bytes.size());
  return bytes;
}

namespace {
// Removes the file even when an assertion fails
struct TempFile {
  const std::string path;
  ~TempFile() { std::remove(path.c_str()); }
};
}  // namespace

static inline bool load_co_from_file(const char *filename, std::vector<char> &co_source) {
    std::ifstream file_stream{filename, std::ios_base::in | std::ios_base::binary};
    if (!file_stream.good()) {
        return false;
    }

    file_stream.seekg(0, std::ios::end);
    std::streampos file_size = file_stream.tellg();
    file_stream.seekg(0, std::ios::beg);

    // Read the file contents
    co_source.resize(file_size);
    file_stream.read(co_source.data(), file_size);

    file_stream.close();

    return true;
}

static inline void JitLink(hipModule_t *Module, hipFunction_t *Kernel, hipLinkState_t *LinkState,
             hipJitInputType input_type, bool from_file, const char *filename) {

   const char* isaopts[] = {"-mllvm", "-inline-threshold=1", "-mllvm", "-inlinehint-threshold=1"};
   std::vector<hipJitOption> jit_options = {hipJitOptionIRtoISAOptExt,
                                               hipJitOptionIRtoISAOptCountExt};
   size_t isaoptssize = 4;
   const void* lopts[] = {(void*)isaopts, (void*)(isaoptssize)};


   HIP_CHECK(hipLinkCreate(jit_options.size(), jit_options.data(), (void **)lopts, LinkState));

   if (!from_file) {
      std::vector<char> co_source;
      REQUIRE(load_co_from_file(filename, co_source) == true);
      HIP_CHECK(hipLinkAddData(*LinkState, input_type, (void*)co_source.data(), co_source.size(),
                               "LinkSPIRV1", 0, nullptr, nullptr));
   } else {
      HIP_CHECK(hipLinkAddFile(*LinkState,input_type, filename, 0, nullptr, nullptr));
   }

   void *linkOut;
   size_t linkSize = 0;
   // Complete Linker Step
   HIP_CHECK(hipLinkComplete(*LinkState, &linkOut, &linkSize));

   // Load codeobject into module
   HIP_CHECK(hipModuleLoadData(Module, linkOut));

   // Locate Kernel Entry Point
   HIP_CHECK(hipModuleGetFunction(Kernel, *Module, "addKernel"));

   // Destroy Linker invocation
   HIP_CHECK(hipLinkDestroy(*LinkState));

}

/**
 * Test Description
 * ------------------------
 *  - Validates SPIR-V linking and kernel execution using HIP's JIT linker with both bundled and
 * unbundled SPIR-V code objects. Tests both hipLinkAddData and hipLinkAddFile APIs
 *
 * Test source
 * ------------------------
 *  - unit/module/hipLinkCreate.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hip_linker_spirv_input) {
    size_t N = ARRAY_SIZE;
    size_t sizeBytes = N * sizeof(int);
    int *A_h = new int[sizeBytes];
    REQUIRE(A_h != nullptr);
    int *A_d; HIP_CHECK(hipMalloc(&A_d, sizeBytes));
    REQUIRE(A_d != nullptr);

    for ( int i = 0; i < N; i++) {
        A_h[i] = REF_VALUE + i;
    }
    HIP_CHECK(hipMemcpy(A_d, A_h, sizeBytes, hipMemcpyHostToDevice));

    hipModule_t Module;
    hipFunction_t Kernel;
    hipLinkState_t Linkstate;

    bool from_file = false;
    hipJitInputType input_type= hipJitInputSpirv;
    const char *filename;
    SECTION("Link Add Data with Bundled Spirv") {
        from_file = false;
        input_type = hipJitInputSpirv;
        filename = SPIRV_BUNDLED_FILE;
    }
    SECTION("Link Add Data with UnBundled Spirv") {
        from_file = false;
        input_type = hipJitInputSpirv;
        filename = SPIRV_FILE;
    }
    SECTION("Link Add File with Bundled Spirv") {
        from_file = true;
        input_type = hipJitInputSpirv;
        filename = SPIRV_BUNDLED_FILE;
    }
    SECTION("Link Add File with UnBundled Spirv") {
        from_file = true;
        input_type = hipJitInputSpirv;
        filename = SPIRV_FILE;
    }

    JitLink(&Module, &Kernel, &Linkstate, input_type, from_file,filename);
    void *args[2] = {&A_d, &N};
    HIP_CHECK(hipModuleLaunchKernel(Kernel, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
    HIP_CHECK(hipModuleUnload(Module));
    HIP_CHECK(hipMemcpy(A_h, A_d, sizeBytes, hipMemcpyDeviceToHost));
    REQUIRE(A_h[0] == REF_VALUE + 2);
    HIP_CHECK(hipFree(A_d));
    delete[] A_h;
}

/**
 * Test Description
 * ------------------------
 * Negative test cases for hipLinkCreate to verify it fails gracefully with invalid arguments like
 * null pointers and mismatched option arrays.
 *
 * Test source
 * ------------------------
 *  - unit/module/hipLinkCreate.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipLinkCreate_Negative) {

    hipLinkState_t linkstate;
    hipJitOption options[4];
    void *optionVals[4];
    options[0] = hipJitOptionInfoLogBuffer;
    options[1] = hipJitOptionInfoLogBufferSizeBytes;
    options[2] = hipJitOptionErrorLogBuffer;
    options[3] = hipJitOptionErrorLogBufferSizeBytes;

    SECTION("linkstate == nullptr") {
        HIP_CHECK_ERROR(hipLinkCreate(0, options, optionVals, nullptr), hipErrorInvalidValue);
    }
    SECTION("num_options != 0 & option val pptr == nullptr") {
        HIP_CHECK_ERROR(hipLinkCreate(4, options, nullptr, &linkstate), hipErrorInvalidValue);
    }
    SECTION("num_options != 0 & option val ptr == nullptr") {
        HIP_CHECK_ERROR(hipLinkCreate(4, options, optionVals, &linkstate), hipErrorInvalidValue);
    }

}
/**
 * Test Description
 * ------------------------
 *  - Validates that unsupported CUDA only options don't crash the linker and result in the correct
 * error.
 *
 * Test source
 * ------------------------
 *  - unit/module/hipLinkCreate.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipLinkCreate_AddLinker_CUDA_only_options) {
  hipLinkState_t linkstate;
  // Random options so that it is not null
  const char* isaopts[] = {"-mllvm", "-inline-threshold=1", "-mllvm", "-inlinehint-threshold=1"};
  size_t isaoptssize = 4;
  const void* lopts[] = {(void*)isaopts, (void*)(isaoptssize)};

  std::vector<hipJitOption> options = {hipJitOptionMaxRegisters,
                                       hipJitOptionThreadsPerBlock,
                                       hipJitOptionWallTime,
                                       hipJitOptionInfoLogBuffer,
                                       hipJitOptionInfoLogBufferSizeBytes,
                                       hipJitOptionErrorLogBuffer,
                                       hipJitOptionErrorLogBufferSizeBytes,
                                       hipJitOptionOptimizationLevel,
                                       hipJitOptionTargetFromContext,
                                       hipJitOptionTarget,
                                       hipJitOptionFallbackStrategy,
                                       hipJitOptionGenerateDebugInfo,
                                       hipJitOptionLogVerbose,
                                       hipJitOptionGenerateLineInfo,
                                       hipJitOptionCacheMode,
                                       hipJitOptionSm3xOpt,
                                       hipJitOptionFastCompile,
                                       hipJitOptionGlobalSymbolNames,
                                       hipJitOptionGlobalSymbolAddresses,
                                       hipJitOptionGlobalSymbolCount,
                                       hipJitOptionLto,
                                       hipJitOptionFtz,
                                       hipJitOptionPrecDiv,
                                       hipJitOptionPrecSqrt,
                                       hipJitOptionFma,
                                       hipJitOptionPositionIndependentCode,
                                       hipJitOptionMinCTAPerSM,
                                       hipJitOptionMaxThreadsPerBlock,
                                       hipJitOptionOverrideDirectiveValues,
                                       hipJitOptionNumOptions};

  HIP_CHECK_ERROR(hipLinkCreate(options.size(), options.data(), (void**)lopts, &linkstate),
                  hipErrorInvalidValue);
}

/**
 * Test Description
 * ------------------------
 *  Verifies error handling of hipLinkAddFile when given invalid parameters, input types, or
 * nonexistent files.
 *
 * Test source
 * ------------------------
 *  - unit/module/hipLinkCreate.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.4
 */
HIP_TEST_CASE(Unit_hipLinkAddFile_Negative) {
    hipLinkState_t linkstate;
    HIP_CHECK(hipLinkCreate(0, nullptr, nullptr, &linkstate));

    SECTION("linkstate == nullptr") {
        HIP_CHECK_ERROR(hipLinkAddFile(nullptr, hipJitInputSpirv, SPIRV_FILE, 0, nullptr, nullptr),
                                                                        hipErrorInvalidHandle);
    }
    SECTION("Jit input Cubin") {
        HIP_CHECK_ERROR(
                hipLinkAddFile(linkstate, hipJitInputCubin, SPIRV_FILE, 0, nullptr, nullptr),
                                                                        hipErrorInvalidValue);
    }
    SECTION("Jit Input PTX") {
        HIP_CHECK_ERROR(hipLinkAddFile(linkstate, hipJitInputPtx, SPIRV_FILE, 0, nullptr, nullptr),
                                                                        hipErrorInvalidValue);
    }
    SECTION("Input File not valid") {
        HIP_CHECK_ERROR(
                hipLinkAddFile(linkstate, hipJitInputSpirv, "unknown_file", 0, nullptr, nullptr),
                                                                    hipErrorInvalidConfiguration);
    }
    SECTION("Input File not SPIR-V") {
        const TempFile temp{hip_test::TempPath("hipLinkAddFile-not-spirv", ".spv")};
        const std::vector<char> image = SpirvWords({0x07230204, kSpirvVersion10, 0, 1, 0});
        std::ofstream file(temp.path, std::ios::binary);
        file.write(image.data(), image.size());
        file.close();
        REQUIRE(file.good());
        HIP_CHECK_ERROR(hipLinkAddFile(linkstate, hipJitInputSpirv, temp.path.c_str(), 0, nullptr,
                                       nullptr),
                        hipErrorInvalidConfiguration);
    }
    (void)hipGetLastError();
    HIP_CHECK(hipLinkDestroy(linkstate));
}

/**
 * Test Description
 * ------------------------
 *  - Verifies hipLinkAddData rejects hipJitInputSpirv input that does not start with a valid SPIR-V
 * header, or an offload bundle without a SPIR-V entry, instead of passing it to comgr.
 *
 * Test source
 * ------------------------
 *  - unit/module/hipLinkCreate.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 7.19
 */
HIP_TEST_CASE(Unit_hipLinkAddData_InvalidSpirv) {
    hipLinkState_t linkstate;
    HIP_CHECK(hipLinkCreate(0, nullptr, nullptr, &linkstate));

    std::vector<char> image;
    SECTION("Random bytes") {
        std::mt19937 rng(0);
        image.resize(4096);
        for (auto& c : image) c = static_cast<char>(rng());
    }
    SECTION("One byte") {
        image = {0x03};
    }
    SECTION("Truncated header") {
        image = SpirvWords({kSpirvMagic, kSpirvVersion10, 0, 1});
    }
    SECTION("Wrong magic") {
        image = SpirvWords({0x07230204, kSpirvVersion10, 0, 1, 0});
    }
    SECTION("Reserved version bits set") {
        image = SpirvWords({kSpirvMagic, 0x00010601, 0, 1, 0});
    }
    SECTION("Nonzero schema") {
        image = SpirvWords({kSpirvMagic, kSpirvVersion10, 0, 1, 1});
    }
    SECTION("Offload bundle without SPIR-V entry") {
        const std::string magic = "__CLANG_OFFLOAD_BUNDLE__";
        image.assign(magic.begin(), magic.end());
        image.resize(magic.size() + sizeof(uint64_t), 0);  // entry count 0
    }

    HIP_CHECK_ERROR(hipLinkAddData(linkstate, hipJitInputSpirv, image.data(), image.size(),
                                   "invalid", 0, nullptr, nullptr),
                    hipErrorInvalidConfiguration);
    (void)hipGetLastError();
    HIP_CHECK(hipLinkDestroy(linkstate));
}
#endif
