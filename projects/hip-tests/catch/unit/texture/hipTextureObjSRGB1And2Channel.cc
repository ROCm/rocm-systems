/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>
#include <hip_test_checkers.hh>
#include <hip_texture_helper.hh>

#include <vector>

__global__ void tex1DSRGBFloatKernel(float* outputData, hipTextureObject_t textureObject) {
#if !__HIP_NO_IMAGE_SUPPORT
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  outputData[x] = tex1D<float>(textureObject, x);
#endif
}

__global__ void tex1DSRGBFloat2Kernel(float2* outputData, hipTextureObject_t textureObject) {
#if !__HIP_NO_IMAGE_SUPPORT
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  outputData[x] = tex1D<float2>(textureObject, x);
#endif
}

// float4 for every channel count, so one kernel covers the 1-, 2- and 4-channel pitched cases;
// the channels a narrower format does not have read back as the usual 0/1 defaults.
__global__ void tex2DSRGBFloat4Kernel(float4* outputData, hipTextureObject_t textureObject,
                                      int width) {
#if !__HIP_NO_IMAGE_SUPPORT
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  outputData[y * width + x] = tex2D<float4>(textureObject, x, y);
#endif
}

// Unnormalized point sampling, so no filtering or addressing contributes to the comparison.
static hipTextureDesc makePointTexDesc(bool sRGB) {
  hipTextureDesc texDesc;
  memset(&texDesc, 0, sizeof(texDesc));
  texDesc.addressMode[0] = hipAddressModeClamp;
  texDesc.addressMode[1] = hipAddressModeClamp;
  texDesc.filterMode = hipFilterModePoint;
  texDesc.readMode = hipReadModeNormalizedFloat;
  texDesc.normalizedCoords = 0;
  texDesc.sRGB = sRGB ? 1 : 0;
  return texDesc;
}

// Re-encode both sides before comparing, as the 4-channel test and the OpenCL CTS do, so the
// hardware table and the host pow() need only agree within the sampling threshold. A missing
// decode still fails: the raw byte re-encodes far outside it.
static bool compareSRGB(float gpuLinear, float cpuLinear, bool sRGB) {
  constexpr float uCharMax = UCHAR_MAX;
  float gpuOutput = sRGB ? hipSRGBMap(gpuLinear) : gpuLinear;
  float cpuExpected = sRGB ? hipSRGBMap(cpuLinear) : cpuLinear;
  gpuOutput *= uCharMax;
  cpuExpected *= uCharMax;
  return sRGB ? hipTextureSamplingVerify<float, hipFilterModePoint, true>(gpuOutput, cpuExpected)
              : hipTextureSamplingVerify<float, hipFilterModePoint, false>(gpuOutput, cpuExpected);
}

static float expectedChannel(unsigned char texel, bool sRGB) {
  constexpr float uCharMax = UCHAR_MAX;
  const float normalized = texel / uCharMax;
  return sRGB ? hipSRGBUnmap(normalized) : normalized;
}

static void run1ChannelTest(const int width, const bool sRGB) {
  std::vector<unsigned char> hData(width);
  for (int j = 0; j < width; j++) {
    hData[j] = static_cast<unsigned char>(j);
  }

  hipChannelFormatDesc channelDesc = hipCreateChannelDesc<unsigned char>();
  hipArray_t hipArray = nullptr;
  HIP_CHECK(hipMallocArray(&hipArray, &channelDesc, width));
  HIP_CHECK(hipMemcpy2DToArray(hipArray, 0, 0, hData.data(), width * sizeof(unsigned char),
                               width * sizeof(unsigned char), 1, hipMemcpyHostToDevice));

  hipResourceDesc resDesc;
  memset(&resDesc, 0, sizeof(resDesc));
  resDesc.resType = hipResourceTypeArray;
  resDesc.res.array.array = hipArray;

  hipTextureDesc texDesc = makePointTexDesc(sRGB);

  hipTextureObject_t textureObject = 0;
  HIP_CHECK(hipCreateTextureObject(&textureObject, &resDesc, &texDesc, nullptr));

  float* dData = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dData), width * sizeof(float)));

  dim3 dimBlock(16, 1, 1);
  dim3 dimGrid((width + dimBlock.x - 1) / dimBlock.x, 1, 1);
  hipLaunchKernelGGL(tex1DSRGBFloatKernel, dimGrid, dimBlock, 0, 0, dData, textureObject);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float> hOutputData(width);
  HIP_CHECK(hipMemcpy(hOutputData.data(), dData, width * sizeof(float), hipMemcpyDeviceToHost));

  bool result = true;
  for (int j = 0; j < width; j++) {
    const float cpuExpected = expectedChannel(hData[j], sRGB);
    if (!compareSRGB(hOutputData[j], cpuExpected, sRGB)) {
      WARN("Mismatch at (" << j << ") texel " << static_cast<int>(hData[j]) << " GPU output: "
                           << hOutputData[j] << " CPU expected: " << cpuExpected << "\n");
      result = false;
      break;
    }
  }

  HIP_CHECK(hipDestroyTextureObject(textureObject));
  HIP_CHECK(hipFree(dData));
  HIP_CHECK(hipFreeArray(hipArray));
  REQUIRE(result);
}

static void run2ChannelTest(const int width, const bool sRGB) {
  std::vector<uchar2> hData(width);
  for (int j = 0; j < width; j++) {
    hData[j].x = static_cast<unsigned char>(j);
    hData[j].y = static_cast<unsigned char>(UCHAR_MAX - j);
  }

  hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar2>();
  hipArray_t hipArray = nullptr;
  HIP_CHECK(hipMallocArray(&hipArray, &channelDesc, width));
  HIP_CHECK(hipMemcpy2DToArray(hipArray, 0, 0, hData.data(), width * sizeof(uchar2),
                               width * sizeof(uchar2), 1, hipMemcpyHostToDevice));

  hipResourceDesc resDesc;
  memset(&resDesc, 0, sizeof(resDesc));
  resDesc.resType = hipResourceTypeArray;
  resDesc.res.array.array = hipArray;

  hipTextureDesc texDesc = makePointTexDesc(sRGB);

  hipTextureObject_t textureObject = 0;
  HIP_CHECK(hipCreateTextureObject(&textureObject, &resDesc, &texDesc, nullptr));

  float2* dData = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dData), width * sizeof(float2)));

  dim3 dimBlock(16, 1, 1);
  dim3 dimGrid((width + dimBlock.x - 1) / dimBlock.x, 1, 1);
  hipLaunchKernelGGL(tex1DSRGBFloat2Kernel, dimGrid, dimBlock, 0, 0, dData, textureObject);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipDeviceSynchronize());

  std::vector<float2> hOutputData(width);
  HIP_CHECK(hipMemcpy(hOutputData.data(), dData, width * sizeof(float2), hipMemcpyDeviceToHost));

  bool result = true;
  for (int j = 0; j < width; j++) {
    const float expectedX = expectedChannel(hData[j].x, sRGB);
    const float expectedY = expectedChannel(hData[j].y, sRGB);
    if (!compareSRGB(hOutputData[j].x, expectedX, sRGB) ||
        !compareSRGB(hOutputData[j].y, expectedY, sRGB)) {
      WARN("Mismatch at (" << j << ") texel " << static_cast<int>(hData[j].x) << ", "
                           << static_cast<int>(hData[j].y) << " GPU output: " << hOutputData[j].x
                           << ", " << hOutputData[j].y << " CPU expected: " << expectedX << ", "
                           << expectedY << "\n");
      result = false;
      break;
    }
  }

  HIP_CHECK(hipDestroyTextureObject(textureObject));
  HIP_CHECK(hipFree(dData));
  HIP_CHECK(hipFreeArray(hipArray));
  REQUIRE(result);
}

// A 1-channel 8-bit sRGB texture must be decoded, not sampled raw.
HIP_TEST_CASE(Unit_hipTextureObjSRGB1Channel_array) {
  CHECK_IMAGE_SUPPORT
  run1ChannelTest(256, true);
}

// Control arm: without the flag the array must come back linear. Point sampling makes this
// exact, so it fails if the decode is applied unconditionally.
HIP_TEST_CASE(Unit_hipTextureObjSRGB1Channel_arrayLinear) {
  CHECK_IMAGE_SUPPORT
  run1ChannelTest(256, false);
}

// A 2-channel 8-bit sRGB texture must decode both channels.
HIP_TEST_CASE(Unit_hipTextureObjSRGB2Channel_array) {
  CHECK_IMAGE_SUPPORT
  run2ChannelTest(256, true);
}

HIP_TEST_CASE(Unit_hipTextureObjSRGB2Channel_arrayLinear) {
  CHECK_IMAGE_SUPPORT
  run2ChannelTest(256, false);
}

// Undecodable formats must error, not silently drop the flag. 4-channel float was already
// refused; these are the 1- and 2-channel cases that used to return hipSuccess.
HIP_TEST_CASE(Unit_hipTextureObjSRGB1And2Channel_unsupportedFormat) {
  CHECK_IMAGE_SUPPORT
#if !HT_AMD
  HIP_SKIP_TEST("sRGB rejection for undecodable 1-/2-channel formats is AMD-specific");
#endif

  constexpr int width = 64;
  hipTextureDesc texDesc = makePointTexDesc(true);

  auto expectRejected = [&](const hipChannelFormatDesc& channelDesc, const char* what) {
    hipArray_t hipArray = nullptr;
    HIP_CHECK(hipMallocArray(&hipArray, &channelDesc, width));

    hipResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypeArray;
    resDesc.res.array.array = hipArray;

    hipTextureObject_t textureObject = 0;
    hipError_t ret = hipCreateTextureObject(&textureObject, &resDesc, &texDesc, nullptr);
    // Release everything before asserting, so a failed REQUIRE cannot leak, and swallow the
    // sticky error the expected failure leaves behind.
    if (ret == hipSuccess) {
      HIP_CHECK(hipDestroyTextureObject(textureObject));
    }
    HIP_CHECK(hipFreeArray(hipArray));
    (void)hipGetLastError();

    INFO("sRGB over " << what);
    REQUIRE(ret == hipErrorInvalidValue);
  };

  expectRejected(hipCreateChannelDesc<float>(), "1-channel float");
  expectRejected(hipCreateChannelDesc<float2>(), "2-channel float");
  expectRejected(hipCreateChannelDesc<ushort1>(), "1-channel 16-bit");
  expectRejected(hipCreateChannelDesc<ushort2>(), "2-channel 16-bit");
}

// hipResourceTypeLinear is CL_MEM_OBJECT_IMAGE1D_BUFFER (HSA 1DB). A buffer descriptor
// supports only a subset of formats and sRGB is not one - see the 1DB arm of
// ImageLutGfx11::MapFormat - so this stays rejected, as the 4-channel sRGB orders already are.
HIP_TEST_CASE(Unit_hipTextureObjSRGB1And2Channel_linearRejected) {
  CHECK_IMAGE_SUPPORT
#if !HT_AMD
  HIP_SKIP_TEST("sRGB rejection for hipResourceTypeLinear is AMD-specific");
#endif

  constexpr int width = 64;
  unsigned char* devPtr = nullptr;
  HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&devPtr), width * sizeof(uchar2)));

  hipTextureDesc texDesc = makePointTexDesc(true);

  // Collect both results, release everything, then assert - so a failing REQUIRE cannot leak
  // devPtr, and the sticky error from the expected failure never reaches the next test.
  hipError_t rets[2] = {hipSuccess, hipSuccess};
  int i = 0;
  for (const auto& channelDesc :
       {hipCreateChannelDesc<unsigned char>(), hipCreateChannelDesc<uchar2>()}) {
    hipResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = hipResourceTypeLinear;
    resDesc.res.linear.devPtr = devPtr;
    resDesc.res.linear.sizeInBytes = width * sizeof(uchar2);
    resDesc.res.linear.desc = channelDesc;

    hipTextureObject_t textureObject = 0;
    rets[i] = hipCreateTextureObject(&textureObject, &resDesc, &texDesc, nullptr);
    if (rets[i] == hipSuccess) {
      HIP_CHECK(hipDestroyTextureObject(textureObject));
    }
    ++i;
  }

  HIP_CHECK(hipFree(devPtr));
  (void)hipGetLastError();

  INFO("1-channel=" << rets[0] << " 2-channel=" << rets[1]);
  REQUIRE(rets[0] == hipErrorInvalidValue);
  REQUIRE(rets[1] == hipErrorInvalidValue);
}

// hipResourceTypePitch2D is CL_MEM_OBJECT_IMAGE2D - a real image, so it does decode; only its
// memory layout is linear. Acceptance is a backend property, so rather than pin a return value
// this asserts 1 and 2 channels match the 4-channel case, i.e. no per-channel-count split.
//
// Creation status alone cannot tell "decoded" from "flag ignored" - both return hipSuccess - so
// whenever creation succeeds every texel is sampled and checked against the decoded value.
static hipError_t tryCreatePitch2DSRGB(const hipChannelFormatDesc& channelDesc,
                                       size_t bytesPerTexel, int numChannels,
                                       unsigned char fillByte) {
  constexpr size_t width = 64;
  constexpr size_t height = 16;
  void* devPtr = nullptr;
  size_t pitch = 0;
  HIP_CHECK(hipMallocPitch(&devPtr, &pitch, width * bytesPerTexel, height));
  // Every channel of every texel holds the same byte, so one expected value covers the whole
  // image regardless of channel count.
  HIP_CHECK(hipMemset2D(devPtr, pitch, fillByte, width * bytesPerTexel, height));

  hipResourceDesc resDesc;
  memset(&resDesc, 0, sizeof(resDesc));
  resDesc.resType = hipResourceTypePitch2D;
  resDesc.res.pitch2D.devPtr = devPtr;
  resDesc.res.pitch2D.width = width;
  resDesc.res.pitch2D.height = height;
  resDesc.res.pitch2D.pitchInBytes = pitch;
  resDesc.res.pitch2D.desc = channelDesc;

  hipTextureDesc texDesc = makePointTexDesc(true);

  hipTextureObject_t textureObject = 0;
  hipError_t ret = hipCreateTextureObject(&textureObject, &resDesc, &texDesc, nullptr);
  if (ret == hipSuccess) {
    float4* dData = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&dData), width * height * sizeof(float4)));

    dim3 dimBlock(16, 4, 1);
    dim3 dimGrid(width / dimBlock.x, height / dimBlock.y, 1);
    hipLaunchKernelGGL(tex2DSRGBFloat4Kernel, dimGrid, dimBlock, 0, 0, dData, textureObject,
                       static_cast<int>(width));
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    std::vector<float4> hOutputData(width * height);
    HIP_CHECK(hipMemcpy(hOutputData.data(), dData, width * height * sizeof(float4),
                        hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(dData));

    const float cpuExpected = expectedChannel(fillByte, true);
    bool result = true;
    for (size_t i = 0; i < hOutputData.size() && result; i++) {
      result = compareSRGB(hOutputData[i].x, cpuExpected, true);
      // The second component matters on its own: a view built with the wrong channel count can
      // decode x and leave y raw.
      if (result && numChannels >= 2) {
        result = compareSRGB(hOutputData[i].y, cpuExpected, true);
      }
    }
    INFO("pitch2D sRGB sample, " << numChannels << " channel(s), fill byte "
                                 << static_cast<int>(fillByte) << ": got " << hOutputData[0].x
                                 << "," << hOutputData[0].y << " expected " << cpuExpected);
    REQUIRE(result);

    HIP_CHECK(hipDestroyTextureObject(textureObject));
  }
  HIP_CHECK(hipFree(devPtr));
  // This probe expects a failure on some backends; do not let it leak into the next test.
  (void)hipGetLastError();
  return ret;
}

HIP_TEST_CASE(Unit_hipTextureObjSRGB1And2Channel_pitch2DMatches4Channel) {
  CHECK_IMAGE_SUPPORT

  // Two fill bytes rather than one: the decode is a curve, so a single value could in principle
  // agree with an undecoded read within the sampling threshold. 128 decodes to about 0.2158 and
  // 64 to about 0.0513, both far from their encoded 0.5020 and 0.2510.
  for (const unsigned char fillByte : {static_cast<unsigned char>(128),
                                       static_cast<unsigned char>(64)}) {
    const hipError_t oneChannel =
        tryCreatePitch2DSRGB(hipCreateChannelDesc<unsigned char>(),
                                                       sizeof(unsigned char), 1, fillByte);
    const hipError_t twoChannel =
        tryCreatePitch2DSRGB(hipCreateChannelDesc<uchar2>(), sizeof(uchar2), 2, fillByte);
    const hipError_t fourChannel =
        tryCreatePitch2DSRGB(hipCreateChannelDesc<uchar4>(), sizeof(uchar4), 4, fillByte);
    INFO("pitch2D sRGB, fill byte " << static_cast<int>(fillByte) << ": 4-channel=" << fourChannel
                                    << " 1-channel=" << oneChannel << " 2-channel=" << twoChannel);
    REQUIRE(oneChannel == hipSuccess);
    REQUIRE(twoChannel == hipSuccess);
    REQUIRE(fourChannel == hipSuccess);
  }
}
