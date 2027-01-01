/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <cmath>

#include <hip_test_common.hh>

#include <hip/hip_bf16.h>
#include <hip/hip_fp4.h>
#include <hip/hip_fp16.h>

template <typename Lambda, typename... Type>
static __global__ void lambda_kernel_launch(Lambda l, Type... args) {
  l(args...);
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given double type data to FP4 type with E2M1
 * format.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_all_fp4_from_double) {
  SECTION("sanityx1") {
    std::vector<double> inputs{-1.0, 0.0, 1.0};
    for (const auto input : inputs) {
      __hip_fp4_e2m1 fp4(input);
      double ret = fp4;
      INFO("Original: " << input << " Return: " << ret);
      REQUIRE(ret == input);
    }
  }
  SECTION("sanityx2") {
    std::vector<double2> inputs{{-1.0, 1.0}, {-2.0, 2.0}};
    for (const auto input : inputs) {
      __hip_fp4x2_e2m1 fp4x2(input);
      double2 ret = fp4x2;
      INFO("Original: " << input.x << " Return: " << ret.x);
      INFO("Original: " << input.y << " Return: " << ret.y);

      REQUIRE(ret.x == input.x);
      REQUIRE(ret.y == input.y);
    }
  }
  SECTION("sanityx4") {
    std::vector<double4> inputs{
        {-1.0, 0.5, 1.5, 1.0}, {-2.0, 0.5, 1.5, 2.0}, {-3.0, 0.5, 1.5, 3.0}};
    for (const auto& input : inputs) {
      __hip_fp4x4_e2m1 fp4x4(input);
      double4 ret = fp4x4;
      INFO("Original: " << input.x << ", " << input.y << ", " << input.z << ", " << input.w
                        << " Return: " << ret.x << ", " << ret.y << ret.z << ", " << ret.w);
      REQUIRE(ret.x == input.x);
      REQUIRE(ret.y == input.y);
      REQUIRE(ret.z == input.z);
      REQUIRE(ret.w == input.w);
    }
  }
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given double data to FP4 type with E2M1
 * format in the device.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_all_fp4_from_double_device) {
  SECTION("sanityx1") {
    auto fp4x1_l = [] __device__(double* inputs, float* outputs, size_t size) {
      int i = threadIdx.x;
      if (i < size) {
        __hip_fp4_e2m1 fp4(inputs[i]);
        outputs[i] = fp4;
      }
    };

    std::vector<double> inputs{-1.0, 0.0, 1.0};
    double* d_in;
    float* d_out;
    HIP_CHECK(hipMalloc(&d_in, sizeof(double) * inputs.size()));
    HIP_CHECK(hipMalloc(&d_out, sizeof(float) * inputs.size()));

    HIP_CHECK(
        hipMemcpy(d_in, inputs.data(), sizeof(double) * inputs.size(), hipMemcpyHostToDevice));
    lambda_kernel_launch<<<1, 32>>>(fp4x1_l, d_in, d_out, inputs.size());
    std::vector<float> outputs(inputs.size(), 0.0f);
    HIP_CHECK(
        hipMemcpy(outputs.data(), d_out, sizeof(float) * inputs.size(), hipMemcpyDeviceToHost));

    for (size_t i = 0; i < inputs.size(); i++) {
      INFO("Original: " << inputs[i] << " Output: " << outputs[i]);
      REQUIRE(inputs[i] == outputs[i]);
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
  }

  SECTION("sanityx2") {
    auto fp4x2_l = [] __device__(double2 * inputs, float2 * outputs, size_t size) {
      int i = threadIdx.x;
      if (i < size) {
        __hip_fp4x2_e2m1 fp4(inputs[i]);
        outputs[i] = fp4;
      }
    };

    std::vector<double2> inputs{{-1.0, 0.0}, {0.0, 1.0}, {1.0, -1.0}, {1.0, 0.0}, {0.0, -1.0}};
    double2* d_in;
    float2* d_out;
    HIP_CHECK(hipMalloc(&d_in, sizeof(double2) * inputs.size()));
    HIP_CHECK(hipMalloc(&d_out, sizeof(float2) * inputs.size()));

    HIP_CHECK(
        hipMemcpy(d_in, inputs.data(), sizeof(double2) * inputs.size(), hipMemcpyHostToDevice));
    lambda_kernel_launch<<<1, 32>>>(fp4x2_l, d_in, d_out, inputs.size());
    std::vector<float2> outputs(inputs.size());
    HIP_CHECK(
        hipMemcpy(outputs.data(), d_out, sizeof(float2) * inputs.size(), hipMemcpyDeviceToHost));

    for (size_t i = 0; i < inputs.size(); i++) {
      INFO("Original: " << inputs[i].x << ", " << inputs[i].y << " Output: " << outputs[i].x << ", "
                        << outputs[i].y);
      REQUIRE(inputs[i].x == outputs[i].x);
      REQUIRE(inputs[i].y == outputs[i].y);
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
  }

  SECTION("sanityx4") {
    auto fp4x4_l = [] __device__(double4 * inputs, float4 * outputs, size_t size) {
      int i = threadIdx.x;
      if (i < size) {
        __hip_fp4x4_e2m1 fp4(inputs[i]);
        outputs[i] = fp4;
      }
    };

    std::vector<double4> inputs{
        {-1.0, 0.0, 1.0, 0.5}, {0.0, 1.0, -0.5, -1.0}, {1.0, 0.0, 1.0, -1.0}};
    double4* d_in;
    float4* d_out;
    HIP_CHECK(hipMalloc(&d_in, sizeof(double4) * inputs.size()));
    HIP_CHECK(hipMalloc(&d_out, sizeof(float4) * inputs.size()));

    HIP_CHECK(
        hipMemcpy(d_in, inputs.data(), sizeof(double4) * inputs.size(), hipMemcpyHostToDevice));
    lambda_kernel_launch<<<1, 32>>>(fp4x4_l, d_in, d_out, inputs.size());
    std::vector<float4> outputs(inputs.size());
    HIP_CHECK(
        hipMemcpy(outputs.data(), d_out, sizeof(float4) * inputs.size(), hipMemcpyDeviceToHost));

    for (size_t i = 0; i < inputs.size(); i++) {
      INFO("Original: " << inputs[i].x << ", " << inputs[i].y << ", " << inputs[i].z << ", "
                        << inputs[i].w << " Output: " << outputs[i].x << ", " << outputs[i].y
                        << ", " << outputs[i].z << ", " << outputs[i].w);
      REQUIRE(inputs[i].x == outputs[i].x);
      REQUIRE(inputs[i].y == outputs[i].y);
      REQUIRE(inputs[i].z == outputs[i].z);
      REQUIRE(inputs[i].w == outputs[i].w);
    }

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
  }
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given signed interger data to FP4 type with E2M1
 * format.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEMPLATE_TEST_CASE(Unit_all_fp4_from_interger_data, int, long int, long long int, short int) {
  SECTION("Fp4 with e2m1") {
    std::vector<TestType> input{-1, 0, 1};
    for (const auto val : input) {
      __hip_fp4_e2m1 fp4(val);
      float ret = fp4;
      INFO("In: " << val);
      INFO("Out: " << ret);
      REQUIRE(ret == val);
    }
  }
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given unsigned integer data to FP4 type with E2M1
 * format.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEMPLATE_TEST_CASE(Unit_all_fp4_from__unsigned_integer_data, unsigned int, unsigned long int,
                   unsigned long long int, unsigned short int) {
  SECTION("Fp4 with e2m1") {
    std::vector<TestType> input{1, 2, 3};
    for (const auto val : input) {
      __hip_fp4_e2m1 fp4(val);
      float ret = fp4;
      INFO("In: " << val);
      INFO("Out: " << ret);
      REQUIRE(ret == val);
    }
  }
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given signed interger data to FP4 type in device with E2M1
 * format.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */

HIP_TEMPLATE_TEST_CASE(Unit_all_fp4_from_integer_data_device, int, long int, long long int,
                   short int) {
  std::vector<float> all_fp4{-6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
                             0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f};
  auto fp4x1_l = [] __device__(TestType * inputs, float* outputs, size_t size) {
    int i = threadIdx.x;
    if (i < size) {
      __hip_fp4_e2m1 fp4(inputs[i]);
      outputs[i] = fp4;
    }
  };

  std::vector<TestType> inputs;
  inputs.reserve(30);
  for (int i = 0; i <= 6; i += 1) {
    inputs.push_back(i);
  }
  TestType* d_in;
  float* d_out;
  HIP_CHECK(hipMalloc(&d_in, sizeof(TestType) * inputs.size()));
  HIP_CHECK(hipMalloc(&d_out, sizeof(float) * inputs.size()));

  HIP_CHECK(
      hipMemcpy(d_in, inputs.data(), sizeof(TestType) * inputs.size(), hipMemcpyHostToDevice));
  lambda_kernel_launch<<<1, 32>>>(fp4x1_l, d_in, d_out, inputs.size());

  std::vector<float> outputs(inputs.size(), 0.0f);
  HIP_CHECK(hipMemcpy(outputs.data(), d_out, sizeof(float) * inputs.size(), hipMemcpyDeviceToHost));

  for (size_t i = 0; i < inputs.size(); i++) {
    auto lbound = std::lower_bound(all_fp4.begin(), all_fp4.end(), outputs[i]);
    INFO("Original: " << inputs[i] << " Output: " << *lbound);
    REQUIRE(*lbound == outputs[i]);
  }

  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_out));
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given unsigned interger data to FP4 type in device with E2M1
 * format.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEMPLATE_TEST_CASE(Unit_all_fp4_from__unsigned_integer_data_device, unsigned int,
                   unsigned long int, unsigned long long int, unsigned short int) {
  std::vector<float> all_fp4{-6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
                             0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f};
  auto fp4x1_l = [] __device__(TestType * inputs, float* outputs, size_t size) {
    int i = threadIdx.x;
    if (i < size) {
      __hip_fp4_e2m1 fp4(inputs[i]);
      outputs[i] = fp4;
    }
  };

  std::vector<TestType> inputs;
  inputs.reserve(30);
  for (int i = -6; i <= 6; i += 1) {
    inputs.push_back(i);
  }
  TestType* d_in;
  float* d_out;
  HIP_CHECK(hipMalloc(&d_in, sizeof(TestType) * inputs.size()));
  HIP_CHECK(hipMalloc(&d_out, sizeof(float) * inputs.size()));

  HIP_CHECK(
      hipMemcpy(d_in, inputs.data(), sizeof(TestType) * inputs.size(), hipMemcpyHostToDevice));
  lambda_kernel_launch<<<1, 32>>>(fp4x1_l, d_in, d_out, inputs.size());

  std::vector<float> outputs(inputs.size(), 0.0f);
  HIP_CHECK(hipMemcpy(outputs.data(), d_out, sizeof(float) * inputs.size(), hipMemcpyDeviceToHost));

  for (size_t i = 0; i < inputs.size(); i++) {
    auto lbound = std::lower_bound(all_fp4.begin(), all_fp4.end(), outputs[i]);
    INFO("Original: " << inputs[i] << " Output: " << *lbound);
    REQUIRE(*lbound == outputs[i]);
  }

  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_out));
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given double type data to FP4 type with E2M3 and
 * E3M2 formats.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_ocp_fp4_from_double_full_range_host) {
  std::vector<double> in;
  in.reserve(30);
  for (double i = -6.0; i <= 6.0; i += 0.5) {
    in.push_back(i);
  }

  std::vector<float> expected{-6.0f, -6.0f, -4.0f, -4.0f, -4.0f, -4.0f, -3.0f, -2.0f, -2.0f,
                              -1.5f, -1.0f, -0.5f, 0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  2.0f,
                              3.0f,  4.0f,  4.0f,  4.0f,  4.0f,  6.0f,  6.0f};

  for (size_t i = 0; i < in.size(); i++) {
    __hip_fp4_e2m1 fp4(in[i]);
    float fp32 = fp4;
    INFO("Original: " << in[i] << " Output: " << fp32 << " Expected: " << expected[i]);
    REQUIRE(expected[i] == fp32);
  }
}

/**
 * Test Description
 * ------------------------
 *  - Basic test to convert given double type data to FP4 type in device with
 * E2M3 and E3M2 formats.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */

HIP_TEST_CASE(Unit_ocp_fp4_from_double_full_range_device) {
  std::vector<float> all_fp4{-6.0f, -4.0f, -3.0f, -2.0f, -1.5f, -1.0f, -0.5f, 0.0f,
                             0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f};
  auto fp4x1_l = [] __device__(double* inputs, float* outputs, size_t size) {
    int i = threadIdx.x;
    if (i < size) {
      __hip_fp4_e2m1 fp4(inputs[i]);
      outputs[i] = fp4;
    }
  };

  std::vector<double> inputs;
  inputs.reserve(30);
  for (double i = -6.0; i <= 6.0; i += 0.5) {
    inputs.push_back(i);
  }
  double* d_in;
  float* d_out;
  HIP_CHECK(hipMalloc(&d_in, sizeof(double) * inputs.size()));
  HIP_CHECK(hipMalloc(&d_out, sizeof(float) * inputs.size()));

  HIP_CHECK(hipMemcpy(d_in, inputs.data(), sizeof(double) * inputs.size(), hipMemcpyHostToDevice));
  lambda_kernel_launch<<<1, 32>>>(fp4x1_l, d_in, d_out, inputs.size());

  std::vector<float> outputs(inputs.size(), 0.0f);
  HIP_CHECK(hipMemcpy(outputs.data(), d_out, sizeof(float) * inputs.size(), hipMemcpyDeviceToHost));

  for (size_t i = 0; i < inputs.size(); i++) {
    auto lbound = std::lower_bound(all_fp4.begin(), all_fp4.end(), outputs[i]);
    INFO("Original: " << inputs[i] << " Output: " << *lbound);
    REQUIRE(*lbound == outputs[i]);
  }

  HIP_CHECK(hipFree(d_in));
  HIP_CHECK(hipFree(d_out));
}

/**
 * Test Description
 * ------------------------
 *  - E2M1 signed zeros must decode to the matching fp16 signed zero. Encoding
 * 0x8 is negative zero and must give fp16 0x8000, not a normal value.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_ocp_fp4_to_halfraw_signed_zero_host) {
  SECTION("scalar") {
    const __half_raw pos =
        __hip_cvt_fp4_to_halfraw(static_cast<__hip_fp4_storage_t>(0x0), __HIP_E2M1);
    const __half_raw neg =
        __hip_cvt_fp4_to_halfraw(static_cast<__hip_fp4_storage_t>(0x8), __HIP_E2M1);

    INFO("E2M1 0x0 -> fp16 bits 0x" << std::hex << pos.x);
    REQUIRE(pos.x == 0x0000);
    REQUIRE(__half2float(pos) == 0.0f);
    REQUIRE(!std::signbit(__half2float(pos)));

    INFO("E2M1 0x8 -> fp16 bits 0x" << std::hex << neg.x);
    REQUIRE(neg.x == 0x8000);
    REQUIRE(__half2float(neg) == 0.0f);
    REQUIRE(std::signbit(__half2float(neg)));
  }

  SECTION("packed pair") {
    // Low nibble 0x8 is -0.0, high nibble 0x0 is +0.0.
    const __half2_raw pair =
        __hip_cvt_fp4x2_to_halfraw2(static_cast<__hip_fp4x2_storage_t>(0x08), __HIP_E2M1);
    INFO("E2M1 pair 0x08 -> fp16 bits 0x" << std::hex << pair.x.x << ", 0x" << pair.y.x);
    REQUIRE(pair.x.x == 0x8000);
    REQUIRE(pair.y.x == 0x0000);
  }
}

/**
 * Test Description
 * ------------------------
 *  - The bf16 destination must decode E2M1 signed zeros to the matching bf16
 * signed zero: encoding 0x8 gives bf16 0x8000, encoding 0x0 gives 0x0000.
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_ocp_fp4_to_bfloat16raw_signed_zero_host) {
  // Low nibble 0x8 is -0.0, high nibble 0x0 is +0.0.
  __hip_fp4x2_e2m1 packed;
  packed.__x = static_cast<__hip_fp4x2_storage_t>(0x08);
  const __hip_bfloat162_raw out = static_cast<__hip_bfloat162_raw>(packed);

  INFO("E2M1 pair 0x08 -> bf16 bits 0x" << std::hex << out.x << ", 0x" << out.y);
  REQUIRE(out.x == 0x8000);
  REQUIRE(out.y == 0x0000);
}

/**
 * Test Description
 * ------------------------
 *  - Exhaustively verify device-side FP4 (E2M1) decoding across all 16 scalar
 * encodings, all 256 packed fp4x2 pairs, and representative fp4x4 quads for
 * half, bfloat16, float, and double outputs (including -0.0 bit-exactness).
 * Test source
 * ------------------------
 *  - /unit/deviceLib/fp4_ocp.cc
 * Test requirements
 * ------------------------
 *  - HIP_VERSION >= 6.5
 */
HIP_TEST_CASE(Unit_ocp_fp4_decode_all_encodings_device) {
  static constexpr uint16_t kE2M1Fp16[16] = {
      0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600,
      0x8000, 0xB800, 0xBC00, 0xBE00, 0xC000, 0xC200, 0xC400, 0xC600,
  };
  static constexpr uint16_t kE2M1Bf16[16] = {
      0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
      0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
  };

  struct DecodeOut {
    uint16_t s_fp16;
    uint16_t s_bf16;
    uint32_t s_f32;
    uint16_t p_fp16_lo;
    uint16_t p_fp16_hi;
    uint16_t p_bf16_lo;
    uint16_t p_bf16_hi;
    uint32_t p_f32_lo;
    uint32_t p_f32_hi;
    double p_f64_lo;
    double p_f64_hi;
    uint32_t q_f32[4];
  };

  auto decode_l = [] __device__(DecodeOut* out) {
    const unsigned int i = threadIdx.x;
    if (i >= 256u) return;

    const __hip_fp4_storage_t raw = static_cast<__hip_fp4_storage_t>(i);
    __hip_fp4_e2m1 s;
    s.__x = raw;
    __hip_fp4x2_e2m1 p;
    p.__x = raw;
    __hip_fp4x4_e2m1 q;
    const unsigned int hi_byte = (i ^ 0xA5u) & 0xFFu;
    q.__x = static_cast<__hip_fp4x4_storage_t>(i | (hi_byte << 8));

    const __half_raw sh = static_cast<__half_raw>(s);
    const __hip_bfloat16_raw sb = static_cast<__hip_bfloat16_raw>(s);
    const float sf = static_cast<float>(s);

    const __half2_raw ph = static_cast<__half2_raw>(p);
    const __hip_bfloat162_raw pb = static_cast<__hip_bfloat162_raw>(p);
    const float2 pf = static_cast<float2>(p);
    const double2 pd = static_cast<double2>(p);
    const float4 qf = static_cast<float4>(q);

    auto f32_bits = [](float v) {
      union {
        float f;
        uint32_t u;
      } c{v};
      return c.u;
    };

    out[i].s_fp16 = sh.x;
    out[i].s_bf16 = sb.x;
    out[i].s_f32 = f32_bits(sf);
    out[i].p_fp16_lo = ph.x.x;
    out[i].p_fp16_hi = ph.y.x;
    out[i].p_bf16_lo = pb.x;
    out[i].p_bf16_hi = pb.y;
    out[i].p_f32_lo = f32_bits(pf.x);
    out[i].p_f32_hi = f32_bits(pf.y);
    out[i].p_f64_lo = pd.x;
    out[i].p_f64_hi = pd.y;
    out[i].q_f32[0] = f32_bits(qf.x);
    out[i].q_f32[1] = f32_bits(qf.y);
    out[i].q_f32[2] = f32_bits(qf.z);
    out[i].q_f32[3] = f32_bits(qf.w);
  };

  DecodeOut* d_out = nullptr;
  HIP_CHECK(hipMalloc(&d_out, 256 * sizeof(DecodeOut)));
  lambda_kernel_launch<<<1, 256>>>(decode_l, d_out);
  HIP_CHECK(hipGetLastError());

  std::vector<DecodeOut> h_out(256);
  HIP_CHECK(hipMemcpy(h_out.data(), d_out, 256 * sizeof(DecodeOut), hipMemcpyDeviceToHost));
  HIP_CHECK(hipFree(d_out));

  for (unsigned int i = 0; i < 256u; ++i) {
    const unsigned int n0 = i & 0xFu;
    const unsigned int n1 = (i >> 4) & 0xFu;
    const unsigned int hi_byte = (i ^ 0xA5u) & 0xFFu;
    const unsigned int n2 = hi_byte & 0xFu;
    const unsigned int n3 = (hi_byte >> 4) & 0xFu;

    INFO("byte=0x" << std::hex << i);
    REQUIRE(h_out[i].s_fp16 == kE2M1Fp16[n0]);
    REQUIRE(h_out[i].s_bf16 == kE2M1Bf16[n0]);
    REQUIRE(h_out[i].s_f32 == (static_cast<uint32_t>(kE2M1Bf16[n0]) << 16));

    REQUIRE(h_out[i].p_fp16_lo == kE2M1Fp16[n0]);
    REQUIRE(h_out[i].p_fp16_hi == kE2M1Fp16[n1]);
    REQUIRE(h_out[i].p_bf16_lo == kE2M1Bf16[n0]);
    REQUIRE(h_out[i].p_bf16_hi == kE2M1Bf16[n1]);
    REQUIRE(h_out[i].p_f32_lo == (static_cast<uint32_t>(kE2M1Bf16[n0]) << 16));
    REQUIRE(h_out[i].p_f32_hi == (static_cast<uint32_t>(kE2M1Bf16[n1]) << 16));

    union {
      uint32_t u;
      float f;
    } e0{static_cast<uint32_t>(kE2M1Bf16[n0]) << 16},
      e1{static_cast<uint32_t>(kE2M1Bf16[n1]) << 16};
    REQUIRE(h_out[i].p_f64_lo == static_cast<double>(e0.f));
    REQUIRE(h_out[i].p_f64_hi == static_cast<double>(e1.f));
    REQUIRE(std::signbit(h_out[i].p_f64_lo) == std::signbit(e0.f));
    REQUIRE(std::signbit(h_out[i].p_f64_hi) == std::signbit(e1.f));

    REQUIRE(h_out[i].q_f32[0] == (static_cast<uint32_t>(kE2M1Bf16[n0]) << 16));
    REQUIRE(h_out[i].q_f32[1] == (static_cast<uint32_t>(kE2M1Bf16[n1]) << 16));
    REQUIRE(h_out[i].q_f32[2] == (static_cast<uint32_t>(kE2M1Bf16[n2]) << 16));
    REQUIRE(h_out[i].q_f32[3] == (static_cast<uint32_t>(kE2M1Bf16[n3]) << 16));
  }
}
