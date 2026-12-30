/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_common.hh>

#include "kernels.hh"
#include "mip_selection_common.hh"
#include "test_fixture.hh"

/**
 * @addtogroup tex1DLayeredLod tex1DLayeredLod
 * @{
 * @ingroup TextureTest
 */

/**
 * Test Description
 * ------------------------
 *    - Test texture fetching with `tex1DLayeredLod` and read mode set to `hipReadModeElementType`.
 * The test is performed with:
 *      - normalized coordinates
 *      - non-normalized coordinates
 *      - Nearest-point sampling
 *      - Linear filtering
 *      - All combinations of different addressing modes.
 * Test source
 * ------------------------
 *    - unit/texture/tex1DLayeredLod.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.7
 */
HIP_TEMPLATE_TEST_CASE(Unit_tex1DLayeredLod_Positive_ReadModeElementType, char, unsigned char,
                   short, unsigned short, int, unsigned int, float) {
  CHECK_TEXTURE_SAMPLING_SUPPORT;

  TextureTestParams<TestType> params = {};
  params.extent = make_hipExtent(1024, 0, 0);
  params.layers = 2;
  params.num_subdivisions = 4;
  params.GenerateTextureDesc(hipReadModeElementType, true);

  TextureTestFixture<TestType, false, true> fixture{params};

  const auto [num_threads, num_blocks] = GetLaunchConfig(1024, params.NumItersX());

  for (auto layer = 0u; layer < params.layers; ++layer) {
    tex1DLayeredLodKernel<vec4<TestType>><<<num_blocks, num_threads>>>(
        fixture.out_alloc_d.ptr(), params.NumItersX(), fixture.tex.object(), params.Width(),
        params.num_subdivisions, params.tex_desc.normalizedCoords, layer, 0);

    fixture.LoadOutput();

    for (auto i = 0u; i < params.NumItersX(); ++i) {
      float x = GetCoordinate(i, params.NumItersX(), params.Width(), params.num_subdivisions,
                              params.tex_desc.normalizedCoords);
      auto ref_val = fixture.tex_h.Tex1DLayered(x, layer, params.tex_desc);
      if (!fixture.Verify(fixture.out_alloc_h[i], ref_val)) {
        INFO("Layer: " << layer);
        INFO("Index: " << i);
        INFO("Filtering mode: " << FilteringModeToString(params.tex_desc.filterMode));
        INFO("Normalized coordinates: " << std::boolalpha << params.tex_desc.normalizedCoords);
        INFO("Address mode: " << AddressModeToString(params.tex_desc.addressMode[0]));
        INFO("x: " << std::fixed << std::setprecision(16) << x);
        REQUIRE(false);
      }
    }
  }
}

/**
 * Test Description
 * ------------------------
 *    - Test texture fetching with `tex1DLayeredLod` and read mode set to
 * `hipReadModeNormalizedFloat`. The test is performed with:
 *      - normalized coordinates
 *      - non-normalized coordinates
 *      - Nearest-point sampling
 *      - Linear filtering
 *      - All combinations of different addressing modes.
 * Test source
 * ------------------------
 *    - unit/texture/tex1DLayeredLod.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.7
 */
HIP_TEMPLATE_TEST_CASE(Unit_tex1DLayeredLod_Positive_ReadModeNormalizedFloat, char, unsigned char,
                   short, unsigned short) {
  CHECK_TEXTURE_SAMPLING_SUPPORT;

  TextureTestParams<TestType> params = {};
  params.extent = make_hipExtent(1024, 0, 0);
  params.layers = 2;
  params.num_subdivisions = 4;
  params.GenerateTextureDesc(hipReadModeNormalizedFloat, true);

  TextureTestFixture<TestType, true, true> fixture{params};

  const auto [num_threads, num_blocks] = GetLaunchConfig(1024, params.NumItersX());

  for (auto layer = 0u; layer < params.layers; ++layer) {
    tex1DLayeredLodKernel<vec4<float>><<<num_blocks, num_threads>>>(
        fixture.out_alloc_d.ptr(), params.NumItersX(), fixture.tex.object(), params.Width(),
        params.num_subdivisions, params.tex_desc.normalizedCoords, layer, 0);

    fixture.LoadOutput();

    for (auto i = 0u; i < params.NumItersX(); ++i) {
      float x = GetCoordinate(i, params.NumItersX(), params.Width(), params.num_subdivisions,
                              params.tex_desc.normalizedCoords);
      auto ref_val = fixture.tex_h.Tex1DLayered(x, layer, params.tex_desc);
      if (!fixture.Verify(fixture.out_alloc_h[i], ref_val)) {
        INFO("Layer: " << layer);
        INFO("i: " << i);
        INFO("Filtering mode: " << FilteringModeToString(params.tex_desc.filterMode));
        INFO("Normalized coordinates: " << std::boolalpha << params.tex_desc.normalizedCoords);
        INFO("Address mode: " << AddressModeToString(params.tex_desc.addressMode[0]));
        INFO("x: " << std::fixed << std::setprecision(16) << x);
        REQUIRE(false);
      }
    }
  }
}

/**
 * Test Description
 * ------------------------
 *    - Verify nonzero mip and array-layer selection with pointer and value overloads.
 * Test source
 * ------------------------
 *    - unit/texture/tex1DLayeredLod.cc
 * Test requirements
 * ------------------------
 *    - HIP_VERSION >= 5.7
 */
HIP_TEST_CASE(Unit_tex1DLayeredLod_NonzeroMipSelection) {
  CHECK_TEXTURE_SAMPLING_SUPPORT;
  CheckMipSelection<1, true>();
}

/**
 * End doxygen group TextureTest.
 * @}
 */
