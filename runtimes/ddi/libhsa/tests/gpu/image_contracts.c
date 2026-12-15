// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* GFX1201 image ABI, caller-owned linear storage and sampler contracts. */
#include "memory_contracts.h"
#include <hsa/hsa_ext_image.h>

static hsa_agent_t gpu;

static void *storage(hsa_ext_image_data_info_t info) {
  void *p = NULL;
  /* Keep the full extent valid at offset one for alignment checks. */
  CHECK(hsa_amd_memory_pool_allocate(host.pool, info.size + 1, 0, &p));
  CHECK(hsa_amd_agents_allow_access(1, &gpu, NULL, p));
  REQUIRE(info.size && info.alignment && (uintptr_t)p % info.alignment == 0);
  memset(p, 0xa5, info.size);
  return p;
}

static void limits(void) {
  /* The deployed ABI writes uint32_t dimensions. Allow enough storage for
     either header spelling and verify the trailing words on both paths. */
  hsa_agent_info_t attr =
      (hsa_agent_info_t)HSA_EXT_AGENT_INFO_IMAGE_2D_MAX_ELEMENTS;
  for (unsigned amd = 0; amd < 2; ++amd) {
    _Alignas(size_t) uint32_t words[4] = {0, 0, UINT32_MAX, UINT32_MAX};
    if (amd)
      CHECK(hsa_amd_image_get_info_max_dim(gpu, attr, words));
    else
      CHECK(hsa_agent_get_info(gpu, attr, words));
    REQUIRE(words[0] == 16384 && words[1] == 16384);
    REQUIRE(words[2] == UINT32_MAX && words[3] == UINT32_MAX);
  }
  size_t alignment = 0;
  CHECK(hsa_agent_get_info(
      gpu,
      (hsa_agent_info_t)HSA_EXT_AGENT_INFO_IMAGE_LINEAR_ROW_PITCH_ALIGNMENT,
      &alignment));
  REQUIRE(alignment == 128);
}

static hsa_status_t layout(const hsa_ext_image_descriptor_t *desc, size_t row,
                           size_t slice, hsa_ext_image_data_info_t *info) {
  return hsa_ext_image_data_get_info_with_layout(
      gpu, desc, HSA_ACCESS_PERMISSION_RW, HSA_EXT_IMAGE_DATA_LAYOUT_LINEAR,
      row, slice, info);
}

static void reject_pitch(const hsa_ext_image_descriptor_t *desc, void *data,
                         size_t row, size_t slice) {
  hsa_ext_image_data_info_t info = {.size = 17, .alignment = 19};
  hsa_ext_image_t out = {.handle = 23};
  EXPECT(layout(desc, row, slice, &info),
         HSA_EXT_STATUS_ERROR_IMAGE_PITCH_UNSUPPORTED);
  EXPECT(hsa_ext_image_create_with_layout(
             gpu, desc, data, HSA_ACCESS_PERMISSION_RW,
             HSA_EXT_IMAGE_DATA_LAYOUT_LINEAR, row, slice, &out),
         HSA_EXT_STATUS_ERROR_IMAGE_PITCH_UNSUPPORTED);
  REQUIRE(info.size == 17 && info.alignment == 19 && out.handle == 23);
}

/* Two slices of one or three rows. The narrower image needs padding both
   within and between slices. The wider image accepts both default strides. */
static void linear(hsa_ext_image_geometry_t geometry, bool padded) {
  const bool array1d = geometry == HSA_EXT_IMAGE_GEOMETRY_1DA;
  const unsigned rows = array1d ? 1 : 3;
  const unsigned width = padded ? 30 : 64;
  const size_t row = padded ? 128 : 256, slice = 256 * rows;
  hsa_ext_image_descriptor_t desc = {
      .geometry = geometry,
      .width = width,
      .height = array1d ? 0 : rows,
      .depth = geometry == HSA_EXT_IMAGE_GEOMETRY_3D ? 2 : 0,
      .array_size = geometry == HSA_EXT_IMAGE_GEOMETRY_3D ? 0 : 2,
      .format = {.channel_type = HSA_EXT_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32,
                 .channel_order = HSA_EXT_IMAGE_CHANNEL_ORDER_R}};
  hsa_ext_image_data_info_t info;
  CHECK(layout(&desc, row, slice, &info));
  REQUIRE(info.size >= 2 * slice);
  unsigned char *data = storage(info);
  /* The with-layout API accepts only explicit layouts. The ordinary API
     selects opaque storage and leaves pitch choice to the provider. */
  const hsa_ext_image_data_layout_t opaque = HSA_EXT_IMAGE_DATA_LAYOUT_OPAQUE;
  hsa_ext_image_data_info_t unused;
  uint32_t mask = UINT32_MAX;
  hsa_ext_image_t rejected = {.handle = 23};
  EXPECT(hsa_ext_image_get_capability_with_layout(gpu, geometry, &desc.format,
                                                  opaque, &mask),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_ext_image_data_get_info_with_layout(
             gpu, &desc, HSA_ACCESS_PERMISSION_RW, opaque, 0, 0, &unused),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_ext_image_create_with_layout(gpu, &desc, data,
                                          HSA_ACCESS_PERMISSION_RW, opaque, 0,
                                          0, &rejected),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(mask == UINT32_MAX && rejected.handle == 23);
  if (padded) {
    /* A zero slice requests exactly the default, even if the hardware
       requires a larger stride. A zero row requests the packed width. */
    reject_pitch(&desc, data, row, 0);
    reject_pitch(&desc, data, row, row * rows);
    reject_pitch(&desc, data, 0, slice);
  } else {
    hsa_ext_image_data_info_t implicit;
    CHECK(layout(&desc, 0, 0, &implicit));
    REQUIRE(implicit.size == info.size && implicit.alignment == info.alignment);
  }
  hsa_ext_image_t image = {.handle = 23};
  EXPECT(hsa_ext_image_create_with_layout(
             gpu, &desc, data + 1, HSA_ACCESS_PERMISSION_RW,
             HSA_EXT_IMAGE_DATA_LAYOUT_LINEAR, row, slice, &image),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_ext_image_create(gpu, &desc, data + 1, HSA_ACCESS_PERMISSION_RW,
                              &image),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(image.handle == 23);
  CHECK(hsa_ext_image_create_with_layout(
      gpu, &desc, data, HSA_ACCESS_PERMISSION_RW,
      HSA_EXT_IMAGE_DATA_LAYOUT_LINEAR, padded ? row : 0, padded ? slice : 0,
      &image));

  /* Compare directly with caller storage. A paired import and export could
     agree even if they addressed the wrong layer. Include every padding byte.
   */
  uint32_t input[2][3][7];
  unsigned char *expected = malloc(info.size);
  REQUIRE(expected);
  memset(expected, 0xa5, info.size);
  for (unsigned z = 0; z < 2; ++z)
    for (unsigned y = 0; y < rows; ++y) {
      for (unsigned x = 0; x < 5; ++x)
        input[z][y][x] = 1 + x + 16 * y + 256 * z;
      memcpy(expected + z * slice + y * row + 4, input[z][y],
             5 * sizeof(uint32_t));
    }
  const hsa_ext_image_region_t region = {
      .offset = {1, 0, 0}, .range = {5, array1d ? 2 : rows, array1d ? 1 : 2}};
  CHECK(hsa_ext_image_import(gpu, input, sizeof(input[0][0]), sizeof(input[0]),
                             image, &region));
  REQUIRE(!memcmp(data, expected, info.size));

  const uint32_t color[4] = {123456, 0, 0, 0};
  const hsa_ext_image_region_t last = {
      .offset = {3, array1d ? 1 : 2, array1d ? 0 : 1}, .range = {1, 1, 1}};
  CHECK(hsa_ext_image_clear(gpu, image, color, &last));
  memcpy(expected + slice + (rows - 1) * row + 12, color, sizeof(uint32_t));
  REQUIRE(!memcmp(data, expected, info.size));
  input[1][rows - 1][2] = color[0];

  uint32_t output[2][3][7] = {0};
  CHECK(hsa_ext_image_export(gpu, image, output, sizeof(output[0][0]),
                             sizeof(output[0]), &region));
  for (unsigned z = 0; z < 2; ++z)
    for (unsigned y = 0; y < rows; ++y) {
      REQUIRE(!memcmp(input[z][y], output[z][y], 5 * sizeof(uint32_t)));
      REQUIRE(!output[z][y][5] && !output[z][y][6]);
    }
  free(expected);
  CHECK(hsa_ext_image_destroy(gpu, image));
  CHECK(hsa_amd_memory_pool_free(data));
}

static void colors(void) {
  const uint32_t ro = HSA_EXT_IMAGE_CAPABILITY_READ_ONLY;
  const uint32_t wo = HSA_EXT_IMAGE_CAPABILITY_WRITE_ONLY;
  const uint32_t rw = HSA_EXT_IMAGE_CAPABILITY_READ_WRITE;
  const struct {
    hsa_ext_image_geometry_t geometry;
    uint32_t order, type, modes, bytes, expected;
  } cases[] = {
      {HSA_EXT_IMAGE_GEOMETRY_2D, HSA_EXT_IMAGE_CHANNEL_ORDER_RGB,
       HSA_EXT_IMAGE_CHANNEL_TYPE_UNORM_SHORT_565, ro | wo | rw, 2, 0xfc00},
      {HSA_EXT_IMAGE_GEOMETRY_2DADEPTH, HSA_EXT_IMAGE_CHANNEL_ORDER_DEPTH,
       HSA_EXT_IMAGE_CHANNEL_TYPE_UNORM_INT16, ro | wo, 2, 0xffff},
      {HSA_EXT_IMAGE_GEOMETRY_2D, HSA_EXT_IMAGE_CHANNEL_ORDER_SRGBA,
       HSA_EXT_IMAGE_CHANNEL_TYPE_UNORM_INT8, ro, 4, 0x4000bcff},
      {HSA_EXT_IMAGE_GEOMETRY_1DB, HSA_EXT_IMAGE_CHANNEL_ORDER_RG,
       HSA_EXT_IMAGE_CHANNEL_TYPE_HALF_FLOAT, ro | wo | rw, 4, 0x38003c00},
      {HSA_EXT_IMAGE_GEOMETRY_1DB, HSA_EXT_IMAGE_CHANNEL_ORDER_SRGBA,
       HSA_EXT_IMAGE_CHANNEL_TYPE_UNORM_INT8, 0, 0, 0}};
  for (size_t i = 0; i < COUNT(cases); ++i) {
    const hsa_ext_image_descriptor_t desc = {
        .geometry = cases[i].geometry,
        .width = 2,
        .height = cases[i].geometry == HSA_EXT_IMAGE_GEOMETRY_1DB ? 0 : 1,
        .array_size =
            cases[i].geometry == HSA_EXT_IMAGE_GEOMETRY_2DADEPTH ? 2 : 0,
        .format = {.channel_order = cases[i].order,
                   .channel_type = cases[i].type}};
    uint32_t opaque = UINT32_MAX, linear_mask = UINT32_MAX;
    CHECK(hsa_ext_image_get_capability(gpu, desc.geometry, &desc.format,
                                       &opaque));
    CHECK(hsa_ext_image_get_capability_with_layout(
        gpu, desc.geometry, &desc.format, HSA_EXT_IMAGE_DATA_LAYOUT_LINEAR,
        &linear_mask));
    REQUIRE(opaque == linear_mask);
    REQUIRE(opaque ==
            (cases[i].modes
                 ? cases[i].modes |
                       HSA_EXT_IMAGE_CAPABILITY_ACCESS_INVARIANT_DATA_LAYOUT
                 : 0));
    hsa_ext_image_data_info_t info;
    if (!(opaque & rw))
      EXPECT(hsa_ext_image_data_get_info(gpu, &desc, HSA_ACCESS_PERMISSION_RW,
                                         &info),
             HSA_EXT_STATUS_ERROR_IMAGE_FORMAT_UNSUPPORTED);
    if (!opaque)
      continue;
    CHECK(hsa_ext_image_data_get_info(gpu, &desc, HSA_ACCESS_PERMISSION_RO,
                                      &info));
    void *data = storage(info);
    hsa_ext_image_t image;
    CHECK(hsa_ext_image_create(gpu, &desc, data, HSA_ACCESS_PERMISSION_RO,
                               &image));
    const float color[] = {1.0f, 0.5f, 0.0f, 0.25f};
    const hsa_ext_image_region_t region = {
        .offset = {1, 0, desc.array_size ? 1 : 0}, .range = {1, 1, 1}};
    CHECK(hsa_ext_image_clear(gpu, image, color, &region));
    uint32_t pixel = 0;
    CHECK(hsa_ext_image_export(gpu, image, &pixel, 0, 0, &region));
    REQUIRE(pixel == cases[i].expected);
    CHECK(hsa_ext_image_destroy(gpu, image));
    CHECK(hsa_amd_memory_pool_free(data));
  }
}

/* A 2D row can be copied into a 3D slice. The matching s-form order
   converts each RGB channel while alpha and untouched pixels stay exact. */
static void copy_srgb(void) {
  const hsa_ext_image_descriptor_t linear = {
      .geometry = HSA_EXT_IMAGE_GEOMETRY_2D,
      .width = 2,
      .height = 1,
      .format = {.channel_order = HSA_EXT_IMAGE_CHANNEL_ORDER_RGBA,
                 .channel_type = HSA_EXT_IMAGE_CHANNEL_TYPE_UNORM_INT8}};
  const hsa_ext_image_descriptor_v2_t srgb = {
      .geometry = HSA_EXT_IMAGE_GEOMETRY_3D,
      .width = 3,
      .height = 1,
      .depth = 2,
      .format = {.channel_order = HSA_EXT_IMAGE_CHANNEL_ORDER_SRGBA,
                 .channel_type = HSA_EXT_IMAGE_CHANNEL_TYPE_UNORM_INT8},
      .mipmap_levels = 1};
  hsa_ext_image_data_info_t info;
  CHECK(hsa_ext_image_data_get_info(gpu, &linear, HSA_ACCESS_PERMISSION_RW,
                                    &info));
  void *a = storage(info);
  CHECK(hsa_ext_image_data_get_info_v2(gpu, &srgb, HSA_ACCESS_PERMISSION_RO,
                                       &info));
  void *b = storage(info);
  hsa_ext_image_t src, dst;
  CHECK(hsa_amd_image_create(gpu, &linear, NULL, a, HSA_ACCESS_PERMISSION_RW,
                             &src));
  CHECK(hsa_amd_image_create_v2(gpu, &srgb, NULL, b, HSA_ACCESS_PERMISSION_RO,
                                &dst));
  const hsa_ext_image_region_t row = {.range = {2, 1, 1}};
  const hsa_ext_image_region_t volume = {.range = {3, 1, 2}};
  const hsa_dim3_t offset = {1, 0, 1};
  const uint8_t input[] = {0, 128, 255, 37, 1, 32, 64, 99};
  const uint8_t encoded[] = {0, 188, 255, 37, 13, 99, 137, 99};
  CHECK(hsa_ext_image_import(gpu, input, 0, 0, src, &row));
  CHECK(hsa_ext_image_copy(gpu, src, &row.offset, dst, &offset, &row.range));
  uint8_t output[24];
  CHECK(hsa_ext_image_export(gpu, dst, output, 0, 0, &volume));
  for (unsigned i = 0; i < 16; ++i)
    REQUIRE(output[i] == 0xa5);
  REQUIRE(!memcmp(output + 16, encoded, sizeof(encoded)));
  const float zeros[4] = {0};
  CHECK(hsa_ext_image_clear(gpu, src, zeros, &row));
  CHECK(hsa_ext_image_copy(gpu, dst, &offset, src, &row.offset, &row.range));
  CHECK(hsa_ext_image_export(gpu, src, output, 0, 0, &row));
  REQUIRE(!memcmp(output, input, sizeof(input)));
  CHECK(hsa_ext_image_destroy_v2(gpu, dst));
  CHECK(hsa_ext_image_destroy(gpu, src));
  CHECK(hsa_amd_memory_pool_free(b));
  CHECK(hsa_amd_memory_pool_free(a));
}

static void mip_views(void) {
  hsa_ext_image_descriptor_v2_t desc = {
      .geometry = HSA_EXT_IMAGE_GEOMETRY_2DA,
      .width = 9,
      .height = 3,
      .array_size = 2,
      .mipmap_levels = 5,
      .format = {.channel_order = HSA_EXT_IMAGE_CHANNEL_ORDER_R,
                 .channel_type = HSA_EXT_IMAGE_CHANNEL_TYPE_UNSIGNED_INT32}};
  hsa_ext_image_data_info_t info;
  /* A 9 by 3 chain ends at level three. The array layer count stays two. */
  EXPECT(hsa_ext_image_data_get_info_v2(gpu, &desc, HSA_ACCESS_PERMISSION_RW,
                                        &info),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  desc.mipmap_levels = 4;
  CHECK(hsa_ext_image_data_get_info_v2(gpu, &desc, HSA_ACCESS_PERMISSION_RW,
                                       &info));
  REQUIRE(info.alignment && !(info.alignment & (info.alignment - 1)));
  void *base;
  CHECK(hsa_amd_memory_pool_allocate(host.pool, info.size + info.alignment, 0,
                                     &base));
  CHECK(hsa_amd_agents_allow_access(1, &gpu, NULL, base));
  void *data =
      (void *)(((uintptr_t)base + info.alignment - 1) & ~(info.alignment - 1));
  hsa_ext_image_t parent = {.handle = 23}, levels[4], alias = {.handle = 23};
  desc.mipmap_levels = 5;
  EXPECT(hsa_ext_image_create_v2(gpu, &desc, data, HSA_ACCESS_PERMISSION_RW,
                                 &parent),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  desc.mipmap_levels = 4;
  EXPECT(hsa_ext_image_create_v2(gpu, &desc, (uint8_t *)data + 1,
                                 HSA_ACCESS_PERMISSION_RW, &parent),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(parent.handle == 23);
  CHECK(hsa_ext_image_create_v2(gpu, &desc, data, HSA_ACCESS_PERMISSION_RW,
                                &parent));
  EXPECT(hsa_ext_image_mipmap_array_get_level(gpu, &parent, 4, NULL, &alias),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  desc.width = desc.height = desc.mipmap_levels = 1;
  desc.array_size = 1;
  EXPECT(hsa_ext_image_mipmap_array_get_level(gpu, &parent, 3, &desc, &alias),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  desc.array_size = 2;
  desc.format.channel_type = HSA_EXT_IMAGE_CHANNEL_TYPE_UNSIGNED_INT8;
  EXPECT(hsa_ext_image_mipmap_array_get_level(gpu, &parent, 3, &desc, &alias),
         HSA_EXT_STATUS_ERROR_IMAGE_FORMAT_UNSUPPORTED);
  REQUIRE(alias.handle == 23);
  desc.format.channel_order = HSA_EXT_IMAGE_CHANNEL_ORDER_RGBA;
  CHECK(hsa_ext_image_mipmap_array_get_level(gpu, &parent, 3, &desc, &alias));

  const hsa_ext_image_region_t last_layer = {.offset = {0, 0, 1},
                                             .range = {1, 1, 1}};
  for (unsigned i = 0; i < COUNT(levels); ++i) {
    CHECK(hsa_ext_image_mipmap_array_get_level(gpu, &parent, i, NULL,
                                               &levels[i]));
    const uint32_t pixel[] = {0x01020304 + i, 0, 0, 0};
    CHECK(hsa_ext_image_clear(gpu, levels[i], pixel, &last_layer));
  }
  CHECK(hsa_ext_image_destroy_v2(gpu, parent));
  const uint32_t channels[] = {17, 34, 51, 68};
  CHECK(hsa_ext_image_clear(gpu, alias, channels, &last_layer));
  CHECK(hsa_ext_image_destroy(gpu, alias));
  for (unsigned i = 0; i < COUNT(levels); ++i) {
    uint32_t actual;
    CHECK(hsa_ext_image_export(gpu, levels[i], &actual, 0, 0, &last_layer));
    REQUIRE(actual == (i == 3 ? 0x44332211u : 0x01020304u + i));
    CHECK(hsa_ext_image_destroy(gpu, levels[i]));
  }
  CHECK(hsa_amd_memory_pool_free(base));
}

static void samplers(void) {
  const hsa_ext_sampler_descriptor_t v1 = {
      .coordinate_mode = HSA_EXT_SAMPLER_COORDINATE_MODE_NORMALIZED,
      .filter_mode = HSA_EXT_SAMPLER_FILTER_MODE_NEAREST,
      .address_mode = HSA_EXT_SAMPLER_ADDRESSING_MODE_REPEAT};
  const hsa_ext_sampler_descriptor_v2_t v2 = {
      .coordinate_mode = HSA_EXT_SAMPLER_COORDINATE_MODE_NORMALIZED,
      .filter_mode = HSA_EXT_SAMPLER_FILTER_MODE_LINEAR,
      .mipmap_filter_mode = HSA_EXT_SAMPLER_FILTER_MODE_NONE,
      .address_modes = {HSA_EXT_SAMPLER_ADDRESSING_MODE_CLAMP_TO_EDGE,
                        HSA_EXT_SAMPLER_ADDRESSING_MODE_CLAMP_TO_BORDER,
                        HSA_EXT_SAMPLER_ADDRESSING_MODE_MIRRORED_REPEAT}};
  hsa_ext_sampler_descriptor_v3_t v3 = {
      .coordinate_mode = v2.coordinate_mode,
      .filter_mode = v2.filter_mode,
      .mipmap_filter_mode = HSA_EXT_SAMPLER_FILTER_MODE_LINEAR,
      .address_modes = {v2.address_modes[0], v2.address_modes[1],
                        v2.address_modes[2]},
      .max_anisotropy = 7};
  hsa_ext_sampler_t a, b, c = {.handle = 23};
  EXPECT(hsa_ext_sampler_create(gpu, NULL, &c),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_ext_sampler_create_v2(gpu, NULL, &c),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_ext_sampler_create_v3(gpu, NULL, &c),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_ext_sampler_create_v3(gpu, &v3, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(c.handle == 23);
  CHECK(hsa_ext_sampler_create(gpu, &v1, &a));
  CHECK(hsa_ext_sampler_create_v2(gpu, &v2, &b));
  CHECK(hsa_ext_sampler_create_v3(gpu, &v3, &c));
  REQUIRE(a.handle && b.handle && c.handle && a.handle != b.handle &&
          b.handle != c.handle && a.handle != c.handle);
  EXPECT(hsa_ext_sampler_destroy(host.agent, b),
         HSA_STATUS_ERROR_INVALID_AGENT);
  CHECK(hsa_ext_sampler_destroy(gpu, b));
  CHECK(hsa_ext_sampler_destroy(gpu, a));
  CHECK(hsa_ext_sampler_destroy(gpu, c));
}

int main(void) {
  start();
  gpu = device.agent;
  limits();
  linear(HSA_EXT_IMAGE_GEOMETRY_1DA, true);
  linear(HSA_EXT_IMAGE_GEOMETRY_2DA, true);
  linear(HSA_EXT_IMAGE_GEOMETRY_3D, true);
  linear(HSA_EXT_IMAGE_GEOMETRY_2DA, false);
  colors();
  copy_srgb();
  mip_views();
  samplers();
  CHECK(hsa_shut_down());
  return 0;
}
