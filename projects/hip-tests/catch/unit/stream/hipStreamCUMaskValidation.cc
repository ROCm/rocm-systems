/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "stream_cu_mask_validation.hh"

#include <hip_test_common.hh>

using namespace StreamCuMask;

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_SmidDecoding) {
  SECTION("CDNA CU, shader-engine and XCC fields") {
    const auto slot = decode_smid(Target::Gfx94x, (7 << 6) | (3 << 4) | 12, false);
    REQUIRE(slot);
    CHECK(slot->xcc == 7);
    CHECK(slot->se == 3);
    CHECK(slot->sa == 0);
    CHECK(slot->unit == 12);
  }

  SECTION("KFD interleaves XCCs independently of harvested slots") {
    const std::set<Slot> active{
        {4, 0, 0, 1}, {4, 0, 0, 3}, {4, 1, 0, 0}, {5, 0, 0, 2}, {5, 1, 0, 1}, {5, 1, 0, 2}};
    const auto bits = build_logical_bits(active, 6);
    REQUIRE(bits);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | 1) == 0);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (5 << 6) | 2) == 1);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | (1 << 4)) == 2);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | 3) == 4);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (5 << 6) | (1 << 4) | 2) == 5);
    CHECK_FALSE(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | 2));
    CHECK_FALSE(build_logical_bits(active, 7));
    CHECK_FALSE(build_logical_bits({{0, 0, 0, 0}, {2, 0, 0, 0}}, 2));
    CHECK_FALSE(build_logical_bits({{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 1}}, 3));
  }

  SECTION("CLR WGP mode normalizes both constituent CUs to the requested HIP bit") {
    const auto bits = build_logical_bits({{0, 2, 0, 4}, {0, 0, 1, 2}}, 2);
    REQUIRE(bits);
    const uint32_t first_wgp = (2 << 5) | 4;
    const uint32_t other_wgp = (1 << 4) | 2;
    CHECK(unwrap_smid(Target::Gfx11, *bits, first_wgp) == 0);
    for (uint32_t cu = 0; cu < 2; ++cu) {
      const auto bit = unwrap_smid(Target::Gfx11, *bits, (first_wgp << 1) | cu, true);
      REQUIRE(bit == 0);
      Mask observed{0};
      set_bit(observed, *bit);
      CHECK(compare(observed, {1}) == Match::Exact);
    }
    CHECK(unwrap_smid(Target::Gfx11, *bits, other_wgp << 1, true) == 1);
    CHECK(unwrap_smid(Target::Gfx12, *bits, other_wgp) == 1);
  }

  SECTION("Native WGP format includes XCC and shader array") {
    const auto bits = build_logical_bits(
        {{0, 1, 0, 8}, {0, 0, 1, 6}, {1, 1, 0, 7}, {1, 0, 1, 1}}, 4);
    REQUIRE(bits);
    CHECK(unwrap_smid(Target::Gfx125x, *bits, (1 << 5) | 8) == 0);
    CHECK(unwrap_smid(Target::Gfx125x, *bits, (1 << 9) | (1 << 5) | 7) == 1);
    CHECK(unwrap_smid(Target::Gfx125x, *bits, (1 << 9) | (1 << 4) | 1) == 3);
    CHECK_FALSE(unwrap_smid(Target::Gfx125x, *bits, UINT32_MAX));
  }
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_ValidationModes) {
  const auto [name, wgp_flag, mode] = GENERATE(table<std::string_view, bool, Mode>({
      {"gfx942", true, Mode::Cu}, {"gfx950", false, Mode::Cu},
      {"gfx1100", true, Mode::ClrWgp}, {"gfx1101", true, Mode::ClrWgp},
      {"gfx1200", true, Mode::ClrWgp}, {"gfx1201", true, Mode::ClrWgp},
      {"gfx1250", false, Mode::NativeWgp}, {"gfx1251", true, Mode::NativeWgp},
  }));
  const auto config = configuration(name, wgp_flag);
  CAPTURE(name, wgp_flag);
  REQUIRE(config);
  CHECK(config->mode == mode);
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_UnsupportedModes) {
  CHECK_FALSE(configuration("gfx1100", false));
  CHECK_FALSE(configuration("gfx1201", false));
  CHECK_FALSE(configuration("gfx900", true));
  CHECK_FALSE(configuration("gfx9999", false));
}

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_MaskContainment) {
  const Mask expected{0xF};
  CHECK(compare({0xF}, expected) == Match::Exact);
  CHECK(compare({0x7}, expected) == Match::Subset);
  CHECK(compare({0x17}, expected) == Match::WrongBits);
  CHECK(compare({0x11}, expected) == Match::WrongBits);
  CHECK(compare({0x0}, expected) == Match::Empty);
  CHECK(compare({0x80000000, 1}, {0x80000000, 1}) == Match::Exact);
  CHECK(compare({0, 2}, {0x80000000, 1}) == Match::WrongBits);
}
