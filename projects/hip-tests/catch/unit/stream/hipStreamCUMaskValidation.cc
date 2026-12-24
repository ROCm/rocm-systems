/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <hip_test_cumask.hh>

using namespace HipTest::CuMask;

HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_SmidDecoding) {
  SECTION("CDNA CU, shader-engine and XCC fields") {
    const auto slot = DecodeSmid(Target::Gfx94x, (7 << 6) | (3 << 4) | 12, false);
    REQUIRE(slot);
    CHECK(slot->xcc == 7);
    CHECK(slot->se == 3);
    CHECK(slot->sa == 0);
    CHECK(slot->unit == 12);
  }

  SECTION("KFD interleaves XCCs independently of harvested slots") {
    const std::set<Slot> active{
        {4, 0, 0, 1}, {4, 0, 0, 3}, {4, 1, 0, 0}, {5, 0, 0, 2}, {5, 1, 0, 1}, {5, 1, 0, 2}};
    const auto bits = BuildLogicalBitMap(active, 6);
    REQUIRE(bits);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | 1) == 0);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (5 << 6) | 2) == 1);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | (1 << 4)) == 2);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | 3) == 4);
    CHECK(unwrap_smid(Target::Gfx94x, *bits, (5 << 6) | (1 << 4) | 2) == 5);
    CHECK_FALSE(unwrap_smid(Target::Gfx94x, *bits, (4 << 6) | 2));
    CHECK_FALSE(BuildLogicalBitMap(active, 7));
    CHECK_FALSE(BuildLogicalBitMap({{0, 0, 0, 0}, {2, 0, 0, 0}}, 2));
    CHECK_FALSE(BuildLogicalBitMap({{0, 0, 0, 0}, {1, 0, 0, 0}, {0, 0, 0, 1}}, 3));
  }

  SECTION("CLR WGP mode normalizes both constituent CUs to the requested HIP bit") {
    const auto bits = BuildLogicalBitMap({{0, 2, 0, 4}, {0, 0, 1, 2}}, 2);
    REQUIRE(bits);
    const uint32_t first_wgp = (2 << 5) | 4;
    const uint32_t other_wgp = (1 << 4) | 2;
    CHECK(unwrap_smid(Target::Gfx11, *bits, first_wgp) == 0);
    for (uint32_t cu = 0; cu < 2; ++cu) {
      CHECK(unwrap_smid(Target::Gfx11, *bits, (first_wgp << 1) | cu, true) == 0);
    }
    CHECK(unwrap_smid(Target::Gfx11, *bits, other_wgp << 1, true) == 1);
    CHECK(unwrap_smid(Target::Gfx12, *bits, other_wgp) == 1);

    const CuMaskTopology topology{"gfx1100", {Target::Gfx11, Mode::ClrWgp}, *bits};
    // Two wave32 samples with opposite CU selectors must produce just one logical bit.
    const Samples both_cus{{32, 1, first_wgp << 1, (first_wgp << 1) | 1}};
    CHECK(ValidateWavePlacement(topology, {1}, both_cus) == Mask{1});
    CHECK(ValidateWavePlacement(topology, {3}, both_cus) == Mask{1});
  }

  SECTION("Native WGP format includes XCC and shader array") {
    const auto bits = BuildLogicalBitMap(
        {{0, 1, 0, 8}, {0, 0, 1, 6}, {1, 1, 0, 7}, {1, 0, 1, 1}}, 4);
    REQUIRE(bits);
    CHECK(unwrap_smid(Target::Gfx125x, *bits, (1 << 5) | 8) == 0);
    CHECK(unwrap_smid(Target::Gfx125x, *bits, (1 << 9) | (1 << 5) | 7) == 1);
    CHECK(unwrap_smid(Target::Gfx125x, *bits, (1 << 9) | (1 << 4) | 1) == 3);
    CHECK_FALSE(unwrap_smid(Target::Gfx125x, *bits, UINT32_MAX));
  }
}

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_ValidationModes) {
  const auto [name, wgp_flag, mode] = GENERATE(table<std::string_view, bool, std::optional<Mode>>({
      {"gfx942", true, Mode::Cu}, {"gfx950", false, Mode::Cu},
      {"gfx1100", true, Mode::ClrWgp}, {"gfx1101", true, Mode::ClrWgp},
      {"gfx1200", true, Mode::ClrWgp}, {"gfx1201", true, Mode::ClrWgp},
      {"gfx1250", false, Mode::NativeWgp}, {"gfx1251", true, Mode::NativeWgp},
      {"gfx1100", false, std::nullopt}, {"gfx1201", false, std::nullopt},
      {"gfx900", true, std::nullopt}, {"gfx9999", false, std::nullopt},
  }));
  CAPTURE(std::string{name}, wgp_flag);
  const auto config = configuration(name, wgp_flag);
  REQUIRE(config.has_value() == mode.has_value());
  if (mode) {
    CHECK(config->mode == *mode);
  }
}

// =================================================================================================
HIP_TEST_CASE(Unit_hipExtStreamCreateWithCUMask_MaskContainment) {
  // One XCC with four shader engines. HIP interleaves the engines for each CU index.
  CuMaskTopology topology{"gfx942", {Target::Gfx94x, Mode::Cu}, {}};
  for (uint32_t bit = 0; bit < 36; ++bit) {
    topology.bits.emplace(Slot{0, bit % 4, 0, bit / 4}, bit);
  }

  // SMIDs 0x00, 0x10, 0x20 and 0x30 select bits 0-3. SMID 0x01 selects bit 4.
  const Mask expected{0xF, 0};
  CHECK(ValidateWavePlacement(topology, expected, {{64, 0, 0, 0x10, 0x20, 0x30}}) == expected);
  CHECK(ValidateWavePlacement(topology, expected, {{64, 0, 0, 0x10, 0x20}}) == Mask{0x7, 0});
  const auto equal_count = CheckWavePlacement(topology, expected, {{64, 0, 0, 0x10, 0x20, 1}});
  CHECK_FALSE(equal_count.valid);
  CHECK(equal_count.cu_mask_encountered == Mask{0x17, 0});
  const auto smaller = CheckWavePlacement(topology, expected, {{64, 0, 0, 1}});
  CHECK_FALSE(smaller.valid);
  CHECK(smaller.cu_mask_encountered == Mask{0x11, 0});
  const auto empty = CheckWavePlacement(topology, expected, {{64, 0}});
  CHECK_FALSE(empty.valid);
  CHECK(empty.cu_mask_encountered == Mask{0, 0});
  CHECK_FALSE(CheckWavePlacement(topology, expected, {{64, 0, UINT32_MAX}}).valid);
  CHECK_FALSE(CheckWavePlacement(topology, expected, {{64, 0, 0x0F}}).valid);

  // Bits 31 and 32 are allowed. Stop at bit 33 before recording the final wave on bit 32.
  const Mask boundary{0x80000000, 1};
  CHECK(ValidateWavePlacement(topology, boundary, {{64, 0, 0x37, 0x08}}) == boundary);
  const auto wrong = CheckWavePlacement(topology, boundary, {{64, 0, 0x37, 0x18, 0x08}});
  CHECK_FALSE(wrong.valid);
  CHECK(wrong.smid == 0x18);
  CHECK(wrong.logical_bit == 33);
  CHECK(wrong.cu_mask_encountered == Mask{0x80000000, 2});
}
