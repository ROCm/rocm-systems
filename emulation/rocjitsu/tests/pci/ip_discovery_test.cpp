// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "rocjitsu/vm/amdgpu/pci/gfx1250/profile.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery.h"
#include "util/diagnostic.h"

#include "embedded_schema.h"
#include "rocjitsu/config/config_common.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_generation_registry.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device_spec.h"
#include "rocjitsu/vm/amdgpu/pci/ip_discovery_profile.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

class Gfx1250DiscoveryTest : public ::testing::Test {
protected:
  void SetUp() override {
    generation_ = rocjitsu::gpu_generations().find(std::string_view("gfx1250"));
    ASSERT_NE(generation_, nullptr) << "the gfx1250 generation is not registered";
  }

  rocjitsu::GpuDiscoveryTopology gfx1250_topology() const { return generation_->topology_defaults; }
  rocjitsu::IpDiscoverySpec gfx1250_spec() const {
    return generation_->discovery_factory(generation_->topology_defaults);
  }

  void build_table(std::vector<std::byte> &table) const { build_table(table, gfx1250_spec()); }

  void build_table(std::vector<std::byte> &table, const rocjitsu::IpDiscoverySpec &spec) const {
    rocjitsu::IpDiscoveryBuild built = rocjitsu::build_ip_discovery_table(spec);
    ASSERT_TRUE(built.ok()) << built.problem;
    table = std::move(built.table);
  }

private:
  const rocjitsu::GpuGenerationDescriptor *generation_ = nullptr;
};

using IpDiscoveryTable = Gfx1250DiscoveryTest;
using IpDiscoveryProfile = Gfx1250DiscoveryTest;

rocjitsu::IpDiscoverySpec empty_discovery_spec(const rocjitsu::GpuDiscoveryTopology &) {
  return {};
}

uint16_t read16(const std::vector<std::byte> &table, std::size_t at) {
  return static_cast<uint16_t>(std::to_integer<uint8_t>(table[at]) |
                               (std::to_integer<uint8_t>(table[at + 1]) << 8));
}

uint32_t read32(const std::vector<std::byte> &table, std::size_t at) {
  return static_cast<uint32_t>(read16(table, at)) |
         (static_cast<uint32_t>(read16(table, at + 2)) << 16);
}

void write16(std::vector<std::byte> &table, std::size_t at, uint16_t value) {
  table[at] = static_cast<std::byte>(value & 0xff);
  table[at + 1] = static_cast<std::byte>((value >> 8) & 0xff);
}

void write32(std::vector<std::byte> &table, std::size_t at, uint32_t value) {
  write16(table, at, static_cast<uint16_t>(value));
  write16(table, at + 2, static_cast<uint16_t>(value >> 16));
}

/// @brief Offset of the block list, as the table list records it.
std::size_t ip_table_offset(const std::vector<std::byte> &table) { return read16(table, 12); }

std::size_t graphics_table_offset(const std::vector<std::byte> &table) {
  return read16(table, 12 + 8);
}

uint16_t byte_sum(const std::vector<std::byte> &table, std::size_t at, std::size_t length) {
  uint16_t sum = 0;
  for (std::size_t i = at; i < at + length; ++i) {
    sum = static_cast<uint16_t>(sum + std::to_integer<uint8_t>(table[i]));
  }
  return sum;
}

/// @brief Restore the block list's checksum after tampering with its contents.
///
/// @details Without this a test that corrupts something structural inside the
/// block list is rejected for a failed checksum instead, which looks like a
/// pass and proves nothing about the check it meant to exercise.
void reseal_block_list(std::vector<std::byte> &table) {
  const std::size_t ip_table = ip_table_offset(table);
  write16(table, 12 + 2, byte_sum(table, ip_table, read16(table, ip_table + 6)));
}

void reseal_graphics_table(std::vector<std::byte> &table) {
  const std::size_t graphics = graphics_table_offset(table);
  write16(table, 12 + 8 + 2, byte_sum(table, graphics, read16(table, 12 + 8 + 4)));
}

/// @brief Restore the binary checksum, which covers everything after it.
void reseal_binary(std::vector<std::byte> &table) {
  write16(table, 8, byte_sum(table, 10, table.size() - 10));
}

TEST_F(IpDiscoveryTable, BuildsATableTheDriverWouldAccept) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));

  const rocjitsu::IpDiscoveryValidation checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_TRUE(checked.valid) << checked.problem;
}

TEST_F(IpDiscoveryTable, PublishesConfiguredGraphicsTopology) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  const std::size_t graphics = read16(table, 12 + 8);

  ASSERT_NE(graphics, 0u);
  EXPECT_EQ(read32(table, graphics), 0x4347u);
  EXPECT_EQ(read16(table, graphics + 4), 2u);
  EXPECT_EQ(read16(table, graphics + 6), 0u);
  EXPECT_EQ(read32(table, graphics + 12), 2u);
  EXPECT_EQ(read32(table, graphics + 16), 8u);
  EXPECT_EQ(read32(table, graphics + 20), 2u);
  EXPECT_EQ(read32(table, graphics + 24), 2u);
  EXPECT_EQ(read32(table, graphics + 56), 32u);
  EXPECT_EQ(read32(table, graphics + 60), 16u);
  EXPECT_EQ(read32(table, graphics + 64), 32u);
  EXPECT_EQ(read32(table, graphics + 68), 320u);
  EXPECT_EQ(read32(table, graphics + 72), 2u);
}

TEST_F(IpDiscoveryTable, RefusesToBuildWithoutAGraphicsBlock) {
  rocjitsu::IpDiscoverySpec spec;
  spec.graphics = gfx1250_spec().graphics;
  spec.blocks.push_back({.hardware_id = rocjitsu::IpHardwareId::Mp0,
                         .instance = 0,
                         .major = 15,
                         .minor = 0,
                         .revision = 8,
                         .register_bases = {0x00016000}});

  const rocjitsu::IpDiscoveryBuild built = rocjitsu::build_ip_discovery_table(spec);
  EXPECT_FALSE(built.ok());
  EXPECT_TRUE(built.table.empty());
  EXPECT_NE(built.problem.find("graphics block"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RefusesToBuildWithoutGraphicsTopology) {
  rocjitsu::IpDiscoverySpec spec = gfx1250_spec();
  spec.graphics = {};

  const rocjitsu::IpDiscoveryBuild built = rocjitsu::build_ip_discovery_table(spec);
  EXPECT_FALSE(built.ok());
  EXPECT_TRUE(built.table.empty());
  EXPECT_NE(built.problem.find("graphics-topology"), std::string::npos);
}

// Register bases are segments, and the driver picks between them with each
// register's `_BASE_IDX` (`SOC15_REG_OFFSET` indexes this very list). A block
// publishing one base therefore answers only for its index-0 registers, and
// gfx1250 puts more registers at index 1 than at index 0. Nothing reports the
// mismatch: the access resolves against the base's zero high dword and lands at
// a raw offset, which reads as a broken register model rather than a short
// table. This is what left GMC initializing against a memory size of zero.
TEST_F(IpDiscoveryProfile, PublishesEverySegmentTheDriverIndexesInto) {
  // Exact counts, not a floor: this pins the modeled profile and catches a list
  // losing its *tail*. NBIO reaches _BASE_IDX 5, so a truncation to two entries
  // would break it while sailing past any lower bound.
  const std::map<rocjitsu::IpHardwareId, std::size_t> expected = {
      {rocjitsu::IpHardwareId::Gc, 4},    {rocjitsu::IpHardwareId::Mp0, 15},
      {rocjitsu::IpHardwareId::Mp1, 15},  {rocjitsu::IpHardwareId::OssSys, 2},
      {rocjitsu::IpHardwareId::Nbif, 6},  {rocjitsu::IpHardwareId::Hdp, 2},
      {rocjitsu::IpHardwareId::MmHub, 2}, {rocjitsu::IpHardwareId::AtHub, 2},
      {rocjitsu::IpHardwareId::Sdma0, 4}, {rocjitsu::IpHardwareId::SmuIo, 2},
  };

  const std::vector<rocjitsu::IpBlock> &blocks = gfx1250_spec().blocks;

  // The whole contract, not a property of whatever happens to be present. A
  // per-present-block loop still passes if a block disappears, is duplicated,
  // or changes version -- exactly the edits that silently change which driver
  // support the guest binds and where it resolves that block's registers.
  //
  // These exact values pin the profile consumed by the register-indexing
  // contract. NBIF segment 0 is intentionally zero because its modeled
  // registers start at raw offset 0.
  struct Expected {
    rocjitsu::IpHardwareId id;
    uint16_t major;
    uint16_t minor;
    uint16_t revision;
    std::vector<uint64_t> bases;
  };
  const std::vector<Expected> contract = {
      {rocjitsu::IpHardwareId::Gc, 12, 1, 0, {0x00001260, 0x0000A000, 0x0001C000, 0x02402C00}},
      {rocjitsu::IpHardwareId::Mp0,
       15,
       0,
       8,
       {0x00016000, 0x00016200, 0x0001CE00, 0x00DC0000, 0x00E00000, 0x00E40000, 0x00E80000,
        0x00EC0000, 0x00F00000, 0x02400400, 0x0243FC00, 0x0244D400, 0x03200000, 0x03240000,
        0x03280000}},
      {rocjitsu::IpHardwareId::Mp1,
       15,
       0,
       8,
       {0x00016000, 0x00016200, 0x0001CE00, 0x00DC0000, 0x00E00000, 0x00E40000, 0x00E80000,
        0x00EC0000, 0x00F00000, 0x02400400, 0x0243FC00, 0x0244D400, 0x03200000, 0x03240000,
        0x03280000}},
      {rocjitsu::IpHardwareId::SmuIo, 15, 0, 8, {0x16800, 0x16a00}},
      {rocjitsu::IpHardwareId::OssSys, 7, 1, 0, {0x000010A0, 0x0240A000}},
      {rocjitsu::IpHardwareId::Nbif,
       7,
       11,
       0,
       {0x00000000, 0x00000014, 0x00000D20, 0x00010400, 0x0241B000, 0x04040000}},
      // 7.0.0 deliberately: the driver's HDP switch has no arm for 7.1.0, which
      // would leave hdp.funcs null and the flush path silently doing nothing.
      {rocjitsu::IpHardwareId::Hdp, 7, 0, 0, {0x00000F20, 0x0240A400}},
      {rocjitsu::IpHardwareId::MmHub, 4, 1, 0, {0x0001A000, 0x02408800}},
      {rocjitsu::IpHardwareId::AtHub, 4, 1, 0, {0x00000C00, 0x02408C00}},
      // GC's segments, which this family shares between the two.
      {rocjitsu::IpHardwareId::Sdma0, 7, 1, 0, {0x00001260, 0x0000A000, 0x0001C000, 0x02402C00}},
  };

  ASSERT_EQ(blocks.size(), contract.size())
      << "the profile publishes a different set of blocks than this contract names";
  for (std::size_t i = 0; i < contract.size(); ++i) {
    const rocjitsu::IpBlock &block = blocks[i];
    const Expected &want = contract[i];
    EXPECT_EQ(block.hardware_id, want.id) << "block " << i;
    EXPECT_EQ(block.instance, 0u) << "block " << i << ": one instance of each is modelled";
    EXPECT_EQ(block.major, want.major) << "block " << i;
    EXPECT_EQ(block.minor, want.minor) << "block " << i;
    EXPECT_EQ(block.revision, want.revision) << "block " << i;
    EXPECT_EQ(block.register_bases, want.bases)
        << "block " << i << ": a changed base resolves this block's registers elsewhere";
  }
}

TEST_F(IpDiscoveryTable, StartsWithTheSignatureTheDriverLooksFor) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));

  ASSERT_GE(table.size(), 4u);
  const auto byte_at = [&table](std::size_t index) {
    return std::to_integer<unsigned>(table[index]);
  };
  // 0x28211407, little endian, which the driver reports as an invalid signature
  // when it is absent.
  EXPECT_EQ(byte_at(0), 0x07u);
  EXPECT_EQ(byte_at(1), 0x14u);
  EXPECT_EQ(byte_at(2), 0x21u);
  EXPECT_EQ(byte_at(3), 0x28u);
}

// The driver checksums the binary and the block list separately, so a table
// corrupted anywhere has to be caught here rather than in a guest's dmesg.
TEST_F(IpDiscoveryTable, RejectsACorruptedBlockList) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  ASSERT_TRUE(rocjitsu::validate_ip_discovery_table(table).valid);

  table[table.size() - 1] = static_cast<std::byte>(std::to_integer<uint8_t>(table.back()) ^ 0xff);

  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

TEST_F(IpDiscoveryTable, RejectsATableWithTheWrongSignature) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  table[0] = std::byte{0};

  const rocjitsu::IpDiscoveryValidation checked = rocjitsu::validate_ip_discovery_table(table);

  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("signature"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsATruncatedTable) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  table.resize(table.size() - 8);

  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

// Every length inside the table is the thing under test, so none of them may
// bound a read of it. Each of these once walked off the end of the buffer.
TEST(IpDiscoveryValidation, RejectsInputTooShortToHoldAHeader) {
  for (std::size_t size = 0; size < 60; ++size) {
    const std::vector<std::byte> table(size, std::byte{0});
    EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid) << "at " << size << " bytes";
  }
}

TEST_F(IpDiscoveryTable, RejectsABlockListShorterThanItsOwnHeader) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  // Point the block list one byte before the end, so the range check on its
  // recorded size passes while its fixed header does not fit.
  write16(table, 12, static_cast<uint16_t>(table.size() - 1));
  write16(table, 12 + 4, 1);
  reseal_binary(table);

  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

TEST_F(IpDiscoveryTable, RejectsMoreDiesThanTheHeaderHasRoomFor) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write16(table, ip_table_offset(table) + 12, 17);
  reseal_block_list(table);
  reseal_binary(table);

  const rocjitsu::IpDiscoveryValidation checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("dies"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsADiePointedPastTheEnd) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write16(table, ip_table_offset(table) + 14 + 2, static_cast<uint16_t>(table.size() - 2));
  reseal_block_list(table);
  reseal_binary(table);

  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

// The bug that shipped: a die offset measured from the table rather than from
// the binary still lands inside the table, so only reading what it points at
// catches it.
TEST_F(IpDiscoveryTable, RejectsADieOffsetMeasuredFromTheWrongPlace) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  const std::size_t ip_table = ip_table_offset(table);
  const uint16_t correct = read16(table, ip_table + 14 + 2);
  write16(table, ip_table + 14 + 2, static_cast<uint16_t>(correct - ip_table));
  reseal_block_list(table);
  reseal_binary(table);

  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

TEST_F(IpDiscoveryTable, RejectsDisagreeingEmbeddedAndOuterSizes) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  const std::size_t ip_table = ip_table_offset(table);
  write16(table, ip_table + 6, static_cast<uint16_t>(read16(table, ip_table + 6) - 8));
  reseal_binary(table);

  const rocjitsu::IpDiscoveryValidation checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("bytes"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsBlockRecordsThatRunPastTheEnd) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  const std::size_t ip_table = ip_table_offset(table);
  const uint16_t die = read16(table, ip_table + 14 + 2);
  // Claim far more blocks than the records behind the die can supply.
  write16(table, die + 2, 4096);
  reseal_block_list(table);
  reseal_binary(table);

  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

TEST_F(IpDiscoveryTable, RejectsAGraphicsBlockWithNoTopologyTable) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write16(table, 12 + 8, 0);
  write16(table, 12 + 8 + 2, 0);
  write16(table, 12 + 8 + 4, 0);
  reseal_binary(table);

  const rocjitsu::IpDiscoveryValidation checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("graphics-topology"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsAGraphicsTableWithTheWrongIdentifier) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write32(table, graphics_table_offset(table), 0);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("identifier"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsAGraphicsTableWithTheWrongEmbeddedSize) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write32(table, graphics_table_offset(table) + 8, 12);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("table says"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsAGraphicsTableWithTheWrongChecksum) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  table[graphics_table_offset(table) + 12] ^= std::byte{1};
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("checksum"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsAnUnsupportedGraphicsTableVersion) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write16(table, graphics_table_offset(table) + 4, 3);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("unsupported version"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsASelfConsistentShortGraphicsTable) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  constexpr uint16_t kShortSize = 12;
  write16(table, 12 + 8 + 4, kShortSize);
  write32(table, graphics_table_offset(table) + 8, kShortSize);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("unsupported version"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsAZeroGraphicsGeometryField) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write32(table, graphics_table_offset(table) + 12, 0);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("zero geometry"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsIndivisibleGraphicsGeometry) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write32(table, graphics_table_offset(table) + 24, 3);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("not divisible"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsIndivisibleShaderComplexGeometry) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  write32(table, graphics_table_offset(table) + 72, 3);
  reseal_graphics_table(table);
  reseal_binary(table);

  const auto checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("shader complexes"), std::string::npos);
}

TEST_F(IpDiscoveryTable, RejectsACorruptedHarvestTable) {
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table));
  const uint16_t harvest = read16(table, 12 + 2 * 8);
  ASSERT_NE(harvest, 0u);
  table[harvest] = static_cast<std::byte>(std::to_integer<uint8_t>(table[harvest]) ^ 0xff);
  reseal_binary(table);

  const rocjitsu::IpDiscoveryValidation checked = rocjitsu::validate_ip_discovery_table(table);
  EXPECT_FALSE(checked.valid);
  EXPECT_NE(checked.problem.find("harvest"), std::string::npos);
}

// Walks to the block count the way the driver does, from the start of the
// binary rather than from the table holding the die list. Written out here
// instead of asking the validator, because a table whose die offsets are
// measured from the wrong place still validates against any checker that makes
// the same mistake — which is how this shipped as "9 blocks" to a driver that
// read zero of them and refused the device with no diagnostic.
TEST_F(IpDiscoveryTable, PutsItsDieWhereTheDriverLooksForIt) {
  const rocjitsu::IpDiscoverySpec spec = gfx1250_spec();
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table, spec));

  const unsigned ip_table = read16(table, 12);           // table_list[0].offset
  const unsigned die = read16(table, ip_table + 14 + 2); // die_info[0].die_offset

  ASSERT_LT(die + 4u, table.size());
  EXPECT_EQ(read16(table, die), 0u) << "die 0 does not identify itself as die 0";
  EXPECT_EQ(read16(table, die + 2), spec.blocks.size());
}

TEST_F(IpDiscoveryTable, DescribesEveryBlockItWasGiven) {
  rocjitsu::IpDiscoverySpec spec = gfx1250_spec();
  const rocjitsu::IpDiscoveryBuild built_smaller = rocjitsu::build_ip_discovery_table(spec);
  ASSERT_TRUE(built_smaller.ok()) << built_smaller.problem;
  const std::vector<std::byte> smaller = built_smaller.table;

  spec.blocks.push_back({.hardware_id = rocjitsu::IpHardwareId::Sdma0,
                         .instance = 1,
                         .major = 7,
                         .minor = 1,
                         .revision = 0,
                         .register_bases = {0x00001260}});
  const rocjitsu::IpDiscoveryBuild built_larger = rocjitsu::build_ip_discovery_table(spec);
  ASSERT_TRUE(built_larger.ok()) << built_larger.problem;
  const std::vector<std::byte> larger = built_larger.table;

  EXPECT_GT(larger.size(), smaller.size());
  EXPECT_TRUE(rocjitsu::validate_ip_discovery_table(larger).valid);
}

// The format records a base count in one byte, so a block with more bases than
// that would serialize a count meaning something else entirely.
TEST_F(IpDiscoveryTable, RefusesToBuildABlockWithMoreBasesThanTheFormatHolds) {
  rocjitsu::IpDiscoverySpec spec = gfx1250_spec();
  spec.blocks.push_back({.hardware_id = rocjitsu::IpHardwareId::Hdp,
                         .instance = 1,
                         .major = 7,
                         .minor = 1,
                         .revision = 0,
                         .register_bases = std::vector<uint64_t>(256, 0x1000)});

  const rocjitsu::IpDiscoveryBuild built = rocjitsu::build_ip_discovery_table(spec);

  EXPECT_FALSE(built.ok());
  EXPECT_TRUE(built.table.empty());
}

// The advertised graphics instance count becomes the guest's XCC mask, so it is
// a deliberate choice rather than an incidental one.
TEST_F(IpDiscoveryProfile, AdvertisesTheRequestedGraphicsInstances) {
  auto topology = gfx1250_topology();
  topology.graphics_instances = 4;
  const rocjitsu::IpDiscoverySpec spec = rocjitsu::gfx1250_discovery_spec(topology);

  int graphics = 0;
  for (const rocjitsu::IpBlock &block : spec.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::Gc) {
      ++graphics;
    }
  }

  EXPECT_EQ(graphics, 4);
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table, spec));
  EXPECT_TRUE(rocjitsu::validate_ip_discovery_table(table).valid);
}

TEST_F(IpDiscoveryProfile, AdvertisesNoMediaBlocks) {
  const rocjitsu::IpDiscoverySpec spec = gfx1250_spec();

  for (const rocjitsu::IpBlock &block : spec.blocks) {
    EXPECT_NE(static_cast<uint16_t>(block.hardware_id), 12u);
  }
  std::vector<std::byte> table;
  ASSERT_NO_FATAL_FAILURE(build_table(table, spec));
  EXPECT_TRUE(rocjitsu::validate_ip_discovery_table(table).valid);
}

} // namespace

// Nothing forces a consumer to check that the registry composed, and a lookup
// on one that did not simply misses -- so a duplicated target or a null factory
// would present as "every part is unknown" rather than as the build mistake it
// is. This is the check that makes composition a build-time failure.
TEST(GpuGenerations, ComposeConsistently) {
  const rocjitsu::GpuGenerationRegistry &generations = rocjitsu::gpu_generations();
  ASSERT_TRUE(generations.ok()) << *generations.error();
  EXPECT_FALSE(generations.generations().empty()) << "a build that presents no GPU is not useful";
  EXPECT_FALSE(generations.known_ids().empty());
}

// The registry answers the question a config asks -- "which part is this" -- and
// both the device and the offline table writer must get the same answer, since
// a guest that saw different hardware depending on which path delivered its
// table would be worse off than with either alone.
TEST(GpuGenerations, ResolveTheSameGenerationByTargetAndByName) {
  const rocjitsu::GpuGenerationRegistry &generations = rocjitsu::gpu_generations();
  ASSERT_TRUE(generations.ok());

  const rocjitsu::GpuGenerationDescriptor *by_target = generations.find(uint32_t{120500});
  ASSERT_NE(by_target, nullptr) << "gfx1250 is the part every current config names";
  EXPECT_EQ(by_target, generations.find(std::string_view("gfx1250")))
      << "the device and the table writer resolved different generations";
  EXPECT_FALSE(by_target->discovery_factory(by_target->topology_defaults).blocks.empty());
}

TEST(GpuGenerations, Gfx950PublishesConfiguredCacheSizesInGcInfo21) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 90500;
  device.l1_size_kb = 16;
  device.l2_size_kb = 8192;
  ASSERT_TRUE(rocjitsu::resolve_gpu_generation_topology(device));
  const auto spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  auto built = rocjitsu::build_ip_discovery_table(spec.discovery);
  ASSERT_TRUE(built.ok()) << built.problem;
  auto &table = built.table;
  const std::size_t gc = graphics_table_offset(table);
  ASSERT_NE(gc, 0u);
  ASSERT_EQ(read16(table, gc + 4), 2u);
  ASSERT_EQ(read16(table, gc + 6), 1u);
  ASSERT_EQ(read32(table, gc + 8), 108u);
  ASSERT_GE(table.size(), gc + 108);
  EXPECT_EQ(read32(table, gc + 80), device.num_cu_per_sh);
  EXPECT_EQ(read32(table, gc + 84), device.l1_size_kb);
  EXPECT_EQ(read32(table, gc + 104), device.l2_size_kb);
  EXPECT_TRUE(rocjitsu::validate_ip_discovery_table(table).valid);

  // A valid checksum cannot make the extended table a v2.0 record.
  write16(table, gc + 6, 0);
  reseal_graphics_table(table);
  reseal_binary(table);
  EXPECT_FALSE(rocjitsu::validate_ip_discovery_table(table).valid);
}

TEST(GpuGenerations, Gfx950PublishesCdna4BlocksAndWave64Topology) {
  const auto *generation = rocjitsu::gpu_generations().find(uint32_t{90500});
  ASSERT_NE(generation, nullptr);
  EXPECT_EQ(generation, rocjitsu::gpu_generations().find("gfx950"));
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 90500;
  ASSERT_TRUE(rocjitsu::resolve_gpu_generation_topology(device));
  const auto spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  const auto &graphics = spec.discovery.graphics;
  EXPECT_EQ(graphics.shader_engines, 4u);
  EXPECT_EQ(graphics.shader_arrays_per_engine, 1u);
  EXPECT_EQ(graphics.compute_units_per_shader_array, 9u);
  EXPECT_EQ(graphics.wavefront_size, 64u);
  EXPECT_EQ(graphics.lds_size_kb, 160u);
  const auto built = rocjitsu::build_ip_discovery_table(spec.discovery);
  ASSERT_TRUE(built.ok()) << built.problem;
  using Id = rocjitsu::IpHardwareId;
  const rocjitsu::IpBlockIndex blocks(spec.discovery);
  const auto check = [&](Id id, uint8_t instance, uint8_t major, uint8_t minor, uint8_t revision,
                         uint64_t first) {
    const auto *block = blocks.find(id, instance);
    ASSERT_NE(block, nullptr);
    EXPECT_EQ(block->major, major);
    EXPECT_EQ(block->minor, minor);
    EXPECT_EQ(block->revision, revision);
    EXPECT_EQ(block->register_bases.front(), first);
  };
  check(Id::Gc, 0, 9, 5, 0, 0x2000);
  check(Id::Sdma0, 0, 4, 4, 5, 0x1260);
  check(Id::Sdma0, 1, 4, 4, 5, 0x1860);
  check(Id::MmHub, 0, 1, 8, 0, 0x18000);
  check(Id::Nbif, 0, 7, 9, 0, 0);
  check(Id::OssSys, 0, 4, 4, 5, 0x10a0);
  EXPECT_EQ(blocks.find(Id::Gc, 1), nullptr);
  EXPECT_EQ(blocks.find(Id::Sdma0, 2), nullptr);
}

TEST(GpuGenerations, TargetOnlyDeviceKeepsGenerationTopologyDefaults) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 120500;

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  EXPECT_EQ(spec.discovery.graphics.shader_engines, 2u);
  EXPECT_EQ(spec.discovery.graphics.shader_arrays_per_engine, 2u);
  EXPECT_EQ(spec.discovery.graphics.wavefront_size, 32u);
  EXPECT_EQ(spec.discovery.graphics.max_waves_per_simd, 16u);
  EXPECT_EQ(spec.discovery.graphics.lds_size_kb, 320u);
}

TEST(GpuGenerations, ExplicitZeroTopologyOverrideRemainsInvalid) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 120500;
  device.discovery_overrides.num_shader_engines = 0;
  ASSERT_TRUE(rocjitsu::resolve_gpu_generation_topology(device));

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  EXPECT_EQ(spec.discovery.graphics.shader_engines, 0u);
  EXPECT_FALSE(rocjitsu::build_ip_discovery_table(spec.discovery).ok());
}

TEST(GpuGenerations, DirectDeviceTopologyIsAuthoritativeForDiscovery) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 120500;
  device.num_shader_engines = 4;
  device.num_shader_arrays_per_engine = 1;
  device.num_cu_per_sh = 6;
  device.wave_front_size = 64;
  device.max_waves_per_simd = 8;
  device.max_slots_scratch_cu = 24;
  device.lds_size_kb = 128;

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  EXPECT_EQ(spec.discovery.graphics.shader_engines, device.num_shader_engines);
  EXPECT_EQ(spec.discovery.graphics.shader_arrays_per_engine, device.num_shader_arrays_per_engine);
  EXPECT_EQ(spec.discovery.graphics.compute_units_per_shader_array, device.num_cu_per_sh);
  EXPECT_EQ(spec.discovery.graphics.wavefront_size, device.wave_front_size);
  EXPECT_EQ(spec.discovery.graphics.max_waves_per_simd, device.max_waves_per_simd);
  EXPECT_EQ(spec.discovery.graphics.max_scratch_slots_per_cu, device.max_slots_scratch_cu);
  EXPECT_EQ(spec.discovery.graphics.lds_size_kb, device.lds_size_kb);
}

TEST(GpuGenerations, PartialDirectDeviceTopologyIsRejected) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 120500;
  device.num_shader_engines = 4;

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  EXPECT_TRUE(spec.discovery.blocks.empty());
  EXPECT_FALSE(rocjitsu::build_ip_discovery_table(spec.discovery).ok());
}

TEST(GpuGenerations, ParsedOmittedTopologyKeepsGenerationDefaults) {
  util::StringDiagnostic diagnostic;
  auto device_result = rocjitsu::config::with_parsed_simulation_config_json(
      R"({"config_version":1,"vm":{"gpu":{"device":{"gfx_target_version":120500,"num_sdma_engines":0}}}})",
      rocjitsu::kEmbeddedSchema, diagnostic.emitter(),
      [&](const rocjitsu::fb::SimulationConfig *config) {
        return rocjitsu::config::kfd_device_from_fb(config->vm()->gpu()->device(), "vm.gpu.device",
                                                    diagnostic.emitter());
      });
  ASSERT_TRUE(device_result.succeeded()) << diagnostic.message();
  auto device = std::move(device_result).value();
  ASSERT_TRUE(rocjitsu::resolve_gpu_generation_topology(device));

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  EXPECT_EQ(device.num_shader_engines, spec.discovery.graphics.shader_engines);
  EXPECT_EQ(device.num_shader_arrays_per_engine, spec.discovery.graphics.shader_arrays_per_engine);
  EXPECT_EQ(device.num_cu_per_sh, spec.discovery.graphics.compute_units_per_shader_array);
  EXPECT_EQ(device.wave_front_size, spec.discovery.graphics.wavefront_size);
  EXPECT_EQ(device.max_waves_per_simd, spec.discovery.graphics.max_waves_per_simd);
  EXPECT_EQ(device.max_slots_scratch_cu, spec.discovery.graphics.max_scratch_slots_per_cu);
  EXPECT_EQ(device.lds_size_kb, spec.discovery.graphics.lds_size_kb);
  EXPECT_EQ(spec.discovery.graphics.wavefront_size, 32u);
  EXPECT_EQ(spec.discovery.graphics.max_waves_per_simd, 16u);
  EXPECT_EQ(spec.discovery.graphics.lds_size_kb, 320u);
}

TEST(GpuGenerations, ParsedTopologyFieldExplicitlyOverridesGenerationDefault) {
  util::StringDiagnostic diagnostic;
  auto device_result = rocjitsu::config::with_parsed_simulation_config_json(
      R"({"config_version":1,"vm":{"gpu":{"device":{"gfx_target_version":120500,"wave_front_size":64,"num_sdma_engines":0}}}})",
      rocjitsu::kEmbeddedSchema, diagnostic.emitter(),
      [&](const rocjitsu::fb::SimulationConfig *config) {
        return rocjitsu::config::kfd_device_from_fb(config->vm()->gpu()->device(), "vm.gpu.device",
                                                    diagnostic.emitter());
      });
  ASSERT_TRUE(device_result.succeeded()) << diagnostic.message();
  auto device = std::move(device_result).value();
  ASSERT_TRUE(rocjitsu::resolve_gpu_generation_topology(device));

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  EXPECT_EQ(spec.discovery.graphics.wavefront_size, 64u);
  EXPECT_EQ(spec.discovery.graphics.max_waves_per_simd, 16u);
  EXPECT_EQ(spec.discovery.graphics.lds_size_kb, 320u);
}

static_assert(std::is_constructible_v<rocjitsu::GpuGenerationRegistry,
                                      const rocjitsu::GpuGenerationDescriptor (&)[1]>);
static_assert(!std::is_constructible_v<rocjitsu::GpuGenerationRegistry,
                                       rocjitsu::GpuGenerationDescriptor (&)[1]>);
static_assert(!std::is_constructible_v<rocjitsu::GpuGenerationRegistry,
                                       rocjitsu::GpuGenerationDescriptor (&&)[2]>);
static_assert(!std::is_constructible_v<rocjitsu::GpuGenerationRegistry,
                                       std::array<rocjitsu::GpuGenerationDescriptor, 1> &&>);
static_assert(!std::is_constructible_v<rocjitsu::GpuGenerationRegistry,
                                       std::span<const rocjitsu::GpuGenerationDescriptor>>);

// An unset target reads as zero, and a generation answering for it would supply
// blocks to every configuration that forgot to say which part it models.
TEST(GpuGenerations, RefuseAnUnsetOrUnknownTarget) {
  const rocjitsu::GpuGenerationRegistry &generations = rocjitsu::gpu_generations();
  ASSERT_TRUE(generations.ok());

  EXPECT_EQ(generations.find(uint32_t{0}), nullptr) << "an unset target was answered for";
  EXPECT_EQ(generations.find(uint32_t{90400}), nullptr);
  EXPECT_EQ(generations.find(std::string_view("")), nullptr);
  EXPECT_EQ(generations.find(std::string_view("gfx999")), nullptr);
}

// The validation itself, driven directly, because the shipped array is expected
// to be consistent -- so nothing else would ever exercise the arm that catches
// two generations claiming one target, which is the mistake adding a part makes.
TEST(GpuGenerations, RefuseDescriptorsThatClaimOneTargetTwice) {
  static constexpr uint32_t kShared[] = {120500};
  static constexpr rocjitsu::GpuDiscoveryTopology kValidTopology = {
      .graphics_instances = 1,
      .shader_engines = 2,
      .shader_arrays_per_engine = 2,
      .compute_units_per_shader_array = 8,
      .wavefront_size = 32,
      .max_waves_per_simd = 16,
      .max_scratch_slots_per_cu = 32,
      .lds_size_kb = 320,
  };
  static const rocjitsu::GpuGenerationDescriptor kClashing[] = {
      {.id = "first",
       .gfx_target_versions = kShared,
       .discovery_factory = &rocjitsu::gfx1250_discovery_spec,
       .topology_defaults = kValidTopology},
      {.id = "second",
       .gfx_target_versions = kShared,
       .discovery_factory = &rocjitsu::gfx1250_discovery_spec,
       .topology_defaults = kValidTopology},
  };
  const rocjitsu::GpuGenerationRegistry clashing(kClashing);
  EXPECT_FALSE(clashing.ok()) << "two generations were allowed to answer for one gfx target";
  EXPECT_EQ(clashing.find(uint32_t{120500}), nullptr)
      << "a registry that did not compose still answered a lookup";

  static constexpr uint32_t kUnset[] = {0};
  static const rocjitsu::GpuGenerationDescriptor kClaimsUnset[] = {
      {.id = "unset",
       .gfx_target_versions = kUnset,
       .discovery_factory = &rocjitsu::gfx1250_discovery_spec,
       .topology_defaults = {}},
  };
  EXPECT_FALSE(rocjitsu::GpuGenerationRegistry(kClaimsUnset).ok());

  static const rocjitsu::GpuGenerationDescriptor kNoFactory[] = {
      {.id = "empty",
       .gfx_target_versions = kShared,
       .discovery_factory = nullptr,
       .topology_defaults = {}},
  };
  EXPECT_FALSE(rocjitsu::GpuGenerationRegistry(kNoFactory).ok());
}
TEST(GpuGenerations, RefuseIncompleteTopologyDefaults) {
  static constexpr uint32_t kTarget[] = {120500};
  static const rocjitsu::GpuGenerationDescriptor kMissingWavefront[] = {
      {.id = "incomplete",
       .gfx_target_versions = kTarget,
       .discovery_factory = &rocjitsu::gfx1250_discovery_spec,
       .topology_defaults =
           {
               .graphics_instances = 1,
               .shader_engines = 2,
               .shader_arrays_per_engine = 2,
               .compute_units_per_shader_array = 8,
               .wavefront_size = 0,
               .max_waves_per_simd = 16,
               .max_scratch_slots_per_cu = 32,
               .lds_size_kb = 320,
           }},
  };

  const rocjitsu::GpuGenerationRegistry incomplete(kMissingWavefront);
  ASSERT_FALSE(incomplete.ok());
  EXPECT_NE(incomplete.error()->find("wavefront_size"), std::string::npos);

  static const rocjitsu::GpuGenerationDescriptor kInvalidProfile[] = {
      {.id = "invalid-profile",
       .gfx_target_versions = kTarget,
       .discovery_factory = &empty_discovery_spec,
       .topology_defaults =
           {
               .graphics_instances = 1,
               .shader_engines = 2,
               .shader_arrays_per_engine = 2,
               .compute_units_per_shader_array = 8,
               .wavefront_size = 32,
               .max_waves_per_simd = 16,
               .max_scratch_slots_per_cu = 32,
               .lds_size_kb = 320,
           }},
  };
  const rocjitsu::GpuGenerationRegistry invalid_profile(kInvalidProfile);
  ASSERT_FALSE(invalid_profile.ok());
  EXPECT_NE(invalid_profile.error()->find("invalid default discovery profile"), std::string::npos);
}

// published_block() answered instance 0 by scanning every record on each call,
// which put a linear walk of the whole table on the interrupt-ring read path --
// once per delivery, with a guest waiting at the end of it. The index is built
// once, and unlike the scan it can be asked about a copy other than the first:
// a table naming several graphics instances describes several blocks, and a
// lookup that could only ever return one of them is not a lookup.
TEST(IpBlockIndex, AnswersForEachInstanceAndNotForBlocksWithNoRegisters) {
  rocjitsu::IpDiscoverySpec spec;
  spec.blocks.push_back({.hardware_id = rocjitsu::IpHardwareId::Gc,
                         .instance = 0,
                         .major = 12,
                         .minor = 1,
                         .revision = 0,
                         .register_bases = {0x1260}});
  spec.blocks.push_back({.hardware_id = rocjitsu::IpHardwareId::Gc,
                         .instance = 1,
                         .major = 12,
                         .minor = 1,
                         .revision = 0,
                         .register_bases = {0x2260}});
  // Named but given no registers, which is how a table says the driver will
  // instantiate a block it can never address.
  spec.blocks.push_back({.hardware_id = rocjitsu::IpHardwareId::Hdp,
                         .instance = 0,
                         .major = 7,
                         .minor = 0,
                         .revision = 0,
                         .register_bases = {}});

  const rocjitsu::IpBlockIndex index(spec);

  const rocjitsu::IpBlock *first = index.find(rocjitsu::IpHardwareId::Gc, 0);
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->register_bases.front(), 0x1260u);

  const rocjitsu::IpBlock *second = index.find(rocjitsu::IpHardwareId::Gc, 1);
  ASSERT_NE(second, nullptr) << "the second graphics instance was not addressable";
  EXPECT_EQ(second->register_bases.front(), 0x2260u)
      << "instance 1 was answered with instance 0's segments";

  EXPECT_EQ(index.find(rocjitsu::IpHardwareId::Gc, 2), nullptr) << "a copy the table never named";
  EXPECT_EQ(index.find(rocjitsu::IpHardwareId::Hdp, 0), nullptr)
      << "a block with no register bases has nothing to answer for";
  EXPECT_EQ(index.find(rocjitsu::IpHardwareId::MmHub, 0), nullptr);
}
