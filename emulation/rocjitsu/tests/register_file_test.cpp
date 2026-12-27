// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "simdojo/components/register_file.h"
#include "simdojo/components/vector_reg.h"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using simdojo::RegisterFile;
using simdojo::RegisterFileStorage;

constexpr size_t SOFTWARE_LAZY_TEST_CAPACITY = 4096;
template <typename RegType>
using SoftwareLazyTestStorage =
    simdojo::detail::SoftwareLazyRegisterStorage<RegType, SOFTWARE_LAZY_TEST_CAPACITY>;
template <typename RegType>
using SoftwareLazyTestFile =
    RegisterFile<RegType, RegisterFileStorage::SOFTWARE_LAZY, SOFTWARE_LAZY_TEST_CAPACITY>;

using SoftwareLazyUint32Storage = SoftwareLazyTestStorage<uint32_t>;
static_assert(!std::is_copy_constructible_v<SoftwareLazyUint32Storage>);
static_assert(!std::is_copy_assignable_v<SoftwareLazyUint32Storage>);
static_assert(!std::is_move_constructible_v<SoftwareLazyUint32Storage>);
static_assert(!std::is_move_assignable_v<SoftwareLazyUint32Storage>);
template <typename File>
concept HasContiguousData = requires(File &file) { file.data(); };
using SoftwareLazyUint32File = SoftwareLazyTestFile<uint32_t>;
static_assert(!HasContiguousData<SoftwareLazyUint32File>);

template <typename File> class RegisterBlockCountTest : public ::testing::Test {};
using RegisterBlockCountTypes =
    ::testing::Types<RegisterFile<uint32_t>, SoftwareLazyUint32File,
                     RegisterFile<uint32_t, RegisterFileStorage::SOFTWARE_LAZY>>;
TYPED_TEST_SUITE(RegisterBlockCountTest, RegisterBlockCountTypes);

TYPED_TEST(RegisterBlockCountTest, CountsAvailableBlocksAcrossExhaustionAndReuse) {
  TypeParam file("registers");
  EXPECT_EQ(file.free_block_count(), 0u);
  file.init(/*total_regs=*/35, /*regs_per_block=*/8);
  EXPECT_EQ(file.free_block_count(), 4u);
  EXPECT_EQ(file.allocate(0), -1);
  EXPECT_EQ(file.free_block_count(), 4u);
  for (uint32_t block = 0; block < 4; ++block) {
    ASSERT_EQ(file.allocate(8), static_cast<int32_t>(block * 8));
    EXPECT_EQ(file.free_block_count(), 3 - block);
  }
  EXPECT_EQ(file.allocate(1), -1);
  file.free(3); // Misaligned and out-of-range frees leave allocation unchanged.
  file.free(40);
  EXPECT_EQ(file.free_block_count(), 0u);
  file.free(8);
  file.free(24);
  EXPECT_EQ(file.free_block_count(), 2u);
  EXPECT_EQ(file.allocate(1), 8);
  EXPECT_EQ(file.free_block_count(), 1u);
  EXPECT_EQ(file.allocate(8), 24);
  EXPECT_EQ(file.free_block_count(), 0u);
  for (uint32_t block = 0; block < 4; ++block) {
    file.free(block * 8);
  }
  EXPECT_EQ(file.free_block_count(), 4u);
}

TYPED_TEST(RegisterBlockCountTest, MixedFixedAndAutomaticPlacementsSelectFirstHole) {
  TypeParam file("registers");
  file.init(/*total_regs=*/24, /*regs_per_block=*/4);
  EXPECT_EQ(file.allocate(1, 1), 4);
  EXPECT_EQ(file.allocate(1, 3), 12);
  EXPECT_EQ(file.allocate(1), 0);
  EXPECT_EQ(file.allocate(1, 1), -1);
  EXPECT_EQ(file.allocate(1), 8);
  file.free(4);
  EXPECT_EQ(file.allocate(1, 5), 20);
  EXPECT_EQ(file.allocate(1, 6), -1);
  EXPECT_EQ(file.allocate(1), 4);
  EXPECT_EQ(file.allocate(1), 16);
  EXPECT_EQ(file.allocate(1), -1);
}

TEST(RegisterFileTest, ContiguousStorageClearsReusedBlock) {
  RegisterFile<uint32_t> file("contiguous");
  file.init(/*total_regs=*/16, /*regs_per_block=*/8);

  ASSERT_EQ(file.allocate(4), 0);
  for (uint32_t i = 0; i < 8; ++i) {
    file[i] = i + 1;
  }

  file.free(0);
  ASSERT_EQ(file.allocate(1), 0);
  for (uint32_t i = 0; i < 8; ++i) {
    EXPECT_EQ(file[i], 0u) << "register " << i;
  }
}

TEST(RegisterFileTest, BorrowedTableTracksChunkAllocationAndReclamation) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using File = SoftwareLazyTestFile<Vgpr>;
  constexpr uint32_t regs = SoftwareLazyTestStorage<Vgpr>::registers_per_chunk();
  File file("registers");
  file.init(2 * regs, regs);
  auto table = file.materialized_registers();
  const auto &reads = table;

  ASSERT_EQ(file.allocate(regs), 0);
  ASSERT_EQ(file.allocate(regs), regs);
  EXPECT_EQ(reads.find(0), nullptr);
  EXPECT_EQ(table.find(regs), nullptr);
  EXPECT_EQ(file.materialized_chunk_count(), 0u);
  file[regs - 1][63] = 1;
  file[regs][0] = 2;
  EXPECT_EQ(reads.find(regs - 1), &file[regs - 1]);
  ASSERT_EQ(table.find(regs), &file[regs]);
  (*table.find(regs))[0] = 3;

  file.free(0);
  ASSERT_EQ(file.allocate(regs), 0);
  EXPECT_EQ(reads.find(regs - 1), nullptr);
  EXPECT_EQ(file[regs][0], 3u);
  EXPECT_EQ(file[regs - 1][63], 0u);
  EXPECT_EQ(reads.find(regs - 1), &file[regs - 1]);
}

TEST(RegisterFileTest, SoftwareLazyStorageMaterializesOnlyMutableChunks) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using Storage = SoftwareLazyTestStorage<Vgpr>;
  Storage storage;
  constexpr uint32_t regs_per_chunk = Storage::registers_per_chunk();
  static_assert(regs_per_chunk > 1);
  storage.init(2 * regs_per_chunk);

  const Storage &const_storage = storage;
  EXPECT_EQ(storage.materialized_chunk_count(), 0u);
  EXPECT_EQ(const_storage[0][0], 0u);
  EXPECT_EQ(const_storage[regs_per_chunk][63], 0u);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(&const_storage[0]) % 64, 0u);
  EXPECT_EQ(storage.materialized_chunk_count(), 0u);

  storage[0][0] = 0x11111111u;
  storage[regs_per_chunk - 1][63] = 0x22222222u;
  EXPECT_EQ(storage.materialized_chunk_count(), 1u);
  storage[regs_per_chunk][0] = 0x33333333u;
  EXPECT_EQ(storage.materialized_chunk_count(), 2u);
  for (uint32_t reg = 0; reg < 2 * regs_per_chunk; ++reg) {
    EXPECT_EQ(reinterpret_cast<uintptr_t>(&const_storage[reg]) % 64, 0u);
  }

  storage.reset(regs_per_chunk / 2, regs_per_chunk);
  EXPECT_EQ(storage.materialized_chunk_count(), 2u);
  EXPECT_EQ(const_storage[0][0], 0x11111111u);
  EXPECT_EQ(const_storage[regs_per_chunk - 1][63], 0u);
  EXPECT_EQ(const_storage[regs_per_chunk][0], 0u);

  storage.reset(0, 2 * regs_per_chunk);
  EXPECT_EQ(storage.materialized_chunk_count(), 0u);
  EXPECT_EQ(const_storage[0][0], 0u);
  EXPECT_EQ(const_storage[regs_per_chunk][0], 0u);
}

TEST(RegisterFileTest, SoftwareLazyRecycledChunksAreZeroBeforeEveryMaterializationPath) {
  using Storage = SoftwareLazyTestStorage<uint32_t>;
  constexpr uint32_t count = Storage::registers_per_chunk();
  Storage storage;
  storage.init(count);
  const auto &read_only = storage;
  for (unsigned path = 0; path < 4; ++path) {
    SCOPED_TRACE(path);
    storage.for_each(0, count, [](uint32_t &value) { value = 0xfeed1234; });
    storage.reset(0, count);
    EXPECT_EQ(storage.materialized_chunk_count(), 0u);
    EXPECT_EQ(read_only[0], 0u);
    EXPECT_EQ(read_only[count - 1], 0u);
    constexpr uint32_t value = 42;
    const auto bytes = std::as_bytes(std::span(&value, 1));
    switch (path) {
    case 0:
      storage[0] = value;
      break;
    case 1:
      storage.for_each(0, 1, [](uint32_t &reg) { reg = value; });
      break;
    case 2:
      storage.copy_from(0, bytes);
      break;
    case 3:
      storage.copy_nonzero_from(0, bytes);
      break;
    }
    EXPECT_EQ(read_only[0], value);
    for (uint32_t index = 1; index < count; ++index) {
      EXPECT_EQ(read_only[index], 0u) << index;
    }
  }
}

TEST(RegisterFileTest, SoftwareLazyClearsRegistersBeyondSpareCapacity) {
  using Storage = SoftwareLazyTestStorage<simdojo::VectorReg<64, uint32_t>>;
  constexpr uint32_t count = 33 * Storage::registers_per_chunk();
  Storage storage;
  storage.init(count);
  for (uint32_t i = 0; i < count; ++i) {
    storage[i][63] = i + 1;
  }
  storage.reset(0, count);
  EXPECT_EQ(storage.materialized_chunk_count(), 0u);
  for (uint32_t i = count; i != 0; --i) {
    EXPECT_EQ(storage[i - 1][63], 0u);
  }
}

TEST(RegisterFileTest, SoftwareLazyStorageSupportsFixedCapacityBoundary) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using Storage = simdojo::detail::SoftwareLazyRegisterStorage<Vgpr, 32>;
  static_assert(Storage::registers_per_chunk() == 16);

  Storage storage;
  storage.init(32);
  storage[31][63] = 0xA5A5A5A5u;

  const Storage &const_storage = storage;
  EXPECT_EQ(const_storage[31][63], 0xA5A5A5A5u);
  EXPECT_EQ(storage.materialized_chunk_count(), 1u);
}

class LazyScalarRegisterFileTest : public ::testing::TestWithParam<uint32_t> {};

TEST_P(LazyScalarRegisterFileTest, SharedChunksPreserveNeighborsAndClearReusedBlocks) {
  using File = RegisterFile<uint32_t, RegisterFileStorage::SOFTWARE_LAZY>;
  static_assert(!HasContiguousData<File>);
  const uint32_t block_size = GetParam();
  constexpr uint32_t block_count = 20;
  File file("sgpr");
  file.init(block_count * block_size, block_size);
  const File &const_file = file;
  for (uint32_t block = 0; block < block_count; ++block) {
    ASSERT_EQ(file.allocate(block_size), static_cast<int32_t>(block * block_size));
  }

  std::vector<uint32_t> copied(block_size, 0xFFFFFFFFu);
  const uint32_t reused_base = 9 * block_size;
  const_file.copy_to(reused_base, block_size, std::as_writable_bytes(std::span(copied)));
  for (uint32_t value : copied) {
    EXPECT_EQ(value, 0u);
  }
  EXPECT_EQ(const_file[block_count * block_size - 1], 0u);
  EXPECT_EQ(file.materialized_chunk_count(), 0u);

  for (uint32_t reg = 0; reg < block_count * block_size; ++reg) {
    file[reg] = reg + 1;
  }
  // The 104-register layout crosses a 4 KiB chunk boundary in this block.
  const_file.copy_to(reused_base, block_size, std::as_writable_bytes(std::span(copied)));
  for (uint32_t reg = 0; reg < block_size; ++reg) {
    EXPECT_EQ(copied[reg], reused_base + reg + 1);
  }

  file.free(reused_base);
  ASSERT_EQ(file.allocate(1), static_cast<int32_t>(reused_base));
  for (uint32_t reg = 0; reg < block_count * block_size; ++reg) {
    const bool was_freed = reg >= reused_base && reg < reused_base + block_size;
    EXPECT_EQ(const_file[reg], was_freed ? 0u : reg + 1) << reg;
  }
  for (uint32_t block = 0; block < block_count; ++block) {
    file.free(block * block_size);
  }
  EXPECT_EQ(file.materialized_chunk_count(), 0u);
  ASSERT_EQ(file.allocate(block_size), 0);
  EXPECT_EQ(const_file[block_size - 1], 0u);
  EXPECT_EQ(file.materialized_chunk_count(), 0u);
}

INSTANTIATE_TEST_SUITE_P(SgprLayouts, LazyScalarRegisterFileTest, ::testing::Values(104u, 128u));

TEST(RegisterFileTest, SoftwareLazyStorageClearsReusedUnalignedBlock) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using File = SoftwareLazyTestFile<Vgpr>;
  File file("software_lazy");
  file.init(/*total_regs=*/48, /*regs_per_block=*/24);

  ASSERT_EQ(file.allocate(24), 0);
  ASSERT_EQ(file.allocate(24), 24);
  file[0][0] = 0x11111111u;
  file[23][63] = 0x22222222u;
  file[24][0] = 0x33333333u;
  file[47][63] = 0x44444444u;
  ASSERT_EQ(file.materialized_chunk_count(), 3u);

  file.free(0);
  EXPECT_EQ(file.materialized_chunk_count(), 2u);
  ASSERT_EQ(file.allocate(1), 0);
  const File &const_file = file;
  EXPECT_EQ(const_file[0][0], 0u);
  EXPECT_EQ(const_file[23][63], 0u);
  EXPECT_EQ(const_file[24][0], 0x33333333u);
  EXPECT_EQ(const_file[47][63], 0x44444444u);

  file.free(0);
  file.free(24);
  EXPECT_EQ(file.materialized_chunk_count(), 0u);
  ASSERT_EQ(file.allocate(1), 0);
  ASSERT_EQ(file.allocate(1), 24);
  EXPECT_EQ(const_file[0][0], 0u);
  EXPECT_EQ(const_file[23][63], 0u);
  EXPECT_EQ(const_file[24][0], 0u);
  EXPECT_EQ(const_file[47][63], 0u);
  EXPECT_EQ(file.materialized_chunk_count(), 0u);
}

TEST(RegisterFileTest, SoftwareLazyStorageReclaimsAlignedBlocksDuringChurn) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using File = SoftwareLazyTestFile<Vgpr>;
  constexpr uint32_t regs_per_block = 512;
  File file("software_lazy");
  file.init(/*total_regs=*/2 * regs_per_block, regs_per_block);

  ASSERT_EQ(file.allocate(regs_per_block), 0);
  ASSERT_EQ(file.allocate(regs_per_block), static_cast<int32_t>(regs_per_block));
  file[0][0] = 0x11111111u;
  file[regs_per_block - 1][63] = 0x22222222u;
  file[regs_per_block][0] = 0x33333333u;
  file[2 * regs_per_block - 1][63] = 0x44444444u;
  ASSERT_EQ(file.materialized_chunk_count(), 4u);

  file.free(0);
  EXPECT_EQ(file.materialized_chunk_count(), 2u);
  const File &const_file = file;
  EXPECT_EQ(const_file[regs_per_block][0], 0x33333333u);
  EXPECT_EQ(const_file[2 * regs_per_block - 1][63], 0x44444444u);

  for (uint32_t value = 1; value <= 8; ++value) {
    ASSERT_EQ(file.allocate(regs_per_block), 0);
    file[regs_per_block / 2][17] = value;
    ASSERT_EQ(file.materialized_chunk_count(), 3u);
    file.free(0);
    EXPECT_EQ(file.materialized_chunk_count(), 2u);
  }

  file.free(regs_per_block);
  EXPECT_EQ(file.materialized_chunk_count(), 0u);
}

TEST(RegisterFileTest, SoftwareLazyLogicalRangeTraversalAndCopyCrossChunks) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using Storage = SoftwareLazyTestStorage<Vgpr>;
  using File = SoftwareLazyTestFile<Vgpr>;
  constexpr uint32_t regs_per_chunk = Storage::registers_per_chunk();
  constexpr uint32_t reg_count = 2 * regs_per_chunk + 1;
  File file("software_lazy");
  file.init(reg_count, reg_count);
  ASSERT_EQ(file.allocate(reg_count), 0);

  const size_t byte_count = static_cast<size_t>(reg_count) * sizeof(Vgpr) - 3;
  std::vector<std::byte> source(byte_count);
  for (size_t idx = 0; idx < source.size(); ++idx) {
    source[idx] = static_cast<std::byte>((idx * 37 + 11) & 0xFF);
  }
  file.copy_from(0, reg_count, source);

  std::vector<std::byte> copied(byte_count);
  const File &const_file = file;
  const_file.copy_to(0, reg_count, copied);
  EXPECT_EQ(copied, source);

  uint32_t visited = 0;
  const_file.for_each(0, reg_count, [&](const Vgpr &reg) {
    EXPECT_EQ(reg[0], file[visited][0]);
    ++visited;
  });
  EXPECT_EQ(visited, reg_count);
}

TEST(RegisterFileTest, SoftwareLazySparseCopyPreservesAbsentZeroChunks) {
  using Vgpr = simdojo::VectorReg<64, uint32_t>;
  using Storage = SoftwareLazyTestStorage<Vgpr>;
  using File = SoftwareLazyTestFile<Vgpr>;
  constexpr uint32_t regs_per_chunk = Storage::registers_per_chunk();
  constexpr uint32_t reg_count = 3 * regs_per_chunk;
  File file("software_lazy");
  file.init(reg_count, reg_count);
  ASSERT_EQ(file.allocate(reg_count), 0);

  std::vector<std::byte> source(static_cast<size_t>(reg_count) * sizeof(Vgpr));
  source[7] = std::byte{0x5A};
  source[2 * regs_per_chunk * sizeof(Vgpr) + 13] = std::byte{0xA5};
  file.copy_nonzero_from(0, reg_count, source);
  EXPECT_EQ(file.materialized_chunk_count(), 2u);

  std::vector<std::byte> copied(source.size());
  const File &const_file = file;
  const_file.copy_to(0, reg_count, copied);
  EXPECT_EQ(copied, source);

  const_file.for_each(regs_per_chunk, regs_per_chunk,
                      [](const Vgpr &reg) { EXPECT_EQ(reg[0], 0u); });
  EXPECT_EQ(file.materialized_chunk_count(), 2u);
}

#if GTEST_HAS_DEATH_TEST && !defined(NDEBUG)
TEST(RegisterFileDeathTest, ConstAccessToFreedBlockAsserts) {
  using File = SoftwareLazyTestFile<uint32_t>;
  File file("software_lazy");
  file.init(/*total_regs=*/16, /*regs_per_block=*/8);

  ASSERT_EQ(file.allocate(1), 0);
  file.free(0);
  const File &const_file = file;

  EXPECT_DEATH({ static_cast<void>(const_file[0]); }, "const access to a free register block");
}

TEST(RegisterFileDeathTest, MutableAccessToFreedBlockAsserts) {
  using File = SoftwareLazyTestFile<uint32_t>;
  File file("software_lazy");
  file.init(/*total_regs=*/16, /*regs_per_block=*/8);

  ASSERT_EQ(file.allocate(1), 0);
  file.free(0);

  EXPECT_DEATH({ static_cast<void>(file[0]); }, "mutable access to a free register block");
}
#endif

} // namespace
