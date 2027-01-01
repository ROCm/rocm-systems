// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "async_vm_test_support.h"
#include "compute_unit_test_util.h"
#include "rocjitsu/code/rj_code.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/encodings.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/machine_insts.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/instruction_encoding.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/isa/operand.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/vm/amdgpu/cu/async_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/cu/decoded_instruction_cache.h"
#include "rocjitsu/vm/amdgpu/cu/instruction_cache.h"
#include "rocjitsu/vm/amdgpu/cu/matrix_coexecution.h"
#include "rocjitsu/vm/amdgpu/cu/mem_state.h"
#include "rocjitsu/vm/amdgpu/cu/memory_wait_scoreboard.h"
#include "rocjitsu/vm/amdgpu/cu/wavefront.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/amdgpu/gpu_vm.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/plugins/execution_plugin.h"
#include "rocjitsu/vm/plugins/instruction_family.h"
#include "rocjitsu/vm/plugins/memory_access_observation.h"
#include "util/diagnostic.h"
#include "util/except.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using rocjitsu::amdgpu::GpuMemory;
using rocjitsu::amdgpu::GpuVm;
using rocjitsu::amdgpu::InstructionCache;
namespace amdgpu = rocjitsu::amdgpu;
namespace cdna4 = rocjitsu::cdna4;

constexpr uint64_t kCodeBase = 0x200000;

/// @brief Fill @p bytes of code memory at kCodeBase with a per-byte pattern.
std::vector<uint8_t> fill_code(GpuMemory &memory, size_t bytes, uint8_t salt) {
  std::vector<uint8_t> expected(bytes);
  for (size_t i = 0; i < bytes; ++i) {
    expected[i] = static_cast<uint8_t>((i * 7) ^ salt);
  }
  memory.write_block(kCodeBase, std::span<const uint8_t>(expected));
  return expected;
}

std::array<uint8_t, InstructionCache::kFetchBytes> fetch_at(InstructionCache &icache,
                                                            const GpuMemory &memory, uint64_t pc) {
  std::array<uint8_t, InstructionCache::kFetchBytes> got{};
  icache.fetch(memory, pc, got.data());
  return got;
}

class ExecutableAddressSpace : public amdgpu::AddressSpaceTranslator,
                               public amdgpu::PhysicalMemoryAccess {
public:
  explicit ExecutableAddressSpace(uint8_t value, size_t size = InstructionCache::kLineSize * 2)
      : bytes_(size, static_cast<std::byte>(value)) {}

  void fill(uint8_t value) { std::ranges::fill(bytes_, static_cast<std::byte>(value)); }

  void write_program(std::span<const uint32_t> words) {
    ASSERT_LE(words.size_bytes(), bytes_.size());
    std::memcpy(bytes_.data(), words.data(), words.size_bytes());
  }

  amdgpu::VmTranslationResult translate(uint64_t address, std::size_t size,
                                        amdgpu::VmAccessKind access) const override {
    if (access != amdgpu::VmAccessKind::Read && access != amdgpu::VmAccessKind::Execute) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted, .translation = {}};
    }
    if (address < kCodeBase || size == 0 || address - kCodeBase > bytes_.size() ||
        size > bytes_.size() - (address - kCodeBase)) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted, .translation = {}};
    }
    return {
        .outcome = amdgpu::VmAccessOutcome::Complete,
        .translation = {.domain = amdgpu::VmMemoryDomain::System,
                        .address = address - kCodeBase,
                        .contiguous_bytes = bytes_.size() - (address - kCodeBase),
                        .mtype = amdgpu::Mtype::RW,
                        .permissions = {.readable = true, .writable = false, .executable = true}}};
  }

  amdgpu::VmAccessOutcome read(amdgpu::VmMemoryDomain domain, uint64_t address,
                               std::span<std::byte> bytes) override {
    if (domain != amdgpu::VmMemoryDomain::System || address > bytes_.size() ||
        bytes.size() > bytes_.size() - address) {
      return amdgpu::VmAccessOutcome::Faulted;
    }
    std::ranges::copy_n(bytes_.begin() + static_cast<ptrdiff_t>(address), bytes.size(),
                        bytes.begin());
    return amdgpu::VmAccessOutcome::Complete;
  }

  amdgpu::VmAccessOutcome write(amdgpu::VmMemoryDomain, uint64_t,
                                std::span<const std::byte>) override {
    return amdgpu::VmAccessOutcome::Faulted;
  }

private:
  std::vector<std::byte> bytes_;
};

class AdmissionTrackedExecutableAddressSpace final : public ExecutableAddressSpace {
public:
  explicit AdmissionTrackedExecutableAddressSpace(bool fixed_execute_admission)
      : ExecutableAddressSpace(0x11), fixed_execute_admission_(fixed_execute_admission) {}

  bool execute_admission_is_fixed() const override { return fixed_execute_admission_; }

  amdgpu::VmAccessAdmission admit_access(uint64_t, std::size_t,
                                         amdgpu::VmAccessKind kind) const override {
    checks_.fetch_add(1, std::memory_order_relaxed);
    if (kind == amdgpu::VmAccessKind::Execute && !allow_execute_.load(std::memory_order_relaxed)) {
      return {.outcome = amdgpu::VmAccessOutcome::Faulted};
    }
    return {};
  }

  uint32_t checks() const { return checks_.load(std::memory_order_relaxed); }
  void deny_execute() { allow_execute_.store(false, std::memory_order_relaxed); }

private:
  const bool fixed_execute_admission_;
  mutable std::atomic<uint32_t> checks_{0};
  std::atomic<bool> allow_execute_{true};
};

std::array<uint8_t, InstructionCache::kFetchBytes>
fetch_at(InstructionCache &icache, const amdgpu::GpuVmAccess &access, uint64_t pc = kCodeBase) {
  std::array<uint8_t, InstructionCache::kFetchBytes> got{};
  EXPECT_EQ(icache.fetch(access, pc, got.data()), amdgpu::VmAccessOutcome::Complete);
  return got;
}

TEST(InstructionCacheTest, DeferredDataRouteRejectsInstructionFetchWithoutPosting) {
  rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x200, 0, 64);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  InstructionCache cache;
  std::array<uint8_t, InstructionCache::kFetchBytes> fetched{};
  EXPECT_EQ(cache.fetch(*access, 0, fetched.data()), amdgpu::VmAccessOutcome::Malformed);
  EXPECT_EQ(memory->backing->posts, 0u);
  EXPECT_EQ(memory->backing->read_effects, 0u);
}

// Every four-byte-aligned PC in a two-line window, including the offsets whose
// fetch window runs off the end of a line, must return the backing bytes.
TEST(InstructionCacheTest, PeekOnlyReturnsPresentAlignedWordsForTheOwningVmid) {
  GpuMemory memory("peek_memory");
  InstructionCache cache;
  constexpr uint64_t pc = 0x4000;
  constexpr uint32_t value = 0x12345678;
  uint32_t word = 0;
  memory.write32(pc + 60, value);
  EXPECT_FALSE(cache.peek_word(pc + 60, 0, word));
  uint8_t fetched[InstructionCache::kFetchBytes];
  cache.fetch(memory, pc, fetched);
  ASSERT_TRUE(cache.peek_word(pc + 60, 0, word));
  EXPECT_EQ(word, value);
  EXPECT_FALSE(cache.peek_word(pc + 61, 0, word));
  EXPECT_FALSE(cache.peek_word(pc + 60, 1, word));
  EXPECT_FALSE(cache.peek_word(pc + InstructionCache::kCacheBytes + 60, 0, word));
  cache.invalidate_all();
  EXPECT_FALSE(cache.peek_word(pc + 60, 0, word));
}

TEST(InstructionCacheTest, TranslatedPeekRequiresResidentAlignedWordsInTheOwningNamespace) {
  GpuVm gpu_vm;
  InstructionCache cache;
  auto backing = std::make_shared<ExecutableAddressSpace>(0x12);
  const auto handle = gpu_vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  uint32_t word = 0;
  EXPECT_FALSE(cache.peek_word(*access, kCodeBase, word));
  fetch_at(cache, *access);
  ASSERT_TRUE(cache.peek_word(*access, kCodeBase + 60, word));
  EXPECT_EQ(word, 0x12121212u);
  EXPECT_FALSE(cache.peek_word(*access, kCodeBase + 61, word));
  EXPECT_FALSE(cache.peek_word(*access, kCodeBase + InstructionCache::kCacheBytes, word));
  EXPECT_FALSE(cache.peek_word(kCodeBase, 7, word));

  auto replacement = std::make_shared<ExecutableAddressSpace>(0x34);
  ASSERT_TRUE(gpu_vm.replace_translated(handle, replacement, replacement));
  const auto replacement_access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(replacement_access);
  EXPECT_FALSE(cache.peek_word(*replacement_access, kCodeBase, word));
  ASSERT_TRUE(cache.peek_word(*access, kCodeBase, word));
  EXPECT_EQ(word, 0x12121212u);
  fetch_at(cache, *replacement_access);
  EXPECT_FALSE(cache.peek_word(*access, kCodeBase, word));
  ASSERT_TRUE(cache.peek_word(*replacement_access, kCodeBase, word));
  EXPECT_EQ(word, 0x34343434u);

  ASSERT_TRUE(gpu_vm.invalidate(handle));
  // The hint does not validate execution access; the ensuing fetch does.
  ASSERT_TRUE(cache.peek_word(*replacement_access, kCodeBase, word));
  EXPECT_EQ(word, 0x34343434u);
  cache.invalidate_all();
  EXPECT_FALSE(cache.peek_word(*replacement_access, kCodeBase, word));
}

TEST(InstructionCacheTest, FetchMatchesBackingMemoryAtEveryAlignedOffset) {
  GpuMemory memory("memory");
  InstructionCache icache;
  const size_t span = InstructionCache::kLineSize * 3;
  const std::vector<uint8_t> expected = fill_code(memory, span, 0x5a);

  for (uint32_t off = 0; off + InstructionCache::kFetchBytes <= span; off += 4) {
    const auto got = fetch_at(icache, memory, kCodeBase + off);
    EXPECT_TRUE(std::ranges::equal(got, std::span(expected).subspan(off, got.size())))
        << "mismatch at offset " << off;
  }
}

TEST(InstructionCacheTest, RepeatedMaintenanceAdvancesEpochAndInvalidatesRefills) {
  GpuMemory memory("memory");
  InstructionCache cache;
  uint64_t epoch = cache.epoch();
  const std::vector<uint8_t> first = fill_code(memory, InstructionCache::kCacheBytes, 0x31);
  for (unsigned cycle = 0; cycle != 3; ++cycle) {
    for (unsigned repeat = 0; repeat != 4; ++repeat) {
      cache.invalidate_all();
      EXPECT_EQ(cache.epoch(), ++epoch);
      uint32_t word = 0;
      EXPECT_FALSE(cache.peek_word(kCodeBase, 0, word));
    }
    for (uint32_t offset = 0; offset != InstructionCache::kCacheBytes;
         offset += InstructionCache::kLineSize) {
      const auto bytes = fetch_at(cache, memory, kCodeBase + offset);
      EXPECT_TRUE(std::ranges::equal(bytes, std::span(first).subspan(offset, bytes.size())));
    }
  }
  const std::vector<uint8_t> second = fill_code(memory, InstructionCache::kCacheBytes, 0x72);
  cache.invalidate_all();
  EXPECT_EQ(cache.epoch(), ++epoch);
  for (uint32_t offset = 0; offset != InstructionCache::kCacheBytes;
       offset += InstructionCache::kLineSize) {
    const auto bytes = fetch_at(cache, memory, kCodeBase + offset);
    EXPECT_TRUE(std::ranges::equal(bytes, std::span(second).subspan(offset, bytes.size())));
  }
}

// The straddling offsets are the interesting ones: assert they are actually
// exercised above, so the loop cannot silently stop covering them.
TEST(InstructionCacheTest, FetchWindowStraddlesALineBoundary) {
  static_assert(InstructionCache::kLineSize % InstructionCache::kFetchBytes == 0);
  GpuMemory memory("memory");
  InstructionCache icache;
  const std::vector<uint8_t> expected = fill_code(memory, InstructionCache::kLineSize * 2, 0x3c);

  // Offset 60 puts 4 bytes in one line and 12 in the next.
  constexpr uint32_t kStraddle = InstructionCache::kLineSize - 4;
  ASSERT_GT(kStraddle + InstructionCache::kFetchBytes, InstructionCache::kLineSize);

  const auto got = fetch_at(icache, memory, kCodeBase + kStraddle);
  EXPECT_TRUE(std::ranges::equal(got, std::span(expected).subspan(kStraddle, got.size())));
}

// The I$ is deliberately not coherent with data writes, matching hardware: a
// write to code memory is invisible until something issues s_icache_inv.
TEST(InstructionCacheTest, CachedLineSurvivesABackingWriteUntilInvalidated) {
  GpuMemory memory("memory");
  InstructionCache icache;
  const std::vector<uint8_t> first = fill_code(memory, InstructionCache::kLineSize, 0x11);

  const auto before = fetch_at(icache, memory, kCodeBase);
  EXPECT_TRUE(std::ranges::equal(before, std::span(first).first(before.size())));

  const std::vector<uint8_t> second = fill_code(memory, InstructionCache::kLineSize, 0x22);
  ASSERT_NE(first, second);

  const auto stale = fetch_at(icache, memory, kCodeBase);
  EXPECT_TRUE(std::ranges::equal(stale, std::span(first).first(stale.size())))
      << "the I$ must not observe a data write on its own";

  icache.invalidate_all();
  const auto after = fetch_at(icache, memory, kCodeBase);
  EXPECT_TRUE(std::ranges::equal(after, std::span(second).first(after.size())));
}

TEST(InstructionCacheTest, InitialL2BindingMatchesRebinding) {
  amdgpu::L2Cache l2("l2");
  InstructionCache bound(&l2);
  InstructionCache standalone(nullptr);
  InstructionCache rebound;
  rebound.set_l2(&l2);
  EXPECT_EQ(bound.coherence_domain(), l2.coherence_domain());
  EXPECT_EQ(bound.epoch(), rebound.epoch());
  EXPECT_EQ(standalone.epoch(), rebound.epoch());
  ASSERT_NE(standalone.coherence_domain(), nullptr);
  EXPECT_NE(standalone.coherence_domain(), bound.coherence_domain());

  bound.set_l2(nullptr);
  EXPECT_NE(bound.coherence_domain(), l2.coherence_domain());
  EXPECT_NE(bound.coherence_domain(), standalone.coherence_domain());
}

TEST(InstructionCacheTest, DeviceMaintenanceInvalidatesLazilyOnOwningThread) {
  GpuMemory memory("memory");
  InstructionCache instruction_cache;
  const std::vector<uint8_t> first = fill_code(memory, InstructionCache::kLineSize, 0x31);
  const std::array<uint8_t, InstructionCache::kFetchBytes> before =
      fetch_at(instruction_cache, memory, kCodeBase);
  ASSERT_TRUE(std::ranges::equal(before, std::span(first).first(before.size())));

  const uint64_t epoch_before = instruction_cache.coherence_domain()->current_instruction_epoch();
  std::vector<uint8_t> second(InstructionCache::kLineSize, 0x72);
  {
    util::FailureOr<rocjitsu::amdgpu::DeviceCacheMaintenanceLease> maintenance =
        instruction_cache.coherence_domain()->acquire_cache_maintenance(
            amdgpu::DeviceCacheOperation::WritebackInvalidate);
    ASSERT_TRUE(maintenance.succeeded());
    EXPECT_EQ(instruction_cache.coherence_domain()->current_instruction_epoch(), epoch_before);
    memory.write_block(kCodeBase, std::span<const uint8_t>(second));
  }
  EXPECT_GT(instruction_cache.coherence_domain()->current_instruction_epoch(), epoch_before);

  const std::array<uint8_t, InstructionCache::kFetchBytes> after =
      fetch_at(instruction_cache, memory, kCodeBase);
  EXPECT_TRUE(std::ranges::equal(after, std::span(second).first(after.size())));
}

// Lines are tagged by address-space identity, so the same virtual address in
// two address spaces must not alias even though it selects the same line.
TEST(InstructionCacheTest, LinesDoNotAliasAcrossVmids) {
  GpuVm gpu_vm;
  InstructionCache icache;
  auto vm0 = std::make_shared<ExecutableAddressSpace>(0x01);
  auto vm1 = std::make_shared<ExecutableAddressSpace>(0x02);
  const auto handle0 = gpu_vm.register_translated(0, vm0, vm0);
  const auto handle1 = gpu_vm.register_translated(1, vm1, vm1);
  ASSERT_TRUE(handle0);
  ASSERT_TRUE(handle1);
  const auto access0 = gpu_vm.snapshot(handle0);
  const auto access1 = gpu_vm.snapshot(handle1);
  ASSERT_TRUE(access0);
  ASSERT_TRUE(access1);

  const auto got0 = fetch_at(icache, *access0);
  EXPECT_TRUE(std::ranges::all_of(got0, [](uint8_t byte) { return byte == 0x01; }));
  uint32_t legacy_word = 0;
  EXPECT_FALSE(icache.peek_word(kCodeBase, 0, legacy_word))
      << "translated code must not satisfy legacy-address-space lookahead";

  const auto got1 = fetch_at(icache, *access1);
  EXPECT_TRUE(std::ranges::all_of(got1, [](uint8_t byte) { return byte == 0x02; }))
      << "the vmid 1 lookup returned vmid 0's line";

  const auto again1 = fetch_at(icache, *access1);
  EXPECT_EQ(again1, got1) << "the vmid 1 fetch did not cache its line";
}

TEST(InstructionCacheTest, RepeatedMaintenanceInvalidatesTranslatedRefills) {
  GpuVm gpu_vm;
  InstructionCache cache;
  auto backing = std::make_shared<ExecutableAddressSpace>(0x11);
  const auto handle = gpu_vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot(handle);
  ASSERT_TRUE(access);
  auto cached = fetch_at(cache, *access);
  for (uint8_t value : {0x22, 0x33, 0x44}) {
    backing->fill(value);
    EXPECT_EQ(fetch_at(cache, *access), cached);
    const uint64_t epoch = cache.epoch();
    cache.invalidate_all();
    cache.invalidate_all();
    EXPECT_EQ(cache.epoch(), epoch + 2);
    cached = fetch_at(cache, *access);
    EXPECT_TRUE(std::ranges::all_of(cached, [value](uint8_t byte) { return byte == value; }));
  }
}

TEST(InstructionCacheTest, CompletionRetainsLegacyReplacementAtTheSameAddress) {
  GpuVm vm;
  auto space = std::make_shared<ExecutableAddressSpace>(0x11);
  const auto access = vm.snapshot(vm.register_translated(7, space, space));
  ASSERT_TRUE(access);
  InstructionCache cache;
  constexpr uint64_t next = kCodeBase + InstructionCache::kLineSize;
  EXPECT_EQ(fetch_at(cache, *access, kCodeBase).front(), 0x11);
  EXPECT_EQ(fetch_at(cache, *access, next).front(), 0x11);

  GpuMemory memory("memory");
  fill_code(memory, InstructionCache::kLineSize, 0x22);
  EXPECT_EQ(fetch_at(cache, memory, kCodeBase).front(), 0x22);
  cache.invalidate_for_completion(access->cache_namespace());
  uint32_t word;
  EXPECT_TRUE(cache.peek_word(kCodeBase, 0, word));
  EXPECT_FALSE(cache.peek_word(*access, kCodeBase, word));
  EXPECT_FALSE(cache.peek_word(*access, next, word));
}

TEST(InstructionCacheTest, TranslatedLinesDoNotAliasAcrossRootReplacement) {
  GpuVm gpu_vm;
  InstructionCache icache;
  auto first = std::make_shared<ExecutableAddressSpace>(0x11);
  const amdgpu::AddressSpaceHandle handle = gpu_vm.register_translated(7, first, first);
  ASSERT_TRUE(handle);
  const std::optional<amdgpu::GpuVmAccess> first_access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(first_access);

  const auto first_fetch = fetch_at(icache, *first_access);
  EXPECT_TRUE(std::ranges::all_of(first_fetch, [](uint8_t byte) { return byte == 0x11; }));

  auto replacement = std::make_shared<ExecutableAddressSpace>(0x22);
  ASSERT_TRUE(gpu_vm.replace_translated(handle, replacement, replacement));
  const std::optional<amdgpu::GpuVmAccess> replacement_access = gpu_vm.snapshot(handle);
  ASSERT_TRUE(replacement_access);
  EXPECT_FALSE(first_access->revoked());
  EXPECT_NE(first_access->cache_namespace(), replacement_access->cache_namespace());

  const auto replacement_fetch = fetch_at(icache, *replacement_access);
  EXPECT_TRUE(std::ranges::all_of(replacement_fetch, [](uint8_t byte) { return byte == 0x22; }));
  const auto retained_old_fetch = fetch_at(icache, *first_access);
  EXPECT_TRUE(std::ranges::all_of(retained_old_fetch, [](uint8_t byte) { return byte == 0x11; }));
}

TEST(InstructionCacheTest, TranslatedHitRejectsARevokedSnapshot) {
  GpuVm gpu_vm;
  InstructionCache icache;
  auto address_space = std::make_shared<ExecutableAddressSpace>(0x11);
  const amdgpu::AddressSpaceHandle handle =
      gpu_vm.register_translated(7, address_space, address_space);
  ASSERT_TRUE(handle);
  const std::optional<amdgpu::GpuVmAccess> access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  ASSERT_FALSE(access->revoked());

  const auto first = fetch_at(icache, *access);
  EXPECT_TRUE(std::ranges::all_of(first, [](uint8_t byte) { return byte == 0x11; }));

  ASSERT_TRUE(gpu_vm.invalidate(handle));
  ASSERT_TRUE(access->revoked());
  std::array<uint8_t, InstructionCache::kFetchBytes> revoked{};
  std::ranges::fill(revoked, uint8_t{0xcc});
  EXPECT_EQ(icache.fetch(*access, kCodeBase, revoked.data()), amdgpu::VmAccessOutcome::Revoked);
  EXPECT_TRUE(std::ranges::all_of(revoked, [](uint8_t byte) { return byte == 0xcc; }));
}

TEST(InstructionCacheTest, FixedExecuteAdmissionUsesResidentLineWithoutPolicyQuery) {
  GpuVm gpu_vm;
  InstructionCache cache;
  auto address_space = std::make_shared<AdmissionTrackedExecutableAddressSpace>(true);
  const auto handle = gpu_vm.register_translated(7, address_space, address_space);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot(handle);
  ASSERT_TRUE(access);

  const auto first = fetch_at(cache, *access);
  const uint32_t checks_after_fill = address_space->checks();
  ASSERT_GT(checks_after_fill, 0u);
  EXPECT_EQ(fetch_at(cache, *access), first);
  EXPECT_EQ(address_space->checks(), checks_after_fill);

  ASSERT_TRUE(gpu_vm.invalidate(handle));
  std::array<uint8_t, InstructionCache::kFetchBytes> destination{};
  EXPECT_EQ(cache.fetch(*access, kCodeBase, destination.data()), amdgpu::VmAccessOutcome::Revoked);
  EXPECT_EQ(address_space->checks(), checks_after_fill);
}

TEST(InstructionCacheTest, LiveExecuteAdmissionRejectsAResidentLineAfterGrantLoss) {
  GpuVm gpu_vm;
  InstructionCache cache;
  auto address_space = std::make_shared<AdmissionTrackedExecutableAddressSpace>(false);
  const auto handle = gpu_vm.register_translated(7, address_space, address_space);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot(handle);
  ASSERT_TRUE(access);

  (void)fetch_at(cache, *access);
  const uint32_t checks_after_fill = address_space->checks();
  (void)fetch_at(cache, *access);
  // One admission covers both the whole fetch and its identical line chunk.
  // A separate full-line check still validates whether this line can be cached.
  EXPECT_EQ(address_space->checks(), checks_after_fill + 2);
  address_space->deny_execute();
  std::array<uint8_t, InstructionCache::kFetchBytes> destination{};
  std::ranges::fill(destination, uint8_t{0xcc});
  EXPECT_EQ(cache.fetch(*access, kCodeBase, destination.data()), amdgpu::VmAccessOutcome::Faulted);
  EXPECT_GT(address_space->checks(), checks_after_fill);
  EXPECT_TRUE(std::ranges::all_of(destination, [](uint8_t byte) { return byte == 0xcc; }));
}

TEST(InstructionCacheTest, TranslatedFetchMatchesEveryAlignedOffsetColdAndWarm) {
  constexpr size_t kBytes = InstructionCache::kLineSize * 2;
  std::array<uint32_t, kBytes / sizeof(uint32_t)> program;
  for (size_t word = 0; word < program.size(); ++word) {
    program[word] = static_cast<uint32_t>(0x10203040u + word * 0x01030507u);
  }
  const auto expected = std::as_bytes(std::span(program));
  GpuVm gpu_vm;
  InstructionCache cache;
  auto address_space = std::make_shared<ExecutableAddressSpace>(0, kBytes);
  address_space->write_program(program);
  const auto handle = gpu_vm.register_translated(7, address_space, address_space);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);

  for (size_t offset = 0; offset + InstructionCache::kFetchBytes <= kBytes;
       offset += sizeof(uint32_t)) {
    SCOPED_TRACE(offset);
    for (unsigned resident_lines = 0; resident_lines <= 2; ++resident_lines) {
      SCOPED_TRACE(resident_lines);
      cache.invalidate_all();
      for (unsigned line = 0; line < resident_lines; ++line) {
        fetch_at(cache, *access, kCodeBase + line * InstructionCache::kLineSize);
      }
      std::array<uint8_t, InstructionCache::kFetchBytes + 2> destination;
      std::ranges::fill(destination, uint8_t{0xcc});
      ASSERT_EQ(cache.fetch(*access, kCodeBase + offset, destination.data() + 1),
                amdgpu::VmAccessOutcome::Complete);
      EXPECT_TRUE(std::ranges::equal(
          std::as_bytes(std::span(destination).subspan(1, InstructionCache::kFetchBytes)),
          std::span(expected).subspan(offset, InstructionCache::kFetchBytes)));
      EXPECT_EQ(destination.front(), 0xcc);
      EXPECT_EQ(destination.back(), 0xcc);
    }
  }
}

amdgpu::AddressSpaceHandle
register_granted_code(uint32_t vmid, rocjitsu::KfdProcess &process,
                      amdgpu::LegacyGpuVmAdapter &adapter, std::span<uint8_t> code,
                      std::shared_ptr<std::atomic<uint64_t>> generation) {
  process.map_pages(kCodeBase, code.data(), code.size(), amdgpu::Mtype::RW);
  return adapter.register_address_space(
      vmid, {.page_table = &process.page_table_,
             .page_table_mutex = &process.page_table_mutex_,
             .page_table_generation = process.page_table_generation(),
             .request_mutex = process.page_table_request_mutex(),
             .mutation_epoch = process.page_table_mutation_epoch(),
             .page_table_cache_state = process.page_table_cache_state(),
             .local_grant_epoch = generation,
             .local_grant = [generation, bytes = code.size()](uint64_t, size_t) {
               return amdgpu::VmLocalGrant{kCodeBase, kCodeBase + bytes, generation->load()};
             }});
}

TEST(InstructionCacheTest, GrantedFetchRechecksCoverageAfterPartialRemap) {
  constexpr uint32_t kVmid = 7;
  constexpr auto execute = amdgpu::VmAccessKind::Execute;
  using Outcome = amdgpu::VmAccessOutcome;
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  rocjitsu::KfdProcess process(kVmid);
  GpuMemory memory("memory");
  GpuVm vm;
  amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
  const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
  const auto handle = register_granted_code(kVmid, process, adapter, code, generation);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  InstructionCache cache;
  code[0] = 1;
  ASSERT_EQ(fetch_at(cache, *access)[0], 1);
  ASSERT_EQ(fetch_at(cache, *access)[0], 1);
  const auto stale = access->local_grant_view(kCodeBase, code.size());
  generation->fetch_add(1);
  std::array<std::byte, InstructionCache::kLineSize> dst{};
  EXPECT_FALSE(access->try_fetch_granted(stale, kCodeBase, dst));
  EXPECT_EQ(dst.front(), std::byte{});
  const auto grant = access->local_grant_view(kCodeBase, code.size());
  ASSERT_TRUE(access->try_fetch_granted(grant, kCodeBase, dst));
  EXPECT_EQ(dst.front(), std::byte{1});
  ASSERT_EQ(fetch_at(cache, *access)[0], 1);
  ASSERT_EQ(fetch_at(cache, *access)[0], 1);

  // Keep the allocation grant, replacing its backing with a partial line.
  process.unmap_pages(kCodeBase, code.size());
  process.map_pages(kCodeBase, code.data(), InstructionCache::kFetchBytes);
  cache.invalidate_all();
  code[0] = 2;
  EXPECT_EQ(fetch_at(cache, *access)[0], 2);
  uint32_t word = 0;
  EXPECT_FALSE(cache.peek_word(*access, kCodeBase, word));

  EXPECT_FALSE(access->try_fetch_granted(grant, kCodeBase, dst));
  EXPECT_EQ(dst.front(), std::byte{1});
  dst.fill(std::byte{});
  EXPECT_EQ(access->query_access(kCodeBase, dst.size(), execute), Outcome::Faulted);
  EXPECT_EQ(access->read(kCodeBase, dst, execute), Outcome::Faulted);
  EXPECT_EQ(dst.front(), std::byte{});

  ASSERT_TRUE(vm.invalidate(handle));
  EXPECT_FALSE(access->try_fetch_granted(grant, kCodeBase, std::span(dst).first(1)));
  const auto fresh = vm.snapshot_pinned(handle);
  ASSERT_TRUE(fresh);
  EXPECT_FALSE(fresh->try_fetch_granted(grant, kCodeBase, std::span(dst).first(1)));
  EXPECT_EQ(access->query_access(kCodeBase, 1, execute), Outcome::Revoked);
  EXPECT_EQ(access->read(kCodeBase, std::span(dst).first(1), execute), Outcome::Revoked);
}

TEST(InstructionCacheTest, GrantedWindowsStraddleContiguousAndWrappedSlots) {
  constexpr uint32_t kVmid = 7;
  constexpr uint32_t kBytes = InstructionCache::kCacheBytes * 2;
  std::array<uint8_t, kBytes> code;
  for (uint32_t i = 0; i < kBytes; ++i) {
    code[i] = static_cast<uint8_t>(i ^ (i / InstructionCache::kCacheBytes));
  }
  rocjitsu::KfdProcess process(kVmid);
  GpuMemory memory("memory");
  GpuVm vm;
  amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
  const auto handle = register_granted_code(kVmid, process, adapter, code,
                                            std::make_shared<std::atomic<uint64_t>>(1));
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  ASSERT_TRUE(access->local_grant_view(kCodeBase, kBytes));
  InstructionCache cache;
  // Revisit both sides of a gap as hits. The remembered range must exclude
  // the middle line until the first fetch fills it.
  for (uint32_t line : {0u, 2u, 0u, 2u, 1u}) {
    const uint32_t offset = line * InstructionCache::kLineSize;
    const auto got = fetch_at(cache, *access, kCodeBase + offset);
    EXPECT_TRUE(std::ranges::equal(got, std::span(code).subspan(offset, got.size())));
  }
  for (uint32_t boundary : {InstructionCache::kLineSize, InstructionCache::kCacheBytes}) {
    fetch_at(cache, *access, kCodeBase + boundary - InstructionCache::kLineSize);
    fetch_at(cache, *access, kCodeBase + boundary);
    for (uint32_t head = 4; head < InstructionCache::kFetchBytes; head += 4) {
      const uint32_t offset = boundary - head;
      const auto got = fetch_at(cache, *access, kCodeBase + offset);
      EXPECT_TRUE(std::ranges::equal(got, std::span(code).subspan(offset, got.size())));
    }
  }
}

TEST(InstructionCacheTest, WrappedGrantedWindowTracksAliasedSlotZero) {
  constexpr uint32_t kVmid = 7;
  constexpr uint32_t kBytes = InstructionCache::kCacheBytes;
  std::array<uint8_t, 2 * kBytes> code{};
  rocjitsu::KfdProcess process(kVmid);
  GpuMemory memory("memory");
  GpuVm vm;
  amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
  const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
  const auto handle = register_granted_code(kVmid, process, adapter, code, generation);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  InstructionCache cache;
  const auto check = [&] {
    for (uint32_t head : {4, 8, 12}) {
      const auto offset = kBytes - head;
      const auto got = fetch_at(cache, *access, kCodeBase + offset);
      EXPECT_TRUE(std::ranges::equal(got, std::span(code).subspan(offset, got.size())));
    }
  };

  code[kBytes] = 1;
  // A sequential sweep must stop joining lines when it displaces slot zero.
  for (uint32_t offset = 0; offset < kBytes; offset += InstructionCache::kFetchBytes) {
    fetch_at(cache, *access, kCodeBase + offset);
  }
  check();
  code[0] = 2;
  code[kBytes] = 3;
  EXPECT_EQ(fetch_at(cache, *access, kCodeBase)[0], 2);
  check();
  code[kBytes] = 4;
  fetch_at(cache, memory, kCodeBase);
  check();
  code[kBytes] = 5;
  generation->fetch_add(1);
  check();

  std::array<uint8_t, InstructionCache::kFetchBytes> dst{};
  EXPECT_EQ(cache.fetch(*access, UINT64_MAX - 3, dst.data()), amdgpu::VmAccessOutcome::Malformed);
  ASSERT_TRUE(vm.invalidate(handle));
  // The warm grant cannot authorize a miss in another slot after retirement.
  EXPECT_EQ(cache.fetch(*access, kCodeBase + kBytes + InstructionCache::kLineSize, dst.data()),
            amdgpu::VmAccessOutcome::Revoked);
}

TEST(InstructionCacheTest, GrantedFillPreservesResidentSiblingsOnPartialReplacement) {
  constexpr uint32_t kVmid = 7;
  constexpr uint64_t kSecond = kCodeBase + InstructionCache::kLineSize;
  constexpr uint32_t kBytes = amdgpu::GpuVmAccess::kMaxContiguousBytes;
  alignas(kBytes) std::array<uint8_t, kBytes> code{};
  rocjitsu::KfdProcess process(kVmid);
  GpuMemory memory("memory");
  GpuVm vm;
  amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
  const auto handle = register_granted_code(kVmid, process, adapter, code,
                                            std::make_shared<std::atomic<uint64_t>>(1));
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  InstructionCache cache;
  EXPECT_EQ(fetch_at(cache, *access, kSecond).front(), 0);
  // A resident hit borrows the execute grant for later misses.
  EXPECT_EQ(fetch_at(cache, *access, kSecond).front(), 0);
  fetch_at(cache, memory, kCodeBase);
  constexpr uint64_t kThird = kSecond + InstructionCache::kLineSize;
  uint32_t word = 0;
  EXPECT_FALSE(cache.peek_word(*access, kThird, word));
  code.fill(0x37);
  EXPECT_EQ(fetch_at(cache, *access).front(), 0x37);
  // The block fill installs a cold sibling without replacing the resident one.
  ASSERT_TRUE(cache.peek_word(*access, kThird, word));
  EXPECT_EQ(word, 0x37373737u);
  EXPECT_EQ(fetch_at(cache, *access, kSecond).front(), 0);
  cache.invalidate_all();
  EXPECT_EQ(fetch_at(cache, *access, kSecond).front(), 0x37);
}

TEST(InstructionCacheTest, PartialLocalGrantStillCachesOnlyCompleteLines) {
  constexpr uint32_t kVmid = 7;
  constexpr uint64_t kSecond = kCodeBase + InstructionCache::kLineSize;
  constexpr uint64_t kTail = kSecond + InstructionCache::kLineSize;
  std::array<uint8_t, 2 * InstructionCache::kLineSize + InstructionCache::kFetchBytes> code{};
  rocjitsu::KfdProcess process(kVmid);
  GpuMemory memory("memory");
  GpuVm vm;
  amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
  const auto handle = register_granted_code(kVmid, process, adapter, code,
                                            std::make_shared<std::atomic<uint64_t>>(1));
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  InstructionCache cache;
  EXPECT_EQ(fetch_at(cache, *access).front(), 0);
  EXPECT_EQ(fetch_at(cache, *access).front(), 0);
  EXPECT_EQ(fetch_at(cache, *access, kSecond).front(), 0);
  EXPECT_EQ(fetch_at(cache, *access, kTail).front(), 0);
  code.fill(0x43);
  EXPECT_EQ(fetch_at(cache, *access).front(), 0);
  EXPECT_EQ(fetch_at(cache, *access, kSecond).front(), 0);
  EXPECT_EQ(fetch_at(cache, *access, kTail).front(), 0x43);
}

TEST(InstructionCacheTest, GrantedRangeTracksLineReplacementMaintenanceAndRevocation) {
  constexpr uint32_t kVmid = 7;
  std::array<uint8_t, InstructionCache::kCacheBytes * 2> code{};
  rocjitsu::KfdProcess process(kVmid);
  GpuMemory memory("memory");
  GpuVm vm;
  amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
  const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
  const auto handle = register_granted_code(kVmid, process, adapter, code, generation);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  ASSERT_TRUE(access->local_grant_view(kCodeBase, code.size()));
  InstructionCache cache;
  std::array<uint32_t, InstructionCache::kFetchBytes / sizeof(uint32_t)> words{};
  const auto match = [&] { return cache.matches_granted_window(*access, kCodeBase, words.data()); };
  const auto warm = [&](uint8_t expected) {
    for (unsigned i = 0; i < 3; ++i) {
      EXPECT_EQ(fetch_at(cache, *access)[0], expected);
      fetch_at(cache, *access, kCodeBase + InstructionCache::kLineSize - sizeof(uint32_t));
    }
    std::memcpy(words.data(), &expected, sizeof(expected));
    EXPECT_TRUE(match());
  };
  warm(0);
  words.back() = 1;
  EXPECT_FALSE(match());
  words.back() = 0;
  code[0] = 1;
  warm(0);
  // A colliding virtual line, then a legacy fill, replace the same slot.
  fetch_at(cache, *access, kCodeBase + InstructionCache::kCacheBytes);
  EXPECT_FALSE(match());
  warm(1);
  code[0] = 2;
  fetch_at(cache, memory, kCodeBase);
  EXPECT_FALSE(match());
  warm(2);
  code[0] = 3;
  cache.invalidate_for_completion(access->cache_namespace());
  EXPECT_FALSE(match());
  warm(3);
  code[0] = 4;
  generation->fetch_add(1);
  EXPECT_FALSE(match());
  warm(4);
  code[0] = 5;
  {
    auto maintenance = cache.coherence_domain()->acquire_cache_maintenance(
        amdgpu::DeviceCacheOperation::WritebackInvalidate);
    ASSERT_TRUE(maintenance.succeeded());
  }
  EXPECT_FALSE(match());
  warm(5);
  ASSERT_TRUE(vm.invalidate(handle));
  EXPECT_FALSE(match());
  std::array<uint8_t, InstructionCache::kFetchBytes> dst{};
  EXPECT_EQ(cache.fetch(*access, kCodeBase, dst.data()), amdgpu::VmAccessOutcome::Revoked);
  EXPECT_EQ(dst.front(), 0);
}

TEST(InstructionCacheTest, TranslatedStraddleRejectsRevocationWithACachedFirstLine) {
  GpuVm gpu_vm;
  InstructionCache cache;
  auto address_space = std::make_shared<ExecutableAddressSpace>(0x11);
  const auto handle = gpu_vm.register_translated(7, address_space, address_space);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  fetch_at(cache, *access);
  ASSERT_TRUE(gpu_vm.invalidate(handle));
  std::array<uint8_t, InstructionCache::kFetchBytes> destination;
  std::ranges::fill(destination, uint8_t{0xcc});
  EXPECT_EQ(cache.fetch(*access, kCodeBase + InstructionCache::kLineSize - sizeof(uint32_t),
                        destination.data()),
            amdgpu::VmAccessOutcome::Revoked);
  EXPECT_TRUE(std::ranges::all_of(destination, [](uint8_t byte) { return byte == 0xcc; }));
}

TEST(InstructionCacheTest, FetchBypassesAnIncompleteCacheLine) {
  GpuVm gpu_vm;
  InstructionCache icache;
  auto address_space =
      std::make_shared<ExecutableAddressSpace>(0x11, InstructionCache::kFetchBytes);
  const amdgpu::AddressSpaceHandle handle =
      gpu_vm.register_translated(7, address_space, address_space);
  ASSERT_TRUE(handle);
  const std::optional<amdgpu::GpuVmAccess> access = gpu_vm.snapshot(handle);
  ASSERT_TRUE(access);

  const auto first = fetch_at(icache, *access);
  EXPECT_TRUE(std::ranges::all_of(first, [](uint8_t byte) { return byte == 0x11; }));

  address_space->fill(0x22);
  const auto second = fetch_at(icache, *access);
  EXPECT_TRUE(std::ranges::all_of(second, [](uint8_t byte) { return byte == 0x22; }))
      << "a partial executable extent must not leave a cached full line";

  std::array<uint8_t, InstructionCache::kFetchBytes> invalid{};
  std::ranges::fill(invalid, uint8_t{0xcc});
  EXPECT_EQ(icache.fetch(*access, kCodeBase + sizeof(uint32_t), invalid.data()),
            amdgpu::VmAccessOutcome::Faulted);
  EXPECT_TRUE(std::ranges::all_of(invalid, [](uint8_t byte) { return byte == 0xcc; }));
}

// A working set larger than the cache must still read correctly once lines
// start evicting each other.
TEST(InstructionCacheTest, FetchIsCorrectWhenTheWorkingSetExceedsTheCache) {
  GpuMemory memory("memory");
  InstructionCache icache;
  const size_t span = InstructionCache::kCacheBytes * 2;
  const std::vector<uint8_t> expected = fill_code(memory, span, 0x7e);

  for (int pass = 0; pass < 2; ++pass) {
    for (uint32_t off = 0; off + InstructionCache::kFetchBytes <= span;
         off += InstructionCache::kLineSize) {
      const auto got = fetch_at(icache, memory, kCodeBase + off);
      EXPECT_TRUE(std::ranges::equal(got, std::span(expected).subspan(off, got.size())))
          << "pass " << pass << " offset " << off;
    }
  }
}

// ---------------------------------------------------------------------------
// CU-level coherence: the points at which something actually invalidates the
// I$ during a run, exercised through the CU rather than by calling
// invalidate_all() directly.
// ---------------------------------------------------------------------------

// CDNA4 encodings. s_mov_b32 is SOP1 with sdst in [22:16], op in [15:8] and
// ssrc0 in [7:0]; inline constant N is encoded as 128 + N.
constexpr uint32_t kSNop = 0xBF800000u;
constexpr uint32_t kSEndpgm = 0xBF810000u;
constexpr uint32_t kSIcacheInv = 0xBF930000u;
constexpr uint32_t s_mov_b32_s0_imm(uint32_t imm) { return 0xBE800000u | (128u + imm); }

/// @brief One CDNA4 CU running a wave from a program at @ref kCodeBase.
///
/// @details Instructions are written straight into GPU memory and the wave is
/// advanced one at a time, so a test can rewrite code between two issues the
/// way self-modifying code or a debugger would.
class CuFixture {
public:
  explicit CuFixture(const std::string &name, uint32_t wf_slots = 1, bool async_mma = false,
                     rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4,
                     rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID,
                     uint32_t vgprs = 256)
      : memory_(name + "_memory"), l2_(name + "_l2") {
    config_.arch = arch;
    config_.target = target;
    config_.num_wf_slots = wf_slots;
    config_.sgprs_per_wf = 106;
    config_.vgprs_per_wf = vgprs;
    config_.lds_size_kb = 64;
    if (async_mma) {
      config_.async_resources = std::make_shared<amdgpu::matrix_coexecution::ExecutionResources>(1);
    }
    l2_.set_backing_memory(&memory_);
    rocjitsu::test::initialize_compute_unit(cu_, name, config_, &memory_, &l2_);
    if (!cu_) {
      return;
    }
  }

  void write_program(std::span<const uint32_t> words, uint64_t base = kCodeBase) {
    for (size_t i = 0; i < words.size(); ++i) {
      memory_.write32(base + i * sizeof(uint32_t), words[i]);
    }
  }

  amdgpu::Wavefront *launch(uint32_t dispatch_id, uint32_t wg_id, uint64_t pc = kCodeBase) {
    cu_->begin_workgroup(dispatch_id, wg_id, 1);
    return cu_->dispatch_wf(wg_id, pc, config_.sgprs_per_wf, config_.vgprs_per_wf);
  }

  /// @brief Bytes the CU's I$ currently returns for @p pc, without refilling.
  std::array<uint8_t, InstructionCache::kFetchBytes> peek(uint64_t pc = kCodeBase) {
    std::array<uint8_t, InstructionCache::kFetchBytes> got{};
    cu_->instruction_cache().fetch(memory_, pc, got.data());
    return got;
  }

  uint32_t read_s0(const amdgpu::Wavefront &wf) const {
    return cu_->read_sgpr(wf.sgpr_alloc().base);
  }

  amdgpu::ComputeUnitCore *cu() { return cu_.get(); }
  GpuMemory &memory() { return memory_; }

private:
  GpuMemory memory_;
  amdgpu::L2Cache l2_;
  amdgpu::ComputeUnitCore::Config config_{};
  std::unique_ptr<amdgpu::ComputeUnitCore> cu_;
};

class CountingDecoder : public rocjitsu::Decoder {
public:
  explicit CountingDecoder(rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4)
      : decoder_(rocjitsu::Decoder::create(arch)) {}

  rocjitsu::DecodeResult decode(const rj_code_binary_inst_t *words,
                                const rocjitsu::DecodeErrorEmitter &emit_error) override {
    ++calls;
    return decoder_->decode(words, emit_error);
  }
  size_t max_instruction_words() const override { return decoder_->max_instruction_words(); }

  unsigned calls = 0;

private:
  std::unique_ptr<rocjitsu::Decoder> decoder_;
};

TEST(InstructionCacheCuTest, LaterWaveOverflowEnablesObservationOfNextWave) {
  namespace rdna3 = rocjitsu::rdna3;
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("next_wave_observer") {}
    bool observes_before_execute_instruction() const override { return true; }
    void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &,
                                          amdgpu::Wavefront &wave) override {
      EXPECT_EQ(pc, kCodeBase);
      EXPECT_EQ(wave.pc, pc);
      last = &wave;
      ++calls;
    }
    amdgpu::Wavefront *last = nullptr;
    unsigned calls = 0;
  };
  constexpr uint32_t vmid = 7;
  constexpr uint32_t overflow = 1u << 3;
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  const auto multiply =
      rdna3::build_vop2(rdna3::kVMulF32Vop2, {.src0 = 256, .vsrc1 = 0, .vdst = 1})[0];
  const std::array<uint32_t, 4> window{multiply};
  std::memcpy(code.data(), window.data(), sizeof(window));
  rocjitsu::KfdProcess process(vmid);
  GpuVm vm;
  CuFixture fixture("adjacent_overflow", 4, false, rocjitsu::IsaFamily::Rdna4);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  cu->restore_arithmetic_policy({amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
  amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
  const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
  const auto handle = register_granted_code(vmid, process, adapter, code, generation);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
  cu->set_gpu_vm(&vm);
  std::array<amdgpu::Wavefront *, 4> waves{};
  for (unsigned i = 0; i < waves.size(); ++i) {
    auto *wf = fixture.launch(1, i);
    ASSERT_NE(wf, nullptr);
    waves[i] = wf;
    wf->set_dispatch_id(1);
    wf->set_process_id(vmid);
    wf->set_address_space(handle);
    wf->set_vm_access(snapshot);
    wf->set_exec(1);
    wf->set_gfx12_trap_ctrl_raw(overflow);
    cu->write_vgpr(wf->vgpr_alloc().base, 0, i == 2 ? 0x7f7fffffu : 0x40000000u);
  }
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));
  cu->set_trap_handler_resolver([&](const amdgpu::Wavefront &wf) {
    EXPECT_EQ(&wf, waves[2]);
    EXPECT_EQ(wf.pc, kCodeBase + 4);
    cu->set_plugin_group(plugins);
    return std::nullopt;
  });

  auto &cache = cu->instruction_cache();
  fetch_at(cache, *access);
  fetch_at(cache, *access);
  ASSERT_TRUE(cache.matches_granted_window(*access, kCodeBase, window.data()));
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(observed->calls, 1u);
  EXPECT_EQ(observed->last, waves[3]);
  for (unsigned i = 0; i < waves.size(); ++i) {
    EXPECT_EQ(waves[i]->pc, kCodeBase + 4);
    EXPECT_EQ(waves[i]->trace_inst_count_, 1u);
    EXPECT_EQ(waves[i]->trapsts() & overflow, i == 2 ? overflow : 0u);
    EXPECT_EQ(cu->read_vgpr(waves[i]->vgpr_alloc().base + 1, 0),
              i == 2 ? 0x7f800000u : 0x40800000u);
  }
}

TEST(InstructionCacheCuTest, GrantedWavesResolveLiveDelegatesAndHintObservers) {
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("granted_delegates") {}
    bool observes_after_execute_instruction() const override { return true; }
    void onAmdgpuAfterExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &inst,
                                         amdgpu::Wavefront &wave) override {
      EXPECT_EQ(wave.pc, pc);
      seen.push_back(wave.wf_id());
      if (pc == kCodeBase) {
        source = const_cast<rocjitsu::Operand *>(inst.src_operand(0));
      }
      if (detach) {
        detach->set_plugin_group(nullptr);
      }
    }
    rocjitsu::Operand *source = nullptr;
    amdgpu::ComputeUnitCore *detach = nullptr;
    std::vector<uint32_t> seen;
  };
  class Source final : public rocjitsu::Operand {
  public:
    Source(amdgpu::ComputeUnitCore &cu, std::shared_ptr<rocjitsu::ExecutionPluginGroup> group)
        : Operand(32, 0), cu_(cu), group_(std::move(group)) {}
    bool execution_backend_available() const override { return true; }
    uint32_t read_scalar(const amdgpu::Wavefront &wave) const override {
      if (wave.wf_id() == 1) {
        cu_.set_plugin_group(group_);
      }
      return 41 + wave.wf_id();
    }

  private:
    amdgpu::ComputeUnitCore &cu_;
    std::shared_ptr<rocjitsu::ExecutionPluginGroup> group_;
  };
  namespace cdna5 = rocjitsu::cdna5;
  constexpr uint32_t vmid = 7;
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  const std::array<uint32_t, 4> words{
      cdna5::build_sop2(cdna5::kSAddCoI32Sop2, {.ssrc0 = 0, .ssrc1 = 129, .sdst = 0})[0],
      cdna5::build_sopp(cdna5::kSDelayAluSopp)[0], cdna5::build_sopp(cdna5::kSWaitAluSopp)[0]};
  std::memcpy(code.data(), words.data(), sizeof(words));
  rocjitsu::KfdProcess process(vmid);
  GpuVm vm;
  CuFixture fixture("granted_delegates", 2, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
  const auto handle = register_granted_code(vmid, process, adapter, code,
                                            std::make_shared<std::atomic<uint64_t>>(1));
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
  const std::array waves{fixture.launch(1, 0), fixture.launch(1, 1)};
  for (auto *wave : waves) {
    ASSERT_NE(wave, nullptr);
    wave->set_process_id(vmid);
    wave->set_address_space(handle);
    wave->set_vm_access(snapshot);
  }
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));
  const auto issue = [&](uint64_t pc) {
    observed->seen.clear();
    for (auto *wave : waves) {
      wave->pc = pc;
    }
    ASSERT_TRUE(cu->step());
    for (auto *wave : waves) {
      EXPECT_EQ(wave->pc, pc + 4);
    }
  };

  // Warm the granted decode and bind its first source. Only the second
  // wave's read installs an observer for that same instruction.
  cu->set_plugin_group(plugins);
  issue(kCodeBase);
  ASSERT_NE(observed->source, nullptr);
  ASSERT_TRUE(cu->instruction_cache().matches_granted_window(*access, kCodeBase, words.data()));
  cu->set_plugin_group(nullptr);
  {
    Source source(*cu, plugins);
    rocjitsu::ScopedOperandDelegate binding(*observed->source, &source);
    issue(kCodeBase);
  }
  EXPECT_EQ(observed->seen, std::vector<uint32_t>{1});
  EXPECT_EQ(fixture.read_s0(*waves[0]), 42u);
  EXPECT_EQ(fixture.read_s0(*waves[1]), 43u);

  // Removing an observer on the first wave must restore the ordinary
  // unobserved hint policy for the second, including pending requests.
  for (auto pc : {kCodeBase + 4, kCodeBase + 8}) {
    cu->set_plugin_group(nullptr);
    waves[1]->request_plugin_after_execute();
    issue(pc);
    const bool pending = waves[1]->take_plugin_after_execute();

    cu->set_plugin_group(plugins);
    observed->detach = nullptr;
    issue(pc);
    ASSERT_EQ(observed->seen, (std::vector<uint32_t>{0, 1}));
    observed->detach = cu;
    waves[1]->request_plugin_after_execute();
    issue(pc);
    EXPECT_EQ(observed->seen, std::vector<uint32_t>{0});
    EXPECT_EQ(waves[1]->take_plugin_after_execute(), pending);
  }
}

TEST(InstructionCacheCuTest, AdjacentGrantedWavesKeepIndependentRegistersAndWaitState) {
  namespace cdna5 = rocjitsu::cdna5;
  constexpr uint32_t vmid = 7;
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  const std::array<uint32_t, 4> words{
      cdna5::build_sop2(cdna5::kSAddCoU32Sop2, {.ssrc0 = 0, .ssrc1 = 255, .sdst = 0})[0], 11u,
      cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {.simm16 = 1})[0],
      cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = 1})[0]};
  std::memcpy(code.data(), words.data(), sizeof(words));
  alignas(GpuMemory::PAGE_SIZE) auto other_code = code;
  const uint32_t literal = 17;
  std::memcpy(other_code.data() + sizeof(uint32_t), &literal, sizeof(literal));
  rocjitsu::KfdProcess other(vmid + 1);
  rocjitsu::KfdProcess process(vmid);
  GpuVm vm;
  CuFixture fixture("adjacent_issue", 4, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
  const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
  const auto handle = register_granted_code(vmid, process, adapter, code, generation);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
  cu->set_gpu_vm(&vm);
  std::array<amdgpu::Wavefront *, 4> waves{};
  for (unsigned i = 0; i < waves.size(); ++i) {
    auto *wave = fixture.launch(1, i);
    ASSERT_NE(wave, nullptr);
    waves[i] = wave;
    wave->set_dispatch_id(1);
    wave->set_process_id(vmid);
    wave->set_address_space(handle);
    wave->set_vm_access(snapshot);
    cu->write_sgpr(wave->sgpr_alloc().base, i == 1 ? UINT32_MAX : i);
  }

  auto &cache = cu->instruction_cache();
  fetch_at(cache, *access);
  fetch_at(cache, *access);
  ASSERT_TRUE(cache.matches_granted_window(*access, kCodeBase, words.data()));

  // Only the third wave has a pending write to SCC.
  auto &pending = waves[2]->ensure_memory_wait_scoreboard();
  constexpr auto km = amdgpu::WaitCounterKind::Km;
  pending.add(
      {pending.issue(km, true), kCodeBase - 8, ~0ull, {rocjitsu::RegClass::SCC, 0, 1}, km, 0xf});
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  for (unsigned i = 0; i < waves.size(); ++i) {
    ASSERT_EQ(waves[i]->pc, kCodeBase + 8);
    EXPECT_EQ(waves[i]->trace_inst_count_, 1u);
    EXPECT_EQ(fixture.read_s0(*waves[i]), i == 1 ? 10u : i + 11u);
    EXPECT_EQ(waves[i]->read_scc(), i == 1);
  }
  pending.clear();
  // The second wave is suspended on the repeated primary hit.
  for (auto *wave : waves) {
    wave->pc = kCodeBase;
  }
  waves[1]->set_runtime_suspended(true);
  ASSERT_TRUE(cu->step());
  for (unsigned i = 0; i < waves.size(); ++i) {
    EXPECT_EQ(waves[i]->pc, i == 1 ? kCodeBase : kCodeBase + 8);
    EXPECT_EQ(fixture.read_s0(*waves[i]), i == 1 ? 10u : i + 22u);
  }
  waves[1]->set_runtime_suspended(false);

  // Relative branches share the decode, but each one must drain its own
  // replay sources before reading the issuing wave's condition.
  for (unsigned i = 0; i < waves.size(); ++i) {
    waves[i]->pc = kCodeBase + 8;
    waves[i]->write_scc(i == 2);
  }
  constexpr auto x = amdgpu::WaitCounterKind::X;
  pending.add({pending.issue(x, true), kCodeBase, ~0ull, {rocjitsu::RegClass::SCC, 0, 1}, x, 0xf});
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(pending.outstanding(x), 0u);
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 1u);
  for (unsigned i = 0; i < waves.size(); ++i) {
    EXPECT_EQ(waves[i]->pc, kCodeBase + (i == 2 ? 16 : 12));
  }

  // The same wait retires one logical event and parks only the third
  // wave. The last slot must still issue in the same step.
  waves[2]->pc = kCodeBase + 12;
  constexpr auto ds = amdgpu::WaitCounterKind::Ds;
  pending.issue(ds);
  pending.issue(ds);
  waves[2]->wait_counters().dscnt = 2;
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(pending.outstanding(ds), 1u);
  for (unsigned i = 0; i < waves.size(); ++i) {
    EXPECT_EQ(waves[i]->pc, kCodeBase + 16);
    EXPECT_EQ(waves[i]->state(), i == 2 ? amdgpu::WfState::WAITCNT : amdgpu::WfState::RUNNING);
  }
  waves[2]->wait_counters().dscnt = 0;
  pending.clear();

  // The same PC can name different code in the next slot.
  const auto other_handle = register_granted_code(vmid + 1, other, adapter, other_code, generation);
  const auto other_access = vm.snapshot_pinned(other_handle);
  ASSERT_TRUE(other_access);
  auto &second = *waves[1];
  second.set_process_id(vmid + 1);
  second.set_address_space(other_handle);
  second.set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*other_access));
  for (auto *wave : waves) {
    wave->pc = kCodeBase;
    cu->write_sgpr(wave->sgpr_alloc().base, 0);
  }
  ASSERT_TRUE(cu->step());
  for (auto *wave : waves) {
    EXPECT_EQ(wave->pc, kCodeBase + 8);
    EXPECT_EQ(fixture.read_s0(*wave), wave == &second ? literal : 11u);
  }
}

TEST(InstructionCacheCuTest, AdjacentCdna4WavesCheckVskipIndependently) {
  namespace cdna4 = rocjitsu::cdna4;
  constexpr uint32_t vmid = 7;
  const std::array words{cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 129, .vdst = 0})[0],
                         cdna4::build_sopp(cdna4::kSCbranchVccnzSopp, {.simm16 = 1})[0]};
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  std::memcpy(code.data(), words.data(), sizeof(words));
  rocjitsu::KfdProcess process(vmid);
  GpuVm vm;
  CuFixture fixture("adjacent_vskip", 3, false, rocjitsu::IsaFamily::Cdna4);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
  const auto handle = register_granted_code(vmid, process, adapter, code,
                                            std::make_shared<std::atomic<uint64_t>>(1));
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
  cu->set_gpu_vm(&vm);
  std::array<amdgpu::Wavefront *, 3> waves{};
  for (unsigned i = 0; i < waves.size(); ++i) {
    auto *wave = fixture.launch(1, i);
    ASSERT_NE(wave, nullptr);
    waves[i] = wave;
    wave->set_process_id(vmid);
    wave->set_address_space(handle);
    wave->set_vm_access(snapshot);
    wave->set_exec(UINT64_MAX);
  }
  // Revisit the same code with the first, middle and last wave skipped in turn.
  // The skipped wave still executes the scalar branch, which shares an encoding
  // with an ALU hint on newer targets.
  for (auto *skipped : waves) {
    for (auto *wave : waves) {
      wave->pc = kCodeBase;
      constexpr auto bit = amdgpu::Wavefront::VSKIP_BIT;
      wave->set_mode_raw((wave->mode_raw() & ~bit) | (wave == skipped ? bit : 0));
      wave->set_vcc(wave == skipped ? 1 : 0);
      cu->write_vgpr(wave->vgpr_alloc().base, 0, 7);
    }
    ASSERT_TRUE(cu->step());
    for (auto *wave : waves) {
      EXPECT_EQ(wave->pc, kCodeBase + 4);
      EXPECT_EQ(cu->read_vgpr_storage(wave->vgpr_alloc().base, 0), wave == skipped ? 7u : 1u);
    }
    ASSERT_TRUE(cu->step());
    for (auto *wave : waves) {
      EXPECT_EQ(wave->pc, kCodeBase + (wave == skipped ? 12 : 8));
    }
  }
}

TEST(DecodedInstructionCacheCuTest, AluHintsIssueIndividuallyAndPreserveMemoryDependencies) {
  using rocjitsu::IsaFamily;
  for (auto arch : {IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    CuFixture fixture("alu_hint_issue", 1, false, arch);
    ASSERT_NE(fixture.cu(), nullptr);
    // S_DELAY_ALU and S_WAIT_ALU (S_WAITCNT_DEPCTR on GFX11).
    constexpr std::array<uint32_t, 4> hints{0xbf870000u, 0xbf87ffffu, 0xbf880000u, 0xbf88ffffu};
    fixture.write_program(hints);
    auto *wave = fixture.launch(1, 0);
    ASSERT_NE(wave, nullptr);
    auto &scoreboard = wave->ensure_memory_wait_scoreboard();
    scoreboard.issue(amdgpu::WaitCounterKind::Load);
    auto effect = std::make_shared<std::atomic_bool>(false);
    wave->set_execution_effect_guard(effect);
    for (size_t index = 0; index < hints.size(); ++index) {
      wave->arm_setreg_vgpr_msb_hazard();
      wave->raise_alu_causes(1);
      fixture.cu()->step();
      ASSERT_EQ(wave->pc, kCodeBase + sizeof(uint32_t) * (index + 1));
      EXPECT_EQ(wave->trace_inst_count_, index + 1);
      EXPECT_FALSE(wave->setreg_vgpr_msb_hazard());
      EXPECT_EQ(wave->pending_alu_causes(), 0u);
      EXPECT_EQ(scoreboard.outstanding(amdgpu::WaitCounterKind::Load), 1u);
      EXPECT_TRUE(effect->load());
    }
  }
}

TEST(DecodedInstructionCacheCuTest, AluHintEncodingsKeepTheirBranchSemanticsOnOlderTargets) {
  using rocjitsu::IsaFamily;
  for (auto arch : {IsaFamily::Rdna1, IsaFamily::Rdna2, IsaFamily::Cdna1, IsaFamily::Cdna2,
                    IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    CuFixture fixture("alu_hint_branches", 1, false, arch);
    ASSERT_NE(fixture.cu(), nullptr);
    // S_CBRANCH_VCCNZ and S_CBRANCH_EXECZ each skip the following word.
    fixture.write_program(std::array<uint32_t, 4>{0xbf870001u, 0, 0xbf880001u, 0});
    auto *wave = fixture.launch(1, 0);
    ASSERT_NE(wave, nullptr);
    wave->set_vcc(1);
    wave->set_exec(0);
    fixture.cu()->step();
    ASSERT_EQ(wave->pc, kCodeBase + 8);
    fixture.cu()->step();
    EXPECT_EQ(wave->pc, kCodeBase + 16);
  }
}

TEST(DecodedInstructionCacheCuTest, AluHintsReachObserversAndReplacementDecoders) {
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    explicit Observer(bool before) : ExecutionPlugin("alu_hint_observer"), before_(before) {}
    bool observes_before_execute_instruction() const override { return before_; }
    bool observes_after_execute_instruction() const override { return !before_; }
    void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &inst,
                                          amdgpu::Wavefront &) override {
      EXPECT_TRUE(before_);
      seen.push_back(inst.amdgpu_operation());
    }
    void onAmdgpuAfterExecuteInstruction(uint64_t, const rocjitsu::Instruction &inst,
                                         amdgpu::Wavefront &) override {
      EXPECT_FALSE(before_);
      seen.push_back(inst.amdgpu_operation());
    }
    std::vector<amdgpu::Operation> seen;

  private:
    bool before_;
  };
  constexpr auto arch = rocjitsu::IsaFamily::Rdna4;
  constexpr std::array<uint32_t, 2> hints{0xbf870001u, 0xbf88fffeu};
  for (bool before : {true, false}) {
    SCOPED_TRACE(before ? "before only" : "after only");
    CuFixture fixture("alu_hint_observer", 1, false, arch);
    ASSERT_NE(fixture.cu(), nullptr);
    auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
    auto observer = std::make_unique<Observer>(before);
    auto *observed = observer.get();
    ASSERT_TRUE(plugins->add(std::move(observer)));
    fixture.cu()->set_plugin_group(plugins);
    fixture.write_program(hints);
    ASSERT_NE(fixture.launch(1, 0), nullptr);
    fixture.cu()->step();
    fixture.cu()->step();
    EXPECT_EQ(observed->seen,
              (std::vector{amdgpu::Operation::S_DELAY_ALU, amdgpu::Operation::S_WAIT_ALU}));
  }

  CuFixture replaced("alu_hint_decoder", 1, false, arch);
  ASSERT_NE(replaced.cu(), nullptr);
  auto decoder = std::make_unique<CountingDecoder>(arch);
  auto *counter = decoder.get();
  replaced.cu()->replace_decoder_for_test(std::move(decoder));
  replaced.write_program(hints);
  ASSERT_NE(replaced.launch(1, 0), nullptr);
  replaced.cu()->step();
  replaced.cu()->step();
  EXPECT_EQ(counter->calls, 2u);
}

TEST(DecodedInstructionCacheCuTest, FetchesFifthGfx10NsaWordAcrossCacheLines) {
  class RecordingDecoder : public CountingDecoder {
  public:
    using CountingDecoder::CountingDecoder;
    rocjitsu::DecodeResult decode(const rj_code_binary_inst_t *words,
                                  const rocjitsu::DecodeErrorEmitter &error) override {
      fifth_word = words[4];
      return CountingDecoder::decode(words, error);
    }
    uint32_t fifth_word = 0;
  };
  for (const rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    CuFixture fixture("gfx10_nsa_fetch", 1, false, arch);
    auto decoder = std::make_unique<RecordingDecoder>(arch);
    RecordingDecoder *observer = decoder.get();
    fixture.cu()->replace_decoder_for_test(std::move(decoder));
    constexpr uint64_t pc = kCodeBase + InstructionCache::kLineSize - 16;
    // IMAGE_LOAD with a three-DWORD NSA extension. Its fifth DWORD is on
    // the next I$ line, outside the ordinary four-word fetch.
    constexpr std::array<uint32_t, 5> words{0xf0001106, 0, 0x04030201, 0x08070605, 0x0c0b0a09};
    fixture.write_program(words, pc);
    ASSERT_NE(fixture.launch(1, 0, pc), nullptr);
    fixture.cu()->step();
    EXPECT_EQ(observer->calls, 1u);
    EXPECT_EQ(observer->fifth_word, words.back());
  }
}

TEST(DecodedInstructionCacheCuTest, ConstructionAndDecoderReplacementPreserveForeignPool) {
  rocjitsu::Instruction::ScopedHeapAllocation restore_allocator;
  CountingDecoder foreign_decoder;
  foreign_decoder.enable_pool();
  const auto alloc_fn = rocjitsu::Instruction::alloc_fn_;
  const auto dealloc_fn = rocjitsu::Instruction::dealloc_fn_;
  const auto pool = rocjitsu::Instruction::alloc_pool_;
  ASSERT_NE(pool, nullptr);
  const auto expect_foreign_pool = [&] {
    EXPECT_EQ(rocjitsu::Instruction::alloc_fn_, alloc_fn);
    EXPECT_EQ(rocjitsu::Instruction::dealloc_fn_, dealloc_fn);
    EXPECT_EQ(rocjitsu::Instruction::alloc_pool_, pool);
  };
  {
    CuFixture fixture("decoded_foreign_pool");
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    expect_foreign_pool();
    fixture.cu()->replace_decoder_for_test(std::make_unique<CountingDecoder>());
    expect_foreign_pool();
    fixture.write_program(std::array<uint32_t, 2>{s_mov_b32_s0_imm(17), kSEndpgm});
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    fixture.cu()->step();
    EXPECT_EQ(fixture.read_s0(*wf), 17u);
    expect_foreign_pool();
    fixture.cu()->step();
    expect_foreign_pool();
  }
  expect_foreign_pool();
}

TEST(DecodedInstructionCacheCuTest, LoopDecodesOnceAndReadsCurrentRegisters) {
  CuFixture fixture("decoded_loop");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>();
  auto *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  // s_mov_b32 s0, s1; s_branch -2. The branch revisits both decoded objects.
  fixture.write_program(std::array<uint32_t, 2>{0xBE800001u, 0xBF82FFFEu});
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  for (uint32_t value = 1; value <= 10; ++value) {
    fixture.cu()->write_sgpr(wf->sgpr_alloc().base + 1, value * 19);
    fixture.cu()->step();
    EXPECT_EQ(fixture.read_s0(*wf), value * 19);
    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase);
  }
  EXPECT_EQ(counter->calls, 2u);
}

// Observers see the current issue only. In particular, a cached FLAT operation
// that previously routed to LDS must not report that old route before execution.
class MemoryReuseObserver final : public rocjitsu::ExecutionPlugin {
public:
  explicit MemoryReuseObserver(
      rocjitsu::plugins::InstructionFamily family = rocjitsu::plugins::InstructionFamily::Global)
      : ExecutionPlugin("memory_reuse"), family_(family) {}

  void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &inst,
                                        amdgpu::Wavefront &) override {
    if (!inst.is_memory_op() &&
        inst.amdgpu_memory_addressing() != amdgpu::MemoryAddressing::Tensor) {
      return;
    }
    ++before_count;
    EXPECT_EQ(inst.data(), nullptr);
    EXPECT_EQ(rocjitsu::plugins::classify_instruction(inst), family_);
  }

  void onAmdgpuAfterExecuteInstruction(uint64_t, const rocjitsu::Instruction &inst,
                                       amdgpu::Wavefront &) override {
    if (inst.is_memory_op() ||
        inst.amdgpu_memory_addressing() == amdgpu::MemoryAddressing::Tensor) {
      instructions.push_back(&inst);
      prepared_states.push_back(inst.data());
    }
  }

  bool observes_memory_routing() const override { return true; }

  void onAmdgpuMemoryAccessRouted(const amdgpu::MemoryAccessObservation &access) override {
    routes.push_back(access.route);
  }

  unsigned before_count = 0;
  std::vector<const rocjitsu::Instruction *> instructions;
  std::vector<const rocjitsu::DynamicInstState *> prepared_states;
  std::vector<amdgpu::MemoryRoute> routes;

private:
  rocjitsu::plugins::InstructionFamily family_;
};

class DecodeObserver final : public rocjitsu::ExecutionPlugin {
public:
  DecodeObserver() : ExecutionPlugin("decode_observer") {}
  bool observes_before_execute_instruction() const override { return true; }
  void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &inst,
                                        amdgpu::Wavefront &) override {
    seen.push_back(&inst);
  }
  std::vector<const rocjitsu::Instruction *> seen;
};

TEST(DecodedInstructionCacheCuTest, RetainedScalarLoadsKeepEachWavesAddressAndRetry) {
  using amdgpu::WaitCounterKind;
  using rocjitsu::IsaFamily;
  namespace cdna5 = rocjitsu::cdna5;
  namespace rdna3 = rocjitsu::rdna3;
  constexpr uint32_t vmid = 7;
  constexpr auto values = std::array<uint32_t, 12>{2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
  for (auto family : {IsaFamily::Cdna4, IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4,
                      IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(family));
    const bool split = family == IsaFamily::Rdna4 || family == IsaFamily::Cdna5;
    const auto counter = split ? WaitCounterKind::Km : WaitCounterKind::Ds;
    const auto load =
        family == IsaFamily::Cdna4
            ? rocjitsu::cdna4::build_smem(rocjitsu::cdna4::kSLoadDwordx2Smem,
                                          {.sdata = 4, .soffset_en = 1, .imm = 1, .soffset = 2})
        : split ? cdna5::build_smem(cdna5::kSLoadB64Smem, {.sdata = 4, .soffset = 2})
                : rdna3::build_smem(rdna3::kSLoadB64Smem, {.sdata = 4, .soffset = 2});
    alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
    std::memcpy(code.data(), load.data(), sizeof(load));
    std::memcpy(code.data() + 64, values.data(), sizeof(values));
    rocjitsu::KfdProcess process(vmid);
    GpuVm vm;
    CuFixture fixture("retained_scalar", 2, false, family);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
    const auto handle = register_granted_code(vmid, process, adapter, code,
                                              std::make_shared<std::atomic<uint64_t>>(1));
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
    cu->l2()->set_gpu_vm(&vm);
    cu->set_gpu_vm(&vm);
    const std::array waves{fixture.launch(1, 0), fixture.launch(1, 1)};
    for (auto *wave : waves) {
      ASSERT_NE(wave, nullptr);
      wave->set_dispatch_id(1);
      wave->set_process_id(vmid);
      wave->set_address_space(handle);
      wave->set_vm_access(snapshot);
      wave->set_exec_raw(0);
      wave->set_mode_raw(wave->mode_raw() | amdgpu::Wavefront::VSKIP_BIT);
      cu->write_sgpr(wave->sgpr_alloc().base, kCodeBase + 64);
      cu->write_sgpr(wave->sgpr_alloc().base + 1, 0);
    }
    // Warm the decode, introduce a pending offset only on the second wave,
    // then defer the first wave's load while the second wave completes.
    for (unsigned pass = 0; pass < 3; ++pass) {
      for (unsigned slot = 0; slot < waves.size(); ++slot) {
        auto &wf = *waves[slot];
        wf.pc = kCodeBase;
        cu->write_sgpr(wf.sgpr_alloc().base + 2, 16 * pass + 8 * slot);
      }
      if (pass == 1) {
        auto &pending = waves[1]->ensure_memory_wait_scoreboard();
        pending.add({pending.issue(counter, true),
                     kCodeBase - 8,
                     UINT64_MAX,
                     {rocjitsu::RegClass::SGPR, 2, 1},
                     counter,
                     0xf});
      } else if (pass == 2) {
        cu->set_memory_ingress_handler(
            [](uint32_t, const amdgpu::GpuVmAccess &,
               std::span<const amdgpu::MemoryIngressSpan> spans) -> amdgpu::MemoryIngressAdmission {
              if (!spans.empty() && spans.front().address == kCodeBase + 96) {
                return {.outcome = amdgpu::VmAccessOutcome::Unavailable, .permit = {}};
              }
              return {};
            });
      }
      ASSERT_TRUE(cu->step());
      if (pass == 2) {
        ASSERT_EQ(waves[0]->state(), amdgpu::WfState::VM_RETRY);
        EXPECT_EQ(cu->read_sgpr(waves[0]->sgpr_alloc().base + 4), values[4]);
        EXPECT_EQ(cu->read_sgpr(waves[1]->sgpr_alloc().base + 4), values[10]);
        cu->set_memory_ingress_handler({});
        waves[0]->set_runtime_suspended(true);
        cu->retry_paused_queue_memory(vmid, waves[0]->queue_id());
        waves[0]->set_runtime_suspended(false);
      }
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), pass ? 1u : 0u);
      for (unsigned slot = 0; slot < waves.size(); ++slot) {
        auto &wf = *waves[slot];
        EXPECT_EQ(wf.pc, kCodeBase + sizeof(load));
        EXPECT_EQ(wf.trace_inst_count_, pass + 1);
        EXPECT_TRUE(wf.wait_counters().empty());
        for (unsigned word = 0; word < 2; ++word) {
          EXPECT_EQ(cu->read_sgpr(wf.sgpr_alloc().base + 4 + word),
                    values[4 * pass + 2 * slot + word]);
        }
        auto &state = wf.ensure_memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(counter), pass == 1 && slot == 1 ? 3u : 2u);
        state.wait(counter, 0);
        EXPECT_TRUE(state.empty());
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedLdsLoadsRecheckAddressesMasksAndDependencies) {
  using amdgpu::WaitCounterKind;
  using rocjitsu::IsaFamily;
  namespace cdna5 = rocjitsu::cdna5;
  namespace rdna3 = rocjitsu::rdna3;
  constexpr uint32_t process_id = 7;
  constexpr auto single = cdna5::build_vds(cdna5::kDsLoadB128Vds, {.addr = 1, .vdst = 4});
  static_assert(single == rdna3::build_ds(rdna3::kDsLoadB128Ds, {.addr = 1, .vdst = 4}));
  // Read the same four dwords in two adjacent payloads.
  constexpr auto pair =
      cdna5::build_vds(cdna5::kDsLoad2addrB64Vds, {.offset1 = 1, .addr = 1, .vdst = 4});

  class Listener final : public amdgpu::ComputeUnitCore::RoutedMemoryListener {
  public:
    void memory_routed(const amdgpu::MemoryAccessObservation &access, const rocjitsu::Instruction &,
                       const amdgpu::Wavefront &wave) override {
      EXPECT_EQ(access.route, amdgpu::MemoryRoute::LOCAL);
      EXPECT_EQ(access.request_lane_mask, wave.exec());
      slots.push_back(wave.wf_id());
      if (group) {
        cu->set_plugin_group(std::move(group));
      }
    }
    amdgpu::ComputeUnitCore *cu = nullptr;
    std::shared_ptr<rocjitsu::ExecutionPluginGroup> group;
    std::vector<uint32_t> slots;
  };

  for (const auto &[family, words] :
       {std::pair{IsaFamily::Rdna3, single}, std::pair{IsaFamily::Rdna3_5, single},
        std::pair{IsaFamily::Rdna4, single}, std::pair{IsaFamily::Cdna5, single},
        std::pair{IsaFamily::Cdna5, pair}}) {
    SCOPED_TRACE(words[0]);
    SCOPED_TRACE(static_cast<unsigned>(family));
    alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
    std::memcpy(code.data(), words.data(), sizeof(words));
    rocjitsu::KfdProcess process(process_id);
    GpuVm vm;
    Listener listener;
    CuFixture fixture("retained_lds", 2, false, family);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
    const auto handle = register_granted_code(process_id, process, adapter, code,
                                              std::make_shared<std::atomic<uint64_t>>(1));
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
    cu->set_gpu_vm(&vm);
    const std::array waves{fixture.launch(1, 0), fixture.launch(1, 1)};
    for (auto *wave : waves) {
      ASSERT_NE(wave, nullptr);
      ASSERT_LT(wave->wf_id(), waves.size());
      wave->set_dispatch_id(1);
      wave->set_process_id(process_id);
      wave->set_address_space(handle);
      wave->set_vm_access(snapshot);
      wave->set_lds_base(wave->wf_id() * 256);
      wave->set_lds_size(256);
    }

    listener.cu = cu;
    listener.group = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
    auto observer = std::make_unique<DecodeObserver>();
    const auto *installed = observer.get();
    ASSERT_TRUE(listener.group->add(std::move(observer)));

    // Reuse the load with different sources, then mask both waves. On the
    // last pass a routing callback installs an observer for the next issue.
    constexpr unsigned masks[][2] = {{1, 2}, {2, 1}, {0, 0}, {3, 2}};
    for (unsigned pass = 0; pass < std::size(masks); ++pass) {
      SCOPED_TRACE(pass);
      if (pass == 3) {
        cu->set_routed_memory_listener(&listener);
      }
      for (auto *wave : waves) {
        wave->pc = kCodeBase;
        const unsigned slot = wave->wf_id();
        wave->set_exec(masks[pass][slot]);
        const auto base = wave->vgpr_alloc().base;
        for (unsigned lane = 0; lane < 2; ++lane) {
          const unsigned offset = 64 * pass + 16 * (lane + slot);
          cu->write_vgpr(base + 1, lane, offset);
          for (unsigned word = 0; word < 4; ++word) {
            const unsigned address = wave->lds_base() + offset + 4 * word;
            wave->lds().write32(address, address);
            cu->write_vgpr(base + 4 + word, lane, 0xdeadbeefu);
          }
        }
      }
      if (pass == 1) {
        auto &pending = waves[1]->ensure_memory_wait_scoreboard();
        constexpr auto load = WaitCounterKind::Load;
        pending.add(
            {pending.issue(load), kCodeBase - 8, 1, {rocjitsu::RegClass::VGPR, 1, 1}, load, 0xf});
      }
      ASSERT_TRUE(cu->step());
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), pass ? 1u : 0u);
      for (auto *wave : waves) {
        ASSERT_EQ(wave->pc, kCodeBase + sizeof(words));
        EXPECT_EQ(wave->trace_inst_count_, pass + 1);
        EXPECT_TRUE(wave->wait_counters().empty());
        auto &state = wave->ensure_memory_wait_scoreboard();
        // The masked issue advances an occupied FIFO and leaves an empty one empty.
        const unsigned count = pass == 2 ? (wave == waves[0] ? 2u : 0u) : 1u;
        EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), count);
        for (unsigned lane = 0; lane < 2; ++lane) {
          const unsigned offset = 64 * pass + 16 * (lane + wave->wf_id());
          for (unsigned word = 0; word < 4; ++word) {
            const unsigned expected =
                wave->exec() & (1u << lane) ? wave->lds_base() + offset + 4 * word : 0xdeadbeefu;
            EXPECT_EQ(cu->read_vgpr(wave->vgpr_alloc().base + 4 + word, lane), expected);
          }
        }
        if (pass != 1 || wave != waves[0]) {
          state.clear();
        }
      }
    }
    EXPECT_EQ(listener.slots, (std::vector<uint32_t>{0, 1}));
    EXPECT_EQ(installed->seen.size(), 1u);
  }
}

TEST(DecodedInstructionCacheCuTest, FullWaveLdsLoadsCaptureWrappedAddressesBeforeWriteback) {
  namespace cdna5 = rocjitsu::cdna5;
  constexpr uint32_t process_id = 7;
  struct Load {
    uint16_t opcode;
    uint8_t offset0, offset1;
    unsigned width;
    // Byte positions relative to the workgroup for lane zero (address -512).
    std::array<unsigned, 4> positions;
  };
  constexpr Load loads[] = {
      {cdna5::kDsLoadB32Vds, 5, 3, 1, {261}},
      {cdna5::kDsLoadB64Vds, 1, 2, 2, {1, 5}},
      {cdna5::kDsLoadB96Vds, 3, 2, 3, {3, 7, 11}},
      {cdna5::kDsLoadB128Vds, 1, 3, 4, {257, 261, 265, 269}},
      {cdna5::kDsLoad2addrB32Vds, 130, 255, 2, {8, 508}},
      {cdna5::kDsLoad2addrStride64B32Vds, 2, 3, 2, {0, 256}},
      {cdna5::kDsLoad2addrB64Vds, 65, 127, 4, {8, 12, 504, 508}},
      {cdna5::kDsLoad2addrStride64B64Vds, 1, 2, 4, {0, 4, 512, 516}},
  };
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  for (size_t i = 0; i < std::size(loads); ++i) {
    const auto &load = loads[i];
    const auto words = cdna5::build_vds(
        load.opcode, {.offset0 = load.offset0, .offset1 = load.offset1, .addr = 4, .vdst = 4});
    std::memcpy(code.data() + i * sizeof(words), words.data(), sizeof(words));
  }
  rocjitsu::KfdProcess process(process_id);
  GpuVm vm;
  CuFixture fixture("dense_lds", 1, false, rocjitsu::IsaFamily::Cdna5, ROCJITSU_CODE_TARGET_INVALID,
                    1024);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
  const auto handle = register_granted_code(process_id, process, adapter, code,
                                            std::make_shared<std::atomic<uint64_t>>(1));
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  auto *wave = fixture.launch(1, 0);
  ASSERT_NE(wave, nullptr);
  wave->set_dispatch_id(1);
  wave->set_process_id(process_id);
  wave->set_address_space(handle);
  wave->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
  wave->set_lds_base(256);
  wave->set_exec(UINT32_MAX);
  const auto low = wave->vgpr_alloc().base + 4;
  for (unsigned offset = 0; offset < 768; offset += 4) {
    wave->lds().write32(wave->lds_base() + offset, 0x9e3779b1u * (offset + 1));
  }

  // The final stride-64 B64 pair ends at the workgroup bound. Shorten
  // the window to clip only its high dword, keeping that canary in LDS.
  struct Pass {
    uint32_t size;
    uint8_t banks;
    uint32_t src, dst;
  };
  // Reuse the same decode with Src0 in bank 1 and Dst in bank 3.
  // Lane zero's address is in bounds for every load. Reading the wrong
  // bank would replicate that lane across the wave instead of falling back.
  constexpr uint32_t low_bank_address = 0u - 512u;
  for (auto [size, banks, src, dst] :
       {Pass{768, 0, low, low}, Pass{764, 0, low, low}, Pass{768, 0xc1, low + 256, low + 768}}) {
    wave->set_vgpr_msb_mode(banks);
    wave->set_lds_size(size);
    wave->pc = kCodeBase;
    for (const auto &load : loads) {
      SCOPED_TRACE(load.opcode);
      SCOPED_TRACE(size);
      for (unsigned lane = 0; lane < 32; ++lane) {
        cu->write_vgpr(dst + load.width, lane, ~lane);
        cu->write_vgpr(src, lane, lane * 8 - 512u);
        for (unsigned word = 0; banks && word < load.width; ++word) {
          cu->write_vgpr(low + word, lane, low_bank_address);
        }
      }
      const auto pc = wave->pc;
      ASSERT_TRUE(cu->step());
      ASSERT_EQ(wave->pc, pc + 8);
      EXPECT_TRUE(wave->wait_counters().empty());
      auto &wait = wave->ensure_memory_wait_scoreboard();
      EXPECT_EQ(wait.outstanding(amdgpu::WaitCounterKind::Ds), 1u);
      wait.clear();
      for (unsigned lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(cu->read_vgpr(dst + load.width, lane), ~lane);
        for (unsigned word = 0; word < load.width; ++word) {
          const auto offset = lane * 8 + load.positions[word];
          const auto expected =
              offset + 4 <= size ? wave->lds().read32(wave->lds_base() + offset) : 0u;
          EXPECT_EQ(cu->read_vgpr(dst + word, lane), expected);
          if (banks) {
            EXPECT_EQ(cu->read_vgpr(low + word, lane), low_bank_address);
          }
        }
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, FullWaveLdsPairsRespectWaveSizeAndVskip) {
  namespace cdna4 = rocjitsu::cdna4;
  namespace rdna3 = rocjitsu::rdna3;
  namespace rdna4 = rocjitsu::rdna4;
  using rocjitsu::IsaFamily;
  constexpr uint32_t process_id = 7;
  struct Case {
    IsaFamily arch;
    uint8_t lanes;
    std::array<uint32_t, 2> code;
    uint32_t size = 1024;
  };
  constexpr auto pair = rdna4::build_vds(rdna4::kDsLoad2addrStride64B64Vds, {.offset1 = 1});
  constexpr Case cases[] = {
      {IsaFamily::Cdna4, 64,
       cdna4::build_ds(cdna4::kDsRead2st64B64Ds, {.offset1 = 1, .addr = 2, .vdst = 2})},
      {IsaFamily::Rdna3, 32, rdna3::build_ds(rdna3::kDsLoad2addrStride64B64Ds, {.offset1 = 1})},
      {IsaFamily::Rdna4, 64, pair},
      // Only the second dword of lane 63's second address lies outside the
      // workgroup. Keep that word nonzero in the underlying LDS allocation.
      {IsaFamily::Rdna4, 64, pair, 1020},
  };
  for (const auto &[arch, lanes, words, size] : cases) {
    SCOPED_TRACE(static_cast<int>(arch));
    SCOPED_TRACE(size);
    alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
    std::memcpy(code.data(), words.data(), sizeof(words));
    rocjitsu::KfdProcess process(process_id);
    GpuVm vm;
    CuFixture fixture("wave_lds_pair", 2, false, arch);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
    const auto handle = register_granted_code(process_id, process, adapter, code,
                                              std::make_shared<std::atomic<uint64_t>>(1));
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    cu->set_gpu_vm(&vm);
    cu->begin_workgroup(1, 0, 2);
    const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
    const std::array waves{cu->dispatch_wf(0, kCodeBase, 106, 256, lanes),
                           cu->dispatch_wf(0, kCodeBase, 106, 256, lanes)};
    for (auto *wave : waves) {
      ASSERT_NE(wave, nullptr);
      wave->set_dispatch_id(1);
      wave->set_process_id(process_id);
      wave->set_address_space(handle);
      wave->set_vm_access(snapshot);
      wave->set_lds_size(size);
      wave->set_exec(lanes == 32 ? UINT32_MAX : UINT64_MAX);
    }
    for (unsigned offset = 0; offset < 1024; offset += 4) {
      waves[0]->lds().write32(offset, 1024 + offset);
    }

    const bool cdna = arch == IsaFamily::Cdna4;
    const auto address = [&](unsigned slot, unsigned lane) {
      return 8 * (slot ? lanes - 1 - lane : lane);
    };
    // Both slots use the same decode. On CDNA4 the second wave first
    // skips issue, then has a v[2:5] destination crossing ACCUM_OFFSET.
    for (unsigned pass = 0; pass < (cdna ? 2u : 1u); ++pass) {
      SCOPED_TRACE(pass);
      if (cdna) {
        auto &second = *waves[1];
        if (pass == 0) {
          second.set_mode_raw(second.mode_raw() | amdgpu::Wavefront::VSKIP_BIT);
        } else {
          second.set_mode_raw(second.mode_raw() & ~amdgpu::Wavefront::VSKIP_BIT);
          second.set_accum_vgpr_base(4);
        }
      }
      for (auto *wave : waves) {
        wave->pc = kCodeBase;
        wave->ensure_memory_wait_scoreboard().clear();
        const auto base = wave->vgpr_alloc().base + (cdna ? 2 : 0);
        for (unsigned lane = 0; lane < lanes; ++lane) {
          cu->write_vgpr(base, lane, address(wave->wf_id(), lane));
          for (unsigned word = 1; word < 4; ++word) {
            cu->write_vgpr(base + word, lane, ~word);
          }
        }
      }
      ASSERT_TRUE(cu->step());
      for (auto *wave : waves) {
        const bool suppressed = cdna && wave == waves[1];
        SCOPED_TRACE(wave->wf_id());
        EXPECT_EQ(wave->pc, kCodeBase + 8);
        EXPECT_TRUE(wave->wait_counters().empty());
        const auto &wait = wave->ensure_memory_wait_scoreboard();
        EXPECT_EQ(wait.outstanding(amdgpu::WaitCounterKind::Ds), suppressed ? 0u : 1u);
        EXPECT_EQ(wait.empty(), suppressed);
        const auto base = wave->vgpr_alloc().base + (cdna ? 2 : 0);
        for (unsigned lane = 0; lane < lanes; ++lane) {
          const auto addr = address(wave->wf_id(), lane);
          for (unsigned word = 0; word < 4; ++word) {
            const auto offset = addr + 512 * (word / 2) + 4 * (word % 2);
            const auto original = word == 0 ? addr : ~word;
            const auto loaded = offset + 4 <= size ? 1024 + offset : 0u;
            EXPECT_EQ(cu->read_vgpr(base + word, lane), suppressed ? original : loaded);
          }
        }
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, GdsAndAccumulatorReadsHaveNoPrivateLdsDescription) {
  namespace cdna4 = rocjitsu::cdna4;
  auto decoder = rocjitsu::Decoder::create(rocjitsu::IsaFamily::Cdna4);
  for (auto fields : {cdna4::DsBuilderFields{.gds = 1}, cdna4::DsBuilderFields{.acc = 1}}) {
    const auto words = cdna4::build_ds(cdna4::kDsReadB32Ds, fields);
    auto decoded = decoder->decode_window(words);
    ASSERT_TRUE(decoded.succeeded());
    EXPECT_EQ(decoded.value()->amdgpu_lds_load(), nullptr);
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedGlobalLoadsRecheckSourcesAndRetryOnlyOneWave) {
  using amdgpu::WaitCounterKind;
  using rocjitsu::IsaFamily;
  namespace cdna5 = rocjitsu::cdna5;
  namespace rdna3 = rocjitsu::rdna3;
  constexpr uint32_t vmid = 7;
  constexpr auto gfx11 = rdna3::build_flat(rdna3::kGlobalLoadAddtidB32Flat, {.seg = 2, .vdst = 4});
  constexpr auto gfx12 =
      cdna5::build_vglobal(cdna5::kGlobalLoadU16Vglobal, {.vdst = 4, .vaddr = 1});
  for (auto family : {IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(static_cast<unsigned>(family));
    const bool narrow = family == IsaFamily::Rdna4 || family == IsaFamily::Cdna5;
    const auto words = narrow ? std::span<const uint32_t>(gfx12) : std::span<const uint32_t>(gfx11);
    alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
    std::memcpy(code.data(), words.data(), words.size_bytes());
    for (unsigned i = 0; i < 12; ++i) {
      const uint32_t payload = 0x1234fed0u + i;
      std::memcpy(code.data() + 64 + 4 * i, &payload, sizeof(payload));
    }
    rocjitsu::KfdProcess process(vmid);
    GpuVm vm;
    CuFixture fixture("retained_global", 2, false, family);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
    const auto handle = register_granted_code(vmid, process, adapter, code,
                                              std::make_shared<std::atomic<uint64_t>>(1));
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
    cu->l2()->set_gpu_vm(&vm);
    cu->set_gpu_vm(&vm);
    const std::array waves{fixture.launch(1, 0), fixture.launch(1, 1)};
    for (auto *wave : waves) {
      ASSERT_NE(wave, nullptr);
      wave->set_dispatch_id(1);
      wave->set_process_id(vmid);
      wave->set_address_space(handle);
      wave->set_vm_access(snapshot);
      cu->write_sgpr(wave->sgpr_alloc().base + 1, 0);
    }
    constexpr uint32_t untouched = 0xdeadbeefu;
    constexpr unsigned masks[][2] = {{1, 2}, {2, 1}, {3, 3}};
    for (unsigned pass = 0; pass < std::size(masks); ++pass) {
      SCOPED_TRACE(pass);
      for (unsigned slot = 0; slot < waves.size(); ++slot) {
        auto &wf = *waves[slot];
        wf.pc = kCodeBase;
        wf.set_exec(masks[pass][slot]);
        cu->write_sgpr(wf.sgpr_alloc().base, kCodeBase + 64 + 16 * pass + 8 * slot);
        for (unsigned lane = 0; lane < 2; ++lane) {
          cu->write_vgpr(wf.vgpr_alloc().base + 1, lane, 4 * (lane ^ slot));
          cu->write_vgpr(wf.vgpr_alloc().base + 4, lane, untouched);
        }
      }
      if (pass == 1) {
        auto &pending = waves[1]->ensure_memory_wait_scoreboard();
        constexpr auto counter = WaitCounterKind::Ds;
        pending.add({pending.issue(counter),
                     kCodeBase - 8,
                     UINT64_MAX,
                     {rocjitsu::RegClass::SGPR, 0, 1},
                     counter,
                     0xf});
      } else if (pass == 2) {
        cu->set_memory_ingress_handler(
            [](uint32_t, const amdgpu::GpuVmAccess &,
               std::span<const amdgpu::MemoryIngressSpan> spans) -> amdgpu::MemoryIngressAdmission {
              if (!spans.empty() && spans.front().address == kCodeBase + 96) {
                return {.outcome = amdgpu::VmAccessOutcome::Unavailable, .permit = {}};
              }
              return {};
            });
      }
      ASSERT_TRUE(cu->step());
      if (pass == 2) {
        // One pipeline owns the first issue. The second wave must still
        // complete at the same PC using its own addresses and payload.
        ASSERT_EQ(waves[0]->state(), amdgpu::WfState::VM_RETRY);
        EXPECT_EQ(cu->read_vgpr(waves[0]->vgpr_alloc().base + 4, 0), untouched);
        EXPECT_NE(cu->read_vgpr(waves[1]->vgpr_alloc().base + 4, 0), untouched);
        cu->set_memory_ingress_handler({});
        waves[0]->set_runtime_suspended(true);
        cu->retry_paused_queue_memory(vmid, waves[0]->queue_id());
        waves[0]->set_runtime_suspended(false);
      }
      EXPECT_EQ(cu->memory_wait_diagnostic_count(), pass ? 1u : 0u);
      for (unsigned slot = 0; slot < waves.size(); ++slot) {
        auto &wf = *waves[slot];
        EXPECT_EQ(wf.pc, kCodeBase + words.size_bytes());
        EXPECT_EQ(wf.trace_inst_count_, pass + 1);
        EXPECT_TRUE(wf.wait_counters().empty());
        for (unsigned lane = 0; lane < 2; ++lane) {
          const auto index = 4 * pass + 2 * slot + (narrow ? (lane ^ slot) : lane);
          const uint32_t payload = (narrow ? 0xfed0u : 0x1234fed0u) + index;
          EXPECT_EQ(cu->read_vgpr(wf.vgpr_alloc().base + 4, lane),
                    masks[pass][slot] & (1u << lane) ? payload : untouched);
        }
        auto &state = wf.ensure_memory_wait_scoreboard();
        EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 1u);
        state.clear();
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedGfx1250ArithmeticChecksCurrentWaitAndExceptionState) {
  namespace cdna5 = rocjitsu::cdna5;
  GpuVm vm;
  CuFixture fixture("retained_arithmetic", 1, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(
      std::array{cdna5::build_sop2(cdna5::kSMulI32Sop2, {.ssrc0 = 0, .ssrc1 = 1, .sdst = 2})[0],
                 cdna5::build_vop2(cdna5::kVMulF32Vop2, {.src0 = 256, .vsrc1 = 0, .vdst = 1})[0]});
  const auto handle = vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  cu->set_functional_quantum(1);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
  wf->set_exec(1);
  const uint32_t sgpr = wf->sgpr_alloc().base;
  const uint32_t vgpr = wf->vgpr_alloc().base;
  cu->write_sgpr(sgpr, 6);
  cu->write_sgpr(sgpr + 1, 7);
  cu->write_vgpr(vgpr, 0, 0x40000000u); // 2.0f
  cu->write_vgpr(vgpr + 1, 1, 0xdeadbeefu);

  unsigned traps = 0;
  cu->set_alu_exception_handler([&](amdgpu::Wavefront &, bool) {
    ++traps;
    return false;
  });
  const auto effect = std::make_shared<std::atomic_bool>(false);
  wf->set_execution_effect_guard(effect);
  constexpr uint32_t overflow = 1u << 3;
  for (bool repeat : {false, true}) {
    wf->pc = kCodeBase;
    wf->set_gfx12_trap_ctrl_raw(repeat ? overflow : 0);
    if (repeat) {
      using amdgpu::WaitCounterKind;
      auto &state = wf->ensure_memory_wait_scoreboard();
      state.add({state.issue(WaitCounterKind::Km),
                 kCodeBase - 8,
                 ~0ull,
                 {rocjitsu::RegClass::SGPR, 0, 1},
                 WaitCounterKind::Km,
                 0xf});
      state.add({state.issue(WaitCounterKind::Load),
                 kCodeBase - 4,
                 1,
                 {rocjitsu::RegClass::VGPR, 1, 1},
                 WaitCounterKind::Load,
                 0xf});
      cu->write_sgpr(sgpr + 1, 8);
      cu->write_vgpr(vgpr, 0, 0x40400000u); // 3.0f
    }
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_TRUE(effect->load());
    EXPECT_EQ(cu->read_sgpr(sgpr + 2), repeat ? 48u : 42u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), repeat ? 1u : 0u);
    // Sticky causes survive, but only new causes can trigger a trap.
    wf->set_trapsts(overflow);
    wf->raise_alu_causes(overflow);
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), repeat ? 2u : 0u);
    EXPECT_EQ(wf->pc, kCodeBase + 8);
    EXPECT_EQ(cu->read_vgpr(vgpr + 1, 0), repeat ? 0x41100000u : 0x40800000u);
    EXPECT_EQ(cu->read_vgpr(vgpr + 1, 1), 0xdeadbeefu);
    EXPECT_NE(wf->trapsts() & overflow, 0u);
    EXPECT_EQ(wf->pending_alu_causes(), 0u);
    EXPECT_EQ(traps, 0u);
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedStatusReadUsesTheCurrentAfterExecuteObserver) {
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("status_observer") {}
    bool observes_before_execute_instruction() const override { return true; }
    bool observes_after_execute_instruction() const override { return true; }
    void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &,
                                          amdgpu::Wavefront &wave) override {
      EXPECT_EQ(wave.wf_id(), 2u);
      ++before;
    }
    void onAmdgpuAfterExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &inst,
                                         amdgpu::Wavefront &wave) override {
      EXPECT_EQ(pc, kCodeBase);
      EXPECT_EQ(wave.pc, pc);
      EXPECT_EQ(wave.wf_id(), 1u + after % 2);
      EXPECT_EQ(inst.amdgpu_operation(), amdgpu::Operation::S_GETREG_B32);
      if (wave.wf_id() == 1) {
        wave.set_state(amdgpu::WfState::PARAM_WAIT);
      }
      ++after;
    }
    unsigned before = 0;
    unsigned after = 0;
  };
  constexpr uint32_t vmid = 7;
  alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
  // STATUS.TRAP_EN comes from the configured trap handler.
  const std::array<uint32_t, 4> window{rocjitsu::cdna5::build_sopk(
      rocjitsu::cdna5::kSGetregB32Sopk, {.simm16 = 2 | (6 << 6), .sdst = 0})[0]};
  std::memcpy(code.data(), window.data(), sizeof(window));
  rocjitsu::KfdProcess process(vmid);
  GpuVm vm;
  CuFixture fixture("retained_status", 3, false, rocjitsu::IsaFamily::Rdna4);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
  const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
  const auto handle = register_granted_code(vmid, process, adapter, code, generation);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
  cu->set_gpu_vm(&vm);
  std::array<amdgpu::Wavefront *, 3> waves{};
  for (unsigned i = 0; i < waves.size(); ++i) {
    auto *wave = fixture.launch(1, i);
    ASSERT_NE(wave, nullptr);
    waves[i] = wave;
    wave->set_process_id(vmid);
    wave->set_address_space(handle);
    wave->set_vm_access(snapshot);
  }
  auto &cache = cu->instruction_cache();
  fetch_at(cache, *access);
  fetch_at(cache, *access);
  ASSERT_TRUE(cache.matches_granted_window(*access, kCodeBase, window.data()));
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));
  cu->set_trap_handler_resolver([cu, plugins](const amdgpu::Wavefront &wave) {
    if (wave.wf_id() == 1) {
      cu->set_plugin_group(plugins);
    }
    return std::nullopt;
  });

  cu->set_functional_quantum(2);
  for (unsigned pass = 1; pass <= 2; ++pass) {
    cu->set_plugin_group(nullptr);
    for (auto *wave : waves) {
      wave->pc = kCodeBase;
      cu->write_sgpr(wave->sgpr_alloc().base, 1u);
    }
    // The newly observed wave parks. The following slot must still issue,
    // but the frontend must regain control before another step.
    const auto result = cu->run_quantum();
    ASSERT_EQ(result.iterations, 1u);
    EXPECT_TRUE(result.yielded);
    EXPECT_EQ(waves[1]->state(), amdgpu::WfState::PARAM_WAIT);
    waves[1]->set_state(amdgpu::WfState::RUNNING);
    for (auto *wave : waves) {
      EXPECT_EQ(wave->pc, kCodeBase + 4);
      EXPECT_EQ(fixture.read_s0(*wave), 0u);
    }
    EXPECT_EQ(observed->before, pass);
    EXPECT_EQ(observed->after, 2 * pass);
  }

  // The same grant can cover changed bytes after a frontend invalidates
  // and refills the instruction cache while a decode is still in flight.
  auto replacement = window;
  replacement[0] = rocjitsu::cdna5::build_sopk(rocjitsu::cdna5::kSGetregB32Sopk,
                                               {.simm16 = 2 | (6 << 6), .sdst = 1})[0];
  cu->set_plugin_group(nullptr);
  cu->set_trap_handler_resolver([&](const amdgpu::Wavefront &wave) {
    if (wave.wf_id() == 1) {
      std::memcpy(code.data(), replacement.data(), sizeof(replacement));
      cache.invalidate_all();
      fetch_at(cache, *access);
      fetch_at(cache, *access);
      EXPECT_TRUE(cache.matches_granted_window(*access, kCodeBase, replacement.data()));
    }
    return std::nullopt;
  });
  for (auto *wave : waves) {
    wave->pc = kCodeBase;
    cu->write_sgpr(wave->sgpr_alloc().base, 1u);
    cu->write_sgpr(wave->sgpr_alloc().base + 1, 2u);
  }
  ASSERT_TRUE(cu->step());
  for (auto *wave : waves) {
    EXPECT_EQ(wave->pc, kCodeBase + 4);
    EXPECT_EQ(fixture.read_s0(*wave), wave == waves[2] ? 1u : 0u);
    EXPECT_EQ(cu->read_sgpr(wave->sgpr_alloc().base + 1), wave == waves[2] ? 0u : 2u);
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedBranchesDrainReplayBeforeReadingCurrentConditions) {
  namespace cdna5 = rocjitsu::cdna5;
  using amdgpu::WaitCounterKind;
  GpuVm vm;
  CuFixture fixture("retained_branches", 1, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array{
      cdna5::build_sopp(cdna5::kSCbranchScc1Sopp, {1})[0],
      cdna5::build_sopp(cdna5::kSCbranchVccnzSopp, {0xfffe})[0],
      cdna5::build_sopp(cdna5::kSCbranchExeczSopp, {0xffff})[0],
  });
  const auto handle = vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  cu->set_functional_quantum(1);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));

  auto &state = wf->ensure_memory_wait_scoreboard();
  using rocjitsu::RegClass;
  constexpr std::array conditions{RegClass::SCC, RegClass::VCC, RegClass::EXEC};
  constexpr std::array taken_pc{kCodeBase + 8, kCodeBase, kCodeBase + 8};
  for (auto counter : {WaitCounterKind::X, WaitCounterKind::Km}) {
    for (bool taken : {false, true}) {
      for (unsigned i = 0; i < conditions.size(); ++i) {
        SCOPED_TRACE(i);
        state.clear();
        wf->pc = kCodeBase + 4 * i;
        wf->write_scc(taken);
        wf->set_vcc(taken);
        wf->set_exec(!taken);
        wf->arm_setreg_vgpr_msb_hazard();
        state.add({state.issue(counter, true),
                   kCodeBase - 4,
                   ~0ull,
                   {conditions[i], 0, 1},
                   counter,
                   0xf});
        const auto before = cu->memory_wait_diagnostic_count();
        ASSERT_EQ(cu->run_quantum().iterations, 1u);
        EXPECT_EQ(wf->pc, taken ? taken_pc[i] : kCodeBase + 4 * (i + 1));
        EXPECT_FALSE(wf->setreg_vgpr_msb_hazard());
        EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
        EXPECT_EQ(cu->memory_wait_diagnostic_count() - before,
                  counter == WaitCounterKind::Km ? 1u : 0u);
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedWaitRechecksLogicalAndPhysicalThresholds) {
  using amdgpu::WaitCounterKind;
  using rocjitsu::IsaFamily;
  for (auto arch : {IsaFamily::Cdna1, IsaFamily::Cdna2, IsaFamily::Cdna3, IsaFamily::Cdna4,
                    IsaFamily::Rdna3, IsaFamily::Rdna3_5, IsaFamily::Rdna4, IsaFamily::Cdna5}) {
    SCOPED_TRACE(arch);
    GpuVm vm;
    CuFixture fixture("retained_wait", 1, false, arch);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    const bool split = arch == IsaFamily::Rdna4 || arch == IsaFamily::Cdna5;
    // Wait for one outstanding LDS operation, leaving other domains alone.
    const auto wait =
        split ? rocjitsu::cdna5::build_sopp(rocjitsu::cdna5::kSWaitDscntSopp, {.simm16 = 1})[0]
        : arch == IsaFamily::Rdna3 || arch == IsaFamily::Rdna3_5
            ? rocjitsu::rdna3::build_sopp(rocjitsu::rdna3::kSWaitcntSopp, {.simm16 = 0xfc17})[0]
            : rocjitsu::cdna4::build_sopp(rocjitsu::cdna4::kSWaitcntSopp, {.simm16 = 0xc17f})[0];
    auto backing = std::make_shared<ExecutableAddressSpace>(0);
    backing->write_program(std::array{wait, kSNop});
    const auto handle = vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    cu->set_gpu_vm(&vm);
    cu->set_functional_quantum(1);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    wf->set_address_space(handle);
    wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
    auto &state = wf->ensure_memory_wait_scoreboard();
    auto &physical = split ? wf->wait_counters().dscnt : wf->wait_counters().lgkmcnt;
    for (bool repeat : {false, true}) {
      wf->pc = kCodeBase;
      wf->set_exec(repeat ? 0 : 1);
      state.clear();
      state.add({state.issue(WaitCounterKind::Ds),
                 kCodeBase - 4,
                 1,
                 {rocjitsu::RegClass::VGPR, 1, 1},
                 WaitCounterKind::Ds,
                 0xf});
      if (repeat) {
        state.issue(WaitCounterKind::Ds);
      }
      state.issue(WaitCounterKind::Load, false, 0, 65);
      physical = repeat ? 2 : 1;
      ASSERT_EQ(cu->run_quantum().iterations, 1u);
      EXPECT_EQ(wf->pc, kCodeBase + 4);
      EXPECT_EQ(state.outstanding(WaitCounterKind::Ds), 1u);
      EXPECT_EQ(state.outstanding(WaitCounterKind::Load), 65u);
      EXPECT_EQ(wf->memory_wait_shadow().test(1), !repeat);
      EXPECT_EQ(wf->state(), repeat ? amdgpu::WfState::WAITCNT : amdgpu::WfState::RUNNING);
    }
    physical = 1;
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_EQ(wf->pc, kCodeBase + 8);
    EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
    EXPECT_EQ(wf->trace_inst_count_, 3u);
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedGfx12RegisterAccessAndBarriersDrainReplaySources) {
  namespace cdna5 = rocjitsu::cdna5;
  using amdgpu::WaitCounterKind;
  for (auto arch : {rocjitsu::IsaFamily::Cdna5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    GpuVm vm;
    CuFixture fixture("retained_control", 1, false, arch);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    auto backing = std::make_shared<ExecutableAddressSpace>(0);
    backing->write_program(std::array{
        cdna5::build_sopk(cdna5::kSGetregB32Sopk, {.simm16 = 1, .sdst = 0})[0],
        cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 193})[0],
        cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = 0xffff})[0],
        cdna5::build_sopp(cdna5::kSSetVgprMsbSopp, {.simm16 = 1})[0],
    });
    const auto handle = vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    cu->set_gpu_vm(&vm);
    cu->set_functional_quantum(1);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    wf->set_address_space(handle);
    wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));

    auto &state = wf->ensure_memory_wait_scoreboard();
    for (bool repeat : {false, true}) {
      wf->pc = kCodeBase;
      wf->set_exec(repeat ? 0 : 1);
      // GETREG waits for replay sources before writing s0. A scalar load
      // to the same register still conflicts with that write.
      state.clear();
      cu->write_sgpr(wf->sgpr_alloc().base, 0xffffffffu);
      const auto counter =
          arch == rocjitsu::IsaFamily::Cdna5 && !repeat ? WaitCounterKind::X : WaitCounterKind::Km;
      state.add({state.issue(counter, true),
                 kCodeBase - 4,
                 ~0ull,
                 {rocjitsu::RegClass::SGPR, 0, 1},
                 counter,
                 0xf});
      const auto before = cu->memory_wait_diagnostic_count();
      ASSERT_EQ(cu->run_quantum().iterations, 1u);
      EXPECT_EQ(cu->memory_wait_diagnostic_count() - before,
                counter == WaitCounterKind::Km ? 1u : 0u);
      EXPECT_EQ(cu->xcnt_diagnostic_count(), 0u);
      EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
      EXPECT_EQ(cu->read_sgpr(wf->sgpr_alloc().base), wf->mode_raw() & 1u);

      state.clear();
      for (unsigned i = 0; i < 2; ++i) {
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          state.issue(WaitCounterKind::X);
        }
        ASSERT_EQ(cu->run_quantum().iterations, 1u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
      }
      EXPECT_EQ(wf->pc, kCodeBase + 12);
      EXPECT_EQ(wf->state(), amdgpu::WfState::RUNNING);
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        if (!repeat) {
          wf->arm_setreg_vgpr_msb_hazard();
        }
        state.issue(WaitCounterKind::X);
        ASSERT_EQ(cu->run_quantum().iterations, 1u);
        EXPECT_EQ(state.outstanding(WaitCounterKind::X), 0u);
        EXPECT_FALSE(wf->setreg_vgpr_msb_hazard());
        EXPECT_EQ(wf->vgpr_msb_mode(), repeat ? 1u : 0u);
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedRdnaArithmeticDrainsBeforeALUTrapDelivery) {
  namespace rdna3 = rocjitsu::rdna3;
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(arch);
    GpuVm vm;
    CuFixture fixture("retained_rdna", 1, false, arch);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    auto backing = std::make_shared<ExecutableAddressSpace>(0);
    const auto multiply =
        rdna3::build_vop2(rdna3::kVMulF32Vop2, {.src0 = 256, .vsrc1 = 0, .vdst = 1})[0];
    backing->write_program(std::array{multiply, multiply});
    const auto handle = vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    cu->set_gpu_vm(&vm);
    cu->set_functional_quantum(1);
    cu->restore_arithmetic_policy({amdgpu::ArithmeticSemantics::BitExactStrictWithFpStatus});
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    wf->set_address_space(handle);
    wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
    wf->set_exec(1);
    const uint32_t vgpr = wf->vgpr_alloc().base;
    cu->write_vgpr(vgpr, 0, 0x7f7fffffu);
    constexpr uint32_t overflow = 1u << 3;
    if (arch == rocjitsu::IsaFamily::Rdna4) {
      wf->set_gfx12_trap_ctrl_raw(overflow);
    } else {
      wf->set_mode_raw(wf->mode_raw() | (overflow << 12));
    }
    unsigned traps = 0;
    cu->set_alu_exception_handler([&](amdgpu::Wavefront &wave, bool has_shader) {
      ++traps;
      EXPECT_FALSE(has_shader);
      EXPECT_EQ(wave.pc, kCodeBase + 8);
      EXPECT_EQ(cu->read_vgpr(vgpr + 1, 0), 0x7f800000u);
      return true;
    });

    // Even an enabled cause needs a live RDNA trap configuration.
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_NE(wf->trapsts() & overflow, 0u);
    EXPECT_EQ(traps, 0u);
    cu->set_trap_handler_resolver([](const amdgpu::Wavefront &) {
      return amdgpu::ComputeUnitCore::TrapHandlerConfig{.runtime_traps = true};
    });
    cu->write_vgpr(vgpr + 1, 0, 0);
    wf->wait_counters().increment(amdgpu::WaitCounterType::VMCNT);
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_EQ(cu->read_vgpr(vgpr + 1, 0), 0x7f800000u);
    EXPECT_EQ(wf->pc, kCodeBase + 8);
    EXPECT_EQ(wf->state(), amdgpu::WfState::WAITCNT);
    EXPECT_EQ(traps, 0u);
    wf->release_wait_counter(amdgpu::WaitCounterType::VMCNT);
    cu->step();
    EXPECT_EQ(traps, 1u);
    EXPECT_EQ(wf->pc, kCodeBase + 8);
  }
}

TEST(DecodedInstructionCacheCuTest, RetainedGfx1250MatrixRechecksPendingSourcesAndWriteMask) {
  namespace cdna5 = rocjitsu::cdna5;
  GpuVm vm;
  CuFixture fixture("retained_matrix", 1, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(
      cdna5::build_vop3p(cdna5::kVWmmaF3216x16x32Bf16Vop3p,
                         {.vdst = 158, .src0 = 256 + 62, .src1 = 256 + 94, .src2 = 256 + 158}));
  const auto handle = vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  cu->set_functional_quantum(1);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
  wf->set_exec(UINT32_MAX);
  const auto base = wf->vgpr_alloc().base;
  for (unsigned reg = 0; reg < 8; ++reg) {
    for (unsigned lane = 0; lane < 32; ++lane) {
      cu->write_vgpr(base + 62 + reg, lane, 0x3f803f80u); // Two BF16 ones.
      cu->write_vgpr(base + 94 + reg, lane, 0x3f803f80u);
    }
  }
  const auto issue = [&](float first, float others, unsigned hazards) {
    wf->pc = kCodeBase;
    EXPECT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_EQ(wf->pc, kCodeBase + 8);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), hazards);
    for (unsigned reg = 0; reg < 8; ++reg) {
      for (unsigned lane = 0; lane < 32; ++lane) {
        EXPECT_EQ(std::bit_cast<float>(cu->read_vgpr(base + 158 + reg, lane)),
                  lane ? others : first);
      }
    }
  };
  // The tied accumulator spans two untouched chunks. Each enabled lane gains 32.
  issue(32, 32, 0);
  using amdgpu::WaitCounterKind;
  auto &state = wf->ensure_memory_wait_scoreboard();
  state.add({state.issue(WaitCounterKind::Ds),
             kCodeBase - 8,
             1,
             {rocjitsu::RegClass::VGPR, 101, 1},
             WaitCounterKind::Ds,
             0xf});
  wf->set_vgpr_write_mask(1);
  issue(64, 32, 1);
  state.wait(WaitCounterKind::Ds, 0);
  wf->set_vgpr_write_mask(UINT32_MAX);
  issue(96, 64, 1);
}

TEST(DecodedInstructionCacheCuTest, RetainedIssueReportsObserversInstalledByDelegates) {
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("delegate_observer") {}
    unsigned before = 0;
    void onAmdgpuBeforeExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &,
                                          amdgpu::Wavefront &wave) override {
      EXPECT_EQ(wave.pc, pc);
      ++before;
    }
    void onAmdgpuAfterExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &inst,
                                         amdgpu::Wavefront &wave) override {
      EXPECT_EQ(wave.pc, pc);
      seen.push_back(&inst);
    }
    std::vector<const rocjitsu::Instruction *> seen;
  };
  class Source final : public rocjitsu::Operand {
  public:
    Source(amdgpu::ComputeUnitCore &cu, std::shared_ptr<rocjitsu::ExecutionPluginGroup> group,
           uint32_t selector)
        : Operand(32, selector), cu_(cu), group_(std::move(group)) {}
    bool execution_backend_available() const override { return true; }
    uint32_t read_scalar(const amdgpu::Wavefront &) const override {
      cu_.set_plugin_group(group_);
      return 41;
    }
    std::optional<uint32_t> vgpr_base_impl(const amdgpu::Wavefront &wave) const override {
      cu_.set_plugin_group(group_);
      return wave.vgpr_alloc().base + 3;
    }
    uint32_t read_lane(const amdgpu::Wavefront &, uint32_t) const override {
      return 0x40400000u; // 3.0f
    }

  private:
    amdgpu::ComputeUnitCore &cu_;
    std::shared_ptr<rocjitsu::ExecutionPluginGroup> group_;
  };

  GpuVm vm;
  CuFixture fixture("rebind_delegate", 1, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  auto code = std::make_shared<ExecutableAddressSpace>(0);
  namespace cdna5 = rocjitsu::cdna5;
  const auto sum = cdna5::build_sop2(cdna5::kSAddCoI32Sop2, {.ssrc0 = 0, .ssrc1 = 129, .sdst = 0});
  const auto product = cdna5::build_vop2(cdna5::kVMulF32Vop2, {.src0 = 256, .vsrc1 = 0, .vdst = 1});
  code->write_program(std::array{sum[0], product[0]});
  const auto handle = vm.register_translated(7, code, code);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  auto *wave = fixture.launch(1, 0);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(7);
  wave->set_address_space(handle);
  wave->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));

  auto group = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto *observed = observer.get();
  ASSERT_TRUE(group->add(std::move(observer)));
  cu->set_plugin_group(group);
  ASSERT_TRUE(cu->step());
  ASSERT_EQ(observed->seen.size(), 1u);

  // The cached source installs the group during its read. The current
  // instruction must report its result before advancing the PC.
  cu->set_plugin_group(nullptr);
  wave->pc = kCodeBase;
  Source source(*cu, group, 0);
  auto *operand = const_cast<rocjitsu::Operand *>(observed->seen.front()->src_operand(0));
  {
    rocjitsu::ScopedOperandDelegate binding(*operand, &source);
    ASSERT_TRUE(cu->step());
  }
  EXPECT_EQ(wave->pc, kCodeBase + 4);
  EXPECT_EQ(fixture.read_s0(*wave), 42u);
  EXPECT_EQ(observed->seen.size(), 2u);
  EXPECT_EQ(observed->before, 1u);

  // A delegate resolving a vector input for the wait checker can activate
  // both observers before the handler has executed.
  const auto base = wave->vgpr_alloc().base;
  wave->set_exec(1);
  cu->write_vgpr(base, 0, 0x40000000u); // 2.0f
  cu->write_vgpr(base + 3, 0, 0x40400000u);
  ASSERT_TRUE(cu->step());
  ASSERT_EQ(observed->seen.size(), 3u);
  cu->set_plugin_group(nullptr);
  wave->pc = kCodeBase + 4;
  auto &state = wave->ensure_memory_wait_scoreboard();
  constexpr auto load = amdgpu::WaitCounterKind::Load;
  // The listed vector input reaches the detailed check. Only its inactive
  // lane is pending, so issuing the product leaves the load outstanding.
  state.add({state.issue(load), kCodeBase, 2, {rocjitsu::RegClass::VGPR, 0, 1}, load, 0xf});
  operand = const_cast<rocjitsu::Operand *>(observed->seen.back()->src_operand(0));
  Source vector_source(*cu, group, 259);
  rocjitsu::ScopedOperandDelegate vector_binding(*operand, &vector_source);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(wave->pc, kCodeBase + 8);
  EXPECT_EQ(cu->read_vgpr(base + 1, 0), 0x40c00000u); // 6.0f
  EXPECT_EQ(cu->memory_wait_diagnostic_count(), 0u);
  EXPECT_EQ(state.outstanding(load), 1u);
  EXPECT_EQ(observed->before, 3u);
  EXPECT_EQ(observed->seen.size(), 4u);
}

TEST(DecodedInstructionCacheCuTest, RetainedBarrierLeaveReportsANewAfterExecuteRequest) {
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("barrier_observer") {}
    uint64_t after_execute_instruction_flags() const override { return rocjitsu::VALU; }
    void onAmdgpuAfterExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &inst,
                                         amdgpu::Wavefront &wave) override {
      EXPECT_EQ(inst.amdgpu_operation(), amdgpu::Operation::S_BARRIER_LEAVE);
      EXPECT_EQ(pc, kCodeBase);
      EXPECT_EQ(wave.pc, pc);
      EXPECT_FALSE(wave.read_scc());
      ++calls;
    }
    unsigned calls = 0;
  };

  GpuVm vm;
  CuFixture fixture("barrier_observer", 2, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  auto code = std::make_shared<ExecutableAddressSpace>(0);
  code->write_program(rocjitsu::cdna5::build_sopp(rocjitsu::cdna5::kSBarrierLeaveSopp));
  const auto handle = vm.register_translated(7, code, code);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  auto *waiter = fixture.launch(0, 0);
  auto *leaver = fixture.launch(0, 0);
  ASSERT_NE(waiter, nullptr);
  ASSERT_NE(leaver, nullptr);
  leaver->set_process_id(7);
  leaver->set_address_space(handle);
  leaver->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));

  cu->begin_workgroup(0, 0, 2, 1);
  waiter->barrier_init(1, 2);
  waiter->barrier_join(1);
  leaver->barrier_join(1);
  ASSERT_TRUE(waiter->barrier_signal(1, 0));
  waiter->barrier_wait(1);
  ASSERT_EQ(waiter->state(), amdgpu::WfState::BARRIER);

  auto group = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<Observer>();
  auto *observed = observer.get();
  ASSERT_TRUE(group->add(std::move(observer)));
  cu->set_on_barrier_resolved([cu, group, leaver](std::span<amdgpu::Wavefront *>) {
    cu->set_plugin_group(group);
    // The request overrides the new observer's vector instruction filter.
    leaver->request_plugin_after_execute();
  });
  leaver->write_scc(true);
  ASSERT_TRUE(cu->step());
  EXPECT_EQ(waiter->state(), amdgpu::WfState::RUNNING);
  EXPECT_EQ(leaver->pc, kCodeBase + 4);
  EXPECT_EQ(observed->calls, 1u);
  EXPECT_FALSE(leaver->plugin_after_execute_requested());
}

TEST(DecodedInstructionCacheCuTest, RetainedBarrierWakeIssuesLaterSlotInSameStep) {
  namespace cdna5 = rocjitsu::cdna5;
  class Observer final : public rocjitsu::ExecutionPlugin {
  public:
    Observer() : ExecutionPlugin("barrier_observer") {}
    uint64_t after_execute_instruction_flags() const override { return rocjitsu::VALU; }
    void onAmdgpuAfterExecuteInstruction(uint64_t pc, const rocjitsu::Instruction &inst,
                                         amdgpu::Wavefront &wave) override {
      EXPECT_EQ(inst.amdgpu_operation(), amdgpu::Operation::S_BARRIER_SIGNAL);
      EXPECT_EQ(pc, kCodeBase + 8);
      EXPECT_EQ(wave.pc, pc);
      ++calls;
    }
    unsigned calls = 0;
  };
  for (bool rebind : {false, true}) {
    SCOPED_TRACE(rebind);
    constexpr uint32_t vmid = 7;
    alignas(GpuMemory::PAGE_SIZE) std::array<uint8_t, GpuMemory::PAGE_SIZE> code{};
    rocjitsu::KfdProcess process(vmid);
    GpuVm vm;
    CuFixture fixture("retained_barrier", 3, false, rocjitsu::IsaFamily::Cdna5);
    auto *cu = fixture.cu();
    ASSERT_NE(cu, nullptr);
    const auto signal = cdna5::build_sop1(cdna5::kSBarrierSignalSop1, {.ssrc0 = 193})[0];
    const auto wait = cdna5::build_sopp(cdna5::kSBarrierWaitSopp, {.simm16 = UINT16_MAX})[0];
    const auto move = cdna5::build_sop1(cdna5::kSMovB32Sop1, {.ssrc0 = 129})[0];
    const std::array words{kSNop, kSNop, signal, wait, move, kSNop};
    std::memcpy(code.data(), words.data(), sizeof(words));
    amdgpu::LegacyGpuVmAdapter adapter(vm, &fixture.memory());
    const auto generation = std::make_shared<std::atomic<uint64_t>>(1);
    const auto handle = register_granted_code(vmid, process, adapter, code, generation);
    ASSERT_TRUE(handle);
    const auto access = vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    cu->set_gpu_vm(&vm);
    auto *first = cu->dispatch_wf(0, kCodeBase, 106, 32);
    auto *signaler = cu->dispatch_wf(0, kCodeBase, 106, 32);
    auto *waiter = cu->dispatch_wf(0, kCodeBase + 8, 106, 32);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(signaler, nullptr);
    ASSERT_NE(waiter, nullptr);
    cu->begin_workgroup(0, 0, 3);
    const auto snapshot = util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access);
    for (auto *wave : {first, signaler, waiter}) {
      wave->set_process_id(vmid);
      wave->set_address_space(handle);
      wave->set_vm_access(snapshot);
    }
    auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
    auto observer = std::make_unique<Observer>();
    auto *observed = observer.get();
    ASSERT_TRUE(plugins->add(std::move(observer)));
    if (rebind) {
      cu->set_on_barrier_resolved([cu, plugins, signaler](std::span<amdgpu::Wavefront *>) {
        cu->set_plugin_group(plugins);
        // This request overrides the new observer's vector instruction filter.
        signaler->request_plugin_after_execute();
      });
    }
    cu->write_sgpr(waiter->sgpr_alloc().base, 0);
    cu->step();
    cu->step();
    ASSERT_EQ(waiter->state(), amdgpu::WfState::BARRIER);
    ASSERT_EQ(waiter->pc, kCodeBase + 16);
    // The waiter already decoded the same signal. Completing the group
    // wakes it before the CU checks the last slot's readiness.
    auto &cache = cu->instruction_cache();
    fetch_at(cache, *access, kCodeBase + 8);
    fetch_at(cache, *access, kCodeBase + 8);
    ASSERT_TRUE(cache.matches_granted_window(*access, kCodeBase + 8, words.data() + 2));
    auto &sources = signaler->ensure_memory_wait_scoreboard();
    sources.issue(amdgpu::WaitCounterKind::X);
    ASSERT_TRUE(cu->step());
    EXPECT_EQ(sources.outstanding(amdgpu::WaitCounterKind::X), 0u);
    EXPECT_TRUE(first->workgroup_barrier_complete());
    EXPECT_EQ(first->pc, kCodeBase + 12);
    EXPECT_EQ(signaler->pc, kCodeBase + 12);
    EXPECT_TRUE(signaler->workgroup_barrier_complete());
    EXPECT_FALSE(waiter->workgroup_barrier_complete());
    EXPECT_EQ(waiter->state(), amdgpu::WfState::RUNNING);
    EXPECT_EQ(waiter->pc, kCodeBase + 20);
    EXPECT_EQ(fixture.read_s0(*waiter), 1u);
    EXPECT_EQ(observed->calls, rebind ? 1u : 0u);
    EXPECT_FALSE(signaler->plugin_after_execute_requested());
  }
}

TEST(DecodedInstructionCacheCuTest, WorkerSharesDecodedBranchButChecksEachWavesDependencies) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<DecodeObserver>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));

  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  CuFixture first("first_branch", 1, false, arch), second("second_branch", 1, false, arch);
  using amdgpu::WaitCounterKind;
  for (auto *fixture : {&first, &second}) {
    ASSERT_NE(fixture->cu(), nullptr);
    fixture->cu()->set_plugin_group(plugins);
    fixture->cu()->set_functional_quantum(1);
    fixture->write_program(std::array<uint32_t, 1>{0xbfa20001}); // s_cbranch_scc1 +1
    auto *wave = fixture->launch(1, 0);
    ASSERT_NE(wave, nullptr);
    const bool taken = fixture == &second;
    wave->write_scc(taken);
    auto &wait = wave->ensure_memory_wait_scoreboard();
    if (taken) {
      wait.add({wait.issue(WaitCounterKind::Km),
                kCodeBase - 4,
                ~0ULL,
                {rocjitsu::RegClass::SCC, 0, 1},
                WaitCounterKind::Km,
                0xf});
    }
    wait.issue(WaitCounterKind::X);
    fixture->cu()->run_quantum();
    EXPECT_EQ(wave->pc, kCodeBase + (taken ? 8 : 4));
    EXPECT_EQ(fixture->cu()->memory_wait_diagnostic_count(), taken ? 1u : 0u);
    EXPECT_EQ(wait.outstanding(WaitCounterKind::X), 0u);
  }
  ASSERT_EQ(observed->seen.size(), 2u);
  EXPECT_EQ(observed->seen[0], observed->seen[1]);
}

void check_alternating_kernels(bool distinct_vmids) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<DecodeObserver>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));

  GpuVm gpu_vm;
  CuFixture first("loop_a"), second("loop_b");
  for (auto *fixture : {&first, &second}) {
    ASSERT_NE(fixture->cu(), nullptr);
    fixture->cu()->set_plugin_group(plugins);
    fixture->cu()->set_functional_quantum(1);
    const uint32_t kernel = fixture == &first ? 0 : 1;
    const uint64_t pc = distinct_vmids ? kCodeBase : kCodeBase + kernel * 8192;
    // s_branch -1. With distinct VMIDs even the fetched words are identical.
    const std::array<uint32_t, 2> program{0xbf82ffff, distinct_vmids ? 0u : kernel};
    auto *wave = fixture->launch(1, 0, pc);
    ASSERT_NE(wave, nullptr);
    if (distinct_vmids) {
      const uint32_t vmid = kernel + 1;
      auto code = std::make_shared<ExecutableAddressSpace>(0);
      code->write_program(program);
      ASSERT_TRUE(gpu_vm.register_translated(vmid, code, code));
      fixture->cu()->set_gpu_vm(&gpu_vm);
      wave->set_process_id(vmid);
    } else {
      fixture->write_program(program, pc);
    }
  }

  // Keep both CU-local decodes alive so a missed worker hit is observable.
  first.cu()->step();
  second.cu()->step();
  first.cu()->run_quantum();
  ASSERT_EQ(observed->seen.size(), 3u);
  const auto *local = observed->seen[1];
  const auto *resident = observed->seen[2];
  ASSERT_NE(resident, observed->seen[0]);
  ASSERT_NE(resident, local);
  for (int i = 0; i < 50; ++i) {
    second.cu()->run_quantum();
    ASSERT_EQ(observed->seen.back(), local);
    first.cu()->run_quantum();
    ASSERT_EQ(observed->seen.back(), resident);
  }
  second.cu()->run_quantum();
  second.cu()->run_quantum();
  const auto *promoted = observed->seen.back();
  ASSERT_NE(promoted, local);
  // Each revisit must find the older worker entry on the first quantum.
  for (int i = 0; i < 3; ++i) {
    first.cu()->run_quantum();
    ASSERT_EQ(observed->seen.back(), resident);
    second.cu()->run_quantum();
    ASSERT_EQ(observed->seen.back(), promoted);
  }
  {
    amdgpu::WorkerDecodeCacheScope nested_run;
    second.cu()->run_quantum();
    EXPECT_NE(observed->seen.back(), promoted);
  }
  second.cu()->run_quantum();
  EXPECT_EQ(observed->seen.back(), promoted);
}

TEST(DecodedInstructionCacheCuTest, RetainedArithmeticChecksPartiallyRetiredLdsResults) {
  namespace cdna5 = rocjitsu::cdna5;
  GpuVm vm;
  CuFixture fixture("partial_lds", 1, false, rocjitsu::IsaFamily::Cdna5);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  const auto first = cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 4, .vdst = 0});
  const auto second = cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 4, .vdst = 2});
  const auto third = cdna5::build_vds(cdna5::kDsLoadB32Vds, {.addr = 4, .vdst = 3});
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(
      std::array{first[0], first[1], second[0], second[1], third[0], third[1],
                 cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = 2})[0],
                 cdna5::build_vop2(cdna5::kVMulF32Vop2, {.src0 = 256, .vsrc1 = 2, .vdst = 1})[0],
                 cdna5::build_sopp(cdna5::kSWaitDscntSopp, {.simm16 = 1})[0],
                 cdna5::build_sopp(cdna5::kSWaitDscntSopp)[0]});
  const auto handle = vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  cu->set_gpu_vm(&vm);
  cu->set_functional_quantum(1);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
  wf->set_exec(1);
  wf->set_lds_size(4);
  const auto vgpr = wf->vgpr_alloc().base;
  cu->write_vgpr(vgpr + 4, 0, 0);
  cu->write_vgpr(vgpr + 1, 1, 42);
  auto &state = wf->ensure_memory_wait_scoreboard();
  const auto &shadow = wf->memory_wait_shadow();
  for (unsigned pass = 0; pass < 2; ++pass) {
    wf->pc = kCodeBase;
    wf->lds().write32(wf->lds_base(), pass ? 0x40400000u : 0x40000000u); // 3.0f or 2.0f
    for (unsigned step = 0; step < 4; ++step) {
      ASSERT_EQ(cu->run_quantum().iterations, 1u);
    }
    ASSERT_EQ(wf->pc, kCodeBase + 28);
    EXPECT_EQ(state.outstanding(amdgpu::WaitCounterKind::Ds), 2u);
    EXPECT_FALSE(shadow.test(0));
    EXPECT_TRUE(shadow.test(2));
    EXPECT_TRUE(shadow.test(3));
    // The multiply reads one ready value and one pending value.
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_EQ(cu->memory_wait_diagnostic_count(), pass + 1u);
    EXPECT_EQ(cu->read_vgpr(vgpr + 1, 0), pass ? 0x41100000u : 0x40800000u);
    EXPECT_EQ(cu->read_vgpr(vgpr + 1, 1), 42u);
    EXPECT_FALSE(shadow.test(2));
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_TRUE(shadow.test(3));
    ASSERT_EQ(cu->run_quantum().iterations, 1u);
    EXPECT_TRUE(state.empty());
    EXPECT_FALSE(shadow.test(3));
  }
}

TEST(DecodedInstructionCacheCuTest, AlternatingKernelsKeepTheirOwnHotDecodes) {
  check_alternating_kernels(/*distinct_vmids=*/false);
}

TEST(DecodedInstructionCacheCuTest, AlternatingVmidsAtTheSameEntryKeepTheirOwnHotDecodes) {
  check_alternating_kernels(/*distinct_vmids=*/true);
}

TEST(DecodedInstructionCacheCuTest, DebuggerQuantaLeaveTheWorkerCacheResident) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<DecodeObserver>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));

  CuFixture resident("resident"), debugged("debugged");
  constexpr std::array<uint32_t, 1> loop{0xbf82ffff}; // s_branch -1
  resident.write_program(loop);
  resident.cu()->set_plugin_group(plugins);
  resident.cu()->set_functional_quantum(1);
  ASSERT_NE(resident.launch(1, 0), nullptr);
  resident.cu()->run_quantum();

  constexpr uint64_t debug_pc = kCodeBase + 8192;
  debugged.write_program(loop, debug_pc);
  ASSERT_NE(debugged.launch(1, 0, debug_pc), nullptr);
  debugged.cu()->set_debug_active(true);
  ASSERT_TRUE(debugged.cu()->run_quantum().ran);
  ASSERT_TRUE(debugged.cu()->run_quantum().ran);

  resident.cu()->run_quantum();
  ASSERT_EQ(observed->seen.size(), 2u);
  EXPECT_EQ(observed->seen[0], observed->seen[1]);
}

TEST(DecodedInstructionCacheCuTest, WorkerLeavesReplacementDecodersLocalToEachCu) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  CuFixture builtin("builtin"), replaced("replacement");
  ASSERT_NE(builtin.cu(), nullptr);
  ASSERT_NE(replaced.cu(), nullptr);
  auto decoder = std::make_unique<CountingDecoder>();
  auto *counter = decoder.get();
  replaced.cu()->replace_decoder_for_test(std::move(decoder));
  for (auto *fixture : {&builtin, &replaced}) {
    fixture->cu()->set_functional_quantum(1);
    fixture->write_program(std::array<uint32_t, 1>{s_mov_b32_s0_imm(17)});
    auto *wave = fixture->launch(1, 0);
    ASSERT_NE(wave, nullptr);
    fixture->cu()->run_quantum();
    EXPECT_EQ(fixture->read_s0(*wave), 17u);
  }
  EXPECT_EQ(counter->calls, 1u);
}

TEST(DecodedInstructionCacheCuTest, NestedQuantumAndTargetSwitchPreserveInstructionLegality) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  CuFixture outer("gfx1251", 1, false, arch, ROCJITSU_CODE_TARGET_GFX1251);
  CuFixture inner("gfx1250", 1, false, arch, ROCJITSU_CODE_TARGET_GFX1250);
  ASSERT_NE(outer.cu(), nullptr);
  ASSERT_NE(inner.cu(), nullptr);
  // v_pk_add_f64 v[4:7], v[8:11], v[12:15] requires gfx1251.
  constexpr std::array<uint32_t, 2> program{0xcc4b4004u, 0x1a021908u};
  outer.write_program(program);
  inner.write_program(program);
  outer.cu()->set_functional_quantum(1);
  inner.cu()->set_functional_quantum(1);
  auto *outer_wave = outer.launch(1, 0);
  auto *inner_wave = inner.launch(1, 0);
  ASSERT_NE(outer_wave, nullptr);
  ASSERT_NE(inner_wave, nullptr);
  // Hold a legal decode across the callback.
  outer.cu()->run_quantum();
  ASSERT_EQ(outer_wave->pc, kCodeBase + 8);
  unsigned rejected = 0;
  inner.cu()->set_illegal_inst_handler([&](amdgpu::Wavefront &wave) {
    ++rejected;
    wave.set_debug_halted(true);
    return true;
  });
  class Nested final : public rocjitsu::ExecutionPlugin {
  public:
    Nested(amdgpu::ComputeUnitCore &cu, amdgpu::Wavefront &wave)
        : ExecutionPlugin("nested"), cu_(cu), wave_(wave) {}
    bool observes_before_execute_instruction() const override { return true; }
    void onAmdgpuBeforeExecuteInstruction(uint64_t, const rocjitsu::Instruction &,
                                          amdgpu::Wavefront &) override {
      // Two consecutive quanta would promote the new target to the worker
      // cache if the outer issue allowed another borrower.
      cu_.run_quantum();
      wave_.set_debug_halted(false);
      cu_.run_quantum();
    }

  private:
    amdgpu::ComputeUnitCore &cu_;
    amdgpu::Wavefront &wave_;
  };
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  ASSERT_TRUE(plugins->add(std::make_unique<Nested>(*inner.cu(), *inner_wave)));
  outer.cu()->set_plugin_group(plugins);
  outer_wave->pc = kCodeBase;
  outer.cu()->run_quantum();
  ASSERT_EQ(outer_wave->pc, kCodeBase + sizeof(program));
  ASSERT_EQ(rejected, 2u);
  // Reject the same window before and after promotion to the worker cache.
  for (unsigned i = 0; i < 2; ++i) {
    inner_wave->set_debug_halted(false);
    inner.cu()->run_quantum();
    EXPECT_EQ(rejected, 3u + i);
    EXPECT_EQ(inner_wave->pc, kCodeBase);
  }
}

TEST(DecodedInstructionCacheCuTest, WorkerSeparatesFamiliesWithoutConcreteTargets) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  using rocjitsu::IsaFamily;
  for (auto arch : {IsaFamily::Cdna5, IsaFamily::Cdna4}) {
    CuFixture fixture("family", 1, false, arch);
    ASSERT_NE(fixture.cu(), nullptr);
    fixture.cu()->set_functional_quantum(1);
    // s_clause 1 on CDNA5, s_cbranch_scc1 +1 on CDNA4.
    fixture.write_program(std::array<uint32_t, 1>{0xbf850001});
    auto *wave = fixture.launch(1, 0);
    ASSERT_NE(wave, nullptr);
    wave->write_scc(true);
    for (int i = 0; i < 2; ++i) {
      wave->pc = kCodeBase;
      fixture.cu()->run_quantum();
      EXPECT_EQ(wave->pc, kCodeBase + (arch == IsaFamily::Cdna5 ? 4 : 8));
    }
  }
}

TEST(DecodedInstructionCacheCuTest, ReplacingAnOldWorkerWindowRespectsTheNewDecoder) {
  using rocjitsu::IsaFamily;
  amdgpu::WorkerDecodeCacheScope decode_cache;
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<DecodeObserver>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));
  // Fill the worker's windows with one family. The next promotion reuses the
  // oldest window at the same PC with the same bytes but another decoder.
  constexpr size_t count = amdgpu::WorkerDecodeCacheScope::kMaxResidentKernels;
  for (size_t i = 0; i <= count; ++i) {
    const bool replace = i == count;
    CuFixture fixture("replace", 1, false, replace ? IsaFamily::Cdna4 : IsaFamily::Cdna5);
    ASSERT_NE(fixture.cu(), nullptr);
    fixture.cu()->set_functional_quantum(1);
    if (replace) {
      fixture.cu()->set_plugin_group(plugins);
    }
    const uint64_t pc = kCodeBase + (replace ? 0 : i * 64);
    // s_clause 1 on CDNA5, s_cbranch_scc1 +1 on CDNA4.
    fixture.write_program(std::array<uint32_t, 1>{0xbf850001}, pc);
    auto *wave = fixture.launch(1, 0, pc);
    ASSERT_NE(wave, nullptr);
    wave->write_scc(true);
    for (int j = 0; j < 2; ++j) {
      wave->pc = pc;
      fixture.cu()->run_quantum();
      EXPECT_EQ(wave->pc, pc + (replace ? 8 : 4));
    }
    if (replace) {
      // The first decode is still live in the CU. Promotion on the second
      // quantum must use a different instruction in the worker window.
      ASSERT_EQ(observed->seen.size(), 2u);
      EXPECT_NE(observed->seen[0], observed->seen[1]);
    }
  }
}

TEST(DecodedInstructionCacheCuTest, WorkerReusesLoadButKeepsMemoryAndRetiredStorageLocal) {
  amdgpu::WorkerDecodeCacheScope decode_cache;
  CuFixture first("first_load"), second("second_load");
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<MemoryReuseObserver>();
  auto *observed = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));

  constexpr uint32_t address = 0x400000;
  for (auto *fixture : {&first, &second}) {
    ASSERT_NE(fixture->cu(), nullptr);
    fixture->cu()->set_functional_quantum(1);
    fixture->cu()->set_plugin_group(plugins);
    fixture->write_program(
        cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sbase = 0, .sdata = 4, .imm = 1}));
    const uint32_t value = fixture == &first ? 0x1234 : 0x5678;
    fixture->memory().write32(address, value);
    auto *wave = fixture->launch(1, 0);
    ASSERT_NE(wave, nullptr);
    const auto base = wave->sgpr_alloc().base;
    fixture->cu()->write_sgpr(base, address);
    fixture->cu()->write_sgpr(base + 1, 0);
    fixture->cu()->run_quantum();
    EXPECT_EQ(fixture->cu()->read_sgpr(base + 4), value);
  }
  ASSERT_EQ(observed->instructions.size(), 2u);
  EXPECT_EQ(observed->instructions[0], observed->instructions[1]);
  ASSERT_EQ(observed->prepared_states.size(), 2u);
  EXPECT_NE(observed->prepared_states[0], observed->prepared_states[1]);
}

TEST(DecodedInstructionCacheCuTest, ScalarMemoryReusesDecodeAndStateWithCurrentAddress) {
  CuFixture fixture("decoded_scalar_memory", 2);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>();
  CountingDecoder *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<MemoryReuseObserver>();
  MemoryReuseObserver *observed = observer.get();
  plugins->add(std::move(observer));
  fixture.cu()->set_plugin_group(plugins);
  const std::array<uint32_t, 2> load =
      cdna4::build_smem(cdna4::kSLoadDwordSmem, {.sbase = 0, .sdata = 4, .imm = 1});
  fixture.write_program(load);
  const std::array<amdgpu::Wavefront *, 2> waves{fixture.launch(1, 0), fixture.launch(1, 1)};
  ASSERT_NE(waves[0], nullptr);
  ASSERT_NE(waves[1], nullptr);
  ASSERT_NE(waves[0]->sgpr_alloc().base, waves[1]->sgpr_alloc().base);

  for (uint32_t pass = 0; pass < 6; ++pass) {
    for (uint32_t index = 0; index < waves.size(); ++index) {
      amdgpu::Wavefront &wave = *waves[index];
      const uint64_t address = 0x400000 + pass * 256 + index * 64;
      fixture.memory().write32(address, 0x12340000 + pass * 2 + index);
      fixture.cu()->write_sgpr(wave.sgpr_alloc().base, static_cast<uint32_t>(address));
      fixture.cu()->write_sgpr(wave.sgpr_alloc().base + 1, 0);
      fixture.cu()->write_sgpr(wave.sgpr_alloc().base + 4, 0xdeadbeef);
      wave.pc = kCodeBase;
    }
    fixture.cu()->step();
    for (uint32_t index = 0; index < waves.size(); ++index) {
      const amdgpu::Wavefront &wave = *waves[index];
      ASSERT_EQ(wave.pc, kCodeBase + 8);
      EXPECT_EQ(fixture.cu()->read_sgpr(wave.sgpr_alloc().base + 4), 0x12340000 + pass * 2 + index);
      EXPECT_EQ(wave.wait_counters().lgkmcnt, 0u);
    }
  }
  EXPECT_EQ(counter->calls, 1u);
  EXPECT_EQ(observed->before_count, 12u);
  ASSERT_EQ(observed->prepared_states.size(), 12u);
  ASSERT_NE(observed->prepared_states.front(), nullptr);
  for (size_t issue = 1; issue < observed->prepared_states.size(); ++issue) {
    EXPECT_EQ(observed->instructions[issue], observed->instructions.front());
    EXPECT_EQ(observed->prepared_states[issue], observed->prepared_states.front());
  }
}

TEST(DecodedInstructionCacheCuTest, TensorDmaResamplesDescriptorsAndClearsMaskedBytes) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  CuFixture fixture("decoded_tensor_memory", 1, false, arch);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  auto decoder = std::make_unique<CountingDecoder>(arch);
  auto *counter = decoder.get();
  cu->replace_decoder_for_test(std::move(decoder));
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<MemoryReuseObserver>();
  auto *seen = observer.get();
  ASSERT_TRUE(plugins->add(std::move(observer)));
  cu->set_plugin_group(plugins);

  // tensor_load_to_lds followed by tensor_store_from_lds, both using D0 in
  // s[0:3], D1 in s[12:19], and null D2 and D3.
  fixture.write_program(std::array<uint32_t, 6>{0xd0710001u, 0x7c000000u, 0x7c7c0c00u, 0xd0714001u,
                                                0x7c000000u, 0x7c7c0c00u});
  auto *wave = fixture.launch(1, 0);
  ASSERT_NE(wave, nullptr);
  wave->set_lds_size(256);
  const auto s = wave->sgpr_alloc().base;
  for (uint32_t offset : {1u, 3u, 18u, 19u}) {
    cu->write_sgpr(s + offset, 0);
  }
  cu->write_sgpr(s, 1);
  cu->write_sgpr(s + 12, 2u << 16); // i32
  cu->write_sgpr(s + 14, 1u << 16); // One tensor row.
  cu->write_sgpr(s + 15, 2u << 16); // Two tile columns.
  cu->write_sgpr(s + 16, 1);        // One tile row.
  cu->write_sgpr(s + 17, 2);        // Row stride in elements.
  for (uint32_t width : {2u, 1u, 0u, 2u}) {
    SCOPED_TRACE(width);
    const uint32_t address = 0x400000 + width * 16;
    fixture.memory().write32(address, 3 + width);
    fixture.memory().write32(address + 4, 7 + width);
    cu->write_sgpr(s + 2, address);
    cu->write_sgpr(s + 13, width << 16);
    wave->pc = kCodeBase;
    cu->step();
    ASSERT_EQ(wave->pc, kCodeBase + 12);
    const uint32_t first = width > 0 ? 3 + width : 0;
    const uint32_t second = width > 1 ? 7 + width : 0;
    EXPECT_EQ(wave->lds().read32(wave->lds_base()), first);
    EXPECT_EQ(wave->lds().read32(wave->lds_base() + 4), second);

    // The store shares CU scratch with the compact load but uses the
    // explicit element list. Publish both columns, including masked zeros.
    cu->write_sgpr(s + 2, address + 8);
    cu->write_sgpr(s + 13, 2u << 16);
    cu->step();
    ASSERT_EQ(wave->pc, kCodeBase + 24);
    EXPECT_EQ(fixture.memory().read32(address + 8), first);
    EXPECT_EQ(fixture.memory().read32(address + 12), second);
    EXPECT_TRUE(wave->wait_counters().empty());
  }
  EXPECT_EQ(counter->calls, 2u);
  EXPECT_EQ(seen->before_count, 8u);
  ASSERT_EQ(seen->prepared_states.size(), 8u);
  ASSERT_NE(seen->prepared_states.front(), nullptr);
  for (const auto *state : seen->prepared_states) {
    EXPECT_EQ(state, seen->prepared_states.front());
  }
}

TEST(DecodedInstructionCacheCuTest, ADeferredTensorOwnsItsDecodeAndPayloadAcrossOtherWaves) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  constexpr uint32_t kLocal = 0x100, kDeferred = 0x104, kOther = 0x108;
  rocjitsu::test::AsyncVmHarness owner;
  auto memory = std::make_shared<rocjitsu::test::AsyncVmMemory>(*owner.owner, 0x200, kDeferred,
                                                                kDeferred + 4);
  // tensor_load_to_lds s[0:3], s[12:19] followed by s_nop.
  constexpr std::array<uint32_t, 4> code{0xd0710001u, 0x7c000000u, 0x7c7c0c00u, kSNop};
  constexpr std::array<uint32_t, 4> values{11, 22, 33, 44};
  memory->store(0, std::as_bytes(std::span(code)));
  memory->store(kLocal, std::as_bytes(std::span(values)));
  GpuVm vm;
  const auto handle = vm.register_translated(7, memory, memory);
  ASSERT_TRUE(handle);
  CuFixture fixture("decoded_tensor_retry", 2, false, arch);
  auto *cu = fixture.cu();
  ASSERT_NE(cu, nullptr);
  cu->set_gpu_vm(&vm);
  auto decoder = std::make_unique<CountingDecoder>(arch);
  auto *counter = decoder.get();
  cu->replace_decoder_for_test(std::move(decoder));
  auto prepare = [&](amdgpu::Wavefront &wave) {
    wave.set_process_id(7);
    wave.set_address_space(handle);
    wave.set_lds_base(cu->allocate_lds(256));
    wave.set_lds_size(256);
    const auto s = wave.sgpr_alloc().base;
    // One row of two dwords.
    const std::array<uint32_t, 4> d0{1, 0, kOther, 0};
    const std::array<uint32_t, 8> d1{2u << 16, 2u << 16, 1u << 16, 2u << 16, 1, 2, 0, 0};
    for (uint32_t i = 0; i < d0.size(); ++i) {
      cu->write_sgpr(s + i, d0[i]);
    }
    for (uint32_t i = 0; i < d1.size(); ++i) {
      cu->write_sgpr(s + 12 + i, d1[i]);
    }
  };
  auto *wave = fixture.launch(1, 0, 0);
  ASSERT_NE(wave, nullptr);
  prepare(*wave);
  cu->step();
  ASSERT_EQ(wave->lds().read32(wave->lds_base()), values[2]);
  ASSERT_EQ(wave->lds().read32(wave->lds_base() + 4), values[3]);

  wave->pc = 0;
  cu->write_sgpr(wave->sgpr_alloc().base + 2, kLocal);
  cu->step();
  ASSERT_EQ(counter->calls, 1u);
  ASSERT_EQ(wave->state(), amdgpu::WfState::VM_RETRY);
  // The first dword is staged and the second is pending. A retry must
  // preserve the staged value even if its source and the CU scratch change.
  constexpr std::array<uint32_t, 1> changed{55};
  memory->store(kLocal, std::as_bytes(std::span(changed)));
  auto *other = fixture.launch(1, 1, 0);
  ASSERT_NE(other, nullptr);
  prepare(*other);
  cu->step();
  EXPECT_EQ(counter->calls, 2u);
  EXPECT_EQ(other->lds().read32(other->lds_base()), values[2]);
  EXPECT_EQ(other->lds().read32(other->lds_base() + 4), values[3]);
  EXPECT_EQ(wave->lds().read32(wave->lds_base()), values[2]);
  EXPECT_EQ(wave->lds().read32(wave->lds_base() + 4), values[3]);
  ASSERT_TRUE(owner.engine.step());
  cu->step();
  EXPECT_EQ(wave->lds().read32(wave->lds_base()), values[0]);
  EXPECT_EQ(wave->lds().read32(wave->lds_base() + 4), values[1]);
  EXPECT_TRUE(wave->wait_counters().empty());
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->read_effects, 1u);
}

TEST(DecodedInstructionCacheCuTest, FlatMemoryReusesCurrentExecDataAndRoute) {
  CuFixture fixture("decoded_flat_memory");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>();
  CountingDecoder *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<MemoryReuseObserver>();
  MemoryReuseObserver *observed = observer.get();
  plugins->add(std::move(observer));
  fixture.cu()->set_plugin_group(plugins);
  constexpr uint64_t kSharedBase = 0x0001'0000'0000'0000ULL;
  fixture.cu()->set_apertures(kSharedBase, kSharedBase + 0xffff, 0, 0);
  const std::array<uint32_t, 2> store = cdna4::build_flat(
      cdna4::kFlatStoreDwordFlat, {.seg = 0, .addr = 0, .data = 2, .saddr = 0x7f});
  const std::array<uint32_t, 2> load =
      cdna4::build_flat(cdna4::kFlatLoadDwordFlat, {.seg = 0, .addr = 0, .saddr = 0x7f, .vdst = 4});
  const uint32_t wait = cdna4::build_sopp(cdna4::kSWaitcntSopp, {.simm16 = 0})[0];
  fixture.write_program(std::array<uint32_t, 6>{store[0], store[1], wait, load[0], load[1], wait});
  amdgpu::Wavefront *wave = fixture.launch(1, 0);
  ASSERT_NE(wave, nullptr);
  wave->set_lds_base(128);
  wave->set_lds_size(4096);
  constexpr std::array<uint64_t, 5> masks{0x5, 0x3, 0, 0xa, 1};
  constexpr std::array<bool, 5> local{false, true, true, false, true};
  for (uint32_t pass = 0; pass < masks.size(); ++pass) {
    SCOPED_TRACE(pass);
    wave->set_exec(masks[pass]);
    for (uint32_t lane = 0; lane < wave->wf_size(); ++lane) {
      const uint32_t offset = pass * 256 + lane * 4;
      const uint64_t address = (local[pass] ? kSharedBase : 0x400000) + offset;
      fixture.cu()->write_vgpr(wave->vgpr_alloc().base, lane, static_cast<uint32_t>(address));
      fixture.cu()->write_vgpr(wave->vgpr_alloc().base + 1, lane,
                               static_cast<uint32_t>(address >> 32));
      fixture.cu()->write_vgpr(wave->vgpr_alloc().base + 2, lane, 1000 * pass + lane);
      fixture.cu()->write_vgpr(wave->vgpr_alloc().base + 4, lane, 0xdeadbeef);
      if (local[pass]) {
        wave->lds().write32(wave->lds_base() + offset, 0xcccccccc);
      } else {
        fixture.memory().write32(address, 0xcccccccc);
      }
    }
    // A replay of the preceding store during EXEC-zero would overwrite these
    // sentinels, even though this issue's addresses have all changed.
    if (masks[pass] == 0) {
      for (uint32_t lane = 0; lane < wave->wf_size(); ++lane) {
        wave->lds().write32(wave->lds_base() + (pass - 1) * 256 + lane * 4, 0xabababab);
      }
    }
    wave->pc = kCodeBase;
    fixture.cu()->step();
    ASSERT_EQ(wave->pc, kCodeBase + 8);
    fixture.cu()->step(); // Retire the store before issuing the dependent load.
    ASSERT_EQ(wave->pc, kCodeBase + 12);
    fixture.cu()->step();
    ASSERT_EQ(wave->pc, kCodeBase + 20);
    fixture.cu()->step(); // Clear the load's dependency before changing the next issue's inputs.
    ASSERT_EQ(wave->pc, kCodeBase + 24);
    for (uint32_t lane = 0; lane < wave->wf_size(); ++lane) {
      const bool active = (masks[pass] & (uint64_t{1} << lane)) != 0;
      EXPECT_EQ(fixture.cu()->read_vgpr(wave->vgpr_alloc().base + 4, lane),
                active ? 1000 * pass + lane : 0xdeadbeef);
      if (local[pass]) {
        EXPECT_EQ(wave->lds().read32(wave->lds_base() + pass * 256 + lane * 4),
                  active ? 1000 * pass + lane : 0xcccccccc);
        if (masks[pass] == 0) {
          EXPECT_EQ(wave->lds().read32(wave->lds_base() + (pass - 1) * 256 + lane * 4), 0xabababab);
        }
      }
    }
    EXPECT_EQ(wave->wait_counters().vmcnt, 0u);
    EXPECT_EQ(wave->wait_counters().lgkmcnt, 0u);
    ASSERT_EQ(observed->routes.size(), 2 * (pass + 1));
    if (masks[pass]) {
      const amdgpu::MemoryRoute expected =
          local[pass] ? amdgpu::MemoryRoute::LOCAL : amdgpu::MemoryRoute::GLOBAL;
      EXPECT_EQ(observed->routes[2 * pass], expected);
      EXPECT_EQ(observed->routes[2 * pass + 1], expected);
    }
  }
  EXPECT_EQ(counter->calls, 4u); // Store, load, and the two distinct fetched wait windows.
  EXPECT_EQ(observed->before_count, 10u);
  ASSERT_EQ(observed->prepared_states.size(), 10u);
  for (size_t issue = 2; issue < observed->prepared_states.size(); ++issue) {
    EXPECT_EQ(observed->instructions[issue], observed->instructions[issue % 2]);
    EXPECT_EQ(observed->prepared_states[issue], observed->prepared_states[issue % 2]);
  }
}

TEST(DecodedInstructionCacheCuTest, MaskedLdsDirectLoadPreservesWarmDecodeAndState) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna3;
  CuFixture fixture("decoded_lds_direct", 1, false, arch);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>(arch);
  CountingDecoder *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  auto plugins = std::make_shared<rocjitsu::ExecutionPluginGroup>(rocjitsu::PluginSinkConfig{});
  auto observer = std::make_unique<MemoryReuseObserver>(rocjitsu::plugins::InstructionFamily::Lds);
  MemoryReuseObserver *observed = observer.get();
  plugins->add(std::move(observer));
  fixture.cu()->set_plugin_group(plugins);
  fixture.write_program(
      rocjitsu::rdna3::build_ldsdir(rocjitsu::rdna3::kLdsDirectLoadLdsdir, {.vdst = 4}));
  auto *wave = fixture.launch(1, 0);
  ASSERT_NE(wave, nullptr);
  wave->set_lds_base(128);
  wave->set_lds_size(4096);
  constexpr std::array<uint64_t, 4> masks{1, 1, 0, 1};
  size_t expected_routes = 0;
  for (uint32_t pass = 0; pass < masks.size(); ++pass) {
    SCOPED_TRACE(pass);
    const uint32_t offset = pass * 4;
    const uint32_t value = 100 + pass;
    wave->set_exec(masks[pass]);
    wave->set_m0((2u << 16) | offset);
    wave->lds().write32(wave->lds_base() + offset, value);
    for (uint32_t lane = 0; lane < wave->wf_size(); ++lane) {
      fixture.cu()->write_vgpr(wave->vgpr_alloc().base + 4, lane, 0xdeadbeef);
    }
    wave->pc = kCodeBase;
    fixture.cu()->step();
    EXPECT_EQ(wave->pc, kCodeBase + 4);
    EXPECT_EQ(counter->calls, 1u);
    for (uint32_t lane = 0; lane < wave->wf_size(); ++lane) {
      EXPECT_EQ(fixture.cu()->read_vgpr(wave->vgpr_alloc().base + 4, lane),
                masks[pass] && lane < 4 ? value : 0xdeadbeef);
    }
    EXPECT_EQ(wave->wait_counters().expcnt, 0u);
    expected_routes += masks[pass] != 0;
    EXPECT_EQ(observed->routes.size(), expected_routes);
  }
  EXPECT_EQ(observed->before_count, 4u);
  ASSERT_EQ(observed->prepared_states.size(), 4u);
  ASSERT_NE(observed->prepared_states[0], nullptr);
  EXPECT_EQ(observed->prepared_states[1], observed->prepared_states[0]);
  EXPECT_EQ(observed->prepared_states[2], nullptr);
  EXPECT_EQ(observed->prepared_states[3], observed->prepared_states[0]);
  for (const auto *instruction : observed->instructions) {
    EXPECT_EQ(instruction, observed->instructions[0]);
  }
  for (const auto route : observed->routes) {
    EXPECT_EQ(route, amdgpu::MemoryRoute::LOCAL);
  }
}

TEST(DecodedInstructionCacheCuTest, IdenticalEncodingsAtDifferentPcsUseCurrentBranchPc) {
  CuFixture fixture("decoded_relocated_loop");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>();
  auto *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  const std::array<uint32_t, 2> program{0xBE800001u, 0xBF82FFFEu};
  constexpr uint64_t other_base = kCodeBase + 0x10010;
  fixture.write_program(program);
  fixture.write_program(program, other_base);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  for (uint32_t value = 1; value <= 4; ++value) {
    const uint64_t base = value % 2 ? kCodeBase : other_base;
    wf->pc = base;
    fixture.cu()->write_sgpr(wf->sgpr_alloc().base + 1, value * 19);
    fixture.cu()->step();
    EXPECT_EQ(fixture.read_s0(*wf), value * 19);
    fixture.cu()->step();
    EXPECT_EQ(wf->pc, base);
  }
  EXPECT_EQ(counter->calls, 2u);
}

TEST(DecodedInstructionCacheCuTest, ContiguousScalarAndVectorLoopsReuseAfterWarmup) {
  for (bool vector : {false, true}) {
    SCOPED_TRACE(vector);
    for (unsigned count : {64, 128}) {
      SCOPED_TRACE(count);
      CuFixture fixture("decoded_contiguous_loop");
      ASSERT_FALSE(::testing::Test::HasFatalFailure());
      auto decoder = std::make_unique<CountingDecoder>();
      auto *counter = decoder.get();
      fixture.cu()->replace_decoder_for_test(std::move(decoder));
      std::vector<uint32_t> program(count + 1);
      for (unsigned i = 0; i < count; ++i) {
        // Distinct four-byte moves of inline constants 0..63 into s0/s1 or v0/v1.
        program[i] = vector ? (0x7e000200u | ((i / 64) << 17) | (128 + i % 64))
                            : (0xbe800000u | ((i / 64) << 16) | (128 + i % 64));
      }
      program[count] = 0xbf820000u | static_cast<uint16_t>(-static_cast<int>(count) - 1);
      fixture.write_program(program);
      auto *wf = fixture.launch(1, 0);
      ASSERT_NE(wf, nullptr);
      for (unsigned pass = 0; pass < 4; ++pass) {
        for (unsigned i = 0; i <= count; ++i) {
          fixture.cu()->step();
        }
        ASSERT_EQ(wf->pc, kCodeBase);
        EXPECT_EQ(counter->calls, count + 1);
        if (vector) {
          for (unsigned reg = 0; reg < count / 64; ++reg) {
            for (unsigned lane = 0; lane < 64; ++lane) {
              EXPECT_EQ(fixture.cu()->read_vgpr(wf->vgpr_alloc().base + reg, lane), 63u);
            }
          }
        } else {
          for (unsigned reg = 0; reg < count / 64; ++reg) {
            EXPECT_EQ(fixture.cu()->read_sgpr(wf->sgpr_alloc().base + reg), 63u);
          }
        }
      }
    }
  }
}

TEST(DecodedInstructionCacheTest, EveryFetchedWordParticipatesInReuse) {
  CountingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  {
    auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
    ASSERT_FALSE(decoded.failed());
    cache.return_completed(kCodeBase, 7, words, decoded);
  }
  unsigned calls = 1;
  ASSERT_EQ(decoder.calls, calls);
  for (unsigned word = 0; word < words.size(); ++word) {
    ++words[word];
    for (unsigned repeat = 0; repeat < 2; ++repeat) {
      auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
      ASSERT_FALSE(decoded.failed());
      cache.return_completed(kCodeBase, 7, words, decoded);
    }
    EXPECT_EQ(decoder.calls, ++calls);
  }
}

TEST(DecodedInstructionCacheTest, FailedReplacementReportsToTheCurrentSink) {
  CountingDecoder decoder(rocjitsu::IsaFamily::Cdna5);
  amdgpu::DecodedInstructionCache cache;
  using Words = std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords>;
  const Words valid{kSNop};
  const Words invalid{0xffffffffu};
  util::StringDiagnostic first, second;

  auto resident = cache.decode(decoder, kCodeBase, 7, valid, first.emitter());
  ASSERT_TRUE(resident.succeeded());
  cache.return_completed(kCodeBase, 7, valid, resident);
  EXPECT_TRUE(cache.decode(decoder, kCodeBase, 7, invalid, second.emitter()).failed());
  EXPECT_EQ(second.message(), "Invalid instruction opcode: FFFFFFFF");
  EXPECT_TRUE(first.message().empty());
  EXPECT_TRUE(cache.decode(decoder, kCodeBase, 7, valid, first.emitter()).succeeded());
  EXPECT_EQ(decoder.calls, 2u);
}

TEST(DecodedInstructionCacheTest, LargeLoopWarmsAndRelocatesFromAHighSlot) {
  using Cache = amdgpu::DecodedInstructionCache;
  using Words = std::array<uint32_t, Cache::kNumWords>;
  CountingDecoder decoder;
  Cache cache;
  auto issue = [&](uint64_t pc, const Words &words) {
    auto decoded = cache.decode(decoder, pc, 7, words, {});
    ASSERT_TRUE(decoded.succeeded());
    ASSERT_NE(decoded.value()->src_operand(0), nullptr);
    EXPECT_EQ(decoded.value()->src_operand(0)->const_value(), words[1]);
    cache.return_completed(pc, 7, words, decoded);
  };

  // Keep one primary hit in flight while the table grows underneath it.
  constexpr unsigned count = Cache::kMaxEntries / 2;
  constexpr uint32_t mov = 0xBE8000FFu; // s_mov_b32 s0, literal
  constexpr uint64_t last = kCodeBase + (count - 1) * 8;
  const Words outer{mov, count};
  issue(last, outer);
  auto held = cache.decode(decoder, last, 7, outer, {});
  ASSERT_TRUE(held.succeeded());
  ASSERT_EQ(decoder.calls, 1u);

  // Two words per instruction. The loop fits only after the table grows.
  auto run_loop = [&] {
    for (unsigned i = 0; i < count; ++i) {
      issue(kCodeBase + i * 8, Words{mov, i});
    }
  };
  for (unsigned pass = 0; pass < 6; ++pass) {
    run_loop();
  }
  const auto warm_calls = decoder.calls;
  EXPECT_GT(warm_calls, count + 1);
  run_loop();
  EXPECT_EQ(decoder.calls, warm_calls);

  // Restore the held instruction at the last PC in the loop. Truncating the
  // index to eight bits would miss when it moves to the first slot.
  cache.return_completed(last, 7, outer, held);
  issue(kCodeBase, outer);
  EXPECT_EQ(decoder.calls, warm_calls);
  cache.clear();
  issue(kCodeBase, outer);
  EXPECT_EQ(decoder.calls, warm_calls + 1);

  // The first miss allocates the small table. The next lookup must not
  // follow a hint into the old, larger table.
  issue(last, Words{mov, count - 1});
  EXPECT_EQ(decoder.calls, warm_calls + 2);
}

TEST(DecodedInstructionCacheTest, DistinctLiteralsRemainCorrectAfterEviction) {
  CountingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  constexpr unsigned working_set = 2 * amdgpu::DecodedInstructionCache::kMaxEntries;
  for (unsigned pass = 0; pass < 2; ++pass) {
    for (unsigned literal = 0; literal < working_set; ++literal) {
      const std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{
          0xBE8000FFu, literal}; // s_mov_b32 s0, literal.
      unsigned calls = 0;
      for (unsigned repeat = 0; repeat < 2; ++repeat) {
        auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
        ASSERT_FALSE(decoded.failed());
        if (repeat == 0) {
          calls = decoder.calls;
        } else {
          EXPECT_EQ(decoder.calls, calls);
        }
        const auto *source = decoded.value()->src_operand(0);
        ASSERT_NE(source, nullptr);
        EXPECT_EQ(source->const_value(), literal);
        cache.return_completed(kCodeBase, 7, words, decoded);
      }
    }
  }
}

TEST(DecodedInstructionCacheCuTest, RewrittenLiteralAndDebuggerBypassUseFreshDecodes) {
  CuFixture fixture("decoded_literal");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>();
  auto *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  fixture.write_program(std::array<uint32_t, 3>{0xBE8000FFu, 17u, kSEndpgm});
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 17u);

  fixture.memory().write32(kCodeBase + 4, 29u);
  wf->pc = kCodeBase;
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 17u);
  EXPECT_EQ(counter->calls, 1u);

  fixture.cu()->instruction_cache().invalidate_all();
  wf->pc = kCodeBase;
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 29u);
  EXPECT_EQ(counter->calls, 2u);

  fixture.cu()->set_debug_active(true);
  fixture.memory().write32(kCodeBase + 4, 43u);
  wf->pc = kCodeBase;
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 43u);
  fixture.cu()->set_debug_active(false);
  wf->pc = kCodeBase;
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 43u);
  EXPECT_EQ(counter->calls, 4u);
}

TEST(DecodedInstructionCacheCuTest, VectorReadsCurrentExecAcrossDispatches) {
  CuFixture fixture("decoded_vector", 2);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto decoder = std::make_unique<CountingDecoder>();
  auto *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  // v_mov_b32_e32 v0, v1; s_branch -2.
  fixture.write_program(std::array<uint32_t, 2>{0x7E000301u, 0xBF82FFFEu});
  for (unsigned dispatch = 1; dispatch <= 3; ++dispatch) {
    auto *wf = fixture.launch(dispatch, dispatch);
    ASSERT_NE(wf, nullptr);
    const auto base = wf->vgpr_alloc().base;
    for (uint64_t mask : {~uint64_t{0}, uint64_t{0}, uint64_t{0x3333333333333333}}) {
      wf->set_exec(mask);
      for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
        fixture.cu()->write_vgpr(base, lane, 0xDEAD0000u + lane);
        fixture.cu()->write_vgpr(base + 1, lane, dispatch * 1000 + lane);
      }
      fixture.cu()->step();
      ASSERT_EQ(wf->pc, kCodeBase + 4);
      for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
        EXPECT_EQ(fixture.cu()->read_vgpr(base, lane),
                  ((mask >> lane) & 1) ? dispatch * 1000 + lane : 0xDEAD0000u + lane);
      }
      fixture.cu()->step();
      ASSERT_EQ(wf->pc, kCodeBase);
    }
    wf->halt();
  }
  EXPECT_EQ(counter->calls, 2u);
}

TEST(DecodedInstructionCacheCuTest, DppDelegatesReadCurrentRegistersAndRestoreAcrossWaves) {
  CuFixture fixture("decoded_dpp", 2);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto *wf0 = fixture.launch(1, 0);
  auto *wf1 = fixture.launch(1, 1);
  ASSERT_NE(wf0, nullptr);
  ASSERT_NE(wf1, nullptr);
  ASSERT_NE(wf0->vgpr_alloc().base, wf1->vgpr_alloc().base);
  CountingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  // v_mov_b32 v0, v1 with DPP quad permutation [1, 0, 3, 2].
  rocjitsu::cdna4::Vop1VopDppMachineInst raw{};
  raw.src0 = amdgpu::SRC_DPP;
  raw.op = rocjitsu::cdna4::kVMovB32Vop1;
  raw.encoding = rocjitsu::cdna4::encoding::kVop1 >> 2;
  raw.vdst = 0;
  raw.vsrc0 = 1;
  raw.dpp_ctrl = 0xB1;
  raw.bound_ctrl = 1;
  raw.bank_mask = 0xF;
  raw.row_mask = 0xF;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{};
  std::memcpy(words.data(), &raw, sizeof(raw));
  const rocjitsu::Instruction *identity = nullptr;
  for (unsigned repeat = 1; repeat <= 4; ++repeat) {
    for (auto *wf : {wf0, wf1}) {
      for (uint64_t mask : {~uint64_t{0}, uint64_t{0}, uint64_t{0x3333333333333333}}) {
        const auto base = wf->vgpr_alloc().base;
        const auto value = repeat * 1000 + base;
        wf->set_exec(mask);
        for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
          fixture.cu()->write_vgpr(base, lane, 0xDEAD0000u + lane);
          fixture.cu()->write_vgpr(base + 1, lane, value + lane);
        }
        auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
        ASSERT_FALSE(decoded.failed());
        if (!identity) {
          identity = decoded.value().get();
        }
        EXPECT_EQ(decoded.value().get(), identity);
        ASSERT_TRUE(fixture.cu()->execute_instruction(decoded.value().get(), *wf).succeeded());
        EXPECT_EQ(decoded.value()->src_operand(0)->delegate(), nullptr);
        for (unsigned lane = 0; lane < wf->wf_size(); ++lane) {
          EXPECT_EQ(fixture.cu()->read_vgpr(base, lane),
                    ((mask >> lane) & 1) ? value + (lane ^ 1u) : 0xDEAD0000u + lane);
        }
        cache.return_completed(kCodeBase, 7, words, decoded);
      }
    }
  }
  EXPECT_EQ(decoder.calls, 1u);
}

TEST(DecodedInstructionCacheTest, InFlightOwnershipPreventsReuse) {
  CountingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  std::unique_ptr<rocjitsu::Instruction> in_flight;
  {
    auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
    ASSERT_FALSE(decoded.failed());
    in_flight = std::move(decoded.value());
    cache.return_completed(kCodeBase, 7, words, decoded);
  }
  auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
  ASSERT_FALSE(decoded.failed());
  EXPECT_NE(decoded.value().get(), in_flight.get());
  EXPECT_EQ(decoder.calls, 2u);
}

TEST(DecodedInstructionCacheTest, OverlappingPrimaryHitsRestoreTheirOwnKeys) {
  CountingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  using Words = std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords>;
  const Words first{0xBE8000FFu, 11}; // s_mov_b32 s0, literal
  const Words second{0xBE8000FFu, 22};
  auto take = [&](const Words &words) { return cache.decode(decoder, kCodeBase, 7, words, {}); };
  auto put = [&](const Words &words, rocjitsu::DecodeResult &decoded) {
    cache.return_completed(kCodeBase, 7, words, decoded);
  };

  auto outer = take(first);
  ASSERT_TRUE(outer.succeeded());
  put(first, outer);
  outer = take(first);
  ASSERT_TRUE(outer.succeeded());

  EXPECT_TRUE(cache.can_repeat_primary(*outer.value(), first));
  auto inner = take(second);
  ASSERT_TRUE(inner.succeeded());
  put(second, inner);
  inner = take(second);
  ASSERT_TRUE(inner.succeeded());
  ASSERT_EQ(decoder.calls, 2u);

  EXPECT_FALSE(cache.can_repeat_primary(*outer.value(), first));
  EXPECT_TRUE(cache.can_repeat_primary(*inner.value(), second));
  // Both instructions are out and the slot still holds the second key.
  put(first, outer);
  outer = take(first);
  ASSERT_TRUE(outer.succeeded());
  EXPECT_EQ(outer.value()->src_operand(0)->const_value(), 11u);
  put(second, inner);
  inner = take(second);
  ASSERT_TRUE(inner.succeeded());
  EXPECT_EQ(inner.value()->src_operand(0)->const_value(), 22u);
  EXPECT_EQ(decoder.calls, 2u);

  cache.clear();
  EXPECT_FALSE(cache.can_repeat_primary(*inner.value(), second));
  put(second, inner);
  EXPECT_TRUE(inner.succeeded());
}

// Fails every execution: first with a detail, then with an encoding error that carries none.
class FailingDecoder final : public rocjitsu::Decoder {
public:
  class Failing final : public rocjitsu::Instruction {
  public:
    Failing() : Instruction("failing", &execute_failing) { size_ = 4; }
  };

  static void execute_failing(rocjitsu::Instruction &, void *wave) {
    auto &wf = *static_cast<amdgpu::Wavefront *>(wave);
    if (std::exchange(with_detail, false)) {
      wf.report_instruction_execution_error(
          amdgpu::InstructionExecutionError::UnsupportedOperandValue, "first-failure-detail");
      return;
    }
    wf.report_instruction_execution_error(
        amdgpu::InstructionExecutionError::InvalidInstructionEncoding);
  }

  rocjitsu::DecodeResult decode(const rj_code_binary_inst_t *,
                                const rocjitsu::DecodeErrorEmitter &) override {
    ++calls;
    return std::unique_ptr<rocjitsu::Instruction>(new Failing);
  }
  size_t max_instruction_words() const override { return 4; }

  unsigned calls = 0;
  static inline bool with_detail = true;
};

TEST(DecodedInstructionCacheCuTest, FailureDetailDoesNotOutlivePreviousFailure) {
  CuFixture fixture("failure_detail");
  auto decoder = std::make_unique<FailingDecoder>();
  auto *counter = decoder.get();
  fixture.cu()->replace_decoder_for_test(std::move(decoder));
  FailingDecoder::with_detail = true;
  fixture.write_program(std::array<uint32_t, 1>{kSNop});
  ASSERT_NE(fixture.launch(1, 0), nullptr);

  testing::internal::CaptureStderr();
  fixture.cu()->step();
  const std::string first_warning = testing::internal::GetCapturedStderr();
  EXPECT_NE(first_warning.find("first-failure-detail"), std::string::npos) << first_warning;
  // The next failure has no detail of its own and must not report the first one's.
  ASSERT_NE(fixture.launch(1, 0), nullptr);
  testing::internal::CaptureStderr();
  fixture.cu()->step();
  const std::string warning = testing::internal::GetCapturedStderr();
  EXPECT_NE(warning.find("could not execute failing"), std::string::npos) << warning;
  EXPECT_EQ(warning.find("first-failure-detail"), std::string::npos) << warning;
  EXPECT_EQ(counter->calls, 2u) << "failed instructions must be decoded again";
}

// An external decoder may return an instruction whose raw encoding points into
// the caller's words.
class BorrowingDecoder final : public rocjitsu::Decoder {
public:
  class Borrowed final : public rocjitsu::Instruction {
  public:
    explicit Borrowed(const uint32_t *words) : Instruction("borrowed", nullptr) {
      raw_encoding_ = words;
      size_ = 4;
    }
  };

  rocjitsu::DecodeResult decode(const rj_code_binary_inst_t *words,
                                const rocjitsu::DecodeErrorEmitter &) override {
    ++calls;
    return std::unique_ptr<rocjitsu::Instruction>(new Borrowed(words));
  }
  size_t max_instruction_words() const override { return 4; }

  unsigned calls = 0;
};

TEST(DecodedInstructionCacheTest, BorrowedEncodingIsNotRetainedAcrossIssues) {
  BorrowingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  {
    auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
    ASSERT_FALSE(decoded.failed());
    ASSERT_EQ(decoded.value()->raw_encoding(), words.data());
    cache.return_completed(kCodeBase, 7, words, decoded);
  }
  // Use the same bytes from a different fetch buffer on the next issue.
  auto next_words = words;
  auto decoded = cache.decode(decoder, kCodeBase, 7, next_words, {});
  ASSERT_FALSE(decoded.failed());
  EXPECT_EQ(decoded.value()->raw_encoding(), next_words.data());
  EXPECT_EQ(decoder.calls, 2u);
}

TEST(DecodedInstructionCacheTest, VopdOwnsItsEncodingAndIsReusedAcrossIssues) {
  struct Case {
    const char *mnemonic;
    int size;
    std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words;
  };
  constexpr Case cases[] = {
      // v_dual_cndmask_b32 v2, v1, v2 :: v_dual_mov_b32 v1, 0, followed in the fetch
      // window by a word that is not part of the encoding.
      {"v_dual_cndmask_b32 :: v_dual_mov_b32", 8, {0xCA500501u, 0x02000080u, 0xFFFFFFFFu}},
      // v_dual_fmaak_f32 v0, v1, v2, 0x40490fdb :: v_dual_mov_b32 v3, v4
      {"v_dual_fmaak_f32 :: v_dual_mov_b32", 12, {0xC8500501u, 0x00020104u, 0x40490FDBu}},
  };
  for (const auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                          rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (const auto &tc : cases) {
      SCOPED_TRACE(std::string(tc.mnemonic) + " arch " + std::to_string(static_cast<int>(arch)));
      CountingDecoder decoder(arch);
      amdgpu::DecodedInstructionCache cache;
      auto words = tc.words;
      {
        auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
        ASSERT_FALSE(decoded.failed());
        ASSERT_EQ(std::string_view(decoded.value()->mnemonic()), tc.mnemonic);
        ASSERT_EQ(decoded.value()->size(), tc.size);
        EXPECT_NE(decoded.value()->raw_encoding(), words.data());
        cache.return_completed(kCodeBase, 7, words, decoded);
      }
      // The next issue fetches the same bytes into a different buffer, and the
      // first buffer no longer holds them.
      auto next_words = words;
      words.fill(0);
      auto decoded = cache.decode(decoder, kCodeBase, 7, next_words, {});
      ASSERT_FALSE(decoded.failed());
      EXPECT_EQ(decoder.calls, 1u);
      EXPECT_NE(decoded.value()->raw_encoding(), next_words.data());
      for (int word = 0; word < tc.size / 4; ++word) {
        EXPECT_EQ(decoded.value()->raw_encoding()[word], tc.words[word]) << word;
      }
    }
  }
}

// gfx1250 VOPD3 is 12 bytes without a literal: its third word holds register
// fields, which consumers such as perfsim read back through raw_encoding().
TEST(DecodedInstructionCacheTest, Gfx1250Vopd3KeepsItsThirdWordAcrossIssues) {
  CountingDecoder decoder(rocjitsu::IsaFamily::Cdna5);
  amdgpu::DecodedInstructionCache cache;
  // v_dual_lshlrev_b32 v1, 3, v0 :: v_dual_lshrrev_b32 v10, 6, v0
  const std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> encoding{
      0xCF455083u, 0x00000086u, 0x0A000001u};
  auto words = encoding;
  {
    auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
    ASSERT_FALSE(decoded.failed());
    ASSERT_EQ(std::string_view(decoded.value()->mnemonic()),
              "v_dual_lshlrev_b32 :: v_dual_lshrrev_b32");
    ASSERT_EQ(decoded.value()->size(), 12);
    cache.return_completed(kCodeBase, 7, words, decoded);
  }
  auto next_words = words;
  words.fill(0);
  auto decoded = cache.decode(decoder, kCodeBase, 7, next_words, {});
  ASSERT_FALSE(decoded.failed());
  EXPECT_EQ(decoder.calls, 1u);
  for (int word = 0; word < 3; ++word) {
    EXPECT_EQ(decoded.value()->raw_encoding()[word], encoding[word]) << word;
  }
}

TEST(DecodedInstructionCacheTest, AddressSpacesAndClearCauseMisses) {
  CountingDecoder decoder;
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  auto issue = [&](uint64_t pc, uint32_t vmid) {
    auto decoded = cache.decode(decoder, pc, vmid, words, {});
    ASSERT_FALSE(decoded.failed());
    cache.return_completed(pc, vmid, words, decoded);
  };
  issue(kCodeBase, 7);
  issue(kCodeBase, 7);
  EXPECT_EQ(decoder.calls, 1u);
  issue(kCodeBase, 8);
  issue(kCodeBase, 7);
  EXPECT_EQ(decoder.calls, 3u);
  issue(kCodeBase + 4 * amdgpu::DecodedInstructionCache::kMaxEntries, 7);
  issue(kCodeBase, 7);
  EXPECT_EQ(decoder.calls, 3u);
  cache.clear();
  issue(kCodeBase, 7);
  EXPECT_EQ(decoder.calls, 4u);
}

TEST(DecodedInstructionCacheTest, ActiveDynamicStateExcludesReuseAndPoolLifetimeIsIndependent) {
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  {
    CountingDecoder decoder;
    decoder.enable_pool();
    {
      auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
      ASSERT_FALSE(decoded.failed());
      decoded.value()->set_data(std::make_unique<rocjitsu::DynamicInstState>());
      cache.return_completed(kCodeBase, 7, words, decoded);
    }
    auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
    ASSERT_FALSE(decoded.failed());
    EXPECT_EQ(decoder.calls, 2u);
    EXPECT_EQ(decoded.value()->data(), nullptr);
    cache.return_completed(kCodeBase, 7, words, decoded);
  }
  // The decoder and its active allocator pool are gone before the cached
  // instruction is destroyed. Cache entries must have independent storage.
  cache.clear();
}

TEST(DecodedInstructionCacheTest, RetiredVectorStateResetsSemanticsAndReusesClearedBuffers) {
  rocjitsu::Instruction instruction("state_probe", nullptr);
  std::unique_ptr<amdgpu::VectorMemState> state =
      instruction.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  amdgpu::VectorMemState *identity = state.get();
  state->is_load = false;
  state->atomic_op = amdgpu::AtomicOp::ADD;
  state->exec_mask = 7;
  state->lane_mask = 3;
  state->per_lane_addr.fill(0xabcdef);
  state->ds2_per_lane_addr.fill(0x123456);
  state->per_lane_lds_addr.fill(32);
  state->per_lane_lds_src_bytes.fill(4);
  state->image_bc_texels.fill(2);
  state->flat_local_lane_mask = 1;
  state->flat_local_allocation_end = 1024;
  state->scratch_swizzle = true;
  state->ds2_active = true;
  state->ds_src2 = true;
  state->gds_m0 = 0x00800010;
  state->ordered_count = amdgpu::VectorMemState::OrderedCount{
      .result_lanes = 7, .address = 8, .value = 9, .exchange = true, .release = true};
  state->address_range_violation_lanes = 3;
  state->response_data.assign(512, 0xaa);
  state->store_data.assign(256, 0xbb);
  state->ds2_response_data.assign(128, 0xcc);
  state->ds2_store_data.assign(64, 0xdd);
  state->translated.requests.push_back({.address = 0x1234, .data_offset = 16, .size = 4});
  state->translated.reordered_data.assign(32, 0xee);
  state->translated.request_index = 1;
  state->translated.completed_bytes = 4;
  state->translated.atomic_lane = 3;
  state->translated.initialized = true;
  state->translated.atomic_loaded = true;
  state->translated.atomic_loaded_value = 42;
  state->translated.peer_data_route = true;
  state->translated.mixed_local_peer_route = true;
  state->translated.nonresident_lanes = 1;
  state->element_lane_masks.assign(32, 3);
  const std::array<const uint8_t *, 5> buffers{
      state->response_data.data(), state->store_data.data(), state->ds2_response_data.data(),
      state->ds2_store_data.data(), state->translated.reordered_data.data()};
  const amdgpu::TranslatedMemoryRequest *requests = state->translated.requests.data();
  instruction.set_data(std::move(state));
  instruction.retire_data();
  EXPECT_EQ(instruction.data(), nullptr);
  EXPECT_EQ(std::as_const(instruction).data(), nullptr);

  state = instruction.acquire_data<amdgpu::VectorMemState>(amdgpu::LOCAL_MEM);
  ASSERT_EQ(state.get(), identity);
  EXPECT_EQ(instruction.data(), nullptr) << "acquisition must not publish partly prepared state";
  EXPECT_EQ(state->tag(), amdgpu::LOCAL_MEM);
  EXPECT_EQ(state->wait_counter_type, amdgpu::WaitCounterType::LGKMCNT);
  EXPECT_TRUE(state->is_load);
  EXPECT_EQ(state->atomic_op, amdgpu::AtomicOp::NONE);
  EXPECT_EQ(state->exec_mask, 0u);
  EXPECT_EQ(state->lane_mask, 0u);
  const auto is_zero = [](auto value) { return value == 0; };
  EXPECT_TRUE(std::ranges::all_of(state->per_lane_addr, is_zero));
  EXPECT_TRUE(std::ranges::all_of(state->ds2_per_lane_addr, is_zero));
  EXPECT_TRUE(std::ranges::all_of(state->per_lane_lds_addr, is_zero));
  EXPECT_TRUE(std::ranges::all_of(state->per_lane_lds_src_bytes, is_zero));
  EXPECT_TRUE(std::ranges::all_of(state->image_bc_texels, is_zero));
  EXPECT_EQ(state->flat_local_lane_mask, 0u);
  EXPECT_FALSE(state->flat_local_allocation_end);
  EXPECT_FALSE(state->scratch_swizzle);
  EXPECT_FALSE(state->ds2_active);
  EXPECT_FALSE(state->ds_src2);
  EXPECT_FALSE(state->gds_m0);
  EXPECT_FALSE(state->ordered_count);
  EXPECT_EQ(state->address_range_violation_lanes, 0u);
  EXPECT_TRUE(state->element_lane_masks.empty());
  EXPECT_EQ(state->translated.request_index, 0u);
  EXPECT_EQ(state->translated.completed_bytes, 0u);
  EXPECT_EQ(state->translated.atomic_lane, 0u);
  EXPECT_FALSE(state->translated.initialized);
  EXPECT_FALSE(state->translated.atomic_loaded);
  EXPECT_EQ(state->translated.atomic_loaded_value, 0u);
  EXPECT_FALSE(state->translated.peer_data_route);
  EXPECT_FALSE(state->translated.mixed_local_peer_route);
  EXPECT_FALSE(state->translated.nonresident_lanes);
  const std::array<std::vector<uint8_t> *, 5> reused{
      &state->response_data, &state->store_data, &state->ds2_response_data, &state->ds2_store_data,
      &state->translated.reordered_data};
  for (size_t buffer = 0; buffer < reused.size(); ++buffer) {
    EXPECT_TRUE(reused[buffer]->empty());
    EXPECT_EQ(reused[buffer]->data(), buffers[buffer]);
    reused[buffer]->resize(32);
    EXPECT_TRUE(std::ranges::all_of(*reused[buffer], [](uint8_t byte) { return byte == 0; }))
        << "resize must not expose payload bytes from the preceding issue";
  }
  EXPECT_TRUE(state->translated.requests.empty());
  EXPECT_EQ(state->translated.requests.data(), requests);
  instruction.set_data(std::move(state));
  EXPECT_EQ(instruction.data(), identity);
}

TEST(DecodedInstructionCacheTest, OnlyRetiredStateMovesBetweenMemoryInstructions) {
  rocjitsu::Instruction::RetiredStorage storage;
  rocjitsu::Instruction first("global", nullptr);
  rocjitsu::Instruction second("local", nullptr);
  auto global = first.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  auto *identity = global.get();
  global->lane_mask = 7;
  first.set_data(std::move(global));

  // A deferred request still owns its active state.
  storage.collect(first);
  ASSERT_EQ(first.data(), identity);
  first.retire_data();
  storage.collect(first);
  storage.offer(second);
  EXPECT_EQ(second.data(), nullptr);

  auto local = second.acquire_data<amdgpu::VectorMemState>(amdgpu::LOCAL_MEM);
  ASSERT_EQ(local.get(), identity);
  EXPECT_EQ(local->tag(), amdgpu::LOCAL_MEM);
  EXPECT_EQ(local->lane_mask, 0u);
  second.set_data(std::move(local));

  // A nested issue can refill the slot but cannot replace a live state.
  first.set_data(first.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM));
  first.retire_data();
  storage.collect(first);
  storage.offer(second);
  EXPECT_EQ(second.data(), identity);
  second.retire_data();
  storage.collect(second);
  storage.offer(first);
  auto recovered = first.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  EXPECT_EQ(recovered.get(), identity);
}

TEST(DecodedInstructionCacheTest, RetiredScalarStateRestoresLoadAndTranslationDefaults) {
  rocjitsu::Instruction instruction("state_probe", nullptr);
  std::unique_ptr<amdgpu::ScalarMemState> state =
      instruction.acquire_data<amdgpu::ScalarMemState>();
  amdgpu::ScalarMemState *identity = state.get();
  state->addr = 0x1234;
  state->is_load = false;
  state->elem_size = 8;
  state->num_dwords = 2;
  state->load_dword_mask = 1;
  state->response_data[0] = 0x12345678;
  state->store_data[15] = 0x87654321;
  state->translated.requests.push_back({.address = 0x1234, .size = 8});
  state->translated.completed_bytes = 4;
  state->translated.initialized = true;
  const amdgpu::TranslatedMemoryRequest *requests = state->translated.requests.data();
  instruction.set_data(std::move(state));
  instruction.retire_data();
  state = instruction.acquire_data<amdgpu::ScalarMemState>();
  ASSERT_EQ(state.get(), identity);
  EXPECT_EQ(state->tag(), amdgpu::SCALAR_MEM);
  EXPECT_EQ(state->addr, 0u);
  EXPECT_TRUE(state->is_load);
  EXPECT_EQ(state->elem_size, 4u);
  EXPECT_EQ(state->num_dwords, 0u);
  EXPECT_EQ(state->load_dword_mask, 0xffffu);
  EXPECT_TRUE(std::ranges::all_of(state->response_data, [](uint32_t word) { return word == 0; }));
  EXPECT_TRUE(std::ranges::all_of(state->store_data, [](uint32_t word) { return word == 0; }));
  EXPECT_TRUE(state->translated.requests.empty());
  EXPECT_EQ(state->translated.requests.data(), requests);
  EXPECT_EQ(state->translated.completed_bytes, 0u);
  EXPECT_FALSE(state->translated.initialized);
}

TEST(DecodedInstructionCacheTest, AbandonedMemoryPreparationDoesNotPublishOrRetainState) {
  rocjitsu::Instruction instruction("state_probe", nullptr);
  std::unique_ptr<amdgpu::ScalarMemState> completed =
      instruction.acquire_data<amdgpu::ScalarMemState>();
  amdgpu::ScalarMemState *identity = completed.get();
  completed->addr = 0x1234;
  completed->num_dwords = 1;
  completed->response_data[0] = 0xdeadbeef;
  instruction.set_data(std::move(completed));
  instruction.retire_data();

  GpuVm gpu_vm;
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  auto owner = std::make_shared<int>(1);
  const std::weak_ptr<int> lifetime = owner;
  const amdgpu::AddressSpaceHandle handle = gpu_vm.register_address_space(
      7, backing, backing, [owner](uint64_t, amdgpu::VmAccessKind) { (void)owner; });
  ASSERT_TRUE(handle);
  {
    std::unique_ptr<amdgpu::ScalarMemState> preparation =
        instruction.acquire_data<amdgpu::ScalarMemState>();
    ASSERT_EQ(preparation.get(), identity);
    EXPECT_EQ(preparation->addr, 0u);
    EXPECT_EQ(preparation->response_data[0], 0u);
    preparation->translated.access = gpu_vm.snapshot_pinned(handle);
    ASSERT_TRUE(preparation->translated.access);
    preparation->addr = 0x5678;
    owner.reset();
    ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
    ASSERT_FALSE(lifetime.expired());
    EXPECT_EQ(instruction.data(), nullptr);
    // Preparation can return before set_data(). The local unique owner must
    // then release its resources without leaving an active or retained alias.
  }
  EXPECT_TRUE(lifetime.expired());
  EXPECT_EQ(instruction.data(), nullptr);
  instruction.retire_data();
  std::unique_ptr<amdgpu::ScalarMemState> retry =
      instruction.acquire_data<amdgpu::ScalarMemState>();
  EXPECT_EQ(retry->addr, 0u);
  EXPECT_EQ(retry->num_dwords, 0u);
  EXPECT_EQ(retry->response_data[0], 0u);
  EXPECT_FALSE(retry->translated.access);
  instruction.set_data(std::move(retry));
  EXPECT_NE(instruction.data(), nullptr);
}

TEST(DecodedInstructionCacheTest, RetirementReleasesVmAndImageOwnersBeforeAnotherIssue) {
  GpuVm gpu_vm;
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  auto memory_owner = std::make_shared<int>(1);
  auto image_owner = std::make_shared<int>(2);
  const std::weak_ptr<int> memory_lifetime = memory_owner;
  const std::weak_ptr<int> image_lifetime = image_owner;
  const amdgpu::AddressSpaceHandle memory_handle = gpu_vm.register_address_space(
      7, backing, backing, [memory_owner](uint64_t, amdgpu::VmAccessKind) { (void)memory_owner; });
  const amdgpu::AddressSpaceHandle image_handle = gpu_vm.register_address_space(
      8, backing, backing, [image_owner](uint64_t, amdgpu::VmAccessKind) { (void)image_owner; });
  ASSERT_TRUE(memory_handle);
  ASSERT_TRUE(image_handle);
  rocjitsu::Instruction instruction("state_probe", nullptr);
  std::unique_ptr<amdgpu::VectorMemState> state =
      instruction.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  amdgpu::VectorMemState *retained = state.get();
  state->texel_status = std::make_unique<amdgpu::TexelStatus>();
  state->image_bc = std::make_unique<amdgpu::VectorMemState::BlockCompressedImage>();
  state->image_status = std::make_unique<amdgpu::ImageFeedback>();
  state->feedback_wait = std::make_unique<amdgpu::MemoryWaitScoreboard::DeferredWrite>();
  state->bvh = std::make_unique<amdgpu::BvhIntersectionAccess>();
  state->image_metadata = std::make_unique<amdgpu::ImageMetadataAccess>();
  state->graphics_sample = std::make_unique<amdgpu::GraphicsSampleAccess>();
  state->translated.access = gpu_vm.snapshot_pinned(memory_handle);
  ASSERT_TRUE(state->translated.access);
  state->image_sample = std::make_unique<amdgpu::ImageSampleAccess>();
  state->image_sample->depth_compare = std::make_unique<amdgpu::ImageSampleAccess::DepthCompare>();
  state->image_sample->taps.resize(1);
  state->image_sample->taps[0].translated.access = gpu_vm.snapshot_pinned(image_handle);
  ASSERT_TRUE(state->image_sample->taps[0].translated.access);
  instruction.set_data(std::move(state));
  memory_owner.reset();
  image_owner.reset();
  ASSERT_TRUE(gpu_vm.unregister_address_space(memory_handle));
  ASSERT_TRUE(gpu_vm.unregister_address_space(image_handle));
  ASSERT_FALSE(memory_lifetime.expired());
  ASSERT_FALSE(image_lifetime.expired());

  instruction.retire_data();
  EXPECT_EQ(instruction.data(), nullptr);
  EXPECT_TRUE(memory_lifetime.expired());
  EXPECT_TRUE(image_lifetime.expired());
  // A decode can stay cached without executing again. Retirement must release
  // all image payloads and pending feedback before a later acquire resets it.
  EXPECT_FALSE(retained->texel_status);
  EXPECT_FALSE(retained->image_bc);
  EXPECT_FALSE(retained->image_status);
  EXPECT_FALSE(retained->feedback_wait);
  EXPECT_FALSE(retained->bvh);
  EXPECT_FALSE(retained->image_metadata);
  EXPECT_FALSE(retained->graphics_sample);
  EXPECT_FALSE(retained->image_sample);
}

TEST(DecodedInstructionCacheTest, RetirementDropsOversizedMemoryBuffers) {
  rocjitsu::Instruction instruction("state_probe", nullptr);
  std::unique_ptr<amdgpu::VectorMemState> state =
      instruction.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  constexpr size_t kOversizedBytes = amdgpu::kMaxRetainedMemoryBufferBytes + 1;
  state->response_data.resize(kOversizedBytes);
  state->store_data.resize(kOversizedBytes);
  state->ds2_response_data.resize(kOversizedBytes);
  state->ds2_store_data.resize(kOversizedBytes);
  state->translated.reordered_data.resize(kOversizedBytes);
  state->translated.requests.resize(
      amdgpu::kMaxRetainedMemoryBufferBytes / sizeof(amdgpu::TranslatedMemoryRequest) + 1);
  instruction.set_data(std::move(state));
  instruction.retire_data();
  state = instruction.acquire_data<amdgpu::VectorMemState>(amdgpu::GLOBAL_MEM);
  EXPECT_EQ(state->response_data.capacity(), 0u);
  EXPECT_EQ(state->store_data.capacity(), 0u);
  EXPECT_EQ(state->ds2_response_data.capacity(), 0u);
  EXPECT_EQ(state->ds2_store_data.capacity(), 0u);
  EXPECT_EQ(state->translated.reordered_data.capacity(), 0u);
  EXPECT_EQ(state->translated.requests.capacity(), 0u);
}

TEST(DecodedInstructionCacheTest, UncachedInstructionsAreHeapBackedWithAnActivePool) {
  rocjitsu::Instruction::ScopedHeapAllocation restore_allocator;
  CountingDecoder decoder;
  decoder.enable_pool();
  const auto pool = static_cast<rocjitsu::Decoder::Pool *>(rocjitsu::Instruction::alloc_pool_);
  ASSERT_NE(pool, nullptr);
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  for (unsigned mode = 0; mode < 4; ++mode) {
    SCOPED_TRACE(mode);
    std::unique_ptr<rocjitsu::Instruction> in_flight;
    {
      const bool enabled = mode != 2;
      auto decoded = cache.decode(decoder, kCodeBase, 7, words, {}, enabled);
      ASSERT_FALSE(decoded.failed());
      EXPECT_FALSE(pool->owns(decoded.value().get()));
      EXPECT_EQ(rocjitsu::Instruction::alloc_pool_, pool);
      if (mode == 1) {
        decoded.value()->set_data(std::make_unique<rocjitsu::DynamicInstState>());
      } else if (mode == 3) {
        in_flight = std::move(decoded.value());
      }
      if (enabled && mode != 0) {
        cache.return_completed(kCodeBase, 7, words, decoded);
      }
    }
    // ArenaAlloc's non-owned-pointer fallback is the supported heap deletion
    // path even when an unrelated decoder's pool is ambient on this thread.
    in_flight.reset();
    EXPECT_EQ(rocjitsu::Instruction::alloc_pool_, pool);
  }
  EXPECT_EQ(decoder.calls, 4u);
}

TEST(DecodedInstructionCacheTest, EntriesOutliveMultipleWorkerPools) {
  amdgpu::DecodedInstructionCache cache;
  std::array<uint32_t, amdgpu::DecodedInstructionCache::kNumWords> words{kSNop};
  const rocjitsu::Instruction *identity = nullptr;
  for (unsigned worker = 0; worker < 4; ++worker) {
    std::thread thread([&] {
      CountingDecoder decoder;
      decoder.enable_pool();
      auto decoded = cache.decode(decoder, kCodeBase, 7, words, {});
      ASSERT_FALSE(decoded.failed());
      EXPECT_FALSE(static_cast<rocjitsu::Decoder::Pool *>(rocjitsu::Instruction::alloc_pool_)
                       ->owns(decoded.value().get()));
      if (!identity) {
        identity = decoded.value().get();
      }
      EXPECT_EQ(decoded.value().get(), identity);
      EXPECT_EQ(decoder.calls, worker == 0 ? 1u : 0u);
      cache.return_completed(kCodeBase, 7, words, decoded);
    });
    thread.join();
  }
  cache.clear();
}

TEST(InstructionCacheCuTest, RetainedSingleStepReportsSkippedAndSelfBranchInstructions) {
  GpuVm gpu_vm;
  CuFixture fixture("retained_single_step");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(
      std::array{cdna4::build_vop1(cdna4::kVMovB32Vop1, {.src0 = 129, .vdst = 0})[0],
                 cdna4::build_sopp(cdna4::kSBranchSopp, {.simm16 = 0xffff})[0]});
  const auto handle = gpu_vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  const auto access = gpu_vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
  wf->set_exec(~uint64_t{0});
  wf->set_mode_raw(wf->mode_raw() | amdgpu::Wavefront::VSKIP_BIT);
  unsigned steps = 0;
  fixture.cu()->set_single_step_handler([&](amdgpu::Wavefront &stepped) {
    EXPECT_EQ(stepped.pc, kCodeBase + 4);
    ++steps;
    return true;
  });
  wf->set_debug_single_step(true);
  // The skipped move advances PC without retiring. The branch retires
  // without advancing PC. Both must complete a debugger single step.
  ASSERT_TRUE(fixture.cu()->step());
  EXPECT_EQ(steps, 1u);
  EXPECT_EQ(fixture.cu()->read_vgpr_storage(wf->vgpr_alloc().base, 0), 0u);
  ASSERT_TRUE(fixture.cu()->step());
  EXPECT_EQ(steps, 2u);
  wf->halt();
}

TEST(InstructionCacheCuTest, AsyncTranslatedLookaheadPreservesCodeCoherence) {
  for (const bool debugger_write : {false, true}) {
    SCOPED_TRACE(debugger_write);
    GpuVm gpu_vm;
    CuFixture fixture("async_translated_coherence", 1, /*async_mma=*/true);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto backing = std::make_shared<ExecutableAddressSpace>(0);
    backing->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(1), kSEndpgm});
    const auto handle = gpu_vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    const auto access = gpu_vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    fixture.cu()->set_gpu_vm(&gpu_vm);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    wf->set_address_space(handle);
    wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
    wf->set_exec(~uint64_t{0});

    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase + 4);
    uint32_t hint = 0;
    ASSERT_TRUE(fixture.cu()->instruction_cache().peek_word(*access, wf->pc, hint));
    ASSERT_EQ(hint, s_mov_b32_s0_imm(1));
    backing->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(2), kSEndpgm});
    if (debugger_write) {
      fixture.cu()->set_debug_active(true);
    } else {
      util::FailureOr<rocjitsu::amdgpu::DeviceCacheMaintenanceLease> maintenance =
          fixture.cu()->instruction_cache().coherence_domain()->acquire_cache_maintenance(
              amdgpu::DeviceCacheOperation::Invalidate);
      ASSERT_TRUE(maintenance.succeeded());
    }
    // Lookahead can still see the old non-MMA word. Ordinary issue must fetch
    // the current bytes before executing, even with async helpers enabled.
    fixture.cu()->step();
    EXPECT_EQ(fixture.read_s0(*wf), 2u);
    fixture.cu()->step();
    EXPECT_TRUE(wf->is_halted());
  }
}

TEST(InstructionCacheCuTest, AsyncTranslatedLookaheadPreservesFullFetchValidation) {
  for (const bool revoke : {false, true}) {
    SCOPED_TRACE(revoke);
    GpuVm gpu_vm;
    CuFixture fixture("async_translated_fetch_validation", 1, /*async_mma=*/true);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto backing = std::make_shared<ExecutableAddressSpace>(0, InstructionCache::kLineSize);
    std::array<uint32_t, InstructionCache::kLineSize / sizeof(uint32_t)> program{};
    program.front() = kSNop;
    program.back() = s_mov_b32_s0_imm(23);
    backing->write_program(program);
    const auto handle = gpu_vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    const auto access = gpu_vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    fixture.cu()->set_gpu_vm(&gpu_vm);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    wf->set_address_space(handle);
    wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
    wf->set_exec(~uint64_t{0});
    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase + 4);
    if (revoke) {
      wf->pc = kCodeBase;
    } else {
      // The first word is resident, but the full issue fetch crosses the
      // executable extent.
      wf->pc = kCodeBase + InstructionCache::kLineSize - sizeof(uint32_t);
    }
    uint32_t hint = 0;
    ASSERT_TRUE(fixture.cu()->instruction_cache().peek_word(*access, wf->pc, hint));
    if (revoke) {
      // A resident hint must still yield without issuing, then resolve a
      // fresh VM snapshot on retry.
      program.front() = s_mov_b32_s0_imm(17);
      backing->write_program(program);
      ASSERT_TRUE(gpu_vm.invalidate(handle));
    }
    fixture.cu()->step();
    if (revoke) {
      ASSERT_FALSE(wf->is_halted());
      EXPECT_EQ(fixture.read_s0(*wf), 0u);
      EXPECT_EQ(wf->pc, kCodeBase);
      EXPECT_EQ(wf->vm_access(), nullptr);
      fixture.cu()->step();
      ASSERT_FALSE(wf->is_halted());
      EXPECT_EQ(fixture.read_s0(*wf), 17u);
    } else {
      EXPECT_TRUE(wf->is_halted());
      EXPECT_FALSE(fixture.cu()->has_active_wfs());
      EXPECT_EQ(wf->sgpr_alloc().count, 0u);
    }
  }
}

TEST(InstructionCacheCuTest, TranslatedLookaheadKeepsMigratedMfmaOnIssuer) {
  for (const bool refresh_hint : {false, true}) {
    SCOPED_TRACE(refresh_hint);
    GpuVm gpu_vm;
    CuFixture fixture("async_translated_stale_hint", 1, /*async_mma=*/true);
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto backing = std::make_shared<ExecutableAddressSpace>(0);
    backing->write_program(std::array<uint32_t, 1>{kSNop});
    const amdgpu::AddressSpaceHandle handle = gpu_vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    const std::optional<amdgpu::GpuVmAccess> access = gpu_vm.snapshot_pinned(handle);
    ASSERT_TRUE(access);
    fixture.cu()->set_gpu_vm(&gpu_vm);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    wf->set_address_space(handle);
    wf->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));
    wf->set_exec(~uint64_t{0});
    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase + 4);

    // Migrated MFMAs stay on the issuer even with a fresh admission hint. Both compute a 16x16
    // matrix of 32s from packed half-precision ones and an inline zero accumulator.
    std::array<uint32_t, 5> program{};
    for (unsigned index = 0; index != 2; ++index) {
      const auto words = cdna4::build_vop3p_mfma(
          cdna4::kVMfmaF3216x16x32F16Vop3pMfma,
          {.vdst = static_cast<uint8_t>(64 + index * 16), .src0 = 256, .src1 = 288, .src2 = 128});
      std::ranges::copy(words, program.begin() + index * 2);
    }
    program.back() = cdna4::build_sopp(cdna4::kSBranchSopp, {.simm16 = 0xffff})[0];
    for (unsigned reg = 0; reg != 4; ++reg) {
      for (unsigned lane = 0; lane != 64; ++lane) {
        fixture.cu()->write_vgpr(wf->vgpr_alloc().base + reg, lane, 0x3c003c00u);
        fixture.cu()->write_vgpr(wf->vgpr_alloc().base + 32 + reg, lane, 0x3c003c00u);
      }
    }
    {
      util::FailureOr<rocjitsu::amdgpu::DeviceCacheMaintenanceLease> maintenance =
          fixture.cu()->instruction_cache().coherence_domain()->acquire_cache_maintenance(
              amdgpu::DeviceCacheOperation::Invalidate);
      ASSERT_TRUE(maintenance.succeeded());
      backing->write_program(program);
    }
    wf->pc = kCodeBase;
    if (refresh_hint) {
      fetch_at(fixture.cu()->instruction_cache(), *access);
    }
    uint32_t hint = 0;
    ASSERT_TRUE(fixture.cu()->instruction_cache().peek_word(*access, wf->pc, hint));
    ASSERT_EQ(hint, refresh_hint ? program.front() : kSNop);
    const uint64_t submitted = amdgpu::async_execution::stats.mma;
    for (unsigned steps = 0; wf->pc < kCodeBase + 16 && steps != 3; ++steps) {
      fixture.cu()->step();
    }
    EXPECT_EQ(wf->pc, kCodeBase + 16);
    EXPECT_EQ(amdgpu::async_execution::stats.mma, submitted);
    for (const unsigned dst : {64u, 80u}) {
      for (unsigned reg = 0; reg != 4; ++reg) {
        for (unsigned lane = 0; lane != 64; ++lane) {
          EXPECT_EQ(fixture.cu()->read_vgpr(wf->vgpr_alloc().base + dst + reg, lane), 0x42000000u);
        }
      }
    }
  }
}

// A warm instruction-cache line must not hide revocation of the VM snapshot
// retained by the CU. Exercise both explicit handles and the VMID fallback.
TEST(InstructionCacheCuTest, VmInvalidationRefreshesAnAlreadyCachedInstruction) {
  for (const bool explicit_handle : {false, true}) {
    SCOPED_TRACE(explicit_handle);
    GpuVm gpu_vm;
    CuFixture fixture("vm_invalidation_cu");
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto backing = std::make_shared<ExecutableAddressSpace>(0);
    backing->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(1), kSEndpgm});
    const auto handle = gpu_vm.register_translated(7, backing, backing);
    ASSERT_TRUE(handle);
    fixture.cu()->set_gpu_vm(&gpu_vm);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    if (explicit_handle) {
      wf->set_address_space(handle);
    }
    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase + 4);

    backing->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(2), kSEndpgm});
    ASSERT_TRUE(gpu_vm.invalidate(handle));
    fixture.cu()->step();
    EXPECT_EQ(fixture.read_s0(*wf), 2u);
  }
}

TEST(InstructionCacheCuTest, RootReplacementRefreshesAnAlreadyCachedInstruction) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_replacement_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto first = std::make_shared<ExecutableAddressSpace>(0);
  first->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(1), kSEndpgm});
  const auto handle = gpu_vm.register_translated(7, first, first);
  ASSERT_TRUE(handle);
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  fixture.cu()->step();
  ASSERT_EQ(wf->pc, kCodeBase + 4);

  auto replacement = std::make_shared<ExecutableAddressSpace>(0);
  replacement->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(2), kSEndpgm});
  ASSERT_TRUE(gpu_vm.replace_translated(handle, replacement, replacement));
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 2u);
}

TEST(InstructionCacheCuTest, ReusedVmidCannotReviveAStaleExplicitHandle) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_stale_handle_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(1), kSEndpgm});
  const auto handle = gpu_vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  fixture.cu()->step();
  ASSERT_EQ(wf->pc, kCodeBase + 4);

  ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
  const auto replacement = gpu_vm.register_translated(7, backing, backing);
  ASSERT_TRUE(replacement);
  EXPECT_NE(handle, replacement);
  fixture.cu()->step();
  EXPECT_TRUE(wf->is_halted());
  EXPECT_FALSE(fixture.cu()->has_active_wfs())
      << "the stale address space must abort the dispatch before executing cached code";
}

TEST(InstructionCacheCuTest, ChangingAddressSpaceSelectsItsOwnInstruction) {
  for (const bool explicit_handle : {false, true}) {
    SCOPED_TRACE(explicit_handle);
    GpuVm gpu_vm;
    CuFixture fixture("vm_switch_cu");
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    auto first = std::make_shared<ExecutableAddressSpace>(0);
    first->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(1), kSEndpgm});
    const auto first_handle = gpu_vm.register_translated(7, first, first);
    auto second = std::make_shared<ExecutableAddressSpace>(0);
    second->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(2), kSEndpgm});
    const auto second_handle = gpu_vm.register_translated(8, second, second);
    ASSERT_TRUE(first_handle);
    ASSERT_TRUE(second_handle);
    fixture.cu()->set_gpu_vm(&gpu_vm);
    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    wf->set_process_id(7);
    if (explicit_handle) {
      wf->set_address_space(first_handle);
    }
    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase + 4);

    wf->set_process_id(8);
    if (explicit_handle) {
      wf->set_address_space(second_handle);
    }
    fixture.cu()->step();
    EXPECT_EQ(fixture.read_s0(*wf), 2u);
  }
}

TEST(InstructionCacheCuTest, RetainedIssueRespectsOverlappingStopsAndSingleStepDuringSleep) {
  GpuVm vm;
  CuFixture fixture("retained_wave_stops");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array{s_mov_b32_s0_imm(1), s_mov_b32_s0_imm(2), s_mov_b32_s0_imm(3),
                                    s_mov_b32_s0_imm(4), kSEndpgm});
  const auto handle = vm.register_translated(7, backing, backing);
  ASSERT_TRUE(handle);
  auto access = vm.snapshot_pinned(handle);
  ASSERT_TRUE(access);
  fixture.cu()->set_gpu_vm(&vm);
  auto *wave = fixture.launch(1, 0);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(7);
  wave->set_address_space(handle);
  wave->set_vm_access(util::IntrusiveSharedPtr<amdgpu::GpuVmAccessSnapshot>::make(*access));

  fixture.cu()->step();
  ASSERT_EQ(fixture.read_s0(*wave), 1u);
  wave->set_debug_halted(true);
  wave->set_runtime_suspended(true);
  wave->set_debug_suspended(true);
  wave->set_sleep_cycles(0x10000u);
  wave->set_debug_halted(false);
  wave->set_debug_suspended(false);
  fixture.cu()->step();
  EXPECT_EQ(wave->sleep_cycles(), 0x10000u);
  wave->set_runtime_suspended(false);
  fixture.cu()->step();
  EXPECT_EQ(wave->sleep_cycles(), 0xffffu);
  EXPECT_EQ(wave->pc, kCodeBase + 4);

  unsigned steps = 0;
  fixture.cu()->set_single_step_handler([&](amdgpu::Wavefront &stepped) {
    EXPECT_EQ(&stepped, wave);
    ++steps;
    return true;
  });
  wave->set_debug_single_step(true);
  fixture.cu()->step();
  EXPECT_EQ(steps, 1u);
  EXPECT_EQ(wave->sleep_cycles(), 0u);
  EXPECT_EQ(fixture.read_s0(*wave), 2u);
  wave->set_debug_single_step(false);
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wave), 3u);
  EXPECT_EQ(steps, 1u);
  fixture.cu()->set_single_step_handler({});

  // A HALT still permits privileged execution.
  wave->set_status_halt(true);
  fixture.cu()->step();
  EXPECT_EQ(wave->pc, kCodeBase + 12);
  wave->set_status_raw(wave->status_raw() | amdgpu::Wavefront::kStatusPrivMask);
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wave), 4u);
  wave->halt();
}

TEST(InstructionCacheCuTest, SwitchingVmServicesDropsTheRetainedAccess) {
  GpuVm first_vm;
  GpuVm second_vm;
  CuFixture fixture("vm_service_switch_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto first = std::make_shared<ExecutableAddressSpace>(0);
  first->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(1), kSEndpgm});
  const auto first_handle = first_vm.register_translated(7, first, first);
  auto second = std::make_shared<ExecutableAddressSpace>(0);
  second->write_program(std::array<uint32_t, 3>{kSNop, s_mov_b32_s0_imm(2), kSEndpgm});
  const auto second_handle = second_vm.register_translated(7, second, second);
  ASSERT_TRUE(first_handle);
  ASSERT_EQ(first_handle, second_handle) << "exercise matching keys in different VM services";
  fixture.cu()->set_gpu_vm(&first_vm);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(7);
  wf->set_address_space(first_handle);
  fixture.cu()->step();
  ASSERT_EQ(wf->pc, kCodeBase + 4);

  fixture.cu()->set_gpu_vm(&second_vm);
  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 2u);
}

struct CountedReporter {
  std::shared_ptr<rocjitsu::KfdProcess> process;
  unsigned *copies;

  CountedReporter(std::shared_ptr<rocjitsu::KfdProcess> owner, unsigned &count)
      : process(std::move(owner)), copies(&count) {}
  CountedReporter(const CountedReporter &other) : process(other.process), copies(other.copies) {
    ++*copies;
  }
  void operator()(uint64_t, amdgpu::VmAccessKind) const {}
};

// Capture a real process as the KFD binding does. Releasing the registry binding
// must not leave that process owned by an idle CU.
TEST(InstructionCacheCuTest, CompletedWaveDoesNotRetainItsVmOwner) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_completed_lifetime_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array<uint32_t, 2>{kSNop, kSEndpgm});
  auto owner = std::make_shared<rocjitsu::KfdProcess>(7);
  const std::weak_ptr<rocjitsu::KfdProcess> lifetime = owner;
  const auto handle = gpu_vm.register_address_space(
      7, backing, backing, [owner](uint64_t, amdgpu::VmAccessKind) { (void)owner; });
  ASSERT_TRUE(handle);
  owner.reset();
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(1);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  fixture.cu()->step();
  ASSERT_EQ(wf->pc, kCodeBase + 4);
  fixture.cu()->step();
  ASSERT_TRUE(wf->is_halted());
  ASSERT_FALSE(fixture.cu()->has_active_wfs());

  ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
  EXPECT_TRUE(lifetime.expired()) << "an idle CU retained the completed process binding";
}

TEST(InstructionCacheCuTest, AbortedWaveDoesNotRetainItsVmOwner) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_aborted_lifetime_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array<uint32_t, 3>{kSNop, kSNop, kSEndpgm});
  auto owner = std::make_shared<rocjitsu::KfdProcess>(7);
  const std::weak_ptr<rocjitsu::KfdProcess> lifetime = owner;
  const auto handle = gpu_vm.register_address_space(
      7, backing, backing, [owner](uint64_t, amdgpu::VmAccessKind) { (void)owner; });
  ASSERT_TRUE(handle);
  owner.reset();
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(1);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  fixture.cu()->step();
  ASSERT_EQ(wf->pc, kCodeBase + 4);
  fixture.cu()->abort_dispatch(1);
  ASSERT_TRUE(wf->is_halted());

  ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
  EXPECT_TRUE(lifetime.expired()) << "an idle CU retained the cancelled process binding";
}

TEST(InstructionCacheCuTest, ReentrantFaultCancellationKeepsAccessUntilIssueReturns) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_reentrant_lifetime_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  auto owner = std::make_shared<rocjitsu::KfdProcess>(7);
  const std::weak_ptr<rocjitsu::KfdProcess> lifetime = owner;
  unsigned faults = 0;
  const auto handle = gpu_vm.register_address_space(
      7, backing, backing, [owner, &fixture, &lifetime, &faults](uint64_t, amdgpu::VmAccessKind) {
        (void)owner;
        ++faults;
        fixture.cu()->abort_dispatch(1);
        // The registry and in-flight access share the generation's callback.
        // Cancellation must leave its owner alive while the callback executes.
        EXPECT_FALSE(lifetime.expired());
      });
  ASSERT_TRUE(handle);
  owner.reset();
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *wf = fixture.launch(1, 0, kCodeBase + InstructionCache::kLineSize * 4);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(1);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  fixture.cu()->step();
  EXPECT_GE(faults, 1u);
  EXPECT_TRUE(wf->is_halted());

  ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
  EXPECT_TRUE(lifetime.expired()) << "fault handling left the binding retained after issue";
}

TEST(InstructionCacheCuTest, ActiveWaveSharesReporterAcrossQuantaAndDirectSteps) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_quantum_lifetime_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array<uint32_t, 3>{kSNop, kSNop, kSEndpgm});
  auto process = std::make_shared<rocjitsu::KfdProcess>(7);
  const std::weak_ptr<rocjitsu::KfdProcess> lifetime = process;
  unsigned copies = 0;
  const auto handle =
      gpu_vm.register_address_space(7, backing, backing, CountedReporter(process, copies));
  ASSERT_TRUE(handle);
  process.reset();
  fixture.cu()->set_gpu_vm(&gpu_vm);
  fixture.cu()->set_functional_quantum(1);
  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  wf->set_dispatch_id(1);
  wf->set_process_id(7);
  wf->set_address_space(handle);
  copies = 0;
  fixture.cu()->run_quantum();
  ASSERT_EQ(wf->pc, kCodeBase + 4);
  EXPECT_EQ(copies, 0u);
  fixture.cu()->run_quantum();
  ASSERT_EQ(wf->pc, kCodeBase + 8);
  EXPECT_EQ(copies, 0u) << "new quantum snapshots must share the fault reporter";
  fixture.cu()->step();
  EXPECT_TRUE(wf->is_halted());
  EXPECT_EQ(copies, 0u) << "direct stepping must share the fault reporter";

  ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
  EXPECT_TRUE(lifetime.expired()) << "the final wave retained its process after retiring";
}

TEST(InstructionCacheCuTest, EndingOneWaveKeepsTheOtherWavesVmAccess) {
  GpuVm gpu_vm;
  CuFixture fixture("vm_multiwave_lifetime_cu", /*wf_slots=*/2);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  auto backing = std::make_shared<ExecutableAddressSpace>(0);
  backing->write_program(std::array<uint32_t, 3>{kSNop, kSNop, kSEndpgm});
  auto process = std::make_shared<rocjitsu::KfdProcess>(7);
  const std::weak_ptr<rocjitsu::KfdProcess> lifetime = process;
  unsigned copies = 0;
  const auto handle =
      gpu_vm.register_address_space(7, backing, backing, CountedReporter(process, copies));
  ASSERT_TRUE(handle);
  process.reset();
  fixture.cu()->set_gpu_vm(&gpu_vm);
  auto *first = fixture.launch(1, 0, kCodeBase + 8);
  auto *second = fixture.launch(1, 1);
  ASSERT_NE(first, nullptr);
  ASSERT_NE(second, nullptr);
  for (auto *wf : {first, second}) {
    wf->set_dispatch_id(1);
    wf->set_process_id(7);
    wf->set_address_space(handle);
  }
  copies = 0;
  fixture.cu()->step();
  ASSERT_TRUE(first->is_halted());
  ASSERT_FALSE(second->is_halted());
  ASSERT_EQ(second->pc, kCodeBase + 4);
  EXPECT_EQ(copies, 0u) << "both waves must share the fault reporter";
  EXPECT_FALSE(lifetime.expired());
  fixture.cu()->step();
  ASSERT_EQ(second->pc, kCodeBase + 8);
  EXPECT_EQ(copies, 0u);
  fixture.cu()->step();
  EXPECT_TRUE(second->is_halted());
  EXPECT_FALSE(fixture.cu()->has_active_wfs());
  EXPECT_EQ(copies, 0u);
  ASSERT_TRUE(gpu_vm.unregister_address_space(handle));
  EXPECT_TRUE(lifetime.expired());
}

// Self-modifying code: the rewritten instruction only becomes visible to the
// fetcher when the wave retires s_icache_inv. This runs the generated
// execute_s_icache_inv_sopp body, which is the only thing standing between the
// architectural invalidation and a wave that keeps executing stale bytes.
TEST(InstructionCacheCuTest, SIcacheInvExecutedByAWaveExposesRewrittenCode) {
  for (const bool invalidate : {false, true}) {
    SCOPED_TRACE(invalidate ? "s_icache_inv" : "s_nop (control)");
    CuFixture fixture(invalidate ? "icache_inv_cu" : "icache_inv_control_cu");
    ASSERT_FALSE(::testing::Test::HasFatalFailure());
    const std::array<uint32_t, 4> program = {
        kSNop,                            // 0x00: fills the line under the PC
        invalidate ? kSIcacheInv : kSNop, // 0x04
        s_mov_b32_s0_imm(1),              // 0x08: rewritten below, before it issues
        kSEndpgm,                         // 0x0c
    };
    fixture.write_program(program);

    auto *wf = fixture.launch(1, 0);
    ASSERT_NE(wf, nullptr);
    fixture.cu()->step();
    ASSERT_EQ(wf->pc, kCodeBase + 4) << "the first instruction did not retire";

    // The whole program is one 64-byte line, so it is already cached.
    fixture.memory().write32(kCodeBase + 8, s_mov_b32_s0_imm(2));

    fixture.cu()->step(); // s_icache_inv, or s_nop in the control
    fixture.cu()->step(); // the rewritten s_mov_b32
    EXPECT_EQ(fixture.read_s0(*wf), invalidate ? 2u : 1u)
        << "a rewritten instruction became visible " << (invalidate ? "too late" : "too early");
  }
}

// A debugger writes breakpoints straight into code memory, so the I$ has to be
// dropped when a session ends. It can attach, plant the breakpoint on a wave
// that is already stopped, and detach without that wave ever issuing -- so the
// invalidation cannot be driven from the issue path's own bypass.
TEST(InstructionCacheCuTest, DebugSessionInvalidatesEvenWithNoIssueWhileAttached) {
  CuFixture fixture("icache_debug_cu");
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  const std::array<uint32_t, 3> program = {
      kSNop,               // 0x00
      s_mov_b32_s0_imm(1), // 0x04: the debugger overwrites this
      kSEndpgm,            // 0x08
  };
  fixture.write_program(program);

  auto *wf = fixture.launch(1, 0);
  ASSERT_NE(wf, nullptr);
  fixture.cu()->step();
  ASSERT_EQ(wf->pc, kCodeBase + 4);

  // Attach, write, detach -- with no instruction issued in between, which is
  // what leaves the CU thread nothing to notice unless the transition itself
  // published the invalidation.
  fixture.cu()->set_debug_active(true);
  fixture.memory().write32(kCodeBase + 4, s_mov_b32_s0_imm(2));
  fixture.cu()->set_debug_active(false);

  fixture.cu()->step();
  EXPECT_EQ(fixture.read_s0(*wf), 2u) << "the wave resumed on pre-attach code bytes";
}

// The launch invalidation belongs to the dispatch, not to each wave placed for
// it: sibling waves of one dispatch share the lines they fill, and only a new
// dispatch starts cold.
TEST(InstructionCacheCuTest, LaunchInvalidationIsOncePerDispatch) {
  CuFixture fixture("icache_dispatch_cu", /*wf_slots=*/4);
  ASSERT_FALSE(::testing::Test::HasFatalFailure());
  fixture.write_program(std::array<uint32_t, 2>{kSNop, kSEndpgm});

  auto *first = fixture.launch(7, 0);
  ASSERT_NE(first, nullptr);
  fixture.cu()->step();
  const auto launched = fixture.peek();

  // Rewrite the code page. Nothing has issued s_icache_inv, so only a launch
  // invalidation can make this visible.
  const std::vector<uint8_t> rewritten =
      fill_code(fixture.memory(), InstructionCache::kLineSize, 0x6b);

  // Another workgroup of the same dispatch: no second invalidation, so the
  // lines its siblings filled are still there.
  ASSERT_NE(fixture.launch(7, 1), nullptr);
  const auto same_dispatch = fixture.peek();
  EXPECT_EQ(same_dispatch, launched) << "a sibling wave cold-started the I$";

  // A new dispatch may have loaded a different kernel at the same VA, so its
  // launch drops everything.
  ASSERT_NE(fixture.launch(8, 0), nullptr);
  const auto next_dispatch = fixture.peek();
  EXPECT_TRUE(std::ranges::equal(next_dispatch, std::span(rewritten).first(next_dispatch.size())))
      << "a new dispatch reused code bytes cached by the previous one";
}

} // namespace
