// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "async_vm_test_support.h"
#include "rocjitsu/kmd/linux/gpu_alias_ingress.h"
#include "rocjitsu/vm/amdgpu/sdma_packet_processor.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace rocjitsu::amdgpu {
namespace {

static_assert(PacketProcessor<SdmaPacketProcessor>);
static_assert(
    std::same_as<decltype(std::declval<SdmaPacketProcessRequest>().access), const GpuVmAccess &>);
static_assert(std::same_as<decltype(std::declval<SdmaPacketProcessRequest>().continuation),
                           SdmaPacketContinuation &>);

class RetryMemory final : public AddressSpaceTranslator, public PhysicalMemoryAccess {
public:
  explicit RetryMemory(std::size_t size = 0x10000, uint64_t segment_size = 16)
      : bytes_(size), segment_size_(segment_size) {}

  VmTranslationResult translate(uint64_t address, std::size_t size, VmAccessKind) const override {
    if (size == 0 || address > bytes_.size() || size > bytes_.size() - address) {
      return {.outcome = VmAccessOutcome::Faulted, .translation = {}};
    }
    return {
        .outcome = VmAccessOutcome::Complete,
        .translation = {.domain = VmMemoryDomain::System,
                        .address = address,
                        .contiguous_bytes = segment_size_ - (address % segment_size_),
                        .mtype = Mtype::RW,
                        .permissions = {.readable = true, .writable = true, .executable = true}}};
  }

  VmAccessOutcome read(VmMemoryDomain, uint64_t address, std::span<std::byte> bytes) override {
    if (address == unavailable_read_address_ && !unavailable_read_returned_) {
      unavailable_read_returned_ = true;
      return VmAccessOutcome::Unavailable;
    }
    if (read_probe_) {
      read_probe_();
    }
    if (address > bytes_.size() || bytes.size() > bytes_.size() - address) {
      return VmAccessOutcome::Faulted;
    }
    std::ranges::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(address), bytes.size(),
                        bytes.begin());
    return VmAccessOutcome::Complete;
  }

  VmAccessOutcome write(VmMemoryDomain, uint64_t address,
                        std::span<const std::byte> bytes) override {
    if (write_probe_) {
      write_probe_();
    }
    ++write_calls_[address];
    if (address == unavailable_write_address_ && !unavailable_write_returned_) {
      unavailable_write_returned_ = true;
      return VmAccessOutcome::Unavailable;
    }
    if (address > bytes_.size() || bytes.size() > bytes_.size() - address) {
      return VmAccessOutcome::Faulted;
    }
    std::ranges::copy(bytes, bytes_.begin() + static_cast<std::ptrdiff_t>(address));
    return VmAccessOutcome::Complete;
  }

  AtomicLoadResult atomic_load(VmMemoryDomain, uint64_t address, uint32_t width) override {
    if (width != 4 && width != 8) {
      return {.outcome = VmAccessOutcome::Malformed};
    }
    uint64_t value = 0;
    std::memcpy(&value, bytes_.data() + address, width);
    return {.outcome = VmAccessOutcome::Complete, .value = value};
  }

  VmAccessOutcome atomic_store(VmMemoryDomain, uint64_t address, uint32_t width,
                               uint64_t value) override {
    if (address == unavailable_atomic_store_address_ && !unavailable_atomic_store_returned_) {
      unavailable_atomic_store_returned_ = true;
      return VmAccessOutcome::Unavailable;
    }
    if ((width != 4 && width != 8) || address > bytes_.size() || width > bytes_.size() - address) {
      return VmAccessOutcome::Faulted;
    }
    std::memcpy(bytes_.data() + address, &value, width);
    return VmAccessOutcome::Complete;
  }

  AtomicCompareExchangeResult compare_exchange(VmMemoryDomain, uint64_t address, uint32_t width,
                                               uint64_t expected, uint64_t desired) override {
    if (address == unavailable_compare_exchange_address_ &&
        !unavailable_compare_exchange_returned_) {
      unavailable_compare_exchange_returned_ = true;
      return {.outcome = VmAccessOutcome::Unavailable};
    }
    if (width != 4 && width != 8) {
      return {.outcome = VmAccessOutcome::Malformed};
    }
    const uint64_t observed = width == 4 ? load<uint32_t>(address) : load<uint64_t>(address);
    if (observed != expected) {
      return {.outcome = VmAccessOutcome::Complete, .observed = observed, .exchanged = false};
    }
    if (width == 4) {
      store(address, static_cast<uint32_t>(desired));
    } else {
      store(address, desired);
    }
    ++successful_compare_exchanges_;
    return {.outcome = VmAccessOutcome::Complete, .observed = observed, .exchanged = true};
  }

  template <typename T> void store(uint64_t address, T value) {
    std::memcpy(bytes_.data() + address, &value, sizeof(value));
  }

  template <typename T> T load(uint64_t address) const {
    T value{};
    std::memcpy(&value, bytes_.data() + address, sizeof(value));
    return value;
  }

  void set_unavailable_write(uint64_t address) { unavailable_write_address_ = address; }
  void set_unavailable_read(uint64_t address) { unavailable_read_address_ = address; }
  void set_unavailable_compare_exchange(uint64_t address) {
    unavailable_compare_exchange_address_ = address;
  }
  void set_read_probe(std::function<void()> probe) { read_probe_ = std::move(probe); }
  void set_write_probe(std::function<void()> probe) { write_probe_ = std::move(probe); }
  void set_unavailable_atomic_store(uint64_t address) {
    unavailable_atomic_store_address_ = address;
  }
  uint32_t write_calls(uint64_t address) const {
    const auto found = write_calls_.find(address);
    return found == write_calls_.end() ? 0 : found->second;
  }
  uint32_t successful_compare_exchanges() const { return successful_compare_exchanges_; }

private:
  std::vector<std::byte> bytes_;
  uint64_t segment_size_;
  std::map<uint64_t, uint32_t> write_calls_;
  std::function<void()> read_probe_;
  std::function<void()> write_probe_;
  uint64_t unavailable_write_address_ = UINT64_MAX;
  uint64_t unavailable_read_address_ = UINT64_MAX;
  uint64_t unavailable_compare_exchange_address_ = UINT64_MAX;
  uint64_t unavailable_atomic_store_address_ = UINT64_MAX;
  bool unavailable_write_returned_ = false;
  bool unavailable_read_returned_ = false;
  bool unavailable_compare_exchange_returned_ = false;
  bool unavailable_atomic_store_returned_ = false;
  uint32_t successful_compare_exchanges_ = 0;
};

class PacketProcessorFixture {
public:
  explicit PacketProcessorFixture(std::size_t size = 0x10000, uint64_t segment_size = 16)
      : memory(std::make_shared<RetryMemory>(size, segment_size)) {
    handle = vm.register_translated(7, memory, memory);
    access = vm.snapshot(handle);
  }
  std::shared_ptr<RetryMemory> memory;
  GpuVm vm;
  AddressSpaceHandle handle;
  std::optional<GpuVmAccess> access;
  SdmaPacketContinuation continuation;
};

std::array<uint32_t, 7> copy_packet(uint64_t source, uint64_t destination, uint32_t bytes) {
  return {1,
          bytes - 1,
          0,
          static_cast<uint32_t>(source),
          static_cast<uint32_t>(source >> 32),
          static_cast<uint32_t>(destination),
          static_cast<uint32_t>(destination >> 32)};
}

std::vector<uint32_t> swap_packet(SdmaPacketDialect dialect, uint64_t address_a, uint64_t address_b,
                                  uint32_t bytes, bool wait = false, bool signal = false) {
  std::vector<uint32_t> words{0x901u | (wait ? 1u << 30 : 0) | (signal ? 1u << 31 : 0)};
  if (wait) {
    words.insert(words.end(), {3u | (3u << 18), 0x3000, 0, 0, 0, UINT32_MAX, UINT32_MAX});
  }
  // GFX12 operands use system scope, as emitted by ROCr.
  const uint32_t parameter = dialect == SdmaPacketDialect::Gfx1250 ? (3u << 18) | (3u << 26) : 0;
  words.insert(words.end(),
               {bytes - 1, parameter, static_cast<uint32_t>(address_a),
                static_cast<uint32_t>(address_a >> 32), static_cast<uint32_t>(address_b),
                static_cast<uint32_t>(address_b >> 32)});
  if (signal) {
    words.insert(words.end(), {0x70u | (3u << 18), 0x3100, 0, 1, 0});
  }
  return words;
}

TEST(SdmaPacketProcessorTest, SwapHandlesBothLayoutsAndMultipleChunks) {
  for (const SdmaPacketDialect dialect :
       {SdmaPacketDialect::LegacyExtendedCount, SdmaPacketDialect::Gfx1250}) {
    for (const uint32_t bytes : {64u, 4160u}) {
      SCOPED_TRACE(static_cast<int>(dialect));
      SCOPED_TRACE(bytes);
      PacketProcessorFixture fixture;
      for (uint32_t index = 0; index < bytes; ++index) {
        fixture.memory->store<uint8_t>(0x1000 + index,
                                       static_cast<uint8_t>((index * 3 + 1) ^ (index >> 8)));
        fixture.memory->store<uint8_t>(0x5000 + index,
                                       static_cast<uint8_t>((index * 7 + 2) ^ (index >> 8)));
      }
      SdmaPacketProcessor processor(dialect);
      const std::vector<uint32_t> packet = swap_packet(dialect, 0x1000, 0x5000, bytes);
      const SdmaPacketProcessResult result =
          processor.process({.available_dwords = packet,
                             .access = *fixture.access,
                             .continuation = fixture.continuation});
      ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
      EXPECT_EQ(result.packet.retirement_bytes, packet.size() * sizeof(uint32_t));
      EXPECT_TRUE(result.operation_committed);
      for (uint32_t index = 0; index < bytes; ++index) {
        ASSERT_EQ(fixture.memory->load<uint8_t>(0x1000 + index),
                  static_cast<uint8_t>((index * 7 + 2) ^ (index >> 8)));
        ASSERT_EQ(fixture.memory->load<uint8_t>(0x5000 + index),
                  static_cast<uint8_t>((index * 3 + 1) ^ (index >> 8)));
      }
    }
  }
}

TEST(SdmaPacketProcessorTest, SwapAdmitsAndMaintainsEachMemoryEffect) {
  PacketProcessorFixture fixture;
  fixture.memory->store<uint64_t>(0x1000, 0x1122334455667788);
  fixture.memory->store<uint64_t>(0x2000, 0xaabbccddeeff0011);

  bool lease_active = false;
  uint32_t maintenance_acquires = 0;
  uint32_t maintenance_releases = 0;
  std::vector<MemoryIngressSpan> admitted;
  fixture.memory->set_read_probe([&] { EXPECT_TRUE(lease_active); });
  fixture.memory->set_write_probe([&] { EXPECT_TRUE(lease_active); });
  SdmaPacketCallbacks callbacks;
  callbacks.admit_memory_ingress = [&](const GpuVmAccess &access,
                                       std::span<const MemoryIngressSpan> spans) {
    EXPECT_EQ(&access, &*fixture.access);
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(spans.size(), 1u);
    if (spans.size() == 1) {
      admitted.push_back(spans.front());
    }
    return MemoryIngressAdmission{};
  };
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++maintenance_acquires;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++maintenance_releases;
                                  })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  const std::vector<uint32_t> packet = swap_packet(SdmaPacketDialect::Gfx1250, 0x1000, 0x2000, 8);
  const SdmaPacketProcessResult result = processor.process({.available_dwords = packet,
                                                            .access = *fixture.access,
                                                            .continuation = fixture.continuation});

  ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(fixture.memory->load<uint64_t>(0x1000), 0xaabbccddeeff0011);
  EXPECT_EQ(fixture.memory->load<uint64_t>(0x2000), 0x1122334455667788);
  EXPECT_FALSE(lease_active);
  EXPECT_EQ(maintenance_acquires, 4u);
  EXPECT_EQ(maintenance_releases, 4u);
  ASSERT_EQ(admitted.size(), 4u);
  EXPECT_EQ(admitted[0].address, 0x1000u);
  EXPECT_EQ(admitted[0].access, VmAccessKind::Read);
  EXPECT_EQ(admitted[1].address, 0x2000u);
  EXPECT_EQ(admitted[1].access, VmAccessKind::Read);
  EXPECT_EQ(admitted[2].address, 0x1000u);
  EXPECT_EQ(admitted[2].access, VmAccessKind::Write);
  EXPECT_EQ(admitted[3].address, 0x2000u);
  EXPECT_EQ(admitted[3].access, VmAccessKind::Write);
  for (const MemoryIngressSpan &span : admitted) {
    EXPECT_EQ(span.size, 8u);
  }
}

TEST(SdmaPacketProcessorTest, SwapWaitSignalUsesCompactedExtentsAndSignalsAfterBothWrites) {
  for (const bool wait : {false, true}) {
    for (const bool signal : {false, true}) {
      SCOPED_TRACE(wait);
      SCOPED_TRACE(signal);
      PacketProcessorFixture fixture;
      fixture.memory->store<uint64_t>(0x1000, 0x1122334455667788);
      fixture.memory->store<uint64_t>(0x2000, 0xaabbccddeeff0011);
      fixture.memory->store<uint64_t>(0x3000, 1);
      fixture.memory->store<uint64_t>(0x3100, 1);
      SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
      const std::vector<uint32_t> packet =
          swap_packet(SdmaPacketDialect::Gfx1250, 0x1000, 0x2000, 64, wait, signal);
      for (std::size_t size = 0; size < packet.size(); ++size) {
        const SdmaPacketProcessResult result =
            processor.process({.available_dwords = std::span(packet).first(size),
                               .access = *fixture.access,
                               .continuation = fixture.continuation});
        ASSERT_EQ(result.packet.status, PacketProcessStatus::NeedInput);
        EXPECT_FALSE(fixture.continuation.pending());
        EXPECT_EQ(result.packet.required_bytes, (size == 0 ? 1 : packet.size()) * sizeof(uint32_t));
      }
      SdmaPacketProcessResult result = processor.process({.available_dwords = packet,
                                                          .access = *fixture.access,
                                                          .continuation = fixture.continuation});
      if (wait) {
        ASSERT_EQ(result.packet.status, PacketProcessStatus::Blocked);
        EXPECT_EQ(fixture.memory->load<uint64_t>(0x1000), 0x1122334455667788u);
        EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), 1u);
        fixture.memory->store<uint64_t>(0x3000, 0);
        result = processor.process({.available_dwords = {},
                                    .access = *fixture.access,
                                    .continuation = fixture.continuation});
      }
      ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
      EXPECT_EQ(fixture.memory->load<uint64_t>(0x1000), 0xaabbccddeeff0011u);
      EXPECT_EQ(fixture.memory->load<uint64_t>(0x2000), 0x1122334455667788u);
      EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), signal ? 0u : 1u);
    }
  }
}

TEST(SdmaPacketProcessorTest, SwapResumesEachWriteWithoutReadingOverwrittenData) {
  for (const uint64_t blocked_address : {0x1010u, 0x2010u}) {
    SCOPED_TRACE(blocked_address);
    PacketProcessorFixture fixture;
    for (uint32_t index = 0; index < 64; ++index) {
      fixture.memory->store<uint8_t>(0x1000 + index, index + 1);
      fixture.memory->store<uint8_t>(0x2000 + index, 255 - index);
    }
    fixture.memory->store<uint64_t>(0x3100, 1);
    fixture.memory->set_unavailable_write(blocked_address);
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
    const std::vector<uint32_t> packet =
        swap_packet(SdmaPacketDialect::Gfx1250, 0x1000, 0x2000, 64, false, true);
    const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                             .access = *fixture.access,
                                                             .continuation = fixture.continuation});
    ASSERT_EQ(first.packet.status, PacketProcessStatus::Blocked);
    EXPECT_TRUE(first.operation_committed);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), 1u);
    const SdmaPacketProcessResult resumed = processor.process(
        {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
    ASSERT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(fixture.memory->write_calls(0x1000), 1u);
    EXPECT_EQ(fixture.memory->write_calls(0x2000), 1u);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), 0u);
    EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 1u);
    for (uint32_t index = 0; index < 64; ++index) {
      EXPECT_EQ(fixture.memory->load<uint8_t>(0x1000 + index), 255 - index);
      EXPECT_EQ(fixture.memory->load<uint8_t>(0x2000 + index), index + 1);
    }
  }
}

TEST(SdmaPacketProcessorTest, SwapResumesReadsAndSignalWithoutReplayingTheExchange) {
  for (const uint64_t blocked_address : {0x1010u, 0x2010u, 0x3100u}) {
    SCOPED_TRACE(blocked_address);
    PacketProcessorFixture fixture;
    fixture.memory->store<uint64_t>(0x1000, 0x1122334455667788);
    fixture.memory->store<uint64_t>(0x2000, 0xaabbccddeeff0011);
    fixture.memory->store<uint64_t>(0x3100, 1);
    if (blocked_address == 0x3100) {
      fixture.memory->set_unavailable_compare_exchange(blocked_address);
    } else {
      fixture.memory->set_unavailable_read(blocked_address);
    }
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
    const std::vector<uint32_t> packet =
        swap_packet(SdmaPacketDialect::Gfx1250, 0x1000, 0x2000, 64, false, true);
    const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                             .access = *fixture.access,
                                                             .continuation = fixture.continuation});
    ASSERT_EQ(first.packet.status, PacketProcessStatus::Blocked);
    EXPECT_EQ(first.operation_committed, blocked_address == 0x3100);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), 1u);
    const SdmaPacketProcessResult resumed = processor.process(
        {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
    ASSERT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x1000), 0xaabbccddeeff0011u);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x2000), 0x1122334455667788u);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), 0u);
    EXPECT_EQ(fixture.memory->write_calls(0x1000), 1u);
    EXPECT_EQ(fixture.memory->write_calls(0x2000), 1u);
    EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 1u);
  }
}

TEST(SdmaPacketProcessorTest, SwapRejectsUnsupportedFieldsAndInvalidRangesBeforeWriting) {
  for (const SdmaPacketDialect dialect :
       {SdmaPacketDialect::LegacyExtendedCount, SdmaPacketDialect::Gfx1250}) {
    for (const std::pair<std::size_t, uint32_t> field : {std::pair{0u, 1u << 18},
                                                         {0u, 1u << 27},
                                                         {0u, 1u << 28},
                                                         {1u, 1u << 30},
                                                         {2u, 1u << 16},
                                                         {2u, 1u << 24},
                                                         {3u, 1u},
                                                         {5u, 1u}}) {
      SCOPED_TRACE(static_cast<int>(dialect));
      SCOPED_TRACE(field.first);
      SCOPED_TRACE(field.second);
      PacketProcessorFixture fixture;
      SdmaPacketProcessor processor(dialect);
      std::vector<uint32_t> packet = swap_packet(dialect, 0x1000, 0x2000, 64);
      packet[field.first] |= field.second;
      const SdmaPacketProcessResult result =
          processor.process({.available_dwords = packet,
                             .access = *fixture.access,
                             .continuation = fixture.continuation});
      EXPECT_EQ(result.packet.status, PacketProcessStatus::Malformed);
      EXPECT_EQ(result.malformed_header, packet.front());
      EXPECT_FALSE(result.operation_committed);
    }
    for (const uint64_t address_a : {uint64_t{0x10000}, UINT64_MAX - 63}) {
      PacketProcessorFixture fixture;
      fixture.memory->store<uint64_t>(0x2000, 0x12345678);
      SdmaPacketProcessor processor(dialect);
      const std::vector<uint32_t> packet = swap_packet(dialect, address_a, 0x2000, 128);
      const SdmaPacketProcessResult result =
          processor.process({.available_dwords = packet,
                             .access = *fixture.access,
                             .continuation = fixture.continuation});
      EXPECT_EQ(result.packet.status, address_a == 0x10000 ? PacketProcessStatus::Faulted
                                                           : PacketProcessStatus::Malformed);
      EXPECT_FALSE(result.operation_committed);
      EXPECT_EQ(fixture.memory->load<uint64_t>(0x2000), 0x12345678u);
    }
  }
  for (const SdmaPacketDialect dialect :
       {SdmaPacketDialect::Legacy, SdmaPacketDialect::Gfx11Plus, SdmaPacketDialect::Rdna4}) {
    PacketProcessorFixture fixture;
    SdmaPacketProcessor processor(dialect);
    const std::vector<uint32_t> packet = swap_packet(dialect, 0x1000, 0x2000, 64);
    EXPECT_EQ(processor
                  .process({.available_dwords = packet,
                            .access = *fixture.access,
                            .continuation = fixture.continuation})
                  .packet.status,
              PacketProcessStatus::Malformed);
  }
}

TEST(SdmaPacketProcessorTest, SwapRejectsUnsupportedWaitSignalFields) {
  for (const std::pair<std::size_t, uint32_t> field :
       {std::pair{1u, 4u}, {2u, 1u}, {9u, 1u}, {14u, 1u}, {15u, 1u}}) {
    SCOPED_TRACE(field.first);
    PacketProcessorFixture fixture;
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
    std::vector<uint32_t> packet =
        swap_packet(SdmaPacketDialect::Gfx1250, 0x1000, 0x2000, 64, true, true);
    packet[field.first] |= field.second;
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});
    EXPECT_EQ(result.packet.status, PacketProcessStatus::Malformed);
    EXPECT_FALSE(result.operation_committed);
  }
}

TEST(SdmaPacketProcessorTest, SwapAlignmentMatchesEachPacketLayout) {
  for (const SdmaPacketDialect dialect :
       {SdmaPacketDialect::LegacyExtendedCount, SdmaPacketDialect::Gfx1250}) {
    for (const bool offset_address_b : {false, true}) {
      SCOPED_TRACE(static_cast<int>(dialect));
      SCOPED_TRACE(offset_address_b);
      PacketProcessorFixture fixture;
      const uint64_t address_a = offset_address_b ? 0x1000 : 0x1020;
      const uint64_t address_b = offset_address_b ? 0x5020 : 0x5000;
      fixture.memory->store<uint64_t>(address_a, 123);
      fixture.memory->store<uint64_t>(address_b, 456);
      SdmaPacketProcessor processor(dialect);
      const std::vector<uint32_t> packet = swap_packet(dialect, address_a, address_b, 64);
      const SdmaPacketProcessResult result =
          processor.process({.available_dwords = packet,
                             .access = *fixture.access,
                             .continuation = fixture.continuation});
      const bool alignment_accepted = dialect == SdmaPacketDialect::Gfx1250;
      EXPECT_EQ(result.packet.status, alignment_accepted ? PacketProcessStatus::Complete
                                                         : PacketProcessStatus::Malformed);
      EXPECT_EQ(result.operation_committed, alignment_accepted);
      EXPECT_EQ(fixture.memory->load<uint64_t>(address_a), alignment_accepted ? 456u : 123u);
      EXPECT_EQ(fixture.memory->load<uint64_t>(address_b), alignment_accepted ? 123u : 456u);
    }
  }
}

TEST(SdmaPacketProcessorTest, SwapRejectsPartialOverlapAndAcceptsIdenticalAndAdjacentRanges) {
  constexpr uint64_t kStart = 0x1000;
  constexpr uint32_t kBytes = 128;
  for (const SdmaPacketDialect dialect :
       {SdmaPacketDialect::LegacyExtendedCount, SdmaPacketDialect::Gfx1250}) {
    for (const uint32_t offset : {0u, 64u, 128u}) {
      for (const bool reverse : {false, true}) {
        SCOPED_TRACE(static_cast<int>(dialect));
        SCOPED_TRACE(offset);
        SCOPED_TRACE(reverse);
        PacketProcessorFixture fixture;
        std::array<uint8_t, 384> original;
        for (uint32_t index = 0; index < original.size(); ++index) {
          original[index] = static_cast<uint8_t>((index * 3 + 1) ^ (index >> 8));
          fixture.memory->store<uint8_t>(kStart + index, original[index]);
        }
        const uint64_t address_a = reverse ? kStart + offset : kStart;
        const uint64_t address_b = reverse ? kStart : kStart + offset;
        SdmaPacketProcessor processor(dialect);
        const std::vector<uint32_t> packet = swap_packet(dialect, address_a, address_b, kBytes);
        testing::internal::CaptureStderr();
        const SdmaPacketProcessResult result =
            processor.process({.available_dwords = packet,
                               .access = *fixture.access,
                               .continuation = fixture.continuation});
        const std::string log = testing::internal::GetCapturedStderr();
        const bool partial_overlap = offset != 0 && offset < kBytes;
        EXPECT_EQ(result.packet.status,
                  partial_overlap ? PacketProcessStatus::Malformed : PacketProcessStatus::Complete);
        if (partial_overlap) {
          EXPECT_FALSE(result.operation_committed);
          EXPECT_NE(log.find("partially overlapping SDMA swap operands"), std::string::npos);
          EXPECT_NE(log.find(reverse ? "address_a=0x1040 address_b=0x1000 bytes=128"
                                     : "address_a=0x1000 address_b=0x1040 bytes=128"),
                    std::string::npos);
          EXPECT_EQ(std::ranges::count(log, '\n'), 1);
        } else {
          EXPECT_TRUE(log.empty());
        }
        for (uint32_t index = 0; index < original.size(); ++index) {
          uint8_t expected = original[index];
          if (!partial_overlap && index < kBytes) {
            expected = original[index + offset];
          } else if (!partial_overlap && index >= offset && index < offset + kBytes) {
            expected = original[index - offset];
          }
          EXPECT_EQ(fixture.memory->load<uint8_t>(kStart + index), expected) << index;
        }
      }
    }
  }
}

TEST(SdmaPacketProcessorTest, FusedCopyKeepsTheSameReservedAddressPolicyForLinearAndSwap) {
  constexpr uint64_t kAddressA = 0x1000;
  constexpr uint64_t kAddressB = 0x2000;
  constexpr uint64_t kWaitAddress = 0x600;
  constexpr uint64_t kSignalAddress = 0x700;
  constexpr std::size_t kWaitAddressLowDword = 2;
  constexpr std::size_t kSignalAddressLowDword = 15;
  constexpr uint32_t kSubopcodeMask = 0xff00;
  for (const bool swapping : {false, true}) {
    SCOPED_TRACE(swapping);
    PacketProcessorFixture fixture;
    fixture.memory->store<uint64_t>(kAddressA, 123);
    fixture.memory->store<uint64_t>(kAddressB, 456);
    fixture.memory->store<uint64_t>(kWaitAddress, 1);
    fixture.memory->store<uint64_t>(kSignalAddress, 7);
    std::vector<uint32_t> packet =
        swap_packet(SdmaPacketDialect::Gfx1250, kAddressA, kAddressB, 64, true, true);
    // Compare the same fused envelope with only the COPY sub-opcode changed.
    if (!swapping) {
      packet[0] &= ~kSubopcodeMask;
    }
    packet[kWaitAddressLowDword] = static_cast<uint32_t>(kWaitAddress);
    packet[kSignalAddressLowDword] = static_cast<uint32_t>(kSignalAddress);
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});
    ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(fixture.memory->load<uint64_t>(kAddressA), swapping ? 456u : 123u);
    EXPECT_EQ(fixture.memory->load<uint64_t>(kAddressB), 123u);
    EXPECT_EQ(fixture.memory->load<uint64_t>(kWaitAddress), 1u);
    EXPECT_EQ(fixture.memory->load<uint64_t>(kSignalAddress), 7u);
    EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 0u);
  }
}

// The copy-rectangle packet layouts and the dialects that decode them.
struct RectLayout {
  bool gfx12_rect;
  SdmaPacketDialect dialect;
};
constexpr RectLayout kRectLayouts[] = {
    {false, SdmaPacketDialect::LegacyExtendedCount},
    {true, SdmaPacketDialect::Gfx1250},
    {true, SdmaPacketDialect::Rdna4},
};

struct LinearRectOptions {
  uint32_t element = 0;
  uint32_t rect_x = 1;
  uint32_t rect_y = 1;
  uint32_t rect_z = 1;
  uint32_t src_pitch_bytes = 0;
  uint32_t dst_pitch_bytes = 0;
  uint32_t src_slice_bytes = 0;
  uint32_t dst_slice_bytes = 0;
  uint32_t src_off_x = 0;
  uint32_t dst_off_x = 0;
  uint32_t src_off_y = 0;
  uint32_t dst_off_y = 0;
  uint32_t src_off_z = 0;
  uint32_t dst_off_z = 0;
};

std::array<uint32_t, 13> linear_rect_packet(bool gfx12_rect, uint64_t source, uint64_t destination,
                                            const LinearRectOptions &shape) {
  const uint32_t element_bytes = 1u << shape.element;
  const uint32_t src_pitch_elements = shape.src_pitch_bytes / element_bytes;
  const uint32_t dst_pitch_elements = shape.dst_pitch_bytes / element_bytes;
  std::array<uint32_t, 13> packet{};
  packet[0] = 1u | (4u << 8) | (shape.element << 29);
  packet[1] = static_cast<uint32_t>(source);
  packet[2] = static_cast<uint32_t>(source >> 32);
  packet[3] = shape.src_off_x | (shape.src_off_y << 16);
  packet[6] = static_cast<uint32_t>(destination);
  packet[7] = static_cast<uint32_t>(destination >> 32);
  packet[8] = shape.dst_off_x | (shape.dst_off_y << 16);
  const uint32_t pitch_shift = gfx12_rect ? 16u : 13u;
  packet[4] = shape.src_off_z | ((src_pitch_elements - 1u) << pitch_shift);
  packet[9] = shape.dst_off_z | ((dst_pitch_elements - 1u) << pitch_shift);
  if (shape.src_slice_bytes != 0 || shape.dst_slice_bytes != 0) {
    packet[5] = shape.src_slice_bytes / element_bytes - 1u;
    packet[10] = shape.dst_slice_bytes / element_bytes - 1u;
  }
  packet[11] = (shape.rect_x - 1u) | ((shape.rect_y - 1u) << 16);
  packet[12] = shape.rect_z - 1u;
  return packet;
}

TEST(SdmaPacketProcessorTest, DwordFillCompletesEveryEncodedElement) {
  constexpr uint64_t kDestination = 0x200;
  constexpr uint32_t kPattern = 0x44332211;
  constexpr uint32_t kSentinel = 0xaabbccdd;
  constexpr uint32_t kOpConstantFill = 11u;
  constexpr uint32_t kFillSizeDword = 2u;
  for (const auto dialect :
       {SdmaPacketDialect::Legacy, SdmaPacketDialect::LegacyExtendedCount,
        SdmaPacketDialect::Gfx11Plus, SdmaPacketDialect::Rdna4, SdmaPacketDialect::Gfx1250}) {
    for (uint32_t count_field : {0u, 4u}) {
      SCOPED_TRACE(static_cast<int>(dialect));
      SCOPED_TRACE(count_field);
      PacketProcessorFixture fixture;
      ASSERT_TRUE(fixture.access);
      const uint64_t trailing = kDestination + count_field + sizeof(uint32_t);
      fixture.memory->store<uint32_t>(trailing, kSentinel);
      const std::array<uint32_t, 5> packet = {kOpConstantFill | (kFillSizeDword << 30),
                                              static_cast<uint32_t>(kDestination), 0u, kPattern,
                                              count_field};
      SdmaPacketProcessor processor(dialect);
      const auto result = processor.process({.available_dwords = packet,
                                             .access = *fixture.access,
                                             .continuation = fixture.continuation});
      ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
      EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), kPattern);
      if (count_field == 4) {
        EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 4), kPattern);
      }
      EXPECT_EQ(fixture.memory->load<uint32_t>(trailing), kSentinel);
    }
  }
}

TEST(SdmaPacketProcessorTest, Gfx1250GeneratesPageEntriesAcrossChunksAndRetries) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
  constexpr uint32_t destination = 0x1000;
  // PTEPDE_GEN with the UC/snoop header used by the guest kernel. Use high
  // bits in the mask, base and increment, and cross a carry on the second entry.
  constexpr std::array<uint32_t, 10> packet{0x0043000c, destination, 0,      0x63, 0x80000000,
                                            0xfffff000, 4,           0x1000, 1,    514};
  constexpr uint32_t last = destination + 514 * sizeof(uint64_t);
  fixture.memory->set_unavailable_write(last);
  auto result = processor.process({.available_dwords = packet,
                                   .access = *fixture.access,
                                   .continuation = fixture.continuation});
  ASSERT_EQ(result.packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(result.operation_committed);
  EXPECT_EQ(fixture.memory->load<uint64_t>(destination), 0x80000004fffff063ull);
  EXPECT_EQ(fixture.memory->load<uint64_t>(destination + 8), 0x8000000600000063ull);
  EXPECT_EQ(fixture.memory->load<uint64_t>(last - 16), 0x80000205001ff063ull);
  EXPECT_EQ(fixture.memory->load<uint64_t>(last), 0u);

  result = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(result.packet.retirement_bytes, sizeof(packet));
  EXPECT_EQ(fixture.memory->write_calls(destination), 1u);
  EXPECT_EQ(fixture.memory->write_calls(last - 16), 1u);
  EXPECT_EQ(fixture.memory->load<uint64_t>(last), 0x8000020700201063ull);
  EXPECT_EQ(fixture.memory->load<uint64_t>(last + 8), 0u);
}

TEST(SdmaPacketProcessorTest, Gfx1250PageGenerationChecksPacketLayoutAndDestinationRange) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
  const auto process = [&](std::span<const uint32_t> words) {
    return processor.process({.available_dwords = words,
                              .access = *fixture.access,
                              .continuation = fixture.continuation});
  };
  std::array<uint32_t, 10> packet{0x0043000c, 0xfffffff8, 0xffffffff, 0x63, 0, 0, 0, 4096, 0, 1};
  const auto partial = process(std::span(packet).first(9));
  EXPECT_EQ(partial.packet.status, PacketProcessStatus::NeedInput);
  EXPECT_EQ(partial.packet.required_bytes, sizeof(packet));
  EXPECT_FALSE(fixture.continuation.pending());

  // Writing two adjacent entries would wrap the destination of the second.
  const auto wrapped = process(packet);
  EXPECT_EQ(wrapped.packet.status, PacketProcessStatus::Malformed);
  EXPECT_FALSE(wrapped.operation_committed);

  // Other PTEPDE sub-opcodes have different layouts.
  packet[0] |= 1u << 8;
  const auto other = process(std::span(packet).first(1));
  EXPECT_EQ(other.packet.status, PacketProcessStatus::Malformed);
  EXPECT_FALSE(fixture.continuation.pending());
}

TEST(SdmaPacketProcessorTest, ExtendedCountCopiesBeyondFourMiB) {
  constexpr uint64_t kSource = 0x1000;
  constexpr uint64_t kDestination = 0x500000;
  constexpr uint32_t kBytes = 0x400010;
  for (const auto dialect :
       {SdmaPacketDialect::Legacy, SdmaPacketDialect::LegacyExtendedCount,
        SdmaPacketDialect::Gfx11Plus, SdmaPacketDialect::Gfx1250, SdmaPacketDialect::Rdna4}) {
    SCOPED_TRACE(static_cast<int>(dialect));
    PacketProcessorFixture fixture(kDestination + kBytes, 0x1000);
    ASSERT_TRUE(fixture.access);
    // Check both ends of the transfer and the first byte beyond the legacy limit.
    fixture.memory->store<uint32_t>(kSource, 0x12345678);
    fixture.memory->store<uint32_t>(kSource + 0x400000, 0x87654321);
    fixture.memory->store<uint32_t>(kSource + kBytes - 4, 0xabcdef01);
    SdmaPacketProcessor processor(dialect);
    auto packet = copy_packet(kSource, kDestination, kBytes);
    packet[1] |= 0xc0000000; // Reserved high bits must not extend the transfer.
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});
    ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_FALSE(fixture.continuation.pending());
    EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x12345678u);
    if (dialect == SdmaPacketDialect::Legacy) {
      EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 0x400000), 0u);
      EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + kBytes - 4), 0u);
    } else {
      EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 0x400000), 0x87654321u);
      EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + kBytes - 4), 0xabcdef01u);
    }
  }
}

TEST(SdmaPacketProcessorTest, CopyResumesAtFirstUncommittedPhysicalSpan) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kSource = 0x100;
  constexpr uint64_t kDestination = 0x200;
  for (uint32_t index = 0; index < 32; ++index) {
    fixture.memory->store<uint8_t>(kSource + index, static_cast<uint8_t>(index + 1));
  }
  fixture.memory->set_unavailable_write(kDestination + 16);

  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
  const auto packet = copy_packet(kSource, kDestination, 32);
  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});

  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(first.packet.retirement_bytes, packet.size() * sizeof(uint32_t));
  EXPECT_EQ(first.packet.retirement, PacketRetirement::Hold);
  EXPECT_TRUE(first.operation_committed);
  EXPECT_FALSE(first.completion_published);
  EXPECT_TRUE(fixture.continuation.pending());
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);

  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement, PacketRetirement::Retire);
  EXPECT_TRUE(resumed.operation_committed);
  EXPECT_TRUE(resumed.completion_published);
  EXPECT_FALSE(fixture.continuation.pending());
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  for (uint32_t index = 0; index < 32; ++index) {
    EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + index), static_cast<uint8_t>(index + 1));
  }
}

TEST(SdmaPacketProcessorTest, AtomicAdd32RetriesOnOneDwordWithoutPublishingAnHsaSignal) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint32_t kCounter = 0x1404;
  fixture.memory->store<uint32_t>(kCounter - 4, 17);
  fixture.memory->store<uint32_t>(kCounter, 1);
  fixture.memory->store<uint32_t>(kCounter + 4, 19);
  fixture.memory->set_unavailable_compare_exchange(kCounter);

  SdmaPacketCallbacks callbacks;
  callbacks.deliver_interrupt = [](uint32_t) {
    ADD_FAILURE() << "32-bit add must not publish an HSA signal";
    return VmAccessOutcome::Faulted;
  };
  callbacks.admit_memory_ingress = [&](const GpuVmAccess &,
                                       std::span<const MemoryIngressSpan> spans) {
    EXPECT_EQ(spans.size(), 1u);
    for (const auto &span : spans) {
      EXPECT_EQ(span.address, kCounter);
      EXPECT_EQ(span.size, sizeof(uint32_t));
      EXPECT_EQ(span.access, VmAccessKind::Atomic);
    }
    return MemoryIngressAdmission{};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount, std::move(callbacks));
  const std::array<uint32_t, 8> packet{10u | (15u << 25), kCounter, 0, UINT32_MAX,
                                       UINT32_MAX,        0,        0, 0};
  const std::array loop_header{packet.front() | (1u << 16)};
  const auto unsupported = processor.process({.available_dwords = loop_header,
                                              .access = *fixture.access,
                                              .continuation = fixture.continuation});
  ASSERT_EQ(unsupported.packet.status, PacketProcessStatus::Malformed);

  const auto first = processor.process({.available_dwords = packet,
                                        .access = *fixture.access,
                                        .continuation = fixture.continuation});
  ASSERT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_FALSE(first.operation_committed);
  // Another writer changed the counter after the first load. Retry must add
  // to the new value and discard the carry out of the low dword.
  fixture.memory->store<uint32_t>(kCounter, 4);
  const auto resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  ASSERT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement_bytes, sizeof(packet));
  EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 1u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kCounter - 4), 17u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kCounter), 3u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kCounter + 4), 19u);
}

TEST(SdmaPacketProcessorTest, SignalPublicationRetryDoesNotReplayCommittedAtomic) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kSignalValue = 0x1408;
  constexpr uint64_t kMailbox = 0x1500;
  fixture.memory->store<uint64_t>(kSignalValue, 8);
  fixture.memory->store<uint64_t>(kSignalValue + 8, kMailbox);
  fixture.memory->store<uint32_t>(kSignalValue + 16, 37);
  fixture.memory->set_unavailable_atomic_store(kMailbox);
  uint32_t interrupts = 0;
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, {.read_register = {},
                                                             .write_register = {},
                                                             .deliver_interrupt =
                                                                 [&](uint32_t event) {
                                                                   EXPECT_EQ(event, 37u);
                                                                   ++interrupts;
                                                                   return VmAccessOutcome::Complete;
                                                                 },
                                                             .acquire_cache_maintenance = {},
                                                             .timestamp = {},
                                                             .admit_memory_ingress = {},
                                                             .admit_private_uc_gtt_copy_source = {},
                                                             .signal_completed = {}});
  const std::array<uint32_t, 8> packet = {
      10u | (47u << 25), static_cast<uint32_t>(kSignalValue), 0, UINT32_MAX, UINT32_MAX, 0, 0, 0};

  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(first.operation_committed);
  EXPECT_FALSE(first.completion_published);
  EXPECT_EQ(fixture.memory->load<uint64_t>(kSignalValue), 7u);
  EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 1u);
  EXPECT_EQ(interrupts, 0u);

  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(fixture.memory->load<uint64_t>(kSignalValue), 7u);
  EXPECT_EQ(fixture.memory->load<uint64_t>(kMailbox), 37u);
  EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 1u);
  EXPECT_EQ(interrupts, 1u);
}

TEST(SdmaPacketProcessorTest, AtomicSignalDecrementReportsCompletionWithOrWithoutEvent) {
  struct Case {
    const char *name;
    uint32_t event_id;
    uint64_t mailbox;
  };
  for (const Case &test_case : {Case{"GpuOnlySignal", 0, 0}, Case{"EventSignal", 37, 0x1500}}) {
    SCOPED_TRACE(test_case.name);
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    constexpr uint64_t kSignalValue = 0x1408;
    fixture.memory->store<uint64_t>(kSignalValue, 8);
    fixture.memory->store<uint64_t>(kSignalValue + 8, test_case.mailbox);
    fixture.memory->store<uint32_t>(kSignalValue + 16, test_case.event_id);
    std::vector<std::string> events;
    SdmaPacketCallbacks callbacks;
    callbacks.deliver_interrupt = [&](uint32_t event) {
      EXPECT_EQ(event, test_case.event_id);
      events.emplace_back("interrupt");
      return VmAccessOutcome::Complete;
    };
    callbacks.signal_completed = [&] {
      EXPECT_EQ(fixture.memory->load<uint64_t>(kSignalValue), 7u);
      events.emplace_back("signal_completed");
    };
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
    const std::array<uint32_t, 8> packet = {
        10u | (47u << 25), static_cast<uint32_t>(kSignalValue), 0, UINT32_MAX, UINT32_MAX, 0, 0, 0};

    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(fixture.memory->load<uint64_t>(kSignalValue), 7u);
    const std::vector<std::string> expected =
        test_case.event_id == 0 ? std::vector<std::string>{"signal_completed"}
                                : std::vector<std::string>{"interrupt", "signal_completed"};
    EXPECT_EQ(events, expected);
  }
}

TEST(SdmaPacketProcessorTest, AtomicIncrementDoesNotReportSignalCompletion) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kCounter = 0x1408;
  fixture.memory->store<uint64_t>(kCounter, 8);
  uint32_t completions = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.deliver_interrupt = [](uint32_t) { return VmAccessOutcome::Complete; };
  callbacks.signal_completed = [&] { ++completions; };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  const std::array<uint32_t, 8> packet = {
      10u | (47u << 25), static_cast<uint32_t>(kCounter), 0, 1, 0, 0, 0, 0};

  const SdmaPacketProcessResult result = processor.process({.available_dwords = packet,
                                                            .access = *fixture.access,
                                                            .continuation = fixture.continuation});

  EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(fixture.memory->load<uint64_t>(kCounter), 9u);
  EXPECT_EQ(completions, 0u);
}

TEST(SdmaPacketProcessorTest, Gfx1250CopyAddsToItsSignalOnceAfterTheDataWrite) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint32_t kSource = 0x1800;
  constexpr uint32_t kDestination = 0x2800;
  // An XIO counter can occupy any translated, aligned GPU address.
  constexpr uint32_t kSignal = 0x1000;
  fixture.memory->store<uint32_t>(kSource, 0x11223344);
  fixture.memory->store<uint64_t>(kSignal, 7);
  fixture.memory->set_unavailable_compare_exchange(kSignal);
  SdmaPacketCallbacks callbacks;
  callbacks.signal_completed = [] { ADD_FAILURE() << "ADD64 increments an ordinary counter"; };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  // WAIT=0 places the six copy dwords immediately after the header. The
  // five signal dwords are the ADD64 opcode, address and 64-bit addend.
  const std::array<uint32_t, 12> packet = {0x80000001, 3,    0,       kSource, 0, kDestination,
                                           0,          0x6f, kSignal, 0,       5, 1};
  const auto blocked = processor.process({.available_dwords = packet,
                                          .access = *fixture.access,
                                          .continuation = fixture.continuation});
  ASSERT_EQ(blocked.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x11223344u);
  EXPECT_EQ(fixture.memory->load<uint64_t>(kSignal), 7u);

  // A concurrent counter update survives the resumed compare/exchange.
  fixture.memory->store<uint64_t>(kSignal, 9);
  const auto resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  ASSERT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement_bytes, sizeof(packet));
  EXPECT_EQ(fixture.memory->load<uint64_t>(kSignal), 0x1'0000'000eu);
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  EXPECT_EQ(fixture.memory->successful_compare_exchanges(), 1u);
}

TEST(SdmaPacketProcessorTest, SwapSignalDecrementReportsCompletion) {
  for (const bool signal : {false, true}) {
    SCOPED_TRACE(signal);
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    fixture.memory->store<uint64_t>(0x1000, 0x1122334455667788);
    fixture.memory->store<uint64_t>(0x2000, 0xaabbccddeeff0011);
    fixture.memory->store<uint64_t>(0x3100, 1);
    uint32_t completions = 0;
    SdmaPacketCallbacks callbacks;
    callbacks.signal_completed = [&] {
      EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), 0u);
      ++completions;
    };
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
    const std::vector<uint32_t> packet =
        swap_packet(SdmaPacketDialect::Gfx1250, 0x1000, 0x2000, 64, false, signal);

    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(fixture.memory->load<uint64_t>(0x3100), signal ? 0u : 1u);
    EXPECT_EQ(completions, signal ? 1u : 0u);
  }
}

TEST(SdmaPacketProcessorTest, FailedCacheMaintenanceStopsEffectsAndRetirement) {
  constexpr uint64_t kSource = 0x1800;
  constexpr uint64_t kDestination = 0x2800;
  const auto copy = copy_packet(kSource, kDestination, 4);
  const std::vector<std::vector<uint32_t>> packets = {
      {copy.begin(), copy.end()},
      {5, static_cast<uint32_t>(kDestination), 0, 0x11223344},
      {17, 0, 0, 1u << 15, 0, 0},
      {17, 0, 0, 1u << 14, 0, 0},
  };
  for (const auto &packet : packets) {
    SCOPED_TRACE(packet[0]);
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    uint32_t maintenance_calls = 0;
    SdmaPacketCallbacks callbacks;
    callbacks.acquire_cache_maintenance =
        [&](SdmaCacheOperation) -> util::FailureOr<CacheMaintenanceResult> {
      ++maintenance_calls;
      return util::Result::failure();
    };
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});
    EXPECT_EQ(maintenance_calls, 1u);
    EXPECT_EQ(result.packet.status, PacketProcessStatus::Faulted);
    EXPECT_EQ(result.packet.retirement, PacketRetirement::Hold);
    EXPECT_FALSE(result.operation_committed);
    EXPECT_FALSE(result.completion_published);
    EXPECT_EQ(fixture.memory->write_calls(kDestination), 0u);
    EXPECT_FALSE(fixture.continuation.pending());
  }
}

TEST(SdmaPacketProcessorTest, FailedCacheReacquisitionRetiresCommittedCopyPrefix) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kSource = 0x100;
  constexpr uint64_t kDestination = 0x200;
  for (uint32_t index = 0; index < 32; ++index) {
    fixture.memory->store<uint8_t>(kSource + index, static_cast<uint8_t>(index + 1));
  }
  fixture.memory->set_unavailable_write(kDestination + 16);
  uint32_t maintenance_calls = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance =
      [&](SdmaCacheOperation) -> util::FailureOr<CacheMaintenanceResult> {
    ++maintenance_calls;
    if (fixture.memory->write_calls(kDestination + 16) != 0) {
      return util::Result::failure();
    }
    return CacheMaintenanceResult{};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  const auto packet = copy_packet(kSource, kDestination, 32);
  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  ASSERT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  ASSERT_TRUE(first.operation_committed);
  const SdmaPacketProcessResult failed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(failed.packet.status, PacketProcessStatus::Faulted);
  EXPECT_EQ(failed.packet.retirement, PacketRetirement::Retire);
  EXPECT_TRUE(failed.operation_committed);
  EXPECT_FALSE(failed.completion_published);
  EXPECT_FALSE(fixture.continuation.pending());
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  for (uint32_t index = 0; index < 32; ++index) {
    EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + index),
              index < 16 ? static_cast<uint8_t>(index + 1) : 0);
  }
}

TEST(SdmaPacketProcessorTest, CacheLeaseIsReleasedOnUnavailableAndReacquiredOnResume) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kDestination = 0x280;
  fixture.memory->set_unavailable_write(kDestination);

  bool lease_active = false;
  uint32_t acquired = 0;
  uint32_t released = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++acquired;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++released;
                                  })};
  };
  const std::array<uint32_t, 5> packet = {11, static_cast<uint32_t>(kDestination), 0, 0x11223344,
                                          3};
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));

  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_FALSE(lease_active);
  EXPECT_EQ(acquired, 1u);
  EXPECT_EQ(released, 1u);

  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_FALSE(lease_active);
  EXPECT_EQ(acquired, 2u);
  EXPECT_EQ(released, 2u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x11223344u);
}

TEST(SdmaPacketProcessorTest, Sdma4RegisterWriteUsesDwordIndicesAndRequiresAllBytes) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  uint32_t writes = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.write_register = [&](uint32_t address, uint32_t value) {
    EXPECT_EQ(address, 0x6302cu);
    EXPECT_EQ(value, 0x3fe00001u);
    ++writes;
    return VmAccessOutcome::Complete;
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount, std::move(callbacks));
  std::array<uint32_t, 3> packet = {0xf000000e, 0x18c0b, 0x3fe00001};
  const auto submit = [&] {
    return processor.process({.available_dwords = packet,
                              .access = *fixture.access,
                              .continuation = fixture.continuation});
  };
  EXPECT_EQ(submit().packet.status, PacketProcessStatus::Complete);
  packet[0] = 0x7000000e;
  EXPECT_EQ(submit().packet.status, PacketProcessStatus::Malformed);
  packet[0] = 0xf000000e;
  packet[1] = 0x40000;
  EXPECT_EQ(submit().packet.status, PacketProcessStatus::Malformed);
  EXPECT_EQ(writes, 1u);
}

TEST(SdmaPacketProcessorTest, Sdma4HdpPollAcknowledgesOnlyAfterCacheMaintenance) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  uint32_t attempts = 0;
  SdmaPacketCallbacks callbacks;
  constexpr uint32_t base = 0xd20 + 0x40;
  callbacks.hdp_registers = {(base + 0x107) * 4, (base + 0x106) * 4};
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    if (++attempts == 1) {
      return CacheMaintenanceResult{.outcome = CacheMaintenanceOutcome::Retry};
    }
    return CacheMaintenanceResult{};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount, std::move(callbacks));
  std::array<uint32_t, 6> packet = {
      0x34000008, (base + 0x107) * 4, (base + 0x106) * 4, 0x400, 0x400, 10};
  const auto submit = [&](std::span<const uint32_t> words) {
    return processor.process({.available_dwords = words,
                              .access = *fixture.access,
                              .continuation = fixture.continuation});
  };
  const auto first = submit(packet);
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(first.packet.retirement, PacketRetirement::Hold);
  EXPECT_FALSE(first.operation_committed);
  EXPECT_EQ(submit({}).packet.status, PacketProcessStatus::Complete);
  packet[3] = packet[4] = 0x800;
  EXPECT_EQ(submit(packet).packet.status, PacketProcessStatus::Complete);
  packet[2] += 4;
  EXPECT_EQ(submit(packet).packet.status, PacketProcessStatus::Malformed);
  EXPECT_EQ(attempts, 3u);
}

TEST(SdmaPacketProcessorTest, Sdma4RocrFlushRetriesWithoutReadingPrivilegedRegisters) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  uint32_t reads = 0;
  uint32_t attempts = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.read_register = [&](uint32_t) {
    ++reads;
    return SdmaPacketRegisterReadResult{.outcome = VmAccessOutcome::Faulted};
  };
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    return CacheMaintenanceResult{.outcome = ++attempts == 1 ? CacheMaintenanceOutcome::Retry
                                                             : CacheMaintenanceOutcome::Complete};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount, std::move(callbacks));
  const auto submit = [&](std::span<const uint32_t> words) {
    return processor.process({.available_dwords = words,
                              .access = *fixture.access,
                              .continuation = fixture.continuation});
  };
  std::array<uint32_t, 6> packet = {8, 0, 0x80000000, 0, 0, 0};
  const auto blocked = submit(packet);
  ASSERT_EQ(blocked.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(blocked.packet.retirement, PacketRetirement::Hold);
  EXPECT_FALSE(blocked.operation_committed);
  const auto resumed = submit({});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement_bytes, sizeof(packet));
  EXPECT_TRUE(resumed.operation_committed);
  EXPECT_EQ(reads, 0u);
  EXPECT_EQ(attempts, 2u);

  // A different register poll on a user ring must still reach the rejecting hook.
  packet[1] = 4;
  EXPECT_EQ(submit(packet).packet.status, PacketProcessStatus::Faulted);
  EXPECT_EQ(reads, 1u);
  EXPECT_EQ(attempts, 2u);
}

TEST(SdmaPacketProcessorTest, PreEffectMaintenanceRefusalRetainsFenceForRetry) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kDestination = 0x280;
  uint32_t attempts = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    if (++attempts == 1) {
      return CacheMaintenanceResult{.outcome = CacheMaintenanceOutcome::Retry};
    }
    return CacheMaintenanceResult{};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  const std::array<uint32_t, 4> packet = {5, static_cast<uint32_t>(kDestination), 0, 0x11223344};

  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(first.packet.retirement, PacketRetirement::Hold);
  EXPECT_EQ(first.packet.retirement_bytes, packet.size() * sizeof(uint32_t));
  EXPECT_FALSE(first.operation_committed);
  EXPECT_FALSE(first.completion_published);
  EXPECT_TRUE(fixture.continuation.pending());
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 0u);

  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement, PacketRetirement::Retire);
  EXPECT_TRUE(resumed.operation_committed);
  EXPECT_TRUE(resumed.completion_published);
  EXPECT_FALSE(fixture.continuation.pending());
  EXPECT_EQ(attempts, 2u);
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x11223344u);
}

TEST(SdmaPacketProcessorTest, MaintenanceRetryRetainsGcrWithoutCommitting) {
  for (uint32_t flags : {1u << 15, 1u << 14}) {
    SCOPED_TRACE(flags);
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    uint32_t attempts = 0;
    SdmaPacketCallbacks callbacks;
    callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
      EXPECT_EQ(operation, flags == (1u << 15) ? SdmaCacheOperation::WritebackInvalidate
                                               : SdmaCacheOperation::Invalidate);
      if (++attempts == 1) {
        return CacheMaintenanceResult{.outcome = CacheMaintenanceOutcome::Retry};
      }
      return CacheMaintenanceResult{};
    };
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
    const std::array<uint32_t, 6> packet = {17, 0, 0, flags, 0, 0};
    const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                             .access = *fixture.access,
                                                             .continuation = fixture.continuation});
    EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
    EXPECT_EQ(first.packet.retirement, PacketRetirement::Hold);
    EXPECT_FALSE(first.operation_committed);
    EXPECT_TRUE(fixture.continuation.pending());
    const SdmaPacketProcessResult resumed = processor.process(
        {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
    EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
    EXPECT_TRUE(resumed.operation_committed);
    EXPECT_FALSE(fixture.continuation.pending());
    EXPECT_EQ(attempts, 2u);
  }
}

TEST(SdmaPacketProcessorTest, MaintenanceRefusalKeepsTokenizedWriteProgress) {
  PacketProcessorFixture fixture(0x10000, 16);
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kDestination = 0x280;
  uint32_t attempts = 0;
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    if (++attempts == 2) {
      return CacheMaintenanceResult{.outcome = CacheMaintenanceOutcome::Retry};
    }
    return CacheMaintenanceResult{};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  const std::array<uint32_t, 12> packet = {
      2,          static_cast<uint32_t>(kDestination),
      0,          7,
      0x04030201, 0x08070605,
      0x0c0b0a09, 0x100f0e0d,
      0x14131211, 0x18171615,
      0x1c1b1a19, 0x201f1e1d,
  };

  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(first.packet.retirement, PacketRetirement::Hold);
  EXPECT_TRUE(first.operation_committed);
  EXPECT_FALSE(first.completion_published);
  EXPECT_TRUE(fixture.continuation.pending());
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  EXPECT_EQ(fixture.memory->write_calls(kDestination + 16), 0u);

  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement, PacketRetirement::Retire);
  EXPECT_TRUE(resumed.operation_committed);
  EXPECT_TRUE(resumed.completion_published);
  EXPECT_FALSE(fixture.continuation.pending());
  EXPECT_EQ(attempts, 3u);
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  EXPECT_EQ(fixture.memory->write_calls(kDestination + 16), 1u);
  for (uint32_t index = 0; index < 32; ++index) {
    EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + index), index + 1);
  }
}

TEST(SdmaPacketProcessorTest, CacheMaintenanceCoversEachLocalBackingSpan) {
  PacketProcessorFixture fixture(0x10000, 16);
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kDestination = 0x280;
  bool lease_active = false;
  uint32_t acquired = 0;
  uint32_t released = 0;
  uint32_t writes = 0;
  fixture.memory->set_write_probe([&] {
    EXPECT_TRUE(lease_active);
    ++writes;
  });
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++acquired;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++released;
                                  })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  const std::array<uint32_t, 12> packet = {
      2, static_cast<uint32_t>(kDestination), 0, 7, 1, 2, 3, 4, 5, 6, 7, 8};

  const auto result = processor.process({.available_dwords = packet,
                                         .access = *fixture.access,
                                         .continuation = fixture.continuation});
  EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_FALSE(lease_active);
  EXPECT_EQ(writes, 2u);
  EXPECT_EQ(acquired, 2u);
  EXPECT_EQ(released, 2u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 1u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 28), 8u);
}

TEST(SdmaPacketProcessorTest, IndirectBufferRetainsNestedWriteProgress) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kIndirect = 0x600;
  constexpr uint64_t kDestination = 0x700;
  const std::array<uint32_t, 12> indirect = {
      2,          static_cast<uint32_t>(kDestination),
      0,          7,
      0x04030201, 0x08070605,
      0x0c0b0a09, 0x100f0e0d,
      0x14131211, 0x18171615,
      0x1c1b1a19, 0x201f1e1d,
  };
  for (std::size_t index = 0; index < indirect.size(); ++index) {
    fixture.memory->store<uint32_t>(kIndirect + index * 4, indirect[index]);
  }
  fixture.memory->set_unavailable_write(kDestination + 16);
  const std::array<uint32_t, 6> packet = {
      4, static_cast<uint32_t>(kIndirect), 0, static_cast<uint32_t>(indirect.size()), 0, 0};
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);

  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(first.operation_committed);
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement_bytes, packet.size() * sizeof(uint32_t));
  EXPECT_EQ(fixture.memory->write_calls(kDestination), 1u);
  for (uint32_t index = 0; index < 32; ++index) {
    EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + index), static_cast<uint8_t>(index + 1));
  }
}

TEST(SdmaPacketProcessorTest, MemoryPollRefreshesValueAfterUnsatisfiedPredicate) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kPollAddress = 0x900;
  fixture.memory->store<uint64_t>(kPollAddress, 0);
  const std::array<uint32_t, 8> packet = {
      8u | (5u << 8) | (3u << 28),
      static_cast<uint32_t>(kPollAddress),
      static_cast<uint32_t>(kPollAddress >> 32),
      1,
      0,
      UINT32_MAX,
      UINT32_MAX,
      0,
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);

  const SdmaPacketProcessResult first = processor.process({.available_dwords = packet,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(fixture.continuation.pending());

  fixture.memory->store<uint64_t>(kPollAddress, 1);
  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement, PacketRetirement::Retire);
  EXPECT_FALSE(fixture.continuation.pending());
}

TEST(SdmaPacketProcessorTest, ReportsBoundedInputNeededWithoutRetainingAPartialPacket) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);

  const SdmaPacketProcessResult empty = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(empty.packet.status, PacketProcessStatus::NeedInput);
  EXPECT_EQ(empty.packet.required_bytes, sizeof(uint32_t));
  EXPECT_FALSE(fixture.continuation.pending());

  const std::array<uint32_t, 1> fence_header = {5};
  const SdmaPacketProcessResult fixed = processor.process({.available_dwords = fence_header,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(fixed.packet.status, PacketProcessStatus::NeedInput);
  EXPECT_EQ(fixed.packet.required_bytes, 4 * sizeof(uint32_t));
  EXPECT_FALSE(fixture.continuation.pending());

  const std::array<uint32_t, 4> write_prefix = {2, 0x200, 0, 3};
  const SdmaPacketProcessResult variable =
      processor.process({.available_dwords = write_prefix,
                         .access = *fixture.access,
                         .continuation = fixture.continuation});
  EXPECT_EQ(variable.packet.status, PacketProcessStatus::NeedInput);
  EXPECT_EQ(variable.packet.required_bytes, 8 * sizeof(uint32_t));
  EXPECT_FALSE(fixture.continuation.pending());

  const std::array<uint32_t, 1> unsupported_atomic = {10};
  const SdmaPacketProcessResult malformed =
      processor.process({.available_dwords = unsupported_atomic,
                         .access = *fixture.access,
                         .continuation = fixture.continuation});
  EXPECT_EQ(malformed.packet.status, PacketProcessStatus::Malformed);
  EXPECT_EQ(malformed.packet.required_bytes, 0u);
  EXPECT_FALSE(fixture.continuation.pending());
}

TEST(SdmaPacketProcessorTest, ConditionalReportsSkippedRetirementFromItsHeaderOnly) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
  const std::array<uint32_t, 5> conditional = {9, 0x300, 0, 1, 7};

  const SdmaPacketProcessResult result = processor.process({.available_dwords = conditional,
                                                            .access = *fixture.access,
                                                            .continuation = fixture.continuation});

  EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(result.packet.retirement, PacketRetirement::Retire);
  EXPECT_EQ(result.packet.retirement_bytes, 12 * sizeof(uint32_t));
  EXPECT_FALSE(fixture.continuation.pending());
}

TEST(SdmaPacketProcessorTest, ProcessesOnlyTheDecodedPacketExtentFromALargeSuffix) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kPollAddress = 0x900;
  fixture.memory->store<uint64_t>(kPollAddress, 0);

  std::vector<uint32_t> unread_suffix(4096, 0xff);
  const std::array<uint32_t, 8> poll = {
      8u | (5u << 8) | (3u << 28),
      static_cast<uint32_t>(kPollAddress),
      0,
      1,
      0,
      UINT32_MAX,
      UINT32_MAX,
      0,
  };
  std::ranges::copy(poll, unread_suffix.begin());
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);

  const SdmaPacketProcessResult first = processor.process({.available_dwords = unread_suffix,
                                                           .access = *fixture.access,
                                                           .continuation = fixture.continuation});
  EXPECT_EQ(first.packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(first.packet.retirement_bytes, poll.size() * sizeof(uint32_t));
  EXPECT_TRUE(fixture.continuation.pending());

  fixture.memory->store<uint64_t>(kPollAddress, 1);
  const SdmaPacketProcessResult resumed = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(resumed.packet.retirement_bytes, poll.size() * sizeof(uint32_t));
  EXPECT_FALSE(fixture.continuation.pending());
}

TEST(SdmaPacketProcessorTest, LinearRectCopiesPitchedRowsAndSkipsTheGap) {
  for (const auto &test_case : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(test_case.dialect));
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    constexpr uint64_t kSource = 0x1000;
    constexpr uint64_t kDestination = 0x1800;
    fixture.memory->store<uint64_t>(kSource, 0x1122334455667788ull);
    fixture.memory->store<uint64_t>(kSource + 8, 0xaabbccddeeff0011ull);
    for (uint32_t i = 0; i < 32; ++i) {
      fixture.memory->store<uint8_t>(kDestination + i, 0x5a);
    }

    const std::array<uint32_t, 13> packet = linear_rect_packet(
        test_case.gfx12_rect, kSource, kDestination,
        {.rect_x = 4, .rect_y = 2, .rect_z = 1, .src_pitch_bytes = 8, .dst_pitch_bytes = 16});
    SdmaPacketProcessor processor(test_case.dialect);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete)
        << static_cast<int>(test_case.dialect);
    EXPECT_EQ(result.packet.retirement_bytes, packet.size() * sizeof(uint32_t));
    EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x55667788u);
    EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 16), 0xeeff0011u);
    EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + 4), 0x5a);
    EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + 15), 0x5a);
  }
}

TEST(SdmaPacketProcessorTest, LinearRectHonorsElementSizeAndSlicePitch) {
  for (const auto &test_case : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(test_case.dialect));
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    constexpr uint64_t kSource = 0x2000;
    constexpr uint64_t kDestination = 0x3000;
    constexpr uint32_t kBytes = 128;
    for (uint32_t i = 0; i < kBytes; ++i) {
      fixture.memory->store<uint8_t>(kSource + i, static_cast<uint8_t>(i + 1));
    }

    // 16-byte elements, two rows, then a second slice. Matches the dword-aligned
    // rectangle hipMemcpy2D submits, plus a slice so the Z stride is exercised.
    const std::array<uint32_t, 13> packet =
        linear_rect_packet(test_case.gfx12_rect, kSource, kDestination,
                           {.element = 4,
                            .rect_x = 2,
                            .rect_y = 2,
                            .rect_z = 2,
                            .src_pitch_bytes = 32,
                            .dst_pitch_bytes = 32,
                            .src_slice_bytes = 64,
                            .dst_slice_bytes = 64});
    SdmaPacketProcessor processor(test_case.dialect);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(result.packet.retirement_bytes, 13u * sizeof(uint32_t));
    for (uint32_t i = 0; i < kBytes; ++i) {
      EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + i), static_cast<uint8_t>(i + 1))
          << "byte " << i;
    }
  }
}

TEST(SdmaPacketProcessorTest, LinearRectKeepsDistinctPaddedSliceStrides) {
  // 16-byte elements, two per row. The source rows are 48 bytes apart and its slices
  // 128 apart; the destination rows are 64 and its slices 160. Each slice pitch
  // exceeds two row pitches, so a copy that flattens the volume into rows moves the
  // wrong bytes and writes into the padding.
  constexpr uint64_t kSource = 0x2000;
  constexpr uint64_t kDestination = 0x3000;
  constexpr uint32_t kRowBytes = 32;
  constexpr uint32_t kRows = 2;
  constexpr uint32_t kSlices = 3;
  constexpr uint32_t kSrcPitch = 48;
  constexpr uint32_t kDstPitch = 64;
  constexpr uint32_t kSrcSlice = 128;
  constexpr uint32_t kDstSlice = 160;
  constexpr uint8_t kGap = 0xee;
  for (const auto &test_case : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(test_case.dialect));
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    for (uint32_t i = 0; i < kSrcSlice * kSlices; ++i) {
      fixture.memory->store<uint8_t>(kSource + i, static_cast<uint8_t>(i + 1));
    }
    for (uint32_t i = 0; i < kDstSlice * kSlices; ++i) {
      fixture.memory->store<uint8_t>(kDestination + i, kGap);
    }

    const std::array<uint32_t, 13> packet =
        linear_rect_packet(test_case.gfx12_rect, kSource, kDestination,
                           {.element = 4,
                            .rect_x = kRowBytes / 16,
                            .rect_y = kRows,
                            .rect_z = kSlices,
                            .src_pitch_bytes = kSrcPitch,
                            .dst_pitch_bytes = kDstPitch,
                            .src_slice_bytes = kSrcSlice,
                            .dst_slice_bytes = kDstSlice});
    SdmaPacketProcessor processor(test_case.dialect);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
    for (uint32_t i = 0; i < kDstSlice * kSlices; ++i) {
      const uint32_t slice = i / kDstSlice;
      const uint32_t row = (i % kDstSlice) / kDstPitch;
      const uint32_t column = (i % kDstSlice) % kDstPitch;
      const bool copied = row < kRows && column < kRowBytes;
      const uint8_t expected =
          copied ? static_cast<uint8_t>(slice * kSrcSlice + row * kSrcPitch + column + 1) : kGap;
      EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + i), expected)
          << "slice " << slice << " row " << row << " column " << column;
    }
  }
}

TEST(SdmaPacketProcessorTest, LinearRectUsesZOriginWhenTheCopyIsOneSlice) {
  for (const auto &test_case : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(test_case.dialect));
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    constexpr uint64_t kSource = 0x1000;
    constexpr uint64_t kDestination = 0x1800;
    fixture.memory->store<uint32_t>(kSource, 0x11111111u);
    fixture.memory->store<uint32_t>(kSource + 32, 0x22222222u);
    fixture.memory->store<uint32_t>(kDestination, 0);

    const std::array<uint32_t, 13> packet =
        linear_rect_packet(test_case.gfx12_rect, kSource, kDestination,
                           {.rect_x = 4,
                            .rect_y = 1,
                            .rect_z = 1,
                            .src_pitch_bytes = 4,
                            .dst_pitch_bytes = 4,
                            .src_slice_bytes = 32,
                            .dst_slice_bytes = 32,
                            .src_off_z = 1});
    SdmaPacketProcessor processor(test_case.dialect);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete)
        << static_cast<int>(test_case.dialect);
    EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x22222222u)
        << static_cast<int>(test_case.dialect);
  }
}

TEST(SdmaPacketProcessorTest, LinearRectScalesXOriginsByTheElementSize) {
  for (const auto &test_case : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(test_case.dialect));
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    constexpr uint64_t kSource = 0x1000;
    constexpr uint64_t kDestination = 0x1800;
    constexpr uint32_t kSrcPitch = 16;
    constexpr uint32_t kDstPitch = 24;
    constexpr uint32_t kSrcOffset = 2;
    constexpr uint32_t kDstOffset = 6;
    constexpr uint32_t kRowBytes = 4;
    constexpr uint32_t kRows = 2;
    constexpr uint8_t kGap = 0x5a;
    for (uint32_t i = 0; i < kSrcPitch * kRows; ++i) {
      fixture.memory->store<uint8_t>(kSource + i, static_cast<uint8_t>(i + 1));
    }
    for (uint32_t i = 0; i < kDstPitch * kRows; ++i) {
      fixture.memory->store<uint8_t>(kDestination + i, kGap);
    }

    // 2-byte elements: X origins of 1 and 3 elements are byte offsets 2 and 6.
    const std::array<uint32_t, 13> packet =
        linear_rect_packet(test_case.gfx12_rect, kSource, kDestination,
                           {.element = 1,
                            .rect_x = kRowBytes / 2,
                            .rect_y = kRows,
                            .rect_z = 1,
                            .src_pitch_bytes = kSrcPitch,
                            .dst_pitch_bytes = kDstPitch,
                            .src_off_x = 1,
                            .dst_off_x = 3});
    SdmaPacketProcessor processor(test_case.dialect);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
    for (uint32_t i = 0; i < kDstPitch * kRows; ++i) {
      const uint32_t row = i / kDstPitch;
      const uint32_t column = i % kDstPitch;
      const bool copied = column >= kDstOffset && column < kDstOffset + kRowBytes;
      const uint8_t expected =
          copied ? static_cast<uint8_t>(row * kSrcPitch + kSrcOffset + (column - kDstOffset) + 1)
                 : kGap;
      EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + i), expected)
          << "row " << row << " column " << column;
    }
  }
}

TEST(SdmaPacketProcessorTest, LinearRectAppliesSourceAndDestinationYOrigins) {
  for (const auto &test_case : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(test_case.dialect));
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    constexpr uint64_t kSource = 0x1000;
    constexpr uint64_t kDestination = 0x1800;
    // Source rows are 8 bytes apart and hold their row number, so a copy that
    // starts at the wrong row shows up in the destination bytes.
    for (uint32_t i = 0; i < 32; ++i) {
      fixture.memory->store<uint8_t>(kSource + i, static_cast<uint8_t>(0x10 * (i / 8) + (i % 8)));
    }
    for (uint32_t i = 0; i < 64; ++i) {
      fixture.memory->store<uint8_t>(kDestination + i, 0x5a);
    }

    // Copy 4x2 bytes from source row 1 to destination row 2 (16-byte pitch).
    const std::array<uint32_t, 13> packet =
        linear_rect_packet(test_case.gfx12_rect, kSource, kDestination,
                           {.rect_x = 4,
                            .rect_y = 2,
                            .rect_z = 1,
                            .src_pitch_bytes = 8,
                            .dst_pitch_bytes = 16,
                            .src_off_y = 1,
                            .dst_off_y = 2});
    SdmaPacketProcessor processor(test_case.dialect);
    const SdmaPacketProcessResult result =
        processor.process({.available_dwords = packet,
                           .access = *fixture.access,
                           .continuation = fixture.continuation});

    ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
    for (uint32_t i = 0; i < 64; ++i) {
      uint8_t expected = 0x5a;
      if (i >= 32 && i < 36) {
        expected = static_cast<uint8_t>(0x10 + (i - 32));
      } else if (i >= 48 && i < 52) {
        expected = static_cast<uint8_t>(0x20 + (i - 48));
      }
      EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + i), expected) << "byte " << i;
    }
  }
}

TEST(SdmaPacketProcessorTest, LinearRectAcceptsTheGfx1250RuntimeFields) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kSource = 0x1000;
  constexpr uint64_t kDestination = 0x1800;
  fixture.memory->store<uint64_t>(kSource, 0x1122334455667788ull);
  fixture.memory->store<uint64_t>(kSource + 8, 0xaabbccddeeff0011ull);
  for (uint32_t i = 0; i < 16; ++i) {
    fixture.memory->store<uint8_t>(kDestination + i, 0x5a);
  }

  std::array<uint32_t, 13> packet = linear_rect_packet(true, kSource, kDestination,
                                                       {.rect_x = 4,
                                                        .rect_y = 1,
                                                        .rect_z = 1,
                                                        .src_pitch_bytes = 16,
                                                        .dst_pitch_bytes = 16,
                                                        .src_off_x = 8,
                                                        .dst_off_x = 4});
  // ROCr sets HEADER.npd and system scope for both sides on gfx1250. The scope
  // fields share bit positions with the pre-GFX12 endian swap.
  constexpr uint32_t kSystemScope = 3;
  packet[0] |= 1u << 28;
  packet[12] |= (kSystemScope << 18) | (kSystemScope << 26);

  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
  const SdmaPacketProcessResult result = processor.process({.available_dwords = packet,
                                                            .access = *fixture.access,
                                                            .continuation = fixture.continuation});

  EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 4), 0xeeff0011u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x5a5a5a5au);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination + 8), 0x5a5a5a5au);
}

TEST(SdmaPacketProcessorTest, LinearRectResumesWithinTheSecondChunk) {
  constexpr uint64_t kSource = 0x1000;
  constexpr uint64_t kDestination = 0x8000;
  constexpr uint32_t kRowBytes = 6000;
  constexpr uint32_t kRows = 2;
  constexpr uint32_t kSrcPitch = 6400;
  constexpr uint32_t kDstPitch = 6144;
  constexpr uint32_t kDstX = 32;
  constexpr uint8_t kGap = 0xe7;
  for (const auto &layout : kRectLayouts) {
    SCOPED_TRACE(static_cast<int>(layout.dialect));
    PacketProcessorFixture fixture(0x10000, 256);
    ASSERT_TRUE(fixture.access);
    const auto pattern = [](uint32_t i) { return static_cast<uint8_t>((i * 17 + i / 251) % 251); };
    for (uint32_t i = 0; i < kSrcPitch * kRows; ++i) {
      fixture.memory->store<uint8_t>(kSource + i, pattern(i));
    }
    for (uint32_t i = 0; i < kDstPitch * kRows; ++i) {
      fixture.memory->store<uint8_t>(kDestination + i, kGap);
    }
    // Stop after the first physical span in chunk two has committed.
    constexpr uint64_t kBlocked = kDestination + 4096 + 256;
    fixture.memory->set_unavailable_write(kBlocked);
    const auto packet = linear_rect_packet(layout.gfx12_rect, kSource, kDestination,
                                           {.rect_x = kRowBytes,
                                            .rect_y = kRows,
                                            .src_pitch_bytes = kSrcPitch,
                                            .dst_pitch_bytes = kDstPitch,
                                            .dst_off_x = kDstX});
    SdmaPacketProcessor processor(layout.dialect);
    const auto first = processor.process({.available_dwords = packet,
                                          .access = *fixture.access,
                                          .continuation = fixture.continuation});
    ASSERT_EQ(first.packet.status, PacketProcessStatus::Blocked);
    ASSERT_TRUE(fixture.continuation.pending());
    EXPECT_EQ(fixture.memory->write_calls(kDestination + kDstX), 1u);
    EXPECT_EQ(fixture.memory->write_calls(kDestination + 4096 + kDstX), 1u);
    EXPECT_EQ(fixture.memory->load<uint8_t>(kBlocked), kGap);
    const auto resumed = processor.process(
        {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
    ASSERT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(resumed.packet.retirement_bytes, packet.size() * sizeof(uint32_t));
    EXPECT_FALSE(fixture.continuation.pending());
    EXPECT_EQ(fixture.memory->write_calls(kDestination + kDstX), 1u);
    EXPECT_EQ(fixture.memory->write_calls(kDestination + 4096 + kDstX), 1u);
    EXPECT_EQ(fixture.memory->write_calls(kBlocked), 2u);
    for (uint32_t i = 0; i < kDstPitch * kRows; ++i) {
      const uint32_t row = i / kDstPitch;
      const uint32_t column = i % kDstPitch;
      const bool copied = column >= kDstX && column < kDstX + kRowBytes;
      EXPECT_EQ(fixture.memory->load<uint8_t>(kDestination + i),
                copied ? pattern(row * kSrcPitch + column - kDstX) : kGap)
          << "row " << row << " column " << column;
    }
  }
}

TEST(SdmaPacketProcessorTest, LargeSubWindowResumesWithIndependentRowAndSliceStrides) {
  PacketProcessorFixture fixture(0xb0000);
  ASSERT_TRUE(fixture.access);
  constexpr uint32_t kSource = 0x1000;
  constexpr uint32_t kDestination = 0xa0000;
  // Copy three rows in each of two slices. XIO's 69,633-byte source
  // pitch needs bit 16 even after encoding the pitch minus one.
  constexpr uint32_t kSrcPitch = 69'633;
  constexpr uint32_t kSrcSlice = 0x50000;
  const std::array<uint32_t, 20> packet{
      0x2401, kSource, 0, 0x4000, 1, 0, kSrcPitch - 1, kSrcSlice - 1, 0, kDestination, 0, 4, 0, 1,
      15,     63,      0, 3,      2, 1};
  const std::array<uint32_t, 6> reads{0x16001, 0x27002, 0x38003, 0x66001, 0x77002, 0x88003};
  const std::array<uint32_t, 6> writes{0xa0044, 0xa0054, 0xa0064, 0xa0084, 0xa0094, 0xa00a4};
  for (auto address : reads) {
    fixture.memory->store<uint32_t>(address, address);
  }
  fixture.memory->set_unavailable_write(writes[1]);
  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount);
  const auto partial = processor.process({.available_dwords = std::span(packet).first(19),
                                          .access = *fixture.access,
                                          .continuation = fixture.continuation});
  ASSERT_EQ(partial.packet.status, PacketProcessStatus::NeedInput);
  EXPECT_EQ(partial.packet.required_bytes, sizeof(packet));
  EXPECT_FALSE(fixture.continuation.pending());
  const auto blocked = processor.process({.available_dwords = packet,
                                          .access = *fixture.access,
                                          .continuation = fixture.continuation});
  ASSERT_EQ(blocked.packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(blocked.operation_committed);
  const auto result = processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = fixture.continuation});
  ASSERT_EQ(result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(result.packet.retirement_bytes, sizeof(packet));
  EXPECT_EQ(fixture.memory->write_calls(writes[0]), 1u);
  for (std::size_t i = 0; i < writes.size(); ++i) {
    EXPECT_EQ(fixture.memory->load<uint32_t>(writes[i]), reads[i]);
    EXPECT_EQ(fixture.memory->load<uint32_t>(writes[i] + 4), 0u);
  }
}

TEST(SdmaPacketProcessorTest, LargeSubWindowRejectsOverflowAndUnsupportedLayoutsBeforeWriting) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  std::array<uint32_t, 20> packet{0x2401, 0x1000};
  packet[9] = 0x2000;
  const auto reject = [&](SdmaPacketDialect dialect) {
    SdmaPacketProcessor processor(dialect);
    const auto result = processor.process({.available_dwords = packet,
                                           .access = *fixture.access,
                                           .continuation = fixture.continuation});
    EXPECT_EQ(result.packet.status, PacketProcessStatus::Malformed);
    EXPECT_EQ(result.packet.retirement, PacketRetirement::Hold);
    EXPECT_FALSE(result.operation_committed);
  };
  for (auto dialect : {SdmaPacketDialect::Legacy, SdmaPacketDialect::Gfx11Plus,
                       SdmaPacketDialect::Rdna4, SdmaPacketDialect::Gfx1250}) {
    reject(dialect);
  }
  for (unsigned index : {0u, 8u, 16u}) {
    packet[index] |= 1u << 16;
    reject(SdmaPacketDialect::LegacyExtendedCount);
    packet[index] &= ~(1u << 16);
  }
  // Two 2^32 dimensions overflow the transfer count.
  packet[17] = packet[18] = UINT32_MAX;
  reject(SdmaPacketDialect::LegacyExtendedCount);
  packet[17] = packet[18] = 0;
  // The final slice starts 2^16 * 2^48 bytes past the destination.
  packet[19] = 1u << 16;
  packet[15] = UINT32_MAX;
  packet[16] = 0xffff;
  reject(SdmaPacketDialect::LegacyExtendedCount);
  EXPECT_EQ(fixture.memory->write_calls(0x2000), 0u);
}

TEST(SdmaPacketProcessorTest, LinearRectRejectsEndianSwap) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  std::array<uint32_t, 13> packet = linear_rect_packet(
      false, 0x1000, 0x1800,
      {.rect_x = 4, .rect_y = 1, .rect_z = 1, .src_pitch_bytes = 4, .dst_pitch_bytes = 4});
  packet[12] |= 1u << 16;

  SdmaPacketProcessor processor(SdmaPacketDialect::LegacyExtendedCount);
  const SdmaPacketProcessResult result = processor.process({.available_dwords = packet,
                                                            .access = *fixture.access,
                                                            .continuation = fixture.continuation});
  EXPECT_EQ(result.packet.status, PacketProcessStatus::Malformed);
}

TEST(SdmaPacketProcessorTest, ReportsMalformedPacketWithoutCollapsingItIntoFault) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250);
  const std::array<uint32_t, 1> unsupported = {0xff};

  const SdmaPacketProcessResult result = processor.process({.available_dwords = unsupported,
                                                            .access = *fixture.access,
                                                            .continuation = fixture.continuation});

  EXPECT_EQ(result.packet.status, PacketProcessStatus::Malformed);
  EXPECT_EQ(result.packet.retirement, PacketRetirement::Hold);
  EXPECT_FALSE(fixture.continuation.pending());
}

TEST(SdmaPacketProcessorTest, DeferredCopyRetiresAfterOneOwnerWriteEffect) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  const std::array<std::byte, 4> source{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
  memory->store(0x80, source);
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy);
  SdmaPacketContinuation continuation;
  const auto packet = copy_packet(0x80, 0x100, source.size());
  auto process = [&] {
    return processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
  };

  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(continuation.pending());
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  (void)sim.engine.step();
  const auto retired = process();
  EXPECT_EQ(retired.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(retired.packet.retirement, PacketRetirement::Retire);
  EXPECT_FALSE(continuation.pending());
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(memory->load(0x100, source.size()),
            std::vector<std::byte>(source.begin(), source.end()));
}

TEST(SdmaPacketProcessorTest, DeferredCopyResetCancelsLateOwnerEvent) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  const std::array<std::byte, 4> source{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
  memory->store(0x80, source);
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy);
  SdmaPacketContinuation continuation;
  const auto packet = copy_packet(0x80, 0x100, source.size());
  EXPECT_EQ(
      processor
          .process({.available_dwords = packet, .access = *access, .continuation = continuation})
          .packet.status,
      PacketProcessStatus::Blocked);
  processor.reset(continuation);
  EXPECT_FALSE(continuation.pending());
  (void)sim.engine.step();
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_GE(memory->backing->cancellations, 1u);
}

TEST(SdmaPacketProcessorTest, CacheMaintenanceAllowsDeferredCopyAfterLeaseRelease) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  const std::array<std::byte, 4> source{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
  memory->store(0x80, source);
  uint32_t maintenance_acquires = 0;
  uint32_t maintenance_releases = 0;
  bool lease_active = false;
  memory->backing->submit_probe = [&] {
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(maintenance_acquires, 2u); // Local source read, then deferred write.
    EXPECT_EQ(maintenance_releases, 2u);
  };
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++maintenance_acquires;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++maintenance_releases;
                                  })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const auto packet = copy_packet(0x80, 0x100, source.size());
  auto process = [&] {
    return processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
  };
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(memory->load(0x100, source.size()), std::vector<std::byte>(source.size()));
  EXPECT_FALSE(lease_active);
  EXPECT_EQ(maintenance_acquires, 2u);
  EXPECT_EQ(maintenance_releases, 2u);

  // A pending token only polls; it neither reacquires maintenance nor reposts.
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(maintenance_acquires, 2u);
  (void)sim.engine.step();
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(memory->load(0x100, source.size()),
            std::vector<std::byte>(source.begin(), source.end()));
  EXPECT_EQ(maintenance_acquires, 2u);
  EXPECT_EQ(maintenance_releases, 2u);
}

TEST(SdmaPacketProcessorTest, IngressPermitCoversLocalStepAndLeavesBeforeDeferredSubmit) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x104, 0x108);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  bool gate_open = false;
  bool permit_active = false;
  bool cache_lease_active = false;
  uint32_t admissions = 0;
  uint32_t maintenance_acquires = 0;
  memory->backing->submit_probe = [&] {
    EXPECT_FALSE(permit_active);
    EXPECT_FALSE(cache_lease_active);
    EXPECT_EQ(admissions, 2u); // Closed attempt and the admitted local step.
  };
  SdmaPacketCallbacks callbacks;
  callbacks.admit_memory_ingress = [&](const GpuVmAccess &expected,
                                       std::span<const MemoryIngressSpan> spans) {
    EXPECT_EQ(&expected, &*access);
    EXPECT_EQ(spans.size(), 1u);
    EXPECT_EQ(spans[0].address, 0x100u);
    EXPECT_EQ(spans[0].size, 8u);
    EXPECT_EQ(spans[0].access, VmAccessKind::Write);
    EXPECT_FALSE(cache_lease_active);
    ++admissions;
    if (!gate_open) {
      return MemoryIngressAdmission{.outcome = VmAccessOutcome::Unavailable, .permit = {}};
    }
    EXPECT_FALSE(permit_active);
    permit_active = true;
    return MemoryIngressAdmission{.outcome = VmAccessOutcome::Complete,
                                  .permit = MemoryIngressPermit([&] { permit_active = false; })};
  };
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(cache_lease_active);
    if (maintenance_acquires == 0) {
      EXPECT_TRUE(permit_active);
    } else {
      EXPECT_FALSE(permit_active);
    }
    cache_lease_active = true;
    ++maintenance_acquires;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] { cache_lease_active = false; })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const std::array<uint32_t, 6> packet{2, 0x100, 0, 1, 0x12345678, 0xabcdef01};
  const auto process = [&] {
    return processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
  };

  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(maintenance_acquires, 0u);
  EXPECT_EQ(memory->backing->posts, 0u);
  EXPECT_EQ(memory->load(0x100, 8), std::vector<std::byte>(8));
  gate_open = true;
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(maintenance_acquires, 2u);
  EXPECT_FALSE(permit_active);
  EXPECT_FALSE(cache_lease_active);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(admissions, 2u);
  EXPECT_EQ(memory->backing->posts, 1u);
  (void)sim.engine.step();
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(
      memory->load(0x100, 8),
      (std::vector<std::byte>{std::byte{0x78}, std::byte{0x56}, std::byte{0x34}, std::byte{0x12},
                              std::byte{0x01}, std::byte{0xef}, std::byte{0xcd}, std::byte{0xab}}));
  EXPECT_EQ(admissions, 2u);
}

TEST(SdmaPacketProcessorTest, PrivateUcGttCopySourcePermitScopesOnlyTheSourceRead) {
  constexpr uint64_t kSource = 0x100;
  constexpr uint64_t kDestination = 0x200;
  constexpr uint32_t kValue = 0x12345678;
  for (const bool source_eligible : {false, true}) {
    SCOPED_TRACE(source_eligible);
    PacketProcessorFixture fixture;
    ASSERT_TRUE(fixture.access);
    fixture.memory->store<uint32_t>(kSource, kValue);
    bool source_permit_active = false;
    uint32_t source_admissions = 0;
    uint32_t source_releases = 0;
    uint32_t maintenance_acquires = 0;
    fixture.memory->set_read_probe([&] { EXPECT_EQ(source_permit_active, source_eligible); });
    fixture.memory->set_write_probe([&] { EXPECT_FALSE(source_permit_active); });

    SdmaPacketCallbacks callbacks;
    callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
      EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
      EXPECT_FALSE(source_permit_active);
      ++maintenance_acquires;
      return CacheMaintenanceResult{};
    };
    callbacks.admit_private_uc_gtt_copy_source = [&](const GpuVmAccess &expected, uint64_t address,
                                                     std::size_t size) {
      EXPECT_EQ(&expected, &*fixture.access);
      EXPECT_EQ(address, kSource);
      EXPECT_EQ(size, sizeof(kValue));
      ++source_admissions;
      if (!source_eligible) {
        return VmPrivateUcGttCopySourceAdmission{};
      }
      source_permit_active = true;
      return VmPrivateUcGttCopySourceAdmission{.outcome = VmAccessOutcome::Complete,
                                               .permit = MemoryIngressPermit([&] {
                                                 source_permit_active = false;
                                                 ++source_releases;
                                               })};
    };
    SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
    const auto packet = copy_packet(kSource, kDestination, sizeof(kValue));
    const auto result = processor.process({.available_dwords = packet,
                                           .access = *fixture.access,
                                           .continuation = fixture.continuation});
    EXPECT_EQ(result.packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), kValue);
    EXPECT_EQ(source_admissions, 1u);
    EXPECT_EQ(source_releases, source_eligible ? 1u : 0u);
    EXPECT_EQ(maintenance_acquires, source_eligible ? 1u : 2u);
    EXPECT_FALSE(source_permit_active);
  }
}

TEST(SdmaPacketProcessorTest, ClosingPrivateUcGttCopySourceRetriesBeforeReading) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kSource = 0x100;
  constexpr uint64_t kDestination = 0x200;
  constexpr uint32_t kValue = 0xabcdef01;
  fixture.memory->store<uint32_t>(kSource, kValue);
  bool closing = true;
  bool source_permit_active = false;
  uint32_t reads = 0;
  uint32_t maintenance_acquires = 0;
  fixture.memory->set_read_probe([&] {
    ++reads;
    EXPECT_TRUE(source_permit_active);
  });
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation) {
    ++maintenance_acquires;
    return CacheMaintenanceResult{};
  };
  callbacks.admit_private_uc_gtt_copy_source =
      [&](const GpuVmAccess &, uint64_t, std::size_t) -> VmPrivateUcGttCopySourceAdmission {
    if (closing) {
      return {.outcome = VmAccessOutcome::Unavailable, .permit = {}};
    }
    source_permit_active = true;
    return {.outcome = VmAccessOutcome::Complete,
            .permit = MemoryIngressPermit([&] { source_permit_active = false; })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  const auto packet = copy_packet(kSource, kDestination, sizeof(kValue));
  const auto process = [&] {
    return processor.process({.available_dwords = packet,
                              .access = *fixture.access,
                              .continuation = fixture.continuation});
  };
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(reads, 0u);
  EXPECT_EQ(maintenance_acquires, 0u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0u);
  closing = false;
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(reads, 1u);
  EXPECT_EQ(maintenance_acquires, 1u);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), kValue);
  EXPECT_FALSE(source_permit_active);
}

TEST(SdmaPacketProcessorTest, ClosingAnAdmittedLocalStepDrainsBeforeARejectedPacketRetries) {
  PacketProcessorFixture fixture;
  ASSERT_TRUE(fixture.access);
  constexpr uint64_t kDestination = 0x180;
  const GpuAliasIngressGate::Key alias{1, 7, kDestination, 11, 13};
  const std::array aliases{alias};
  auto gate = std::make_shared<GpuAliasIngressGate>();
  std::mutex effect_mutex;
  std::condition_variable effect_condition;
  bool effect_entered = false;
  bool release_effect = false;
  fixture.memory->set_write_probe([&] {
    std::unique_lock lock(effect_mutex);
    if (effect_entered) {
      return;
    }
    effect_entered = true;
    effect_condition.notify_all();
    effect_condition.wait(lock, [&] { return release_effect; });
  });
  SdmaPacketCallbacks callbacks;
  callbacks.admit_memory_ingress = [gate, &aliases](const GpuVmAccess &,
                                                    std::span<const MemoryIngressSpan> spans) {
    EXPECT_EQ(spans.size(), 1u);
    auto permit = gate->try_acquire(aliases);
    if (!permit) {
      return MemoryIngressAdmission{.outcome = VmAccessOutcome::Unavailable, .permit = {}};
    }
    return MemoryIngressAdmission{.outcome = VmAccessOutcome::Complete,
                                  .permit = std::move(*permit)};
  };
  SdmaPacketProcessor first_processor(SdmaPacketDialect::Gfx1250, callbacks);
  SdmaPacketProcessor second_processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  SdmaPacketContinuation first_continuation;
  SdmaPacketContinuation second_continuation;
  const std::array<uint32_t, 5> first_packet{2, kDestination, 0, 0, 0x11223344};
  const std::array<uint32_t, 5> second_packet{2, kDestination, 0, 0, 0xaabbccdd};
  SdmaPacketProcessResult first_result;
  std::thread worker([&] {
    first_result = first_processor.process({.available_dwords = first_packet,
                                            .access = *fixture.access,
                                            .continuation = first_continuation});
  });
  {
    std::unique_lock lock(effect_mutex);
    if (!effect_condition.wait_for(lock, std::chrono::seconds(1), [&] { return effect_entered; })) {
      release_effect = true;
      effect_condition.notify_all();
      lock.unlock();
      worker.join();
      FAIL() << "SDMA local backing effect did not begin";
    }
  }

  std::mutex owner_mutex;
  std::vector<std::function<int()>> owner_queue;
  bool drained = false;
  const auto post = [&](std::function<int()> continuation) {
    std::lock_guard lock(owner_mutex);
    owner_queue.push_back(std::move(continuation));
    return true;
  };
  ASSERT_TRUE(gate->close(alias, post, [&] {
    drained = true;
    return 0;
  }));
  {
    std::lock_guard lock(owner_mutex);
    EXPECT_TRUE(owner_queue.empty());
  }
  const SdmaPacketProcessResult rejected =
      second_processor.process({.available_dwords = second_packet,
                                .access = *fixture.access,
                                .continuation = second_continuation});
  EXPECT_EQ(rejected.packet.status, PacketProcessStatus::Blocked);
  EXPECT_FALSE(rejected.operation_committed);
  {
    std::lock_guard lock(effect_mutex);
    release_effect = true;
  }
  effect_condition.notify_all();
  worker.join();
  EXPECT_EQ(first_result.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0x11223344u);
  EXPECT_FALSE(drained);
  std::function<int()> continuation;
  {
    std::lock_guard lock(owner_mutex);
    ASSERT_EQ(owner_queue.size(), 1u);
    continuation = std::move(owner_queue.back());
  }
  continuation();
  EXPECT_TRUE(drained);
  ASSERT_TRUE(gate->reopen(alias));
  const SdmaPacketProcessResult resumed = second_processor.process(
      {.available_dwords = {}, .access = *fixture.access, .continuation = second_continuation});
  EXPECT_EQ(resumed.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(fixture.memory->load<uint32_t>(kDestination), 0xaabbccddu);
}

TEST(SdmaPacketProcessorTest, BroadcastCopyResumesAfterDeferredDestinationWithCacheMaintenance) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x108);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  const std::array<std::byte, 8> source{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4},
                                        std::byte{5}, std::byte{6}, std::byte{7}, std::byte{8}};
  const std::vector<std::byte> expected(source.begin(), source.end());
  memory->store(0x80, source);

  bool lease_active = false;
  uint32_t maintenance_acquires = 0;
  uint32_t maintenance_releases = 0;
  memory->backing->submit_probe = [&] {
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(maintenance_acquires, memory->backing->posts + 1u);
    EXPECT_EQ(maintenance_releases, maintenance_acquires);
  };
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++maintenance_acquires;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++maintenance_releases;
                                  })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const std::array<uint32_t, 9> packet = {1u | (1u << 27), 7, 0, 0x80, 0, 0x100, 0, 0x200, 0};
  auto process = [&] {
    EXPECT_FALSE(lease_active);
    auto result = processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
    EXPECT_FALSE(lease_active);
    return result;
  };

  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_TRUE(continuation.pending());
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(maintenance_acquires, 2u); // Local source read, then first deferred write.
  EXPECT_EQ(maintenance_releases, 2u);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(maintenance_acquires, 2u); // Polling does not reacquire maintenance.

  (void)sim.engine.step();
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->write_effects, 1u);
  EXPECT_EQ(memory->load(0x100, source.size()),
            (std::vector<std::byte>{source[0], source[1], source[2], source[3], {}, {}, {}, {}}));
  EXPECT_EQ(memory->load(0x200, source.size()), std::vector<std::byte>(source.size()));
  EXPECT_EQ(maintenance_acquires, 2u);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 2u);
  EXPECT_EQ(maintenance_acquires, 3u);
  EXPECT_EQ(maintenance_releases, 3u);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 2u);
  EXPECT_EQ(maintenance_acquires, 3u);

  (void)sim.engine.step();
  const auto retired = process();
  EXPECT_EQ(retired.packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(retired.packet.retirement, PacketRetirement::Retire);
  EXPECT_FALSE(continuation.pending());
  EXPECT_EQ(memory->backing->posts, 2u);
  EXPECT_EQ(memory->backing->write_effects, 2u);
  EXPECT_EQ(memory->backing->read_effects, 0u);
  EXPECT_EQ(memory->load(0x100, source.size()), expected);
  EXPECT_EQ(memory->load(0x200, source.size()), expected);
  EXPECT_EQ(maintenance_acquires, 4u); // Local second destination after deferred completion.
  EXPECT_EQ(maintenance_releases, 4u);
}

TEST(SdmaPacketProcessorTest, ResetCancelsPostedDeferredCopyWithCacheMaintenance) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  const std::array<std::byte, 4> source{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
  memory->store(0x80, source);

  bool lease_active = false;
  uint32_t maintenance_acquires = 0;
  uint32_t maintenance_releases = 0;
  memory->backing->submit_probe = [&] {
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(maintenance_acquires, 2u);
    EXPECT_EQ(maintenance_releases, 2u);
  };
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++maintenance_acquires;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++maintenance_releases;
                                  })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const auto packet = copy_packet(0x80, 0x100, source.size());
  auto process = [&] {
    EXPECT_FALSE(lease_active);
    auto result = processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
    EXPECT_FALSE(lease_active);
    return result;
  };

  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(maintenance_acquires, 2u);
  EXPECT_EQ(maintenance_releases, 2u);

  processor.reset(continuation);
  EXPECT_FALSE(lease_active);
  EXPECT_FALSE(continuation.pending());
  EXPECT_EQ(memory->backing->cancellations, 1u);
  (void)sim.engine.step();
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(memory->backing->write_effects, 0u);
  EXPECT_EQ(memory->load(0x100, source.size()), std::vector<std::byte>(source.size()));
  EXPECT_EQ(maintenance_acquires, 2u);
  EXPECT_EQ(maintenance_releases, 2u);
}

TEST(SdmaPacketProcessorTest, CacheMaintenanceAllowsDeferredCopySource) {
  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
  ASSERT_TRUE(access);
  const std::array<std::byte, 4> source{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};
  memory->store(0x100, source);
  bool lease_active = false;
  uint32_t maintenance_acquires = 0;
  uint32_t maintenance_releases = 0;
  memory->backing->submit_probe = [&] {
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(maintenance_acquires, 1u);
    EXPECT_EQ(maintenance_releases, 1u);
  };
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    lease_active = true;
    ++maintenance_acquires;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                    EXPECT_TRUE(lease_active);
                                    lease_active = false;
                                    ++maintenance_releases;
                                  })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const auto packet = copy_packet(0x100, 0x200, source.size());
  auto process = [&] {
    return processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
  };

  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(memory->backing->posts, 1u);
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_EQ(maintenance_acquires, 1u);
  (void)sim.engine.step();
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(memory->backing->read_effects, 1u);
  EXPECT_EQ(memory->load(0x200, source.size()),
            std::vector<std::byte>(source.begin(), source.end()));
  EXPECT_EQ(maintenance_acquires, 2u); // Deferred read, then local destination write.
  EXPECT_EQ(maintenance_releases, 2u);
}

TEST(SdmaPacketProcessorTest, CacheMaintenanceAllowsPeerOnlyFillAndWrite) {
  for (const std::array<uint32_t, 5> packet : {
           std::array<uint32_t, 5>{11, 0x100, 0, 0x11223344, 3},
           std::array<uint32_t, 5>{2, 0x100, 0, 0, 0x11223344},
       }) {
    SCOPED_TRACE(packet[0]);
    ::rocjitsu::test::AsyncVmHarness sim;
    auto memory =
        std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
    GpuVm vm;
    const auto access = vm.snapshot(vm.register_translated(7, memory, memory));
    ASSERT_TRUE(access);
    bool lease_active = false;
    uint32_t maintenance_acquires = 0;
    uint32_t maintenance_releases = 0;
    memory->backing->submit_probe = [&] {
      EXPECT_FALSE(lease_active);
      EXPECT_EQ(maintenance_acquires, 1u);
      EXPECT_EQ(maintenance_releases, 1u);
    };
    SdmaPacketCallbacks callbacks;
    callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
      EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
      EXPECT_FALSE(lease_active);
      lease_active = true;
      ++maintenance_acquires;
      return CacheMaintenanceResult{.lease = SdmaCacheLease([&] {
                                      EXPECT_TRUE(lease_active);
                                      lease_active = false;
                                      ++maintenance_releases;
                                    })};
    };
    SdmaPacketProcessor processor(SdmaPacketDialect::Gfx1250, std::move(callbacks));
    SdmaPacketContinuation continuation;
    auto process = [&] {
      return processor.process(
          {.available_dwords = packet, .access = *access, .continuation = continuation});
    };

    EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
    EXPECT_EQ(memory->backing->posts, 1u);
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
    EXPECT_EQ(maintenance_acquires, 1u);
    (void)sim.engine.step();
    EXPECT_EQ(process().packet.status, PacketProcessStatus::Complete);
    EXPECT_EQ(memory->backing->write_effects, 1u);
    const std::array<std::byte, 4> expected{std::byte{0x44}, std::byte{0x33}, std::byte{0x22},
                                            std::byte{0x11}};
    EXPECT_EQ(memory->load(0x100, expected.size()),
              std::vector<std::byte>(expected.begin(), expected.end()));
    EXPECT_EQ(maintenance_acquires, 1u);
    EXPECT_EQ(maintenance_releases, 1u);
  }
}

TEST(SdmaPacketProcessorTest, CacheMaintenanceRechecksRouteAfterAcquiringLocalLease) {
  class ChangingRoute final : public AddressSpaceTranslator {
  public:
    explicit ChangingRoute(std::shared_ptr<::rocjitsu::test::AsyncVmMemory> memory)
        : memory_(std::move(memory)) {}

    VmTranslationResult translate(uint64_t address, std::size_t size,
                                  VmAccessKind access) const override {
      return memory_->translate(address, size, access);
    }

    std::optional<VmTransferToken>
    prepare_deferred_write(PhysicalMemoryAccess &memory, uint64_t address,
                           std::span<const std::byte> bytes,
                           const std::shared_ptr<VmTransferEffectGate> &gate) const override {
      ++prepare_calls;
      return peer_enabled ? memory_->prepare_deferred_write(memory, address, bytes, gate)
                          : std::nullopt;
    }

    VmTransferStep write_step(PhysicalMemoryAccess &memory, uint64_t address,
                              std::span<const std::byte> bytes) const override {
      ++local_write_attempts;
      return AddressSpaceTranslator::write_step(memory, address, bytes);
    }

    bool peer_enabled = false;
    mutable uint32_t prepare_calls = 0;
    mutable uint32_t local_write_attempts = 0;

  private:
    std::shared_ptr<::rocjitsu::test::AsyncVmMemory> memory_;
  };

  ::rocjitsu::test::AsyncVmHarness sim;
  auto memory = std::make_shared<::rocjitsu::test::AsyncVmMemory>(*sim.owner, 0x400, 0x100, 0x104);
  auto translator = std::make_shared<ChangingRoute>(memory);
  GpuVm vm;
  const auto access = vm.snapshot(vm.register_translated(7, translator, memory));
  ASSERT_TRUE(access);
  bool lease_active = false;
  memory->backing->submit_probe = [&] {
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(translator->prepare_calls, 2u);
  };
  SdmaPacketCallbacks callbacks;
  callbacks.acquire_cache_maintenance = [&](SdmaCacheOperation operation) {
    EXPECT_EQ(operation, SdmaCacheOperation::WritebackInvalidate);
    EXPECT_FALSE(lease_active);
    EXPECT_EQ(translator->prepare_calls, 1u);
    translator->peer_enabled = true;
    lease_active = true;
    return CacheMaintenanceResult{.lease = SdmaCacheLease([&] { lease_active = false; })};
  };
  SdmaPacketProcessor processor(SdmaPacketDialect::Legacy, std::move(callbacks));
  SdmaPacketContinuation continuation;
  const std::array<uint32_t, 5> packet = {2, 0x100, 0, 0, 0x11223344};
  auto process = [&] {
    return processor.process(
        {.available_dwords = packet, .access = *access, .continuation = continuation});
  };

  EXPECT_EQ(process().packet.status, PacketProcessStatus::Blocked);
  EXPECT_FALSE(lease_active);
  EXPECT_EQ(translator->prepare_calls, 2u);
  EXPECT_EQ(translator->local_write_attempts, 0u);
  EXPECT_EQ(memory->backing->posts, 1u);
  (void)sim.engine.step();
  EXPECT_EQ(process().packet.status, PacketProcessStatus::Complete);
  EXPECT_EQ(memory->backing->write_effects, 1u);
}

} // namespace
} // namespace rocjitsu::amdgpu
