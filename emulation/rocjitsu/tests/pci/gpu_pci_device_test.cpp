// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "config_test_util.h"
#include "embedded_schema.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna5/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/shared/scalar_operand_resolve.h"
#include "rocjitsu/isa/isa_family.h"
#include "rocjitsu/kmd/linux/legacy_gpu_vm.h"
#include "rocjitsu/stats/statistics.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/compute_queue_binding_factory.h"
#include "rocjitsu/vm/amdgpu/cu/compute_unit.h"
#include "rocjitsu/vm/amdgpu/hsa_clock.h"
#include "rocjitsu/vm/amdgpu/pci/bar_access_trace.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_generation_registry.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device.h"
#include "rocjitsu/vm/amdgpu/pci/gpu_pci_device_spec.h"
#include "rocjitsu/vm/amdgpu/pci/mmio_registers.h"
#include "rocjitsu/vm/amdgpu/pci/physical_memory_access.h"
#include "rocjitsu/vm/amdgpu/pci/register_symbols.h"
#include "rocjitsu/vm/amdgpu/sdma_ring_consumer.h"
#include "rocjitsu/vm/amdgpu/xcd.h"
#include "rocjitsu/vm/soc.h"
#include "rocjitsu/vm/topology_assembly.h"
#include "rocjitsu/vm/virtual_machine.h"
#include "scoped_temp.h"
#include "test_paths.h"
#include "util/diagnostic.h"
#include "util/distributed_shared_mutex.h"

#include "simdojo/sim/simulation.h"
#include "simdojo/sim/topology.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

constexpr uint64_t kVramBytes = 16ULL * 1024 * 1024;
constexpr uint64_t kGfx12SystemLeafPteFlags = (uint64_t{1} << 63) | 0x63;

/// @brief KFD target version for the gfx1250 PCI fixtures.
constexpr uint32_t kGfx1250Target = 120500;

/// @brief A configuration equivalent to what a config file would supply.
rocjitsu::GpuPciDeviceSpec gfx1250_spec() {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.vendor_id = 0x1002;
  device.device_id = 0x1250;
  device.pci_revision_id = 0x5a;
  device.local_mem_size = kVramBytes;
  device.num_shader_engines = 2;
  device.num_shader_arrays_per_engine = 2;
  device.num_cu_per_sh = 8;
  device.wave_front_size = 32;
  device.max_waves_per_simd = 16;
  device.max_slots_scratch_cu = 32;
  device.lds_size_kb = 320;
  return rocjitsu::gpu_pci_spec_from_config(device, {});
}

class GpuDevice : public ::testing::Test {
protected:
  GpuDevice() : GpuDevice(gfx1250_spec(), rocjitsu::IsaFamily::Cdna5) {}

  GpuDevice(rocjitsu::GpuPciDeviceSpec spec, rocjitsu::IsaFamily arch)
      : soc_("soc", &memory_, arch), device_("gpu", std::move(spec), &trace_, &soc_) {
    xcd_.set_command_processor(&command_processor_);
    EXPECT_TRUE(soc_.add_xcd(&xcd_).succeeded());
    command_processor_.set_gpu_vm(&soc_.gpu_vm());
  }

  rocjitsu::RegisterSymbols symbols_;
  rocjitsu::BarAccessTrace trace_{symbols_};
  rocjitsu::amdgpu::GpuMemory memory_{"memory"};
  rocjitsu::amdgpu::CommandProcessor command_processor_{"cp"};
  rocjitsu::amdgpu::Xcd xcd_{"xcd"};
  rocjitsu::amdgpu::CommandProcessor hidden_command_processor_{"hidden-cp"};
  rocjitsu::amdgpu::Xcd hidden_xcd_{"hidden-xcd"};
  rocjitsu::SoC soc_;
  rocjitsu::GpuPciDevice device_;

  [[nodiscard]] uint32_t read_register(rocjitsu::MmioRegister reg) {
    std::array<std::byte, 4> raw{};
    EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                                 rocjitsu::byte_offset_of(reg), /*write=*/false),
              4);
    return std::bit_cast<uint32_t>(raw);
  }

  /// @brief Value read at @p byte_offset, or kAccessFailed if the read failed.
  /// @details A refused access must not also hand back a plausible value: the
  /// caller would assert on it and report a wrong register content, sending the
  /// reader after the value instead of after the refusal.
  static constexpr uint32_t kAccessFailed = 0xDEADDEADu;
  [[nodiscard]] uint32_t read_register_at(uint64_t byte_offset) {
    std::array<std::byte, 4> raw{};
    if (device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, byte_offset,
                           /*write=*/false) != 4) {
      ADD_FAILURE() << "the register at byte " << byte_offset << " could not be read";
      return kAccessFailed;
    }
    return std::bit_cast<uint32_t>(raw);
  }

  void write_register_at(uint64_t byte_offset, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(value);
    EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, byte_offset,
                                 /*write=*/true),
              4);
  }

  [[nodiscard]] const simdojo::BarSpec *bar(int index) {
    static std::vector<simdojo::BarSpec> bars;
    bars = device_.bars();
    const auto found = std::ranges::find(bars, index, &simdojo::BarSpec::index);
    return found == bars.end() ? nullptr : &*found;
  }

  void add_hidden_xcd() {
    ASSERT_EQ(soc_.num_xcds(), 1u);
    hidden_xcd_.set_command_processor(&hidden_command_processor_);
    ASSERT_TRUE(soc_.add_xcd(&hidden_xcd_).succeeded());
    command_processor_.set_xcd_topology(0, {&command_processor_, &hidden_command_processor_});
    hidden_command_processor_.set_xcd_topology(1,
                                               {&command_processor_, &hidden_command_processor_});
  }
};

// Physical BAR5 offsets from the selected driver's NBIO 7.11 and MP1 15.0.8 headers.
constexpr uint64_t kSmuMessage = (0x1ce00 + 0x68) * 4;
constexpr uint64_t kSmuResponse = kSmuMessage + 4;
constexpr uint64_t kSmuArg0 = kSmuMessage + 8;

TEST_F(GpuDevice, SmuIoClockTracksTheGpuProfilingDomainAcrossReset) {
  constexpr uint64_t high = (0x16a00 + 0x30) * 4;
  constexpr uint64_t low = high + 4;
  const auto sample = [&] {
    const auto before = rocjitsu::amdgpu::gpu_timestamp(rocjitsu::IsaFamily::Cdna5);
    const uint32_t first_hi = read_register_at(high);
    uint32_t lo = read_register_at(low);
    const uint32_t hi = read_register_at(high);
    if (first_hi != hi) {
      lo = read_register_at(low);
    }
    const uint64_t tick = (uint64_t{hi} << 32) | lo;
    EXPECT_GE(tick, before);
    EXPECT_LE(tick, rocjitsu::amdgpu::gpu_timestamp(rocjitsu::IsaFamily::Cdna5));
    return tick;
  };
  const uint64_t first = sample();
  write_register_at(high, 0xffffffffu);
  write_register_at(low, 0xffffffffu);
  EXPECT_GT(sample(), first);
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_GT(sample(), first);
}

TEST_F(GpuDevice, SmuReportsReadinessAndTheSelectedFirmwareInterface) {
  write_register_at(0x38, 0x03b10024);
  EXPECT_EQ(read_register_at(0x3c), 1u);
  write_register_at(0x38, 0x03b10020);
  EXPECT_EQ(read_register_at(0x3c), 0u);

  write_register_at(kSmuResponse, 0);
  write_register_at(kSmuMessage, 4); // GetDriverIfVersion
  EXPECT_EQ(read_register_at(kSmuResponse), 1u);
  EXPECT_EQ(read_register_at(kSmuArg0), 0x007d0000u);
  write_register_at(kSmuMessage, 0xffff);
  EXPECT_EQ(read_register_at(kSmuResponse), 0xfeu);
}

TEST_F(GpuDevice, SmuTransfersMetricsToTheSelectedDriverBuffer) {
  constexpr uint64_t kBuffer = 0x9000;
  constexpr uint32_t kPoison = 0xfeedbeef;
  const auto write_dword = [&](uint64_t offset) {
    auto value = std::bit_cast<std::array<std::byte, 4>>(kPoison);
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, value, offset, true), 4);
  };
  const auto read_dword = [&](uint64_t offset) {
    std::array<std::byte, 4> value{};
    EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, value, offset, false), 4);
    return std::bit_cast<uint32_t>(value);
  };
  for (const auto &[command, bytes] : {std::pair{0x29u, 388u}, std::pair{7u, 1128u}}) {
    for (const uint64_t offset : {kBuffer - 4, kBuffer, kBuffer + bytes - 4, kBuffer + bytes}) {
      write_dword(offset);
    }
    write_register_at(kSmuArg0, kBuffer);
    write_register_at(kSmuArg0 + 4, 0);
    write_register_at(kSmuMessage, 9); // SetDriverDramAddr
    write_register_at(kSmuMessage, command);
    EXPECT_EQ(read_register_at(kSmuResponse), 1u);
    EXPECT_EQ(read_dword(kBuffer - 4), kPoison);
    EXPECT_EQ(read_dword(kBuffer), 0u);
    EXPECT_EQ(read_dword(kBuffer + bytes - 4), 0u);
    EXPECT_EQ(read_dword(kBuffer + bytes), kPoison);
  }
  write_register_at(kSmuArg0 + 4, 1);
  write_register_at(kSmuMessage, 9);
  write_register_at(kSmuMessage, 0x29);
  EXPECT_EQ(read_register_at(kSmuResponse), 0xffu);
}

TEST_F(GpuDevice, SmuMode2StaysBusyUntilTheBarCommandFinishes) {
  write_register_at(kSmuArg0, 2);
  auto command = std::bit_cast<std::array<std::byte, 4>>(3u);
  std::function<void()> completion;
  ASSERT_EQ(device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, command, kSmuMessage,
                                     true, completion),
            4);
  ASSERT_TRUE(completion);
  EXPECT_EQ(read_register_at(kSmuResponse), 0u);
  write_register_at(kSmuMessage, 4); // An interleaved query cannot complete the pending reset.
  EXPECT_EQ(read_register_at(kSmuResponse), 0u);
  write_register_at(kSmuResponse, 1);
  EXPECT_EQ(read_register_at(kSmuResponse), 0u);
  completion();
  EXPECT_EQ(read_register_at(kSmuResponse), 1u);
}

TEST_F(GpuDevice, SmuMode2ResetsAsicStateWhilePreservingVramAndMsixProgramming) {
  const auto msix = device_.interrupts();
  constexpr uint64_t kVramOffset = 0x1000;
  auto value = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0xcafef00d});
  ASSERT_EQ(device_.bar_access(msix.table_bar, value, msix.table_offset, true), 4);
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, value, kVramOffset, true), 4);
  write_register_at(0x4498, 0xabcd1000); // IH_RB_WPTR_ADDR_LO
  ASSERT_TRUE(device_.interrupt_ring().programmed());

  write_register_at(kSmuArg0, 1);
  write_register_at(kSmuMessage, 3);
  EXPECT_EQ(read_register_at(kSmuResponse), 0xfdu);
  ASSERT_TRUE(device_.interrupt_ring().programmed());

  write_register_at(kSmuArg0, 2);
  write_register_at(kSmuMessage, 3);
  EXPECT_EQ(read_register_at(kSmuResponse), 1u);
  EXPECT_FALSE(device_.interrupt_ring().programmed());
  EXPECT_EQ(read_register_at(0x4498), 0u);
  std::array<std::byte, 4> readback{};
  ASSERT_EQ(device_.bar_access(msix.table_bar, readback, msix.table_offset, false), 4);
  EXPECT_EQ(readback, value);
  readback = {};
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, readback, kVramOffset, false), 4);
  EXPECT_EQ(readback, value);
}

// A flush is issued and then waited for, and nothing else reports it finishing.
// An unanswered acknowledge is therefore not a quiet gap in the register model
// but a stall of the driver's full timeout, once per flush — it cost about
// nine seconds each and eighty-eight seconds of a boot.
//
// The addresses here are written out rather than derived the way the device
// derives them, because a test that recomputed them from the same segment list
// would agree with the device about an address the driver does not use. Each is
// `(segment + register + engine * stride) * 4`, with the register from the
// offset headers and engine 17, which is the one the GART flush picks:
//   GFXHUB  (0x1260 + 0x1669 + 17) * 4 == 0xa368
//   MMHUB   (0x1a000 + 0x0599 + 17) * 4 == 0x696a8
// The second of those is the register a guest boot was seen spinning on ten
// million times, and only that one: a GFXHUB flush returns before touching any
// register while the graphics block is unpowered, which holds for as long as
// this device does not bring that block up, so every stalled flush was MMHUB's.
TEST_F(GpuDevice, PublishesVmidZeroBeforeAcknowledgingItsInvalidation) {
  ASSERT_TRUE(device_.usable());

  EXPECT_EQ(read_register_at(0xa368), 0u);
  EXPECT_EQ(read_register_at(0x696a8), 0u);

  // Engine 0 and the last engine, since the driver reaches engines by stride
  // and modelling only the one it happens to use today would break silently.
  EXPECT_EQ(read_register_at((0x1a000 + 0x0599) * 4), 0u);
  EXPECT_EQ(read_register_at((0x1a000 + 0x0599 + 17) * 4), 0u);

  // The request is written rather than read, so what is checked is that the
  // device models it at all: an unmodelled register drops the write and reads
  // back zero. Reading a request register back is not something the driver
  // does, but this asserts the model, not hardware fidelity.
  constexpr uint64_t kMmHubRequest17 = (0x1a000 + 0x0587 + 17) * 4;
  write_register_at(kMmHubRequest17, 0x1);
  EXPECT_EQ(read_register_at(kMmHubRequest17), 0x1u)
      << "MMHUB engine 17's request was dropped as unmodelled";
  EXPECT_EQ(read_register_at(0x696a8) & 1u, 1u);

  constexpr uint64_t kGcBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kGcBase + reg) * 4; };
  constexpr uint64_t kPageTable = 0x10000;
  // amdgpu_gmc_pd_addr() stores the page-table address together with the
  // GFX12 valid and snooped PDE flags in these registers.
  constexpr uint64_t kEncodedPageTable = kPageTable | 0x5;
  constexpr uint64_t kGartStart = 0x100000000ULL;
  write_register_at(absolute(0x169f), static_cast<uint32_t>(kEncodedPageTable));
  write_register_at(absolute(0x16a0), static_cast<uint32_t>(kEncodedPageTable >> 32));
  write_register_at(absolute(0x16bf), static_cast<uint32_t>(kGartStart >> 12));
  write_register_at(absolute(0x16c0), static_cast<uint32_t>(kGartStart >> 44));
  write_register_at(absolute(0x16df), static_cast<uint32_t>((kGartStart + 0xfff) >> 12));
  write_register_at(absolute(0x16e0), static_cast<uint32_t>((kGartStart + 0xfff) >> 44));

  const rocjitsu::amdgpu::AddressSpaceHandle gart = soc_.gpu_vm().gart_address_space();
  ASSERT_TRUE(gart);
  const uint64_t old_epoch = soc_.gpu_vm().lookup(gart)->translation_epoch;
  write_register_at(absolute(0x1657 + 17), 1);

  EXPECT_EQ(read_register_at(0xa368) & 1u, 1u);
  ASSERT_TRUE(soc_.gpu_vm().lookup(gart));
  const uint64_t published_epoch = soc_.gpu_vm().lookup(gart)->translation_epoch;
  EXPECT_EQ(published_epoch, old_epoch + 1);
  const auto translated =
      soc_.gpu_vm().translate(gart, kGartStart, 1, rocjitsu::amdgpu::VmAccessKind::Read);
  EXPECT_EQ(translated.outcome, rocjitsu::amdgpu::VmAccessOutcome::Unavailable)
      << "the published GART did not preserve the absent transport as a typed outcome";

  // A later failed publication must withdraw this request's old acknowledge.
  // Otherwise the guest can mistake a stale success bit for this flush
  // completing against the invalid replacement root.
  write_register_at(absolute(0x16df), 0);
  write_register_at(absolute(0x16e0), 0);
  write_register_at(absolute(0x1657 + 17), 1);

  EXPECT_EQ(read_register_at(0xa368) & 1u, 0u);
  ASSERT_TRUE(soc_.gpu_vm().lookup(gart));
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, published_epoch);
}

TEST_F(GpuDevice, ReportsAReadOnlyAddressConfigurationMatchingItsTopology) {
  ASSERT_TRUE(device_.usable());
  constexpr uint64_t kGbAddrConfigRead = (0x1260 + 0x13e2) * 4;
  constexpr uint32_t kTwoEnginesAndTwoBackendsPerEngine = 0x04080000;

  ASSERT_EQ(read_register_at(kGbAddrConfigRead), kTwoEnginesAndTwoBackendsPerEngine);
  write_register_at(kGbAddrConfigRead, 0xffffffff);
  EXPECT_EQ(read_register_at(kGbAddrConfigRead), kTwoEnginesAndTwoBackendsPerEngine);
}

TEST(GpuDeviceTopology, AcceptsTheZeroEncodingForOneEngineAndOneBackend) {
  rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
  spec.discovery.graphics.shader_engines = 1;
  spec.discovery.graphics.shader_arrays_per_engine = 1;
  spec.discovery.graphics.render_backends_per_engine = 1;
  spec.discovery.graphics.shader_complexes_per_engine = 1;

  rocjitsu::GpuPciDevice device("one-by-one", spec, nullptr);
  ASSERT_TRUE(device.usable());

  constexpr uint64_t kGbAddrConfigRead = (0x1260 + 0x13e2) * sizeof(uint32_t);
  std::array<std::byte, sizeof(uint32_t)> raw{};
  ASSERT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, kGbAddrConfigRead,
                              /*write=*/false),
            static_cast<int64_t>(raw.size()));
  EXPECT_EQ(std::bit_cast<uint32_t>(raw), 0u);
}

// A host without util/shared_memory.h cannot map the aperture, and the device
// has to come up there all the same: it publishes its discovery table into
// memory and serves the memory BAR by file offset.
TEST(GpuDeviceFileOnlyVram, ComesUpAndServesItsMemoryBarWithoutAMapping) {
  rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
  spec.vram_access = rocjitsu::VramStore::Access::FileOnly;
  spec.pcie.atomic_completer_32 = true;
  spec.pcie.atomic_completer_64 = true;

  rocjitsu::GpuPciDevice device("file-only-vram", spec, nullptr);
  ASSERT_TRUE(device.usable());
  EXPECT_FALSE(device.pcie().atomic_completer_32);
  EXPECT_FALSE(device.pcie().atomic_completer_64);

  // Its atomics are emulated under a mutex that a VMM mapping the aperture
  // would not take, so the BAR has to trap.
  const std::vector<simdojo::BarSpec> bars = device.bars();
  const auto vram =
      std::ranges::find(bars, rocjitsu::GpuPciDevice::kVramBar, &simdojo::BarSpec::index);
  ASSERT_NE(vram, bars.end());
  EXPECT_LT(vram->backing_fd, 0);
  EXPECT_TRUE(vram->mmap_areas.empty());

  constexpr uint64_t kOffset = 0x1000;
  constexpr uint32_t kValue = 0x12345678;
  auto stored = std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(kValue);
  ASSERT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kVramBar, stored, kOffset, /*write=*/true),
            static_cast<int64_t>(stored.size()));
  std::array<std::byte, sizeof(uint32_t)> loaded{};
  ASSERT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kVramBar, loaded, kOffset, /*write=*/false),
            static_cast<int64_t>(loaded.size()));
  EXPECT_EQ(std::bit_cast<uint32_t>(loaded), kValue);
}

TEST_F(GpuDevice, CompletesFirmwareFreeComputeCacheInvalidation) {
  ASSERT_TRUE(device_.usable());
  constexpr uint64_t kComputeDataCacheOperation = (0xA000 + 0x290c) * 4;
  constexpr uint64_t kComputeInstructionCacheOperation = (0xA000 + 0x297a) * 4;

  for (const uint64_t operation : {kComputeDataCacheOperation, kComputeInstructionCacheOperation}) {
    ASSERT_EQ(read_register_at(operation), 0x2u);
    write_register_at(operation, 0x3u);
    EXPECT_EQ(read_register_at(operation), 0x2u)
        << "the trigger write cleared the already-complete status";
  }
}

TEST_F(GpuDevice, ReportsFirmwareFreeSdmaMicrocodeStartupComplete) {
  ASSERT_TRUE(device_.usable());
  constexpr uint64_t kSdmaStatuses[] = {
      (0x1260 + 0x0024) * 4,
      (0x1260 + 0x0024 + 0x0600) * 4,
  };
  constexpr uint64_t kInstructionCacheOperations[] = {
      (0xA000 + 0x589d) * 4,
      (0xA000 + 0x589d + 0x0030) * 4,
  };

  for (std::size_t engine = 0; engine < std::size(kSdmaStatuses); ++engine) {
    const uint64_t status = kSdmaStatuses[engine];
    const uint64_t operation = kInstructionCacheOperations[engine];
    EXPECT_EQ(read_register_at(status) & 0x08000001u, 0x08000001u);
    ASSERT_EQ(read_register_at(operation) & 0x20u, 0x20u);

    // The driver's read-modify-write sets PRIME_ICACHE. Completion remains set
    // in the same register so its following poll observes a primed cache.
    write_register_at(operation, read_register_at(operation) | 0x10u);
    EXPECT_EQ(read_register_at(operation) & 0x30u, 0x30u);

    write_register_at(status, 0);
    EXPECT_EQ(read_register_at(status) & 0x08000001u, 0x08000001u);
  }
}

// Covers the older flush path, which brackets a flush with an acquire of the
// engine's semaphore and *releases it by writing zero*. A register that stored
// that write would grant the first acquire and stall every flush after it, so
// this one has to ignore writes -- which is the whole reason read-only
// registers exist here. The version this device publishes today does not take
// the semaphore, so this is covering the profile rather than the boot.
//   MMHUB semaphore, engine 17: (0x1a000 + 0x0575 + 17) * 4 == 0x69618
TEST_F(GpuDevice, KeepsGrantingTheInvalidationSemaphoreAfterItIsReleased) {
  ASSERT_TRUE(device_.usable());
  constexpr uint64_t kMmHubSemaphore17 = 0x69618;
  ASSERT_EQ(read_register_at(kMmHubSemaphore17) & 0x1u, 0x1u) << "the acquire is never granted";

  write_register_at(kMmHubSemaphore17, 0);

  EXPECT_EQ(read_register_at(kMmHubSemaphore17) & 0x1u, 0x1u)
      << "releasing the semaphore latched it low, so the next flush would stall";
}

// The driver says where it put the interrupt ring only by writing these
// registers, and it says it in pieces: the address arrives shifted down by
// eight across two registers, the size as the logarithm of a dword count, and
// the write-pointer address split across two more. Reading that back wrongly
// would point the device at the wrong guest memory, which is indistinguishable
// from the driver never being interrupted.
//   OSSSYS segment 0x10a0, all _BASE_IDX 0, so byte offset (0x10a0 + reg) * 4:
//     IH_RB_CNTL 0x0080 -> 0x4480      IH_RB_BASE 0x0083 -> 0x448c
//     IH_RB_BASE_HI 0x0084 -> 0x4490   WPTR_ADDR_HI 0x0085 -> 0x4494
//     WPTR_ADDR_LO 0x0086 -> 0x4498
TEST_F(GpuDevice, ReadsBackTheInterruptRingTheDriverProgrammed) {
  ASSERT_TRUE(device_.usable());
  EXPECT_EQ(device_.interrupt_ring().base, 0u) << "nothing has been programmed yet";
  EXPECT_FALSE(device_.interrupt_ring().enabled);

  // A ring at 0x1234_5678_9A00 of 256 KiB, its write pointer at 0xABCD_1000,
  // switched on and asking for an interrupt per entry. 256 KiB is 65536 dwords,
  // so the size field is 16.
  constexpr uint64_t kRingBase = 0x123456789a00;
  // Above four gigabytes on purpose: a guest with that much memory routinely
  // puts the write pointer there, and a 32-bit value would leave the high half
  // of the decode unproven -- deleting it entirely would still pass.
  constexpr uint64_t kWptrAddress = 0x5abcd1000;
  write_register_at(0x448c, static_cast<uint32_t>(kRingBase >> 8));
  write_register_at(0x4490, static_cast<uint32_t>(kRingBase >> 40) & 0xff);
  write_register_at(0x4498, static_cast<uint32_t>(kWptrAddress));
  write_register_at(0x4494, static_cast<uint32_t>(kWptrAddress >> 32) & 0xffff);
  // Size 16, enabled, interrupt per entry, and the address-space field saying
  // these are bus addresses (2 at bit 28).
  write_register_at(0x4480, (16u << 1) | (1u << 0) | (1u << 17) | (2u << 28));

  const rocjitsu::InterruptRing ring = device_.interrupt_ring();
  EXPECT_EQ(ring.base, kRingBase);
  EXPECT_EQ(ring.wptr_address, kWptrAddress);
  EXPECT_EQ(ring.bytes, 256u * 1024) << "the size field is a logarithm of a dword count";
  EXPECT_TRUE(ring.enabled);
  EXPECT_TRUE(ring.raises_messages);
  EXPECT_EQ(ring.space, rocjitsu::InterruptRingSpace::BusAddress);

  // The same registers with the space the driver uses when it loads firmware
  // through the security processor: the addresses are then translated, and
  // acting on them as if they were bus addresses would write somewhere real
  // and wrong.
  write_register_at(0x4480, (16u << 1) | (1u << 0) | (1u << 17) | (4u << 28));
  EXPECT_EQ(device_.interrupt_ring().space, rocjitsu::InterruptRingSpace::GpuVirtual);
}

// programmed() is what decides whether the shutdown diagnostic says anything,
// so the states it must recognise are the partial ones: a driver that sized a
// ring, or named a write-pointer address, and then stopped has said a great
// deal, and reporting that as nothing programmed hides exactly the state worth
// seeing. The test above jumps from reset defaults straight to a fully enabled
// ring and would not notice any of these being dropped.
TEST_F(GpuDevice, ReportsAPartiallyProgrammedInterruptRingAsProgrammed) {
  ASSERT_TRUE(device_.usable());
  ASSERT_FALSE(device_.interrupt_ring().programmed()) << "a reset ring has said nothing";

  // Each of these on its own, from reset, with the base and the enable bit
  // still clear -- the two fields a narrower predicate would have keyed on.
  struct Case {
    const char *what;
    uint64_t reg;
    uint32_t value;
  };
  for (const Case &partial :
       {Case{"a size alone", 0x4480, 16u << 1}, Case{"an address space alone", 0x4480, 2u << 28},
        Case{"a request for messages alone", 0x4480, 1u << 17},
        Case{"a write-pointer address alone", 0x4498, 0xabcd1000u}}) {
    EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
    ASSERT_FALSE(device_.interrupt_ring().programmed()) << "reset did not clear the ring";

    write_register_at(partial.reg, partial.value);
    const rocjitsu::InterruptRing ring = device_.interrupt_ring();
    EXPECT_TRUE(ring.programmed()) << partial.what << " was reported as nothing programmed";
    EXPECT_EQ(ring.base, 0u) << partial.what;
    EXPECT_FALSE(ring.enabled) << partial.what;
  }

  // And back to nothing, so the diagnostic does not keep reporting a ring the
  // guest has already taken away.
  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_FALSE(device_.interrupt_ring().programmed());
}

// A segment that wraps when turned into a byte address would otherwise pass an
// aperture bounds test and land on an unrelated register -- the ring's control
// dword resolving on top of something the driver depends on.
TEST(GpuDeviceFlushes, RefusesASegmentThatWrapsIntoTheAperture) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

  rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::OssSys) {
      block.register_bases.front() = std::numeric_limits<uint64_t>::max() - 0x7f;
    }
  }

  rocjitsu::RegisterSymbols symbols;
  rocjitsu::BarAccessTrace trace(symbols);
  rocjitsu::GpuPciDevice wrapped("wrapped", spec, &trace);
  ASSERT_TRUE(wrapped.usable()) << "the hubs are untouched, so the device still comes up";

  // This segment puts the ring's control dword at byte zero: the control
  // register sits 0x80 dwords into the block, and 0x80 past this base is
  // exactly 2^64. Unchecked, the multiply lands it inside the aperture and the
  // device both defines it there and reads the ring back out of it.
  std::array<std::byte, 4> raw{};
  const auto enabled = std::bit_cast<std::array<std::byte, 4>>(uint32_t{1});
  ASSERT_EQ(wrapped.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, 0, /*write=*/false), 4);
  raw = enabled;
  (void)wrapped.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, 0, /*write=*/true);

  EXPECT_FALSE(wrapped.interrupt_ring().programmed())
      << "a wrapped segment resolved the ring's control register onto byte zero";
}

/// @brief Guest memory and an interrupt line, recorded rather than delivered.
class RecordingTransport : public simdojo::DmaEngine, public simdojo::IrqSink {
public:
  [[nodiscard]] bool read(uint64_t guest_phys, std::span<std::byte> dst) override {
    {
      std::unique_lock lock(read_mutex_);
      if (blocked_read_address_.has_value() && *blocked_read_address_ == guest_phys) {
        read_is_blocked_ = true;
        read_state_changed_.notify_all();
        read_state_changed_.wait(lock, [this]() { return release_blocked_read_; });
        blocked_read_address_.reset();
        read_is_blocked_ = false;
        release_blocked_read_ = false;
      }
    }
    const std::lock_guard lock(memory_mutex_);
    for (std::size_t i = 0; i < dst.size(); ++i) {
      const auto found = memory_.find(guest_phys + i);
      dst[i] = found == memory_.end() ? std::byte{0} : found->second;
    }
    return true;
  }

  simdojo::DmaAccessOutcome read_outcome(uint64_t guest_phys, std::span<std::byte> dst) override {
    {
      const std::lock_guard lock(memory_mutex_);
      if (next_read_outcome_ && next_read_outcome_->first == guest_phys) {
        const simdojo::DmaAccessOutcome outcome = next_read_outcome_->second;
        next_read_outcome_.reset();
        return outcome;
      }
    }
    return read(guest_phys, dst) ? simdojo::DmaAccessOutcome::Complete
                                 : simdojo::DmaAccessOutcome::Faulted;
  }

  [[nodiscard]] bool write(uint64_t guest_phys, std::span<const std::byte> src) override {
    std::function<void(uint64_t)> before_write;
    {
      const std::lock_guard lock(memory_mutex_);
      before_write = before_write_;
    }
    if (before_write) {
      before_write(guest_phys);
    }
    const std::lock_guard lock(memory_mutex_);
    if (refuse_writes_ || writes_before_refusing_ == 0) {
      return false;
    }
    if (writes_before_refusing_ > 0) {
      --writes_before_refusing_;
    }
    writes_.emplace_back(guest_phys, src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
      memory_[guest_phys + i] = src[i];
    }
    return true;
  }

  simdojo::DmaAccessOutcome write_outcome(uint64_t guest_phys,
                                          std::span<const std::byte> src) override {
    {
      const std::lock_guard lock(memory_mutex_);
      if (next_write_outcome_ && next_write_outcome_->first == guest_phys) {
        const simdojo::DmaAccessOutcome outcome = next_write_outcome_->second;
        next_write_outcome_.reset();
        return outcome;
      }
    }
    return write(guest_phys, src) ? simdojo::DmaAccessOutcome::Complete
                                  : simdojo::DmaAccessOutcome::Faulted;
  }

  simdojo::DmaAtomicLoadResult atomic_load(uint64_t guest_phys, uint32_t width) override {
    if ((width != sizeof(uint16_t) && width != sizeof(uint32_t) && width != sizeof(uint64_t)) ||
        guest_phys % width != 0) {
      return {.outcome = simdojo::DmaAccessOutcome::Malformed};
    }
    std::array<std::byte, sizeof(uint64_t)> bytes{};
    const simdojo::DmaAccessOutcome outcome =
        read_outcome(guest_phys, std::span(bytes).first(width));
    uint64_t value = 0;
    if (outcome == simdojo::DmaAccessOutcome::Complete) {
      std::memcpy(&value, bytes.data(), width);
    }
    return {.outcome = outcome, .value = value};
  }

  simdojo::DmaAccessOutcome atomic_store(uint64_t guest_phys, uint32_t width,
                                         uint64_t value) override {
    if ((width != sizeof(uint32_t) && width != sizeof(uint64_t)) || guest_phys % width != 0) {
      return simdojo::DmaAccessOutcome::Malformed;
    }
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(value);
    return write_outcome(guest_phys, std::span(bytes).first(width));
  }

  [[nodiscard]] bool trigger(uint32_t vector) override {
    const std::lock_guard lock(memory_mutex_);
    triggered_.push_back(vector);
    return !refuse_trigger_;
  }

  [[nodiscard]] uint32_t dword_at(uint64_t guest_phys) {
    std::array<std::byte, 4> raw{};
    (void)read(guest_phys, raw);
    return std::bit_cast<uint32_t>(raw);
  }

  template <typename T> void store_value(uint64_t guest_phys, T value) {
    const auto raw = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
    const std::lock_guard lock(memory_mutex_);
    for (std::size_t i = 0; i < raw.size(); ++i) {
      memory_[guest_phys + i] = raw[i];
    }
  }

  void clear_memory() {
    const std::lock_guard lock(memory_mutex_);
    memory_.clear();
  }

  [[nodiscard]] bool memory_empty() const {
    const std::lock_guard lock(memory_mutex_);
    return memory_.empty();
  }

  void clear_writes() {
    const std::lock_guard lock(memory_mutex_);
    writes_.clear();
  }

  void set_before_write(std::function<void(uint64_t)> observer) {
    const std::lock_guard lock(memory_mutex_);
    before_write_ = std::move(observer);
  }

  [[nodiscard]] std::vector<std::pair<uint64_t, std::size_t>> writes() const {
    const std::lock_guard lock(memory_mutex_);
    return writes_;
  }

  void fail_next_read(uint64_t guest_phys, simdojo::DmaAccessOutcome outcome) {
    const std::lock_guard lock(memory_mutex_);
    next_read_outcome_ = std::pair{guest_phys, outcome};
  }

  void fail_next_write(uint64_t guest_phys, simdojo::DmaAccessOutcome outcome) {
    const std::lock_guard lock(memory_mutex_);
    next_write_outcome_ = std::pair{guest_phys, outcome};
  }

  void refuse_writes(bool refuse) {
    const std::lock_guard lock(memory_mutex_);
    refuse_writes_ = refuse;
  }

  void accept_writes_before_refusing(int count) {
    const std::lock_guard lock(memory_mutex_);
    writes_before_refusing_ = count;
  }

  void refuse_trigger(bool refuse) {
    const std::lock_guard lock(memory_mutex_);
    refuse_trigger_ = refuse;
  }

  void clear_triggered() {
    const std::lock_guard lock(memory_mutex_);
    triggered_.clear();
  }

  [[nodiscard]] std::vector<uint32_t> triggered() const {
    const std::lock_guard lock(memory_mutex_);
    return triggered_;
  }

  void block_next_read_at(uint64_t guest_phys) {
    const std::lock_guard lock(read_mutex_);
    blocked_read_address_ = guest_phys;
    read_is_blocked_ = false;
    release_blocked_read_ = false;
  }

  [[nodiscard]] bool wait_for_blocked_read(std::chrono::milliseconds timeout) {
    std::unique_lock lock(read_mutex_);
    return read_state_changed_.wait_for(lock, timeout, [this]() { return read_is_blocked_; });
  }

  void release_read() {
    const std::lock_guard lock(read_mutex_);
    release_blocked_read_ = true;
    read_state_changed_.notify_all();
  }

private:
  mutable std::mutex memory_mutex_;
  std::map<uint64_t, std::byte> memory_;
  /// @brief Every write, as address and length, so a transfer that overran can
  /// be told apart from a legitimate one to the address it overran into.
  std::vector<std::pair<uint64_t, std::size_t>> writes_;
  std::function<void(uint64_t)> before_write_;
  std::vector<uint32_t> triggered_;
  bool refuse_writes_ = false;
  bool refuse_trigger_ = false;
  /// @brief Writes to accept before refusing, or negative for no limit.
  int writes_before_refusing_ = -1;
  std::optional<std::pair<uint64_t, simdojo::DmaAccessOutcome>> next_read_outcome_;
  std::optional<std::pair<uint64_t, simdojo::DmaAccessOutcome>> next_write_outcome_;
  std::mutex read_mutex_;
  std::condition_variable read_state_changed_;
  std::optional<uint64_t> blocked_read_address_;
  bool read_is_blocked_ = false;
  bool release_blocked_read_ = false;
};

class SessionTestDevice final : public simdojo::PciDevice {
public:
  SessionTestDevice() : PciDevice("session-test", {}) {}

  [[nodiscard]] std::vector<simdojo::BarSpec> bars() const override { return {}; }
  [[nodiscard]] int64_t bar_access(int, std::span<std::byte>, uint64_t, bool) override {
    return -1;
  }
  void dma_map(const simdojo::DmaRegion &) override {}
  void dma_unmap(const simdojo::DmaRegion &) override {}

  [[nodiscard]] std::shared_ptr<simdojo::PciTransportSession> capture_session() const {
    return transport_session();
  }
};

class OutcomeTransport final : public simdojo::DmaEngine, public simdojo::IrqSink {
public:
  bool read(uint64_t guest_phys, std::span<std::byte> dst) override {
    return read_outcome(guest_phys, dst) == simdojo::DmaAccessOutcome::Complete;
  }
  bool write(uint64_t guest_phys, std::span<const std::byte> src) override {
    return write_outcome(guest_phys, src) == simdojo::DmaAccessOutcome::Complete;
  }
  simdojo::DmaAccessOutcome read_outcome(uint64_t, std::span<std::byte> dst) override {
    ++reads;
    std::ranges::fill(dst, std::byte{0x5a});
    return outcome;
  }
  simdojo::DmaAccessOutcome write_outcome(uint64_t, std::span<const std::byte>) override {
    ++writes;
    return outcome;
  }
  bool trigger(uint32_t) override { return true; }

  simdojo::DmaAccessOutcome outcome = simdojo::DmaAccessOutcome::Complete;
  uint32_t reads = 0;
  uint32_t writes = 0;
};

class SessionBackedMemory final : public rocjitsu::PciMemoryAccess {
public:
  explicit SessionBackedMemory(std::shared_ptr<simdojo::PciTransportSession> session)
      : session_(std::move(session)) {}

  [[nodiscard]] std::shared_ptr<simdojo::PciTransportSession>
  capture_transport_session() const override {
    return session_;
  }
  bool read_vram(uint64_t offset, std::span<std::byte> bytes) override {
    ++vram_reads;
    if (offset > vram.size() || bytes.size() > vram.size() - offset) {
      return false;
    }
    std::ranges::copy(std::span(vram).subspan(offset, bytes.size()), bytes.begin());
    return true;
  }
  bool write_vram(uint64_t offset, std::span<const std::byte> bytes) override {
    if (offset > vram.size() || bytes.size() > vram.size() - offset) {
      return false;
    }
    std::ranges::copy(bytes, vram.begin() + static_cast<std::ptrdiff_t>(offset));
    return true;
  }
  rocjitsu::amdgpu::AtomicLoadResult atomic_load_vram(uint64_t offset, uint32_t width) override {
    if ((width != sizeof(uint32_t) && width != sizeof(uint64_t)) || offset % width != 0 ||
        offset > vram.size() || width > vram.size() - offset) {
      return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Faulted};
    }
    uint64_t value = 0;
    std::memcpy(&value, vram.data() + offset, width);
    return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Complete, .value = value};
  }
  rocjitsu::amdgpu::VmAccessOutcome atomic_store_vram(uint64_t offset, uint32_t width,
                                                      uint64_t value) override {
    if ((width != sizeof(uint32_t) && width != sizeof(uint64_t)) || offset % width != 0 ||
        offset > vram.size() || width > vram.size() - offset) {
      return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
    }
    std::memcpy(vram.data() + offset, &value, width);
    return rocjitsu::amdgpu::VmAccessOutcome::Complete;
  }
  rocjitsu::amdgpu::AtomicCompareExchangeResult compare_exchange_vram(uint64_t offset,
                                                                      uint32_t width,
                                                                      uint64_t expected,
                                                                      uint64_t desired) override {
    if ((width != sizeof(uint32_t) && width != sizeof(uint64_t)) || offset % width != 0 ||
        offset > vram.size() || width > vram.size() - offset) {
      return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Faulted};
    }
    uint64_t observed = 0;
    std::memcpy(&observed, vram.data() + offset, width);
    const uint64_t mask = width == sizeof(uint64_t) ? UINT64_MAX : UINT32_MAX;
    if ((observed & mask) == (expected & mask)) {
      std::memcpy(vram.data() + offset, &desired, width);
    }
    return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Complete,
            .observed = observed,
            .exchanged = (observed & mask) == (expected & mask)};
  }
  bool read_register(uint64_t, uint32_t &) override { return false; }
  bool write_register(uint64_t, uint32_t) override { return false; }
  bool deliver_interrupt(const rocjitsu::InterruptEntry &) override { return false; }

  std::array<std::byte, 0x4000> vram{};
  uint32_t vram_reads = 0;

private:
  std::shared_ptr<simdojo::PciTransportSession> session_;
};

// Models the ownership shape of GpuPciDevice: the object that supplies local
// memory also owns the transport session captured by retained VM bindings.
class LifetimeBoundMemory final : public simdojo::PciDevice, public rocjitsu::PciMemoryAccess {
public:
  LifetimeBoundMemory() : PciDevice("lifetime-bound-memory", {}) {}
  ~LifetimeBoundMemory() override { shutdown_transport(); }

  [[nodiscard]] std::vector<simdojo::BarSpec> bars() const override { return {}; }
  [[nodiscard]] int64_t bar_access(int, std::span<std::byte>, uint64_t, bool) override {
    return -1;
  }
  void dma_map(const simdojo::DmaRegion &) override {}
  void dma_unmap(const simdojo::DmaRegion &) override {}

  [[nodiscard]] std::shared_ptr<simdojo::PciTransportSession>
  capture_transport_session() const override {
    return transport_session();
  }
  bool read_vram(uint64_t offset, std::span<std::byte> bytes) override {
    if (offset > vram_.size() || bytes.size() > vram_.size() - offset) {
      return false;
    }
    std::ranges::copy(std::span(vram_).subspan(offset, bytes.size()), bytes.begin());
    return true;
  }
  bool write_vram(uint64_t offset, std::span<const std::byte> bytes) override {
    if (offset > vram_.size() || bytes.size() > vram_.size() - offset) {
      return false;
    }
    std::ranges::copy(bytes, vram_.begin() + static_cast<std::ptrdiff_t>(offset));
    return true;
  }
  rocjitsu::amdgpu::AtomicLoadResult atomic_load_vram(uint64_t, uint32_t) override {
    return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Faulted};
  }
  rocjitsu::amdgpu::VmAccessOutcome atomic_store_vram(uint64_t, uint32_t, uint64_t) override {
    return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
  }
  rocjitsu::amdgpu::AtomicCompareExchangeResult compare_exchange_vram(uint64_t, uint32_t, uint64_t,
                                                                      uint64_t) override {
    return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Faulted};
  }
  bool read_register(uint64_t, uint32_t &) override { return false; }
  bool write_register(uint64_t, uint32_t) override { return false; }
  bool deliver_interrupt(const rocjitsu::InterruptEntry &) override { return false; }

private:
  std::array<std::byte, 16> vram_{};
};

TEST(PciBackingSession, StaleGenerationCannotReachReattachedTransport) {
  SessionTestDevice device;
  OutcomeTransport first;
  OutcomeTransport second;
  simdojo::PciDevice::Transport first_endpoints{.irq = &first, .dma = &first};
  simdojo::PciDevice::Transport second_endpoints{.irq = &second, .dma = &second};

  ASSERT_TRUE(device.attach_transport(&first_endpoints));
  std::shared_ptr<simdojo::PciTransportSession> first_session = device.capture_session();
  ASSERT_NE(first_session, nullptr);
  const uint64_t first_generation = first_session->generation();

  std::shared_ptr<simdojo::PciTransportSession> closing =
      device.revoke_transport_session(&first_endpoints);
  ASSERT_EQ(closing, first_session);
  closing->wait_until_drained();
  ASSERT_TRUE(device.detach_transport(&first_endpoints));

  ASSERT_TRUE(device.attach_transport(&second_endpoints));
  std::shared_ptr<simdojo::PciTransportSession> second_session = device.capture_session();
  ASSERT_NE(second_session, nullptr);
  EXPECT_NE(second_session->generation(), first_generation);

  std::array<std::byte, 4> bytes{};
  EXPECT_FALSE(first_session->acquire());
  EXPECT_EQ(first.reads, 0u);
  EXPECT_EQ(second.reads, 0u);
  auto second_lease = second_session->acquire();
  ASSERT_TRUE(second_lease);
  EXPECT_EQ(second_lease.read(0x1000, bytes), simdojo::DmaAccessOutcome::Complete);
  EXPECT_EQ(second.reads, 1u);
  second_lease = {};
  EXPECT_TRUE(device.detach_transport(&second_endpoints));
}

TEST(PciBackingSession, RevokeRefusesNewOperationsAndDetachWaitsForAdmittedOne) {
  SessionTestDevice device;
  OutcomeTransport transport;
  simdojo::PciDevice::Transport endpoints{.irq = &transport, .dma = &transport};
  ASSERT_TRUE(device.attach_transport(&endpoints));
  std::shared_ptr<simdojo::PciTransportSession> session = device.capture_session();
  auto admitted = session->acquire();
  ASSERT_TRUE(admitted);

  std::future<bool> detached =
      std::async(std::launch::async, [&]() { return device.detach_transport(&endpoints); });
  for (int attempt = 0;
       attempt < 100 && session->state() == simdojo::PciTransportSession::State::Open; ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  EXPECT_EQ(session->state(), simdojo::PciTransportSession::State::Closing);
  EXPECT_FALSE(session->acquire()) << "revocation admitted a new endpoint operation";
  EXPECT_EQ(detached.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout)
      << "detach returned while an admitted operation still held endpoint lifetime";

  admitted = {};
  EXPECT_TRUE(detached.get());
  EXPECT_EQ(session->state(), simdojo::PciTransportSession::State::Revoked);
}

TEST(PciBackingSession, RefusesReattachUntilDetachedSessionDrains) {
  SessionTestDevice device;
  OutcomeTransport first;
  OutcomeTransport second;
  simdojo::PciDevice::Transport first_endpoints{.irq = &first, .dma = &first};
  simdojo::PciDevice::Transport second_endpoints{.irq = &second, .dma = &second};
  ASSERT_TRUE(device.attach_transport(&first_endpoints));
  std::shared_ptr<simdojo::PciTransportSession> first_session = device.capture_session();
  simdojo::PciTransportSession::OperationLease admitted = first_session->acquire();
  ASSERT_TRUE(admitted);

  std::future<bool> detached =
      std::async(std::launch::async, [&]() { return device.detach_transport(&first_endpoints); });
  for (int attempt = 0;
       attempt < 100 && first_session->state() == simdojo::PciTransportSession::State::Open;
       ++attempt) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (first_session->state() != simdojo::PciTransportSession::State::Closing) {
    admitted = {};
    EXPECT_TRUE(detached.get());
    FAIL() << "detach did not begin revoking the session";
  }

  EXPECT_TRUE(device.transport_attached());
  EXPECT_FALSE(device.attach_transport(&second_endpoints))
      << "a new transport was installed while the detached session still used its endpoints";

  admitted = {};
  ASSERT_TRUE(detached.get());
  EXPECT_FALSE(device.transport_attached());
  EXPECT_TRUE(device.attach_transport(&second_endpoints));
  EXPECT_TRUE(device.detach_transport(&second_endpoints));
}

TEST(PciPhysicalMemoryAccess, PreservesTypedOutcomesAndRejectsARevokedGeneration) {
  SessionTestDevice device;
  OutcomeTransport transport;
  simdojo::PciDevice::Transport endpoints{.irq = &transport, .dma = &transport};
  ASSERT_TRUE(device.attach_transport(&endpoints));
  std::shared_ptr<simdojo::PciTransportSession> session = device.capture_session();
  SessionBackedMemory memory(session);
  rocjitsu::PciPhysicalMemoryAccess physical(memory);
  std::array<std::byte, 4> bytes{};

  for (const simdojo::DmaAccessOutcome transport_outcome :
       {simdojo::DmaAccessOutcome::Complete, simdojo::DmaAccessOutcome::Unavailable,
        simdojo::DmaAccessOutcome::Faulted, simdojo::DmaAccessOutcome::Malformed}) {
    transport.outcome = transport_outcome;
    const rocjitsu::amdgpu::VmAccessOutcome expected = [&]() {
      switch (transport_outcome) {
      case simdojo::DmaAccessOutcome::Complete:
        return rocjitsu::amdgpu::VmAccessOutcome::Complete;
      case simdojo::DmaAccessOutcome::Unavailable:
        return rocjitsu::amdgpu::VmAccessOutcome::Unavailable;
      case simdojo::DmaAccessOutcome::Faulted:
        return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
      case simdojo::DmaAccessOutcome::Malformed:
        return rocjitsu::amdgpu::VmAccessOutcome::Malformed;
      }
      return rocjitsu::amdgpu::VmAccessOutcome::Malformed;
    }();
    EXPECT_EQ(physical.read(rocjitsu::amdgpu::VmMemoryDomain::System, 0x2000, bytes), expected);
  }

  EXPECT_EQ(physical.read(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(physical.read(rocjitsu::amdgpu::VmMemoryDomain::Local, memory.vram.size(), bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Faulted);
  EXPECT_EQ(physical.read(rocjitsu::amdgpu::VmMemoryDomain::Compatibility, 0, bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Malformed);

  transport.outcome = simdojo::DmaAccessOutcome::Complete;
  EXPECT_EQ(physical.atomic_store(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, sizeof(uint32_t),
                                  0x01020304),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  const auto local_load =
      physical.atomic_load(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, sizeof(uint32_t));
  EXPECT_EQ(local_load.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(local_load.value, 0x01020304u);
  const auto local_cas = physical.compare_exchange(rocjitsu::amdgpu::VmMemoryDomain::Local, 0,
                                                   sizeof(uint32_t), 0x01020304, 0x12345678);
  EXPECT_EQ(local_cas.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_TRUE(local_cas.exchanged);
  const auto system_cas = physical.compare_exchange(rocjitsu::amdgpu::VmMemoryDomain::System,
                                                    0x2000, sizeof(uint32_t), 0, 1);
  EXPECT_EQ(system_cas.outcome, rocjitsu::amdgpu::VmAccessOutcome::Faulted)
      << "the fake DMA engine does not claim atomicity via read/write synthesis";

  std::shared_ptr<simdojo::PciTransportSession> closing =
      device.revoke_transport_session(&endpoints);
  ASSERT_NE(closing, nullptr);
  closing->wait_until_drained();
  EXPECT_EQ(physical.read(rocjitsu::amdgpu::VmMemoryDomain::System, 0x2000, bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(physical.read(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(
      physical.atomic_load(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, sizeof(uint32_t)).outcome,
      rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_TRUE(device.detach_transport(&endpoints));
}

TEST(PciPhysicalMemoryAccess, DeviceDestructionRevokesRetainedBackingBeforeOwnerDies) {
  OutcomeTransport transport;
  simdojo::PciDevice::Transport endpoints{.irq = &transport, .dma = &transport};
  std::unique_ptr<rocjitsu::PciPhysicalMemoryAccess> physical;
  std::shared_ptr<simdojo::PciTransportSession> session;
  {
    auto memory = std::make_unique<LifetimeBoundMemory>();
    ASSERT_TRUE(memory->attach_transport(&endpoints));
    session = memory->capture_transport_session();
    ASSERT_NE(session, nullptr);
    physical = std::make_unique<rocjitsu::PciPhysicalMemoryAccess>(*memory);

    std::array<std::byte, 4> bytes{};
    EXPECT_EQ(physical->read(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, bytes),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
  }

  EXPECT_EQ(session->state(), simdojo::PciTransportSession::State::Revoked);
  std::array<std::byte, 4> bytes{};
  EXPECT_EQ(physical->read(rocjitsu::amdgpu::VmMemoryDomain::Local, 0, bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(physical->read(rocjitsu::amdgpu::VmMemoryDomain::System, 0, bytes),
            rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
}

TEST(PciPhysicalMemoryAccess, RewalksRemainBoundToTheirTransportSession) {
  SessionTestDevice device;
  OutcomeTransport transport;
  simdojo::PciDevice::Transport endpoints{.irq = &transport, .dma = &transport};
  ASSERT_TRUE(device.attach_transport(&endpoints));
  SessionBackedMemory first_memory(device.capture_session());
  rocjitsu::PciPhysicalMemoryAccess first(first_memory);

  auto admitted = first.admit_pt_rewalk();
  ASSERT_EQ(admitted.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_TRUE(admitted.permit.pt_epoch());
  const auto old_epoch = admitted.permit.pt_epoch();
  admitted.permit.reset();
  auto matched = first.admit_pt_rewalk(old_epoch);
  EXPECT_EQ(matched.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  matched.permit.reset();

  ASSERT_TRUE(device.detach_transport(&endpoints));
  ASSERT_TRUE(device.attach_transport(&endpoints));
  EXPECT_EQ(first.admit_pt_rewalk().outcome, rocjitsu::amdgpu::VmAccessOutcome::Unavailable);
  SessionBackedMemory current_memory(device.capture_session());
  rocjitsu::PciPhysicalMemoryAccess current(current_memory);
  EXPECT_EQ(current.admit_pt_rewalk(old_epoch).outcome, rocjitsu::amdgpu::VmAccessOutcome::Revoked);
  auto fresh = current.admit_pt_rewalk();
  ASSERT_EQ(fresh.outcome, rocjitsu::amdgpu::VmAccessOutcome::Complete);
  ASSERT_TRUE(fresh.permit.pt_epoch());
  EXPECT_NE(fresh.permit.pt_epoch().session_identity, old_epoch.session_identity);
  fresh.permit.reset();
  EXPECT_TRUE(device.detach_transport(&endpoints));
}

TEST(VramStoreAtomics, PerformsStrongAlignedOperationsWithoutReadWriteSynthesis) {
  rocjitsu::VramStore vram("atomic-vram", 0x2000, 0x1000);
  ASSERT_TRUE(vram.usable());

  ASSERT_TRUE(vram.atomic_store(0x100, sizeof(uint64_t), 7));
  const auto loaded = vram.atomic_load(0x100, sizeof(uint64_t));
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->value, 7u);
  const auto loaded16 = vram.atomic_load(0x100, sizeof(uint16_t));
  ASSERT_TRUE(loaded16.has_value());
  EXPECT_EQ(loaded16->value, 7u);

  const auto exchanged = vram.compare_exchange(0x100, sizeof(uint64_t), 7, 11);
  ASSERT_TRUE(exchanged.has_value());
  EXPECT_EQ(exchanged->observed, 7u);
  EXPECT_TRUE(exchanged->exchanged);

  const auto mismatch = vram.compare_exchange(0x100, sizeof(uint64_t), 7, 13);
  ASSERT_TRUE(mismatch.has_value());
  EXPECT_EQ(mismatch->observed, 11u);
  EXPECT_FALSE(mismatch->exchanged);

  ASSERT_TRUE(vram.atomic_store(0x1100, sizeof(uint32_t), 7));
  const auto fallback_exchange =
      vram.compare_exchange(0x1100, sizeof(uint32_t), 0x100000007ULL, 11);
  ASSERT_TRUE(fallback_exchange.has_value());
  EXPECT_EQ(fallback_exchange->observed, 7u);
  EXPECT_TRUE(fallback_exchange->exchanged);
  const auto fallback_loaded = vram.atomic_load(0x1100, sizeof(uint32_t));
  ASSERT_TRUE(fallback_loaded.has_value());
  EXPECT_EQ(fallback_loaded->value, 11u);

  EXPECT_FALSE(vram.atomic_load(0x101, sizeof(uint64_t)).has_value());
  EXPECT_FALSE(vram.atomic_store(0x2000, sizeof(uint64_t), 1));
}

TEST(VramStore, RejectsInvalidApertureSizesBeforeMapping) {
  const rocjitsu::VramStore zero_aperture("zero-aperture", 0x2000, 0);
  EXPECT_FALSE(zero_aperture.usable());
  EXPECT_EQ(zero_aperture.backing_id(), 0u);

  const rocjitsu::VramStore oversized_aperture("oversized-aperture", 0x1000, 0x2000);
  EXPECT_FALSE(oversized_aperture.usable());
  EXPECT_EQ(oversized_aperture.backing_id(), 0u);

  const rocjitsu::VramStore zero_backing("zero-backing", 0, 0);
  EXPECT_FALSE(zero_backing.usable());
  EXPECT_EQ(zero_backing.backing_id(), 0u);
}

TEST(VramStore, KeepsOneCanonicalIdentityForItsSealedLifetime) {
  const rocjitsu::VramStore first("first", 0x2000, 0x1000);
  const rocjitsu::VramStore second("second", 0x2000, 0x1000);
  ASSERT_TRUE(first.usable());
  ASSERT_TRUE(second.usable());
  ASSERT_NE(first.backing_id(), 0u);
  EXPECT_NE(first.backing_id(), second.backing_id());
}

TEST_F(GpuDevice, PublishesStableVramBackingIdentityAcrossReset) {
  ASSERT_TRUE(device_.usable());
  const auto initial = device_.bars();
  ASSERT_FALSE(initial.empty());
  const uint64_t backing_id = initial.front().backing_id;
  ASSERT_NE(backing_id, 0u);
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(device_.bars().front().backing_id, backing_id);

  rocjitsu::GpuPciDevice other("other", gfx1250_spec(), nullptr);
  ASSERT_TRUE(other.usable());
  EXPECT_NE(other.bars().front().backing_id, backing_id);
}

class AlwaysAvailableAddressSpace final : public rocjitsu::amdgpu::AddressSpaceTranslator,
                                          public rocjitsu::amdgpu::PhysicalMemoryAccess {
public:
  rocjitsu::amdgpu::VmTranslationResult
  translate(uint64_t address, std::size_t size,
            rocjitsu::amdgpu::VmAccessKind /*access*/) const override {
    return {
        .outcome = rocjitsu::amdgpu::VmAccessOutcome::Complete,
        .translation = {.domain = rocjitsu::amdgpu::VmMemoryDomain::System,
                        .address = address,
                        .contiguous_bytes = size,
                        .mtype = rocjitsu::amdgpu::Mtype::RW,
                        .permissions = {.readable = true, .writable = true, .executable = true}}};
  }

  rocjitsu::amdgpu::VmAccessOutcome read(rocjitsu::amdgpu::VmMemoryDomain domain, uint64_t,
                                         std::span<std::byte> bytes) override {
    if (domain != rocjitsu::amdgpu::VmMemoryDomain::System) {
      return rocjitsu::amdgpu::VmAccessOutcome::Malformed;
    }
    std::ranges::fill(bytes, std::byte{0});
    return rocjitsu::amdgpu::VmAccessOutcome::Complete;
  }

  rocjitsu::amdgpu::VmAccessOutcome write(rocjitsu::amdgpu::VmMemoryDomain domain, uint64_t,
                                          std::span<const std::byte>) override {
    if (domain != rocjitsu::amdgpu::VmMemoryDomain::System) {
      return rocjitsu::amdgpu::VmAccessOutcome::Malformed;
    }
    return rocjitsu::amdgpu::VmAccessOutcome::Complete;
  }
};

class PciReadProbeAddressSpace final : public rocjitsu::amdgpu::AddressSpaceTranslator,
                                       public rocjitsu::amdgpu::PhysicalMemoryAccess {
public:
  static constexpr uint64_t kCode = 0x100;
  static constexpr uint64_t kScalarData = 0x200;
  static constexpr uint64_t kVectorData = 0x220;

  rocjitsu::amdgpu::VmTranslationResult translate(uint64_t address, std::size_t size,
                                                  rocjitsu::amdgpu::VmAccessKind) const override {
    if (address == kScalarData) {
      ++scalar_translations;
    }
    if (address == kVectorData) {
      ++vector_translations;
    }
    if (address > bytes_.size() || size > bytes_.size() - address) {
      return {.outcome = rocjitsu::amdgpu::VmAccessOutcome::Faulted, .translation = {}};
    }
    return {
        .outcome = rocjitsu::amdgpu::VmAccessOutcome::Complete,
        .translation = {.domain = rocjitsu::amdgpu::VmMemoryDomain::System,
                        .address = address,
                        .contiguous_bytes = bytes_.size() - address,
                        .mtype = rocjitsu::amdgpu::Mtype::RW,
                        .permissions = {.readable = true, .writable = true, .executable = true}}};
  }

  rocjitsu::amdgpu::VmAccessOutcome read(rocjitsu::amdgpu::VmMemoryDomain domain, uint64_t address,
                                         std::span<std::byte> bytes) override {
    if (domain != rocjitsu::amdgpu::VmMemoryDomain::System || address > bytes_.size() ||
        bytes.size() > bytes_.size() - address) {
      return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
    }
    if (address == kScalarData) {
      ++scalar_reads;
    }
    if (address == kVectorData) {
      ++vector_reads;
    }
    std::ranges::copy_n(bytes_.begin() + static_cast<std::ptrdiff_t>(address), bytes.size(),
                        bytes.begin());
    return rocjitsu::amdgpu::VmAccessOutcome::Complete;
  }

  rocjitsu::amdgpu::VmAccessOutcome write(rocjitsu::amdgpu::VmMemoryDomain, uint64_t,
                                          std::span<const std::byte>) override {
    return rocjitsu::amdgpu::VmAccessOutcome::Faulted;
  }

  template <typename T> void store(uint64_t address, const T &value) {
    ASSERT_LE(address + sizeof(value), bytes_.size());
    std::memcpy(bytes_.data() + address, &value, sizeof(value));
  }

  uint32_t scalar_reads = 0;
  uint32_t vector_reads = 0;
  mutable uint32_t scalar_translations = 0;
  mutable uint32_t vector_translations = 0;

private:
  std::array<std::byte, 0x1000> bytes_{};
};

TEST(GpuDevicePeerReadProbe, ConstructorReplacesPreexistingCuHandlersAndPreservesBacking) {
  using namespace rocjitsu;
  using namespace rocjitsu::amdgpu;

  GpuMemory memory("pci-peer-probe-memory");
  L2Cache l2("pci-peer-probe-l2");
  CommandProcessor cp("pci-peer-probe-cp");
  Xcd xcd("pci-peer-probe-xcd");
  std::unique_ptr<ComputeUnitCore> cu;
  SoC soc("pci-peer-probe-soc", &memory, rocjitsu::IsaFamily::Cdna5);
  xcd.set_command_processor(&cp);
  ASSERT_TRUE(soc.add_xcd(&xcd).succeeded());
  cp.set_gpu_vm(&soc.gpu_vm());

  ComputeUnitCore::Config config{};
  config.arch = rocjitsu::IsaFamily::Cdna5;
  config.num_wf_slots = 1;
  config.sgprs_per_wf = 128;
  config.vgprs_per_wf = 32;
  config.lds_size_kb = 320;
  cu = ComputeUnitCore::create("pci-peer-probe-cu", config, &memory, &l2);
  ASSERT_NE(cu, nullptr);
  cp.add_compute_unit(cu.get());

  auto external = std::make_shared<PciReadProbeAddressSpace>();
  const AddressSpaceHandle address_space =
      soc.gpu_vm().register_address_space(77, external, external);
  ASSERT_TRUE(address_space);
  constexpr uint32_t kScalarValue = 0x12345678u;
  constexpr uint32_t kVectorValue = 0x87654321u;
  external->store(PciReadProbeAddressSpace::kScalarData, kScalarValue);
  external->store(PciReadProbeAddressSpace::kVectorData, kVectorValue);

  // s_load_b32 s8, s[0:1], 0; global_load_dword v8, v0, s[0:1].
  constexpr std::array<uint32_t, 2> scalar_load{0xf4000200u, 0xf9000000u};
  constexpr auto vector_load =
      cdna5::build_vglobal(cdna5::kGlobalLoadB32Vglobal, {.saddr = 0, .vdst = 8, .vaddr = 0});
  const std::array<uint32_t, 5> code{scalar_load[0], scalar_load[1], vector_load[0], vector_load[1],
                                     vector_load[2]};
  external->store(PciReadProbeAddressSpace::kCode, code);

  Wavefront *wf = cu->dispatch_wf(0, PciReadProbeAddressSpace::kCode, 128, 32);
  ASSERT_NE(wf, nullptr);
  wf->set_process_id(77);
  wf->set_address_space(address_space);
  wf->set_exec(1);
  cu->write_sgpr(wf->sgpr_alloc().base,
                 static_cast<uint32_t>(PciReadProbeAddressSpace::kScalarData));
  cu->write_sgpr(wf->sgpr_alloc().base + 1, 0);
  cu->write_vgpr(wf->vgpr_alloc().base, 0,
                 PciReadProbeAddressSpace::kVectorData - PciReadProbeAddressSpace::kScalarData);

  uint32_t old_scalar_calls = 0;
  uint32_t old_vector_calls = 0;
  const auto old_handler = [](uint64_t expected, std::byte value, uint32_t &calls) {
    return [expected, value, &calls](uint32_t process_id, const GpuVmAccess &, uint64_t address,
                                     std::span<std::byte> bytes, const PendingCacheFill *fill) {
      EXPECT_EQ(process_id, 77u);
      EXPECT_EQ(address, expected);
      EXPECT_EQ(fill, nullptr);
      ++calls;
      std::ranges::fill(bytes, value);
      return true;
    };
  };
  cu->set_peer_cache_read_handlers(
      old_handler(PciReadProbeAddressSpace::kScalarData, std::byte{0xa5}, old_scalar_calls),
      old_handler(PciReadProbeAddressSpace::kVectorData, std::byte{0x5a}, old_vector_calls));

  const auto issue_both_loads = [&] {
    constexpr uint64_t kEnd = PciReadProbeAddressSpace::kCode + sizeof(code);
    for (unsigned step = 0; step < 8 && wf->pc < kEnd; ++step) {
      (void)cu->step();
    }
    ASSERT_EQ(wf->pc, kEnd);
  };
  issue_both_loads();
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 8), 0xa5a5a5a5u);
  EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 8, 0), 0x5a5a5a5au);
  EXPECT_EQ(old_scalar_calls, 1u);
  EXPECT_EQ(old_vector_calls, 1u);
  EXPECT_EQ(external->scalar_reads, 0u);
  EXPECT_EQ(external->vector_reads, 0u);
  const uint32_t sentinel_scalar_translations = external->scalar_translations;
  const uint32_t sentinel_vector_translations = external->vector_translations;
  ASSERT_GT(sentinel_scalar_translations, 0u);
  ASSERT_GT(sentinel_vector_translations, 0u);

  GpuPciDevice device("pci-peer-probe", gfx1250_spec(), nullptr, &soc);
  ASSERT_TRUE(device.usable());
  const uint32_t before_scalar_translations = external->scalar_translations;
  const uint32_t before_vector_translations = external->vector_translations;
  wf->pc = PciReadProbeAddressSpace::kCode;
  issue_both_loads();
  EXPECT_EQ(cu->read_sgpr_storage(wf->sgpr_alloc().base + 8), kScalarValue);
  EXPECT_EQ(cu->read_vgpr(wf->vgpr_alloc().base + 8, 0), kVectorValue);
  EXPECT_EQ(old_scalar_calls, 1u);
  EXPECT_EQ(old_vector_calls, 1u);
  EXPECT_EQ(external->scalar_reads, 1u);
  EXPECT_EQ(external->vector_reads, 1u);
  // The PCI constructor removes the earlier peer-cache shortcuts. Each load
  // now translates once and reaches backing without observation overhead.
  EXPECT_EQ(external->scalar_translations - before_scalar_translations, 1u);
  EXPECT_EQ(external->vector_translations - before_vector_translations, 1u);
}

// MES submits fixed 64-dword API frames through a VMID-0 ring in GART. The
// device has to walk the GART PTEs, execute both the requested operation and
// the query-status frame appended behind it, and publish all three pieces of
// progress: the API status, the ring fence, and the queue read pointer.
class GpuDeviceQueues : public GpuDevice {
protected:
  using GpuDevice::GpuDevice;
  static constexpr uint64_t kPageTable = 0x10000;
  static constexpr uint64_t kGartStart = 0x100000000ULL;
  static constexpr uint64_t kRingGpu = kGartStart;
  static constexpr uint64_t kReadPointerGpu = kGartStart + 0x1000;
  static constexpr uint64_t kApiStatusGpu = kGartStart + 0x2000;
  static constexpr uint64_t kRingFenceGpu = kGartStart + 0x3000;
  static constexpr uint64_t kSchedulerMqdGpu = kGartStart + 0x4000;
  static constexpr uint64_t kSchedulerRingGpu = kGartStart + 0x5000;
  static constexpr uint64_t kSchedulerReadPointerGpu = kGartStart + 0x6000;
  static constexpr uint64_t kSchedulerApiStatusGpu = kGartStart + 0x7000;
  static constexpr uint64_t kSchedulerRingFenceGpu = kGartStart + 0x8000;
  static constexpr uint64_t kRingPhysical = 0x200000;
  static constexpr uint64_t kReadPointerPhysical = 0x210000;
  static constexpr uint64_t kApiStatusPhysical = 0x220000;
  static constexpr uint64_t kRingFencePhysical = 0x230000;
  static constexpr uint64_t kSchedulerMqdPhysical = 0x240000;
  static constexpr uint64_t kSchedulerRingPhysical = 0x250000;
  static constexpr uint64_t kSchedulerReadPointerPhysical = 0x260000;
  static constexpr uint64_t kSchedulerApiStatusPhysical = 0x270000;
  static constexpr uint64_t kSchedulerRingFencePhysical = 0x280000;
  static constexpr uint64_t kSdmaWritePointerMc = kSchedulerRingFenceGpu + 8;
  static constexpr uint64_t kSdmaWritePointerBacking = kSchedulerRingFencePhysical + 8;
  static constexpr uint64_t kInterruptRing = 0x300000;
  static constexpr uint64_t kInterruptWritePointer = 0x301000;
  static constexpr uint64_t kDefaultComputeDoorbell = 0x900;
  static constexpr uint64_t kDefaultComputeRingGpu = 0x10000;
  static constexpr uint64_t kDefaultComputeReadPointerGpu = 0x11ff0;
  static constexpr uint64_t kDefaultComputeWritePointerGpu = 0x11ff8;
  static constexpr uint64_t kSecondComputeDoorbell = 0x904;
  static constexpr uint64_t kSecondComputeRingGpu = 0x12000;
  static constexpr uint64_t kSecondComputeReadPointerGpu = 0x13ff0;
  static constexpr uint64_t kSecondComputeWritePointerGpu = 0x13ff8;
  static constexpr uint64_t kDefaultProcessPageTable = 0x30000;
  static constexpr uint64_t kDefaultProcessPdb2 = 0x31000;
  static constexpr uint64_t kDefaultProcessPdb1 = 0x32000;
  static constexpr uint64_t kDefaultProcessPdb0 = 0x33000;
  static constexpr uint64_t kDefaultProcessPtb = 0x34000;
  static constexpr uint64_t kDefaultComputeRingPhysical = 0x290000;
  static constexpr uint64_t kDefaultComputeSecondPagePhysical = 0x2a0000;
  static constexpr uint64_t kDefaultComputeReadPointerPhysical =
      kDefaultComputeSecondPagePhysical + 0xff0;
  static constexpr uint64_t kSecondComputeRingPhysical = 0x2b0000;
  static constexpr uint64_t kSecondComputeSecondPagePhysical = 0x2c0000;

  RecordingTransport transport_;
  simdojo::PciDevice::Transport attached_{.irq = &transport_, .dma = &transport_};

  void SetUp() override {
    ASSERT_TRUE(device_.attach_transport(&attached_));

    configure_gart();
  }

  void configure_gart() {
    constexpr uint64_t kGcBase = 0x1260;
    const auto absolute = [](uint64_t reg) { return (kGcBase + reg) * 4; };
    write_register_at(absolute(0x169f), static_cast<uint32_t>(kPageTable));
    write_register_at(absolute(0x16a0), static_cast<uint32_t>(kPageTable >> 32));
    write_register_at(absolute(0x16bf), static_cast<uint32_t>(kGartStart >> 12));
    write_register_at(absolute(0x16c0), static_cast<uint32_t>(kGartStart >> 44));
    write_register_at(absolute(0x16df), static_cast<uint32_t>((kGartStart + 0x8fff) >> 12));
    write_register_at(absolute(0x16e0), static_cast<uint32_t>((kGartStart + 0x8fff) >> 44));

    for (const auto &[page, physical] :
         {std::pair{0u, kRingPhysical}, std::pair{1u, kReadPointerPhysical},
          std::pair{2u, kApiStatusPhysical}, std::pair{3u, kRingFencePhysical},
          std::pair{4u, kSchedulerMqdPhysical}, std::pair{5u, kSchedulerRingPhysical},
          std::pair{6u, kSchedulerReadPointerPhysical}, std::pair{7u, kSchedulerApiStatusPhysical},
          std::pair{8u, kSchedulerRingFencePhysical}}) {
      const uint64_t pte = physical | kGfx12SystemLeafPteFlags;
      auto raw = std::bit_cast<std::array<std::byte, 8>>(pte);
      ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, raw,
                                   kPageTable + page * sizeof(uint64_t), /*write=*/true),
                8);
    }

    // Configuration writes are pending state. The VMID-0 identity changes
    // translator only when the hub invalidation publishes the snapshot.
    write_register_at(absolute(0x1657 + 17), 1);

    write_register_at(absolute(0x1fb1), static_cast<uint32_t>(kRingGpu >> 8));
    write_register_at(absolute(0x1fb2), static_cast<uint32_t>(kRingGpu >> 40));
    write_register_at(absolute(0x1fb4), static_cast<uint32_t>(kReadPointerGpu));
    write_register_at(absolute(0x1fb5), static_cast<uint32_t>(kReadPointerGpu >> 32));
    write_register_at(absolute(0x1fb8), 0x40000060);
    write_register_at(absolute(0x1fba), 9);
    write_register_at(absolute(0x1fab), 1);
  }

  void TearDown() override {
    if (device_.transport_attached()) {
      EXPECT_TRUE(device_.detach_transport(&attached_));
    }
  }

  void store_dword(uint64_t physical, uint32_t value) { transport_.store_value(physical, value); }

  void store_qword(uint64_t physical, uint64_t value) { transport_.store_value(physical, value); }

  void store_vram_qword(uint64_t offset, uint64_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 8>>(value);
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, raw, offset,
                                 /*write=*/true),
              8);
  }

  void store_vram_dword(uint64_t offset, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(value);
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, raw, offset,
                                 /*write=*/true),
              4);
  }

  [[nodiscard]] uint32_t vram_dword_at(uint64_t offset) {
    std::array<std::byte, 4> raw{};
    EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, raw, offset,
                                 /*write=*/false),
              4);
    return std::bit_cast<uint32_t>(raw);
  }

  template <std::size_t N> void ring_doorbell(uint64_t offset, std::array<std::byte, N> &value) {
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, value, offset,
                                 /*write=*/true),
              static_cast<int64_t>(N));
    device_.drain_doorbell_inbox_for_test();
  }

  void ring_doorbell(uint64_t offset, uint64_t producer) {
    auto value = std::bit_cast<std::array<std::byte, sizeof(producer)>>(producer);
    ring_doorbell(offset, value);
  }

  template <typename Predicate> bool drain_until(Predicate done) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!done() && std::chrono::steady_clock::now() < deadline) {
      device_.drain_doorbell_inbox_for_test();
    }
    return done();
  }

  void submit_default_compute_queue(bool aql = false, bool second = false) {
    const uint64_t ring_gpu = second ? kSecondComputeRingGpu : kDefaultComputeRingGpu;
    const uint64_t read_pointer_gpu =
        second ? kSecondComputeReadPointerGpu : kDefaultComputeReadPointerGpu;
    const uint64_t write_pointer_gpu =
        second ? kSecondComputeWritePointerGpu : kDefaultComputeWritePointerGpu;
    const uint64_t doorbell = second ? kSecondComputeDoorbell : kDefaultComputeDoorbell;
    const uint64_t frame = kRingPhysical + (second ? 64 * sizeof(uint32_t) : 0);
    store_vram_qword(kDefaultProcessPageTable, kDefaultProcessPdb2 | 1);
    store_vram_qword(kDefaultProcessPdb2, kDefaultProcessPdb1 | 1);
    store_vram_qword(kDefaultProcessPdb1, kDefaultProcessPdb0 | 1);
    store_vram_qword(kDefaultProcessPdb0, kDefaultProcessPtb | 1);
    store_vram_qword(kDefaultProcessPtb + (second ? 0x12 : 0x10) * sizeof(uint64_t),
                     (second ? kSecondComputeRingPhysical : kDefaultComputeRingPhysical) |
                         kGfx12SystemLeafPteFlags);
    store_vram_qword(
        kDefaultProcessPtb + (second ? 0x13 : 0x11) * sizeof(uint64_t),
        (second ? kSecondComputeSecondPagePhysical : kDefaultComputeSecondPagePhysical) |
            kGfx12SystemLeafPteFlags);

    if (!second) {
      store_qword(kReadPointerPhysical, 0);
    }
    store_dword(kApiStatusPhysical, 0);
    store_dword(frame, 0x00040021);
    store_dword(frame + 1 * sizeof(uint32_t), 3);
    store_qword(frame + 2 * sizeof(uint32_t), kDefaultProcessPageTable);
    store_dword(frame + 18 * sizeof(uint32_t), static_cast<uint32_t>(doorbell / 4));
    store_qword(frame + 20 * sizeof(uint32_t), kSchedulerMqdGpu);
    store_qword(frame + 22 * sizeof(uint32_t), write_pointer_gpu);
    store_dword(frame + 28 * sizeof(uint32_t), 1);
    store_qword(frame + 38 * sizeof(uint32_t), kApiStatusGpu);
    store_qword(frame + 40 * sizeof(uint32_t), 1);

    store_dword(kSchedulerMqdPhysical + 130 * sizeof(uint32_t), 0);
    store_dword(kSchedulerMqdPhysical + 136 * sizeof(uint32_t),
                static_cast<uint32_t>(ring_gpu >> 8));
    store_dword(kSchedulerMqdPhysical + 137 * sizeof(uint32_t),
                static_cast<uint32_t>(ring_gpu >> 40));
    store_dword(kSchedulerMqdPhysical + 139 * sizeof(uint32_t),
                static_cast<uint32_t>(read_pointer_gpu));
    store_dword(kSchedulerMqdPhysical + 140 * sizeof(uint32_t),
                static_cast<uint32_t>(read_pointer_gpu >> 32));
    store_dword(kSchedulerMqdPhysical + 141 * sizeof(uint32_t),
                static_cast<uint32_t>(write_pointer_gpu));
    store_dword(kSchedulerMqdPhysical + 142 * sizeof(uint32_t),
                static_cast<uint32_t>(write_pointer_gpu >> 32));
    store_dword(kSchedulerMqdPhysical + 143 * sizeof(uint32_t), doorbell);
    store_dword(kSchedulerMqdPhysical + 145 * sizeof(uint32_t), 9 | (aql ? 0x08000000 : 0));
    store_dword(kSchedulerMqdPhysical + 181 * sizeof(uint32_t), aql ? 1 : 0);

    auto mes_doorbell = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(
        second ? uint64_t{128} : uint64_t{64});
    ring_doorbell(0x60, mes_doorbell);
    ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
    ASSERT_EQ(soc_.mes_engine()->active_queues(), second ? 2u : 1u);
    ASSERT_EQ(soc_.queue_registry().active_queues(), second ? 2u : 1u);
    if (aql) {
      ASSERT_EQ(command_processor_.registered_queue_count_for_test(), second ? 2u : 1u);
    } else {
      ASSERT_EQ(command_processor_.registered_pm4_queue_count_for_test(), second ? 2u : 1u);
    }
  }

  void enable_interrupt_ring() {
    write_register_at(0x448c, static_cast<uint32_t>(kInterruptRing >> 8));
    write_register_at(0x4498, static_cast<uint32_t>(kInterruptWritePointer));
    write_register_at(0x4480, (10u << 1) | (1u << 0) | (1u << 17) | (2u << 28));
  }

  void map_sdma_queue_page(uint32_t page, uint64_t physical) {
    store_vram_qword(kDefaultProcessPageTable, kDefaultProcessPdb2 | 1);
    store_vram_qword(kDefaultProcessPdb2, kDefaultProcessPdb1 | 1);
    store_vram_qword(kDefaultProcessPdb1, kDefaultProcessPdb0 | 1);
    store_vram_qword(kDefaultProcessPdb0, kDefaultProcessPtb | 1);
    store_vram_qword(kDefaultProcessPtb + (page >> 12) * sizeof(uint64_t),
                     physical | kGfx12SystemLeafPteFlags);
  }

  void remove_sdma_queue(uint32_t doorbell, uint32_t frame_index = 1) {
    const uint64_t frame = kRingPhysical + frame_index * 64 * sizeof(uint32_t);
    store_dword(frame, 0x00040031);
    store_dword(frame + sizeof(uint32_t), doorbell / sizeof(uint32_t));
    store_qword(frame + 6 * sizeof(uint32_t), kRingFenceGpu);
    store_qword(frame + 8 * sizeof(uint32_t), frame_index + 1);
    ring_doorbell(0x60, (frame_index + 1) * 64);
  }

  void restore_sdma_queue() {
    std::array<std::byte, 64 * sizeof(uint32_t)> add{};
    ASSERT_TRUE(transport_.read(kRingPhysical, add));
    transport_.store_value(kRingPhysical + 2 * add.size(), add);
    ring_doorbell(0x60, 192);
  }

  [[nodiscard]] std::optional<rocjitsu::amdgpu::AddressSpaceHandle>
  submit_sdma_queue(uint32_t process_id, uint64_t doorbell_offset, uint64_t ring_gpu,
                    uint64_t read_pointer_gpu, uint64_t write_pointer_gpu, uint64_t page_table_base,
                    uint64_t write_pointer_mc = 0) {
    store_qword(kReadPointerPhysical, 0);
    store_dword(kApiStatusPhysical, 0);
    store_dword(kRingPhysical, 0x00040021);
    store_dword(kRingPhysical + 1 * sizeof(uint32_t), process_id);
    store_qword(kRingPhysical + 2 * sizeof(uint32_t), page_table_base);
    store_dword(kRingPhysical + 18 * sizeof(uint32_t),
                static_cast<uint32_t>(doorbell_offset / sizeof(uint32_t)));
    store_qword(kRingPhysical + 20 * sizeof(uint32_t), kSchedulerMqdGpu);
    store_qword(kRingPhysical + 22 * sizeof(uint32_t), write_pointer_mc);
    store_dword(kRingPhysical + 28 * sizeof(uint32_t), 2);
    store_dword(kRingPhysical + 30 * sizeof(uint32_t), 16);
    store_qword(kRingPhysical + 38 * sizeof(uint32_t), kApiStatusGpu);
    store_qword(kRingPhysical + 40 * sizeof(uint32_t), 1);

    store_dword(kSchedulerMqdPhysical + 1 * sizeof(uint32_t), static_cast<uint32_t>(ring_gpu >> 8));
    store_dword(kSchedulerMqdPhysical + 2 * sizeof(uint32_t),
                static_cast<uint32_t>(ring_gpu >> 40));
    store_dword(kSchedulerMqdPhysical + 7 * sizeof(uint32_t),
                static_cast<uint32_t>(read_pointer_gpu));
    store_dword(kSchedulerMqdPhysical + 8 * sizeof(uint32_t),
                static_cast<uint32_t>(read_pointer_gpu >> 32));
    store_qword(kSchedulerMqdPhysical + 24 * sizeof(uint32_t), write_pointer_gpu);
    store_dword(kSchedulerMqdPhysical + 126 * sizeof(uint32_t), 1);
    store_dword(kSchedulerMqdPhysical + 127 * sizeof(uint32_t), 7);

    ring_doorbell(0x60, 64);
    return soc_.mes_engine()->process_address_space_for_test(process_id);
  }
};

class GpuDeviceGfx1250Mes : public GpuDeviceQueues {};

class GpuDeviceGfx950 : public GpuDeviceQueues {
protected:
  static rocjitsu::GpuPciDeviceSpec spec() {
    rocjitsu::config::KfdDeviceConfig device;
    device.gfx_target_version = 90500;
    device.vendor_id = 0x1002;
    device.device_id = 0x75a0;
    device.local_mem_size = kVramBytes;
    return rocjitsu::gpu_pci_spec_from_config(device, {});
  }
  explicit GpuDeviceGfx950(rocjitsu::GpuPciDeviceSpec config = spec(),
                           rocjitsu::IsaFamily arch = rocjitsu::IsaFamily::Cdna4)
      : GpuDeviceQueues(std::move(config), arch) {}

  void SetUp() override {
    ASSERT_TRUE(device_.usable());
    ASSERT_TRUE(device_.attach_transport(&attached_));
  }

  static constexpr uint64_t gc(uint32_t reg) { return (0x2000u + reg) * 4; }

  void check_translated_pm4_fence() {
    program_process();
    program_compute_queue(false);
    ASSERT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 1u);
    const uint32_t packets[] = {0xc0033700, 0x100500, 0x12000, 0, 0xabcdef01};
    for (size_t index = 0; index < std::size(packets); ++index) {
      store_dword(kRingPhysical + index * 4, packets[index]);
    }
    ring_doorbell(kDefaultComputeDoorbell, std::size(packets));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0xabcdef01u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(packets));
  }

  static constexpr uint64_t atc(uint32_t reg) { return (0xc20u + reg) * 4; }

  void map_process(uint32_t vmid, uint16_t pasid, uint64_t root) {
    write_register_at(atc(0x3f + vmid), 0x80000000u | pasid);
    ASSERT_EQ(read_register_at(atc(0x3e)) & (1u << vmid), 1u << vmid);
    write_register_at(atc(0x3e), 1u << vmid);
    write_register_at(gc(0x8cb + 2 * vmid), static_cast<uint32_t>(root));
    write_register_at(gc(0x8cc + 2 * vmid), static_cast<uint32_t>(root >> 32));
  }

  static constexpr uint64_t ih(uint32_t reg) { return (0x10a0u + reg) * 4; }

  void program_ih() {
    write_register_at(ih(0x81), static_cast<uint32_t>(kInterruptRing >> 8));
    write_register_at(ih(0x86), static_cast<uint32_t>(kInterruptWritePointer));
    write_register_at(ih(0x80), (1u << 28) | 0x20021);
  }

  void program_process(bool flush = true) {
    map_process(3, 42, kDefaultProcessPageTable | 1);
    write_register_at(ih(0xec), 1);
    write_register_at(ih(3), 0x8000002a);
    write_register_at(ih(0xec), 0);
    write_register_at(ih(0x13), 0x8000002a);
    store_vram_qword(kDefaultProcessPageTable, kDefaultProcessPdb1 | 1);
    store_vram_qword(kDefaultProcessPdb1, kDefaultProcessPdb0 | 1);
    store_vram_qword(kDefaultProcessPdb0, kDefaultProcessPtb | (uint64_t{1} << 56) | 1);
    store_vram_qword(kDefaultProcessPtb + 0x10 * 8, kRingPhysical | 0x63);
    store_vram_qword(kDefaultProcessPtb + 0x11 * 8, kReadPointerPhysical | 0x63);
    store_vram_qword(kDefaultProcessPtb + 0x12 * 8, kRingFencePhysical | 0x63);
    if (flush) {
      write_register_at(gc(0x894), 0x7c0008);
      ASSERT_EQ(read_register_at(gc(0x8a6)), 8u);
    }
  }

  static constexpr uint64_t rlc(uint32_t index, uint32_t offset) {
    return (0x1260 + (index / 8) * 0x600 + 0x130 + (index % 8) * 0x58 + offset) * 4;
  }

  void program_rlc(uint32_t index, uint32_t doorbell, uint32_t vmid = 3, bool enable = true) {
    const uint32_t control = (vmid << 24) | (1u << 12) | (10u << 1);
    write_register_at(rlc(index, 0), control);
    ASSERT_EQ(read_register_at(rlc(index, 0x11)) & 4u, 4u);
    write_register_at(rlc(index, 0x2b), doorbell);
    write_register_at(rlc(index, 0x12), 0x10000000);
    write_register_at(rlc(index, 3), 0);
    write_register_at(rlc(index, 4), 0);
    write_register_at(rlc(index, 5), 0);
    write_register_at(rlc(index, 6), 0);
    write_register_at(rlc(index, 1), 0x10000 >> 8);
    write_register_at(rlc(index, 2), 0);
    write_register_at(rlc(index, 9), 0x11000);
    write_register_at(rlc(index, 8), 0);
    if (enable) {
      write_register_at(rlc(index, 0), control | 1);
    }
  }

  void program_sdma_sibling() {
    // Keep this VM bound with another active queue and independent ring storage.
    store_vram_qword(kDefaultProcessPtb + 0x13 * 8, kSchedulerRingPhysical | 0x63);
    ASSERT_NO_FATAL_FAILURE(program_rlc(1, 0x628, 3, false));
    write_register_at(rlc(1, 1), 0x13000 >> 8);
    write_register_at(rlc(1, 9), 0x11008);
    write_register_at(rlc(1, 0), read_register_at(rlc(1, 0)) | 1);
    ASSERT_EQ(soc_.sdma_queue_scheduler().active_queues(), 1u);
  }

  void program_compute_queue(bool aql, bool second = false) {
    write_register_at(gc(0x22), second ? 0x104 : 4);
    write_register_at(gc(0x1248), 3);
    write_register_at(gc(0x124d), (second ? kSecondComputeRingGpu : kDefaultComputeRingGpu) >> 8);
    write_register_at(gc(0x1250),
                      second ? kSecondComputeReadPointerGpu : kDefaultComputeReadPointerGpu);
    write_register_at(gc(0x1252),
                      second ? kSecondComputeWritePointerGpu : kDefaultComputeWritePointerGpu);
    write_register_at(gc(0x1256), 9);
    write_register_at(gc(0x127a), aql);
    write_register_at(gc(0x1254),
                      0x40000000u | (second ? kSecondComputeDoorbell : kDefaultComputeDoorbell));
    write_register_at(gc(0x1247), 1);
  }

  void program_kiq(uint32_t selector = 9) {
    write_register_at(gc(0x22), selector);
    write_register_at(gc(0x124d), static_cast<uint32_t>(kRingGpu >> 8));
    write_register_at(gc(0x124e), static_cast<uint32_t>(kRingGpu >> 40));
    write_register_at(gc(0x1250), static_cast<uint32_t>(kReadPointerGpu));
    write_register_at(gc(0x1251), static_cast<uint32_t>(kReadPointerGpu >> 32));
    write_register_at(gc(0x1254), 0x40000060);
    write_register_at(gc(0x1256), 0xc0000009);
    write_register_at(gc(0x1247), 1);
  }

  std::function<void()> defer_register_write(uint32_t reg, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(value);
    std::function<void()> complete;
    EXPECT_EQ(device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, gc(reg), true,
                                       complete),
              4);
    return complete;
  }

  void enable_gart() {
    write_register_at(gc(0x8cb), static_cast<uint32_t>(kPageTable) | 5u);
    write_register_at(gc(0x8eb), static_cast<uint32_t>(kGartStart >> 12));
    write_register_at(gc(0x90b), static_cast<uint32_t>((kGartStart + 0x3fff) >> 12));
    for (const auto &[page, physical] :
         {std::pair{0u, kRingPhysical}, std::pair{1u, kReadPointerPhysical},
          std::pair{2u, kApiStatusPhysical}, std::pair{3u, kRingFencePhysical}}) {
      const uint64_t flags = page == 0 ? (uint64_t{3} << 57) | 0x73 : 0x63;
      store_vram_qword(kPageTable + page * sizeof(uint64_t), physical | flags);
    }
    write_register_at(gc(0x860), 1);
  }
};

TEST(GpuDeviceTopology, RejectsGfx9ShaderDimensionsOutsideTheDriverBitmap) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 90500;
  ASSERT_TRUE(rocjitsu::resolve_gpu_generation_topology(device));
  device.local_mem_size = kVramBytes;
  const auto usable = [&] {
    return rocjitsu::GpuPciDevice("gfx950", rocjitsu::gpu_pci_spec_from_config(device, {}), nullptr)
        .usable();
  };
  ASSERT_TRUE(usable());
  for (const auto &[engines, arrays] : {std::pair{8u, 1u}, std::pair{1u, 8u}}) {
    device.num_shader_engines = engines;
    device.num_shader_arrays_per_engine = arrays;
    EXPECT_FALSE(usable()) << engines << " engines, " << arrays << " arrays";
  }
  device.num_shader_engines = 4;
  device.num_shader_arrays_per_engine = 1;
  device.num_cu_per_sh = 31;
  ASSERT_TRUE(usable());
  device.num_cu_per_sh = 32;
  EXPECT_FALSE(usable());
}

TEST_F(GpuDeviceGfx950, AddressTranslationHubAcknowledgesMappingsWithWriteOneToClear) {
  write_register_at(atc(0x42), 0x8000002a);
  write_register_at(atc(0x44), 0x80000040);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0x28u);
  EXPECT_EQ(read_register_at(atc(0x42)), 0x8000002au);
  write_register_at(atc(0x3e), 8);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0x20u);
  write_register_at(atc(0x44), 0);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0x20u);
  write_register_at(atc(0x3e), 0x20);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0u);
}

TEST_F(GpuDeviceGfx950, DefersVmidPublicationAndIgnoresStaleCompletions) {
  const auto baseline = soc_.gpu_vm().active_address_spaces();
  auto raw = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0x8000002a});
  std::function<void()> map;
  ASSERT_EQ(
      device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, atc(0x42), true, map), 4);
  ASSERT_TRUE(map);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0u);
  map_process(3, 43, kDefaultProcessPageTable | 1);
  map();
  EXPECT_EQ(read_register_at(atc(0x3e)), 0u);
  EXPECT_EQ(read_register_at(atc(0x42)), 0x8000002bu);
  auto flush = defer_register_write(0x894, 0x7c0008);
  ASSERT_TRUE(flush);
  EXPECT_EQ(read_register_at(gc(0x8a6)), 0u);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline);
  flush();
  EXPECT_EQ(read_register_at(gc(0x8a6)), 8u);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline + 1);
  auto late = defer_register_write(0x894, 0x7c0008);
  ASSERT_TRUE(late);
  EXPECT_EQ(read_register_at(gc(0x8a6)), 0u);
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  late();
  EXPECT_EQ(read_register_at(gc(0x8a6)), 0u);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline);
}

TEST_F(GpuDeviceGfx950, KernelFlushPublishesOnlyMatchingRootsAndReleasesThemOnUnmapAndReset) {
  enable_gart();
  program_kiq();
  const auto baseline = soc_.gpu_vm().active_address_spaces();
  map_process(3, 42, kDefaultProcessPageTable | 1);
  map_process(5, 43, (kDefaultProcessPageTable + 4096) | 1);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline);
  store_dword(kRingPhysical, 0xc0009800);
  store_dword(kRingPhysical + 4, 0x40000011 | (42u << 5));
  ring_doorbell(0x60, 2);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline + 1);
  write_register_at(gc(0x894), 0x7c0020);
  EXPECT_EQ(read_register_at(gc(0x8a6)), 0x20u);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline + 2);
  write_register_at(atc(0x42), 0);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline + 1);
  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline);
  EXPECT_EQ(read_register_at(atc(0x44)), 0u);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0u);
}

TEST_F(GpuDeviceGfx950, FlushCapturesTheProgrammedRootAndPasidAtAdmission) {
  enable_gart();
  program_kiq();
  constexpr uint64_t root_a = 0x100030000ull;
  constexpr uint64_t root_b = root_a + 0x10000;
  const auto install = [&](uint64_t root, uint64_t page, uint32_t value) {
    store_qword(root, (root + 0x1000) | 3);
    store_qword(root + 0x1000, (root + 0x2000) | 3);
    store_qword(root + 0x2000, (root + 0x3000) | (uint64_t{1} << 56) | 3);
    store_qword(root + 0x3000 + 0x10 * 8, page | 0x63);
    store_dword(page, value);
  };
  install(root_a, kDefaultComputeRingPhysical, 0xaaaa);
  install(root_b, kSecondComputeRingPhysical, 0xbbbb);
  const auto stage = [&](uint64_t root) {
    write_register_at(gc(0x8d1), static_cast<uint32_t>(root));
    write_register_at(gc(0x8d2), static_cast<uint32_t>(root >> 32));
  };
  stage(root_a | 3);
  write_register_at(atc(0x42), 0x8000002a);
  auto first = defer_register_write(0x894, 8);
  ASSERT_TRUE(first);
  stage(root_b | 3);
  first();
  const auto handle = device_.hqd_address_space_for_test(3);
  ASSERT_TRUE(handle);
  const auto expect_page = [&](uint32_t value) {
    std::array<std::byte, 4> data{};
    ASSERT_EQ(soc_.gpu_vm().read(handle, 0x10000, data),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(std::bit_cast<uint32_t>(data), value);
  };
  expect_page(0xaaaa);
  const auto flush_pasid = [&](uint32_t offset, uint16_t pasid) {
    store_dword(kRingPhysical + 4 * offset, 0xc0009800);
    store_dword(kRingPhysical + 4 * (offset + 1), 0x40000011 | (uint32_t{pasid} << 5));
    ring_doorbell(0x60, offset + 2);
  };
  flush_pasid(0, 43);
  expect_page(0xaaaa);
  flush_pasid(2, 42);
  expect_page(0xbbbb);

  stage(root_a | 3);
  auto older = defer_register_write(0x894, 8);
  ASSERT_TRUE(older);
  stage(0);
  auto invalid = defer_register_write(0x894, 8);
  ASSERT_TRUE(invalid);
  invalid();
  older();
  EXPECT_EQ(read_register_at(gc(0x8a6)) & 8, 0u);
  expect_page(0xbbbb);
}

TEST_F(GpuDeviceGfx950, IndependentEnginesAcknowledgeAnEquivalentLaterFlush) {
  enable_gart();
  map_process(3, 42, kDefaultProcessPageTable | 1);
  constexpr uint32_t mask = 1u | (1u << 3);
  auto earlier = defer_register_write(0x893, mask);
  auto later = defer_register_write(0x894, mask);
  ASSERT_TRUE(earlier);
  ASSERT_TRUE(later);
  later();
  ASSERT_EQ(read_register_at(gc(0x8a6)) & mask, mask);
  const auto gart = soc_.gpu_vm().gart_address_space();
  const auto process = device_.hqd_address_space_for_test(3);
  ASSERT_TRUE(process);
  const auto gart_epoch = soc_.gpu_vm().lookup(gart)->translation_epoch;
  const auto process_epoch = soc_.gpu_vm().lookup(process)->translation_epoch;
  earlier();
  EXPECT_EQ(read_register_at(gc(0x8a5)) & mask, mask);
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, gart_epoch);
  EXPECT_EQ(soc_.gpu_vm().lookup(process)->translation_epoch, process_epoch);

  earlier = defer_register_write(0x893, mask);
  write_register_at(gc(0x90b), static_cast<uint32_t>((kGartStart + 0x2fff) >> 12));
  write_register_at(gc(0x8d1), (kDefaultProcessPageTable + 4096) | 1);
  later = defer_register_write(0x894, mask);
  ASSERT_TRUE(earlier);
  ASSERT_TRUE(later);
  later();
  earlier();
  EXPECT_EQ(read_register_at(gc(0x8a6)) & mask, mask);
  EXPECT_EQ(read_register_at(gc(0x8a5)) & mask, 0u);
}

TEST_F(GpuDeviceGfx950, FlushCompletesPendingGartDisableBeforeAcknowledging) {
  enable_gart();
  const auto gart = soc_.gpu_vm().gart_address_space();
  const auto snapshot = soc_.gpu_vm().snapshot(gart);
  ASSERT_TRUE(snapshot);
  ASSERT_TRUE(snapshot->info().ready);
  auto disable = defer_register_write(0x860, 0);
  auto flush = defer_register_write(0x894, 1);
  ASSERT_TRUE(disable);
  ASSERT_TRUE(flush);
  flush();
  EXPECT_EQ(read_register_at(gc(0x8a6)) & 1, 1u);
  EXPECT_FALSE(soc_.gpu_vm().lookup(gart)->ready);
  EXPECT_TRUE(snapshot->revoked());
  const auto epoch = soc_.gpu_vm().lookup(gart)->translation_epoch;
  disable();
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, epoch);
}

TEST_F(GpuDeviceGfx950, OldGartOperationsCannotRepublishAfterDisable) {
  enable_gart();
  const auto handle = soc_.gpu_vm().gart_address_space();
  auto enable = defer_register_write(0x860, 1);
  auto flush = defer_register_write(0x894, 1);
  ASSERT_TRUE(enable);
  ASSERT_TRUE(flush);
  write_register_at(gc(0x860), 0);
  enable();
  flush();
  const auto info = soc_.gpu_vm().lookup(handle);
  ASSERT_TRUE(info);
  EXPECT_FALSE(info->ready);
  EXPECT_EQ(read_register_at(gc(0x8a6)) & 1, 0u);
}

TEST_F(GpuDeviceGfx950, ComputeQueueBindsAnAqlVmidAndPinsTheRootUntilDequeue) {
  program_compute_queue(true);
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  EXPECT_EQ(command_processor_.registered_queue_count_for_test(), 0u);
  const auto baseline = soc_.gpu_vm().active_address_spaces();
  // The stock guest starts ROCr's internal copy queue before the first
  // PASID invalidation, then adds the application queue after it.
  program_process(/*flush=*/false);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline);
  program_compute_queue(true);
  ASSERT_EQ(command_processor_.registered_queue_count_for_test(), 1u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);
  EXPECT_EQ(command_processor_.queue_process_identity_kind_for_test(0xfffe0000, 3),
            rocjitsu::amdgpu::ProcessIdentityKind::Vmid);
  write_register_at(atc(0x42), 0x80000033);
  EXPECT_EQ(read_register_at(atc(0x3e)), 0u);
  EXPECT_EQ(read_register_at(atc(0x42)), 0x8000002au);
  write_register_at(gc(0x125d), 1);
  EXPECT_EQ(command_processor_.registered_queue_count_for_test(), 0u);
  write_register_at(atc(0x42), 0);
  EXPECT_EQ(read_register_at(atc(0x3e)), 8u);
  EXPECT_EQ(soc_.gpu_vm().active_address_spaces(), baseline);
}

TEST_F(GpuDeviceGfx950, ComputeQueueExecutesUserPm4ThroughItsOwnPageTable) {
  check_translated_pm4_fence();
}

class GpuDeviceGfx942 : public GpuDeviceGfx950 {
protected:
  GpuDeviceGfx942() : GpuDeviceGfx950(mi300x_spec(), rocjitsu::IsaFamily::Cdna3) {}

  static rocjitsu::GpuPciDeviceSpec mi300x_spec() {
    rocjitsu::config::LoadedConfig loaded;
    if (!rocjitsu::test::load_valid_config(rocjitsu::test::config_path("gfx942_cdna3.json"),
                                           loaded)) {
      ADD_FAILURE() << "could not load bundled MI300X profile";
      return {};
    }
    auto config = rocjitsu::gpu_pci_spec_from_config(loaded.device, loaded.pci);
    config.vram_bytes = kVramBytes;
    config.vram_aperture_bytes = kVramBytes;
    return config;
  }
};

TEST_F(GpuDeviceGfx942, ComputeQueueExecutesUserPm4ThroughItsOwnPageTable) {
  check_translated_pm4_fence();
}

TEST_F(GpuDeviceGfx950, RestoresAqlFromThePolledReservationWithoutAnotherDoorbell) {
  command_processor_.startup();
  program_process();
  program_compute_queue(true);
  write_register_at(gc(0x125d), 1);
  ASSERT_EQ(read_register_at(gc(0x1247)), 0u);
  store_qword(kReadPointerPhysical + 0xff0, 1);
  store_qword(kReadPointerPhysical + 0xff8, 2);
  store_dword(kRingPhysical + 64, HSA_PACKET_TYPE_BARRIER_AND);
  write_register_at(gc(0x1084), 1);
  program_compute_queue(true);
  transport_.fail_next_read(kReadPointerPhysical + 0xff8, simdojo::DmaAccessOutcome::Unavailable);
  command_processor_.doorbell_event()->execute(0, nullptr);
  command_processor_.doorbell_event()->execute(1, nullptr);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 2u);
  command_processor_.shutdown();
}

TEST_F(GpuDeviceGfx950, DrainAndSaveStopAtAnUnpublishedRestoredAqlSlot) {
  command_processor_.startup();
  program_process();
  for (const uint32_t request : {1u, 3u}) {
    SCOPED_TRACE(request);
    for (const auto &[published, ring_later_slot] :
         {std::pair{0u, false}, {1u, false}, {0u, true}}) {
      SCOPED_TRACE(published);
      SCOPED_TRACE(ring_later_slot);
      const uint32_t reserved = published + (ring_later_slot ? 2 : 1);
      store_qword(kReadPointerPhysical + 0xff0, 0);
      store_qword(kReadPointerPhysical + 0xff8, reserved);
      store_dword(kRingPhysical, HSA_PACKET_TYPE_BARRIER_AND);
      const uint64_t reserved_slot = kRingPhysical + published * sizeof(hsa_barrier_and_packet_t);
      store_dword(reserved_slot, HSA_PACKET_TYPE_INVALID);
      write_register_at(gc(0x1084), 1);
      program_compute_queue(true);
      ASSERT_EQ(read_register_at(gc(0x1247)), 1u);

      if (ring_later_slot) {
        // Another producer can publish and ring behind the paused producer.
        store_dword(reserved_slot + sizeof(hsa_barrier_and_packet_t), HSA_PACKET_TYPE_BARRIER_AND);
        ring_doorbell(kDefaultComputeDoorbell, published + 1);
      }

      // Dequeue before the CP samples WPTR. The published prefix must still retire.
      write_register_at(gc(0x125d), request);
      ASSERT_EQ(read_register_at(gc(0x1247)), 1u);
      for (unsigned step = 0; step < 4; ++step) {
        command_processor_.doorbell_event()->execute(step, nullptr);
        device_.drain_doorbell_inbox_for_test();
      }
      ASSERT_EQ(read_register_at(gc(0x1247)), 0u);
      ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), published);

      // The paused producer publishes during eviction. Restore picks up this slot.
      store_dword(reserved_slot, HSA_PACKET_TYPE_BARRIER_AND);
      write_register_at(gc(0x1084), 1);
      program_compute_queue(true);
      command_processor_.doorbell_event()->execute(4, nullptr);
      command_processor_.doorbell_event()->execute(5, nullptr);
      EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), reserved);
      write_register_at(gc(0x125d), request);
      ASSERT_EQ(read_register_at(gc(0x1247)), 0u);
    }
  }
  command_processor_.shutdown();
}

TEST_F(GpuDeviceGfx950, DrainHonorsAnAqlDoorbellInsideThePolledReservations) {
  command_processor_.startup();
  program_process();
  store_qword(kReadPointerPhysical + 0xff8, 2);
  store_dword(kRingPhysical, HSA_PACKET_TYPE_INVALID);
  store_dword(kRingPhysical + sizeof(hsa_barrier_and_packet_t), HSA_PACKET_TYPE_BARRIER_AND);
  write_register_at(gc(0x1084), 1);
  program_compute_queue(true);
  command_processor_.doorbell_event()->execute(0, nullptr);
  ring_doorbell(kDefaultComputeDoorbell, 0);
  write_register_at(gc(0x125d), 1);
  command_processor_.doorbell_event()->execute(1, nullptr);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 0u);

  // Completing the notified slot also uncovers the published suffix of the restore poll.
  store_dword(kRingPhysical, HSA_PACKET_TYPE_BARRIER_AND);
  for (unsigned step = 2; step < 6; ++step) {
    command_processor_.doorbell_event()->execute(step, nullptr);
    device_.drain_doorbell_inbox_for_test();
  }
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 2u);
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  command_processor_.shutdown();
}

TEST_F(GpuDeviceGfx950, DrainAndSaveRetainEachExplicitAqlDoorbell) {
  command_processor_.startup();
  program_process();
  // Start at the last slot and retire a published prefix. Both notifications
  // arrive before the first CP pass, when it has not sampled the restored RPTR.
  constexpr uint64_t start = 63;
  constexpr uint64_t hole = start + 1;
  for (const uint32_t request : {1u, 3u}) {
    SCOPED_TRACE(request);
    for (const bool higher_first : {false, true}) {
      SCOPED_TRACE(higher_first);
      store_qword(kReadPointerPhysical + 0xff0, start);
      store_qword(kReadPointerPhysical + 0xff8, hole + 2);
      store_dword(kRingPhysical + start * sizeof(hsa_barrier_and_packet_t),
                  HSA_PACKET_TYPE_BARRIER_AND);
      store_dword(kRingPhysical, HSA_PACKET_TYPE_INVALID);
      store_dword(kRingPhysical + sizeof(hsa_barrier_and_packet_t), HSA_PACKET_TYPE_BARRIER_AND);
      write_register_at(gc(0x1084), 1);
      program_compute_queue(true);
      ring_doorbell(kDefaultComputeDoorbell, higher_first ? hole + 1 : hole);
      ring_doorbell(kDefaultComputeDoorbell, higher_first ? hole : hole + 1);
      write_register_at(gc(0x125d), request);
      for (unsigned step = 0; step < 4; ++step) {
        command_processor_.doorbell_event()->execute(step, nullptr);
        device_.drain_doorbell_inbox_for_test();
      }
      EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
      EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), hole);

      // Publishing the directly notified slot must let the pending close retire
      // both packets without either producer ringing again.
      store_dword(kRingPhysical, HSA_PACKET_TYPE_BARRIER_AND);
      for (unsigned step = 4; step < 8; ++step) {
        command_processor_.doorbell_event()->execute(step, nullptr);
        device_.drain_doorbell_inbox_for_test();
      }
      EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), hole + 2);
      EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
    }
  }
  command_processor_.shutdown();
}

TEST_F(GpuDeviceGfx950, DrainAndSaveDeferAnAqlBarrierWaitingOnAnEvictedQueue) {
  command_processor_.startup();
  program_process(false);
  store_vram_qword(kDefaultProcessPtb + 0x13 * 8, kApiStatusPhysical | 0x63);
  constexpr uint64_t signal = 0x14000, signal_vram = 0x60000;
  store_vram_qword(kDefaultProcessPtb + (signal >> 12) * 8, signal_vram | 0x61);
  write_register_at(gc(0x894), 0x7c0008);

  for (const uint32_t request : {1u, 3u}) {
    SCOPED_TRACE(request);
    for (const auto page : {kReadPointerPhysical, kApiStatusPhysical}) {
      store_qword(page + 0xff0, 0);
      store_qword(page + 0xff8, 0);
    }
    program_compute_queue(true);
    program_compute_queue(true, true);
    write_register_at(gc(0x22), 4);
    write_register_at(gc(0x125d), request);
    ASSERT_EQ(read_register_at(gc(0x1247)), 0u);

    // New work on the evicted queue will satisfy the live queue's barrier.
    store_vram_qword(signal_vram + 8, 1);
    store_dword(kRingPhysical, HSA_PACKET_TYPE_BARRIER_AND);
    store_qword(kRingPhysical + offsetof(hsa_barrier_and_packet_t, completion_signal), signal);
    store_qword(kReadPointerPhysical + 0xff8, 1);
    store_dword(kRingFencePhysical, HSA_PACKET_TYPE_BARRIER_AND);
    store_qword(kRingFencePhysical + offsetof(hsa_barrier_and_packet_t, dep_signal), signal);
    store_qword(kApiStatusPhysical + 0xff8, 1);
    ring_doorbell(kSecondComputeDoorbell, 0);
    command_processor_.doorbell_event()->execute(0, nullptr);

    write_register_at(gc(0x22), 0x104);
    write_register_at(gc(0x125d), request);
    command_processor_.doorbell_event()->execute(1, nullptr);
    device_.drain_doorbell_inbox_for_test();
    ASSERT_EQ(read_register_at(gc(0x1247)), 0u);
    ASSERT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), 0u);
    ASSERT_EQ(vram_dword_at(signal_vram + 8), 1u);

    // Restore both rings without a new doorbell. Only queue A can release B.
    write_register_at(gc(0x1084), 3);
    program_compute_queue(true, true);
    command_processor_.doorbell_event()->execute(2, nullptr);
    EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), 0u);
    program_compute_queue(true);
    command_processor_.doorbell_event()->execute(3, nullptr);
    command_processor_.doorbell_event()->execute(4, nullptr);
    EXPECT_EQ(vram_dword_at(signal_vram + 8), 0u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 1u);
    EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), 1u);
    write_register_at(gc(0x125d), request);
    write_register_at(gc(0x22), 0x104);
    write_register_at(gc(0x125d), request);
  }
  command_processor_.shutdown();
}

class GpuDeviceGfx950Pm4 : public GpuDeviceGfx950,
                           public ::testing::WithParamInterface<std::tuple<uint32_t, bool>> {
protected:
  void SetUp() override {
    GpuDeviceGfx950::SetUp();
    rocjitsu::amdgpu::ComputeUnitCore::Config config{};
    config.arch = rocjitsu::IsaFamily::Cdna4;
    config.num_wf_slots = 1;
    config.sgprs_per_wf = 128;
    config.vgprs_per_wf = 32;
    cu_ = rocjitsu::amdgpu::ComputeUnitCore::create("cu", config, &memory_, &l2_);
    ASSERT_TRUE(cu_);
    command_processor_.add_compute_unit(cu_.get());
  }
  void TearDown() override {
    GpuDeviceGfx950::TearDown();
    EXPECT_TRUE(device_.shutdown_frontend());
  }

  rocjitsu::amdgpu::L2Cache l2_{"l2"};
  std::unique_ptr<rocjitsu::amdgpu::ComputeUnitCore> cu_;
};

TEST_P(GpuDeviceGfx950Pm4, ResumesAPreemptableRingWaitWithItsShaderRegisters) {
  program_process(false);
  store_vram_qword(kDefaultProcessPtb + 0x13 * 8, kApiStatusPhysical | 0x63);
  write_register_at(gc(0x894), 0x7c0008);

  // B publishes a marker, programs workgroup dimensions, then waits on A.
  // The empty dispatch validates all three restored dimensions before the fence.
  constexpr uint32_t waiting[] = {
      0xc0033700, 0x100500, 0x13080, 0, 1,        // WRITE_DATA marker
      0xc0037600, 0x207,    8,       4, 2,        // SET_SH_REG NUM_THREAD_X/Y/Z
      0xc0053c00, 0xd3,     0x13084, 0, 1, 1, 32, // WAIT_MEM_PREEMPTABLE
      0xc0031500, 0,        1,       1, 1,        // DISPATCH_DIRECT
      0xc0033700, 0x100500, 0x13088, 0, 1,        // WRITE_DATA completion
  };
  constexpr uint32_t release[] = {0xc0033700, 0x100500, 0x13084, 0, 1};
  constexpr uint32_t ring_dwords = 1024, start = ring_dwords - 4;
  constexpr uint32_t producer = start + std::size(waiting);
  for (size_t i = 0; i < std::size(waiting); ++i) {
    store_dword(kRingFencePhysical + ((start + i) % ring_dwords) * 4, waiting[i]);
  }
  for (size_t i = 0; i < std::size(release); ++i) {
    store_dword(kRingPhysical + i * 4, release[i]);
  }

  const auto [request, poll_on_restore] = GetParam();
  store_dword(kApiStatusPhysical + 0xff0, start);
  store_qword(kApiStatusPhysical + 0xff8, producer);
  write_register_at(gc(0x1084), 2);
  write_register_at(gc(0x22), 0x104);
  write_register_at(gc(0x1245), 0x18000); // CP_MQD_BASE_ADDR_LO
  program_compute_queue(false);
  program_compute_queue(false, true);
  ring_doorbell(kSecondComputeDoorbell, producer);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical + 0x80), 1u);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), (start + 10) % ring_dwords);
  write_register_at(gc(0x22), 4);
  write_register_at(gc(0x125d), request);
  ASSERT_EQ(read_register_at(gc(0x1247)), 0u);
  store_qword(kReadPointerPhysical + 0xff8, std::size(release));
  write_register_at(gc(0x22), 0x104);
  write_register_at(gc(0x125d), request);
  ASSERT_TRUE(drain_until([&] { return read_register_at(gc(0x1247)) == 0; }));
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), (start + 10) % ring_dwords);

  // Restore B first. KFD polls WPTR; a direct producer can also ring again
  // with an absolute cursor before CP has read the wrapped RPTR.
  store_dword(kApiStatusPhysical + 0x80, 7);
  write_register_at(gc(0x1084), poll_on_restore ? 3 : 1);
  program_compute_queue(false, true);
  if (!poll_on_restore) {
    ring_doorbell(kSecondComputeDoorbell, producer);
  }
  command_processor_.doorbell_event()->execute(0, nullptr);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), (start + 10) % ring_dwords);
  program_compute_queue(false);
  for (unsigned turn = 1; turn <= 4; ++turn) {
    command_processor_.doorbell_event()->execute(turn, nullptr);
  }
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(release));
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0x84), 1u);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0x80), 7u);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0x88), 1u);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), producer % ring_dwords);
  write_register_at(gc(0x125d), request);
  write_register_at(gc(0x22), 0x104);
  write_register_at(gc(0x125d), request);
}

INSTANTIATE_TEST_SUITE_P(DrainAndSave, GpuDeviceGfx950Pm4,
                         ::testing::Combine(::testing::Values(1u, 3u), ::testing::Bool()));

TEST_F(GpuDeviceGfx950, PollsAPreemptableRingWaitUntilMemoryChanges) {
  program_process();
  constexpr uint32_t wait[] = {0xc0053c00, 0xd3, 0x12000, 0, 1, 1, 32};
  for (size_t i = 0; i < std::size(wait); ++i) {
    store_dword(kRingPhysical + i * 4, wait[i]);
  }
  program_compute_queue(false);
  ring_doorbell(kDefaultComputeDoorbell, std::size(wait));
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 0u);
  store_dword(kRingFencePhysical, 1);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(wait));
}

TEST_F(GpuDeviceGfx950, ChainedPm4WaitKeepsTheHqdActiveUntilTheIbFinishes) {
  program_process();
  constexpr uint32_t ib[] = {
      0xc0053c00, 0xd3,     0x12080, 0, 1, 1, 32, // WAIT_MEM_PREEMPTABLE
      0xc0033700, 0x100500, 0x12084, 0, 1,        // WRITE_DATA completion
  };
  constexpr uint32_t chain[] = {0xc0023f00, 0x12000, 0, (1u << 20) | std::size(ib)};
  for (size_t i = 0; i < std::size(ib); ++i) {
    store_dword(kRingFencePhysical + i * 4, ib[i]);
  }
  for (size_t i = 0; i < std::size(chain); ++i) {
    store_dword(kRingPhysical + i * 4, chain[i]);
  }
  program_compute_queue(false);
  ring_doorbell(kDefaultComputeDoorbell, std::size(chain));
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(chain));
  write_register_at(gc(0x125d), 3);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 0x84), 0u);
  store_dword(kRingFencePhysical + 0x80, 1);
  ASSERT_TRUE(drain_until([&] { return read_register_at(gc(0x1247)) == 0; }));
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 0x84), 1u);
}

TEST_F(GpuDeviceGfx950, RestoresPm4FromThePolledDwordCursorAcrossRingWrap) {
  program_process();
  constexpr uint32_t ring_dwords = 1024;
  constexpr uint32_t start = ring_dwords - 5;
  store_dword(kReadPointerPhysical + 0xff0, start);
  program_compute_queue(false);
  const uint32_t first[] = {0xc0033700, 0x100500, 0x12000, 0, 1};
  for (size_t index = 0; index < std::size(first); ++index) {
    store_dword(kRingPhysical + ((start + index) % ring_dwords) * 4, first[index]);
  }
  constexpr uint32_t consumer = start + std::size(first);
  ring_doorbell(kDefaultComputeDoorbell, consumer);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), consumer % ring_dwords);
  write_register_at(gc(0x125d), 1);
  ASSERT_EQ(read_register_at(gc(0x1247)), 0u);

  const uint32_t pending[] = {0xc0033700, 0x100500, 0x12000, 0, 0xabcdef01};
  for (size_t index = 0; index < std::size(pending); ++index) {
    store_dword(kRingPhysical + ((consumer + index) % ring_dwords) * 4, pending[index]);
  }
  constexpr uint32_t producer = consumer + std::size(pending);
  store_qword(kReadPointerPhysical + 0xff8, producer);
  write_register_at(gc(0x1084), 1);
  program_compute_queue(false);
  transport_.fail_next_read(kReadPointerPhysical + 0xff8, simdojo::DmaAccessOutcome::Unavailable);
  command_processor_.doorbell_event()->execute(0, nullptr);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 1u);
  command_processor_.doorbell_event()->execute(1, nullptr);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0xabcdef01u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), producer % ring_dwords);
}

TEST_F(GpuDeviceGfx950, IgnoresAbsoluteDoorbellsAlreadyCoveredByTheRestorePoll) {
  program_process();
  const auto write_packet = [&](uint32_t start, uint32_t value) {
    const uint32_t packet[] = {0xc0033700, 0x100500, 0x12000, 0, value};
    for (size_t i = 0; i < std::size(packet); ++i) {
      store_dword(kRingPhysical + 4 * ((start + i) % 1024), packet[i]);
    }
  };
  for (const uint64_t start : {0u, 1024u}) {
    SCOPED_TRACE(start);
    store_qword(kReadPointerPhysical + 0xff0, 0);
    store_qword(kReadPointerPhysical + 0xff8, start + 10);
    write_packet(start, 1);
    write_packet(start + 5, 2);
    write_register_at(gc(0x1084), 1);
    program_compute_queue(false);
    for (uint64_t cursor : {start + 5, start + 10}) {
      auto raw = std::bit_cast<std::array<std::byte, 8>>(cursor);
      ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, raw,
                                   kDefaultComputeDoorbell, true),
                8);
    }
    command_processor_.doorbell_event()->execute(0, nullptr);
    ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
    write_packet(start + 10, 3);
    device_.drain_doorbell_inbox_for_test();
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 10u);
    store_qword(kReadPointerPhysical + 0xff8, start + 15);
    ring_doorbell(kDefaultComputeDoorbell, start + 15);
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 3u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 15u);
    write_register_at(gc(0x125d), 1);
    ASSERT_EQ(read_register_at(gc(0x1247)), 0u);
  }
}

TEST_F(GpuDeviceGfx950, Pm4WaitRewalksTheFlushedProcessRootWithoutReplayingWrites) {
  program_process();
  program_compute_queue(false);
  const uint32_t packets[] = {0xc0033700, 0x100500, 0x12000, 0, 1, 0xc0053c00,
                              0x13,       0x12004,  0,       1, 1, 32,
                              0xc0033700, 0x100500, 0x12008, 0, 3};
  for (size_t i = 0; i < std::size(packets); ++i) {
    store_dword(kRingPhysical + i * 4, packets[i]);
  }
  ring_doorbell(kDefaultComputeDoorbell, std::size(packets));
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 5u);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 1u);
  store_dword(kRingFencePhysical, 2);
  write_register_at(gc(0x894), 8);
  ASSERT_EQ(read_register_at(gc(0x8a6)), 8u);
  store_dword(kRingFencePhysical + 4, 1);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 8), 3u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(packets));
}

TEST_F(GpuDeviceGfx950, KeepsADoorbellThatRacesTheRestoredProducerPoll) {
  program_process();
  constexpr uint64_t consumer = (uint64_t{1} << 32) + 2 * 1024;
  store_qword(kReadPointerPhysical + 0xff8, consumer);
  const uint32_t packet[] = {0xc0033700, 0x100500, 0x12000, 0, 0xabcd};
  for (size_t index = 0; index < std::size(packet); ++index) {
    store_dword(kRingPhysical + index * 4, packet[index]);
  }
  write_register_at(gc(0x1084), 1);
  program_compute_queue(false);
  ring_doorbell(kDefaultComputeDoorbell, consumer + std::size(packet));
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0xabcdu);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(packet));
}

TEST_F(GpuDeviceGfx950, DrainAndSaveDeliverAdmittedDoorbellsBeforeClosingUserQueues) {
  program_process(false);
  store_vram_qword(kDefaultProcessPtb + 0x13 * 8, kApiStatusPhysical | 0x63);
  write_register_at(gc(0x894), 0x7c0008);

  // A waits on a word past the end of B's packet. B writes it when PCI
  // delivers the doorbell captured before its dequeue request.
  const uint32_t wait[] = {0xc0053c00, 0x13, 0x12080, 0, 1, 1, 32};
  const uint32_t signal[] = {0xc0033700, 0x100500, 0x12080, 0, 1};
  for (size_t i = 0; i < std::size(wait); ++i) {
    store_dword(kRingPhysical + i * 4, wait[i]);
  }
  for (size_t i = 0; i < std::size(signal); ++i) {
    store_dword(kRingFencePhysical + i * 4, signal[i]);
  }
  for (const uint32_t request : {1u, 3u}) {
    SCOPED_TRACE(request);
    store_dword(kReadPointerPhysical + 0xff0, 0);
    store_dword(kApiStatusPhysical + 0xff0, 0);
    store_dword(kRingFencePhysical + 0x80, 0);
    program_compute_queue(false);
    program_compute_queue(false, true);
    ring_doorbell(kDefaultComputeDoorbell, std::size(wait));
    ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 0u);
    auto producer = std::bit_cast<std::array<std::byte, 8>>(uint64_t{std::size(signal)});
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, producer,
                                 kSecondComputeDoorbell, true),
              8);
    write_register_at(gc(0x125d), request);
    ASSERT_EQ(read_register_at(gc(0x1247)), 1u);
    write_register_at(gc(0x22), 4);
    write_register_at(gc(0x125d), request);
    ASSERT_EQ(read_register_at(gc(0x1247)), 1u);

    ASSERT_TRUE(drain_until([&] { return read_register_at(gc(0x1247)) == 0; }));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 0x80), 1u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(wait));
    write_register_at(gc(0x22), 0x104);
    EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
    EXPECT_EQ(transport_.dword_at(kApiStatusPhysical + 0xff0), std::size(signal));
  }
}

TEST_F(GpuDeviceGfx950, DrainAndSaveKeepActiveUntilTheCommittedCursorIsVisible) {
  program_process();
  for (const uint32_t request : {1u, 3u}) {
    store_dword(kReadPointerPhysical + 0xff0, 0);
    program_compute_queue(false);
    const uint32_t packet[] = {0xc0033700, 0x100500, 0x12000, 0, request};
    for (size_t index = 0; index < std::size(packet); ++index) {
      store_dword(kRingPhysical + index * 4, packet[index]);
    }
    transport_.fail_next_write(kReadPointerPhysical + 0xff0,
                               simdojo::DmaAccessOutcome::Unavailable);
    ring_doorbell(kDefaultComputeDoorbell, std::size(packet));
    ASSERT_EQ(transport_.dword_at(kRingFencePhysical), request);
    ASSERT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), 0u);
    transport_.fail_next_write(kReadPointerPhysical + 0xff0,
                               simdojo::DmaAccessOutcome::Unavailable);
    write_register_at(gc(0x125d), request);
    EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
    ASSERT_TRUE(drain_until([&] { return read_register_at(gc(0x1247)) == 0; }));
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical + 0xff0), std::size(packet));
  }
}

TEST_F(GpuDeviceGfx950, RoutesComputeEventsAndFaultsThroughTheXccVmidLookupTable) {
  program_process();
  program_ih();
  program_compute_queue(false);
  const uint32_t packets[] = {0xc0064900, 0,          1u << 24, 0,       0, 0, 0,
                              0x654,      0xc0033700, 0x100500, 0x13000, 0, 1};
  for (size_t i = 0; i < std::size(packets); ++i) {
    store_dword(kRingPhysical + i * 4, packets[i]);
  }
  ring_doorbell(kDefaultComputeDoorbell, std::size(packets));
  device_.drain_doorbell_inbox_for_test();
  ASSERT_EQ(transport_.dword_at(kInterruptWritePointer), 64u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing), 0x0300b514u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 12), 0x1002au);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 16), 0x654u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 32), 0x0300001bu);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 44), 0x1002au);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 48), 0x13u);
  write_register_at(ih(3), 0);
  device_.deliver_cp_interrupt_for_test(3, 0x655);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 64u);
}

TEST_F(GpuDeviceGfx950, KernelQueueRetiresSetResourcesAndUconfigOnTheSelectedPipe) {
  enable_gart();
  constexpr uint64_t scratch = 0xc040 * 4;
  constexpr uint32_t selector = (2u << 2) | 1u;
  program_kiq(selector);
  write_register_at(gc(0x22), 4);
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  write_register_at(scratch, 0xcafedead);
  store_dword(kRingPhysical, 0xc006a000);
  for (uint32_t index = 1; index < 8; ++index) {
    store_dword(kRingPhysical + 4 * index, 0);
  }
  store_dword(kRingPhysical + 16, 0x12345678); // cleaner shader address [39:8]
  store_dword(kRingPhysical + 20, 0xab);       // cleaner shader address [47:40]
  store_dword(kRingPhysical + 32, 0xc0017900);
  store_dword(kRingPhysical + 36, 0x40);
  store_dword(kRingPhysical + 40, 0xdeadbeef);
  ring_doorbell(0x60, 8);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 8u);
  EXPECT_EQ(read_register_at(scratch), 0xcafedeadu);
  ring_doorbell(0x60, 11);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 11u);
  EXPECT_EQ(read_register_at(gc(0x124f)), 0u);
  EXPECT_EQ(read_register_at(scratch), 0xdeadbeefu);
  write_register_at(gc(0x22), selector);
  EXPECT_EQ(read_register_at(gc(0x124f)), 11u);
  EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
  write_register_at(gc(0x125d), 1);
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);
}

TEST_F(GpuDeviceGfx950, KernelQueueWaitsForBothHubsAndWritesTheFence) {
  enable_gart();
  program_kiq();
  const uint32_t packets[] = {
      0xc0033700,
      1u << 16,
      0x2894,
      0,
      0x7c0001, // WRITE_DATA GCVM
      0xc0053c00,
      3,
      0x28a6,
      0,
      1,
      1,
      32, // WAIT_REG_MEM
      0xc0033700,
      1u << 16,
      0x18bd4,
      0,
      0x7c0001, // MMVM
      0xc0053c00,
      3,
      0x18be6,
      0,
      1,
      1,
      32,
      0xc0009800,
      0x40000071, // INVALIDATE_TLBS, PASID 3
      0xc0033700,
      0x100500,
      static_cast<uint32_t>(kRingFenceGpu),
      static_cast<uint32_t>(kRingFenceGpu >> 32),
      42,
  };
  for (size_t index = 0; index < std::size(packets); ++index) {
    store_dword(kRingPhysical + 4 * index, packets[index]);
  }
  ring_doorbell(0x60, std::size(packets));
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), std::size(packets));
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 42u);
  EXPECT_EQ(read_register_at(gc(0x8a6)), 1u);
  EXPECT_EQ(read_register_at(0x18be6 * 4), 1u);
}

TEST_F(GpuDeviceGfx950, KernelWriteDataCannotProgramAnotherQueue) {
  enable_gart();
  program_kiq();
  const uint32_t packets[] = {0xc0033700, 1u << 16, 0x3247, 0, 0};
  for (size_t index = 0; index < std::size(packets); ++index) {
    store_dword(kRingPhysical + 4 * index, packets[index]);
  }
  ring_doorbell(0x60, std::size(packets));
  EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
}

TEST_F(GpuDeviceGfx950, DequeueDrainsBeforeClearingActiveAndDiscardsAnOldDoorbell) {
  enable_gart();
  program_kiq();
  store_dword(kRingPhysical, 0xc0017900);
  store_dword(kRingPhysical + 4, 0x40);
  store_dword(kRingPhysical + 8, 91);
  auto raw = std::bit_cast<std::array<std::byte, 8>>(uint64_t{3});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, raw, 0x60, true), 8);
  auto retire = defer_register_write(0x125d, 1);
  ASSERT_TRUE(retire);
  EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
  retire();
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  program_kiq();
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
  ring_doorbell(0x60, 3);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 3u);
  EXPECT_EQ(read_register_at(gc(0x124f)), 3u);

  write_register_at(gc(0x125d), 1);
  write_register_at(gc(0x124f), 0);
  store_dword(kRingPhysical + 8, 92);
  program_kiq();
  ring_doorbell(0x60, 3);
  EXPECT_EQ(read_register_at(0xc040 * 4), 92u);
  EXPECT_EQ(read_register_at(gc(0x124f)), 3u);

  // Restore near ring end. The old first packet must remain unpublished
  // until a new doorbell crosses the wrap.
  write_register_at(gc(0x125d), 1);
  write_register_at(gc(0x124f), 1021);
  store_dword(kRingPhysical + 1021 * 4, 0xc0017900);
  store_dword(kRingPhysical + 1022 * 4, 0x40);
  store_dword(kRingPhysical + 1023 * 4, 93);
  program_kiq();
  write_register_at(gc(0x125d), 1);
  EXPECT_EQ(read_register_at(gc(0x124f)), 1021u);
  EXPECT_EQ(read_register_at(0xc040 * 4), 92u);
  write_register_at(gc(0x1247), 1);
  ring_doorbell(0x60, 1024);
  EXPECT_EQ(read_register_at(0xc040 * 4), 93u);
  EXPECT_EQ(read_register_at(gc(0x124f)), 0u);
  store_dword(kRingPhysical + 8, 94);
  ring_doorbell(0x60, 3);
  EXPECT_EQ(read_register_at(0xc040 * 4), 94u);
  EXPECT_EQ(read_register_at(gc(0x124f)), 3u);
}

TEST_F(GpuDeviceGfx950, ExplicitDisableReleasesKernelQueueAfterTerminalWritebackFailure) {
  enable_gart();
  program_kiq();
  store_dword(kRingPhysical, 0xc0017900);
  store_dword(kRingPhysical + 4, 0x40);
  store_dword(kRingPhysical + 8, 91);
  transport_.fail_next_write(kReadPointerPhysical, simdojo::DmaAccessOutcome::Faulted);
  ring_doorbell(0x60, 3);
  EXPECT_EQ(read_register_at(0xc040 * 4), 91u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);

  write_register_at(gc(0x125d), 1);
  EXPECT_EQ(read_register_at(gc(0x1247)), 1u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 1u);
  write_register_at(gc(0x1247), 0);
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);

  write_register_at(gc(0x124f), 0);
  store_dword(kRingPhysical + 8, 92);
  program_kiq();
  ring_doorbell(0x60, 3);
  EXPECT_EQ(read_register_at(0xc040 * 4), 92u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 3u);
}

TEST_F(GpuDeviceGfx950, RejectsAqlAndUnprivilegedKernelQueues) {
  enable_gart();
  program_kiq();
  write_register_at(gc(0x125d), 1);
  for (const uint32_t control : {9u, 0x40000009u, 0x80000009u}) {
    write_register_at(gc(0x1256), control);
    write_register_at(gc(0x1247), 1);
    EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  }
  write_register_at(gc(0x1256), 0xc0000009);
  write_register_at(gc(0x127a), 1);
  write_register_at(gc(0x1247), 1);
  EXPECT_EQ(read_register_at(gc(0x1247)), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);
}

TEST_F(GpuDeviceGfx950, ResetDiscardsPendingKernelQueueActivation) {
  enable_gart();
  program_kiq();
  write_register_at(gc(0x125d), 1);
  auto activate = defer_register_write(0x1247, 1);
  ASSERT_TRUE(activate);
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  activate();
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);
}

TEST_F(GpuDeviceGfx942, PublishesMi300xPackageAndAsicRevision) {
  const auto spec = mi300x_spec();
  ASSERT_EQ(spec.id.device, 0x74a1u);
  ASSERT_EQ(spec.asic_revision, 1u);
  const rocjitsu::IpBlockIndex blocks(spec.discovery);
  using Id = rocjitsu::IpHardwareId;
  const auto expect_version = [&](Id id, uint8_t major, uint8_t minor, uint8_t revision) {
    const auto *block = blocks.find(id, 0);
    ASSERT_NE(block, nullptr);
    EXPECT_TRUE(block->is(id, major, minor, revision));
  };
  expect_version(Id::Gc, 9, 4, 3);
  expect_version(Id::Sdma0, 4, 4, 2);
  expect_version(Id::OssSys, 4, 4, 2);
  expect_version(Id::SmuIo, 13, 0, 3);

  const auto check_straps = [&] {
    EXPECT_EQ(vram_dword_at(0) & 0xffffffu, 0x02aa55u);
    const uint32_t rom = vram_dword_at(0x48) & 0xffffu;
    EXPECT_EQ(vram_dword_at(rom + 4), 0x4d4f5441u);
    for (const auto &[dword, expected] :
         {std::pair{0xd36u, 1u << 24}, std::pair{0x16823u, 1u << 2}}) {
      std::array<std::byte, 4> bytes{};
      ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, bytes, dword * 4, false),
                4);
      EXPECT_EQ(std::bit_cast<uint32_t>(bytes), expected);
    }
  };
  check_straps();
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  check_straps();
}

TEST_F(GpuDeviceGfx950, PartitionAndFramebufferRegistersFollowDiscoverySegments) {
  rocjitsu::GpuPciDeviceSpec relocated = spec();
  relocated.vram_bytes = 64ull << 20;
  relocated.asic_revision = 1;
  constexpr uint32_t kShift = 0x40;
  for (rocjitsu::IpBlock &block : relocated.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::Nbif) {
      block.register_bases.at(2) += kShift;
    } else if (block.hardware_id == rocjitsu::IpHardwareId::Gc) {
      block.register_bases.at(1) += kShift;
    } else if (block.hardware_id == rocjitsu::IpHardwareId::MmHub) {
      block.register_bases.at(0) += kShift;
    }
  }

  rocjitsu::GpuPciDevice device("relocated", relocated, nullptr);
  ASSERT_TRUE(device.usable());
  const auto check = [&](uint32_t dword, uint32_t expected) {
    std::array<std::byte, 4> bytes{};
    ASSERT_EQ(
        device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, bytes, (dword + kShift) * 4, false),
        4);
    EXPECT_EQ(std::bit_cast<uint32_t>(bytes), expected) << "register " << dword;
  };
  check(0xd36, 1u << 24); // NBIF ASIC revision.
  check(0xe82, 1);        // NBIF NPS1 capability.
  check(0xe84, 0x10);     // NBIF NPS1 status.
  check(0xf828, 8);       // GC XCC count in XCP 0.
  check(0x18c9d, 3);      // MMHUB inclusive top in 16 MiB units.
}

TEST_F(GpuDeviceGfx950, ExposesPostedAtomShadowAndSinglePartitionRegisters) {
  EXPECT_EQ(vram_dword_at(0) & 0xffffffu, 0x02aa55u);
  const auto rom = vram_dword_at(0x48) & 0xffffu;
  EXPECT_EQ(vram_dword_at(rom + 4), 0x4d4f5441u);
  const auto data = vram_dword_at(rom + 0x20) & 0xffffu;
  const auto commands = vram_dword_at(rom + 0x1e) & 0xffffu;
  const auto size = [this](uint32_t offset) { return vram_dword_at(offset) & 0xffffu; };
  ASSERT_EQ(size(commands), 166u);
  ASSERT_LE(commands + size(commands), data);
  for (uint32_t slot = 0; slot != 81; ++slot) {
    EXPECT_EQ(size(commands + 4 + slot * 2), 0u) << slot;
  }
  const auto firmware = size(data + 4 + 2 * 4);
  const auto smu = size(data + 4 + 2 * 8);
  const auto umc = size(data + 4 + 2 * 24);
  EXPECT_LE(data + size(data), firmware);
  EXPECT_LE(firmware + size(firmware), smu);
  EXPECT_EQ(size(smu), 28u);
  EXPECT_LE(smu + size(smu), umc);
  EXPECT_LE(umc + size(umc), 1024u);
  const auto scratch = vram_dword_at(firmware + 24);
  EXPECT_EQ(read_register_at((scratch + 7) * 4) & 0x200u, 0x200u);
  EXPECT_EQ(read_register_at(0xe84 * 4), 0x10u);
  EXPECT_EQ(read_register_at(0xf828 * 4), 8u);
  EXPECT_EQ(read_register_at(gc(0x642)), 2u << 19);
  EXPECT_EQ(read_register_at(0x1285 * 4), 1u);
  EXPECT_EQ(read_register_at(0x1885 * 4), 1u);
  for (auto kind : {simdojo::ResetKind::FunctionLevel, simdojo::ResetKind::LostConnection}) {
    store_vram_dword(0, 0);
    store_vram_dword(rom + 4, 0);
    write_register_at((scratch + 7) * 4, 0);
    ASSERT_TRUE(device_.reset(kind).succeeded());
    EXPECT_EQ(vram_dword_at(0) & 0xffffffu, 0x02aa55u);
    EXPECT_EQ(vram_dword_at(rom + 4), 0x4d4f5441u);
    EXPECT_EQ(read_register_at((scratch + 7) * 4) & 0x200u, 0x200u);
  }
}

TEST_F(GpuDeviceGfx950, RlcClockCaptureLatchesTheProfilingClock) {
  constexpr uint64_t low = (0xa000 + 0x4c24) * 4;
  constexpr uint64_t high = low + 4;
  constexpr uint64_t capture = low + 8;
  const auto read_clock = [&] {
    const uint32_t lo = read_register_at(low);
    return (uint64_t{read_register_at(high)} << 32) | lo;
  };
  const auto sample = [&] {
    const auto before = rocjitsu::amdgpu::gpu_timestamp(rocjitsu::IsaFamily::Cdna4);
    write_register_at(capture, 1);
    const auto after = rocjitsu::amdgpu::gpu_timestamp(rocjitsu::IsaFamily::Cdna4);
    const auto value = read_clock();
    EXPECT_GE(value, before);
    EXPECT_LE(value, after);
    return value;
  };

  EXPECT_EQ(read_clock(), 0u);
  const auto first = sample();
  const auto second = sample();
  EXPECT_GT(second, first);
  write_register_at(low, 0);
  write_register_at(high, 0);
  write_register_at(capture, 2);
  EXPECT_EQ(read_clock(), second);
  EXPECT_GT(sample(), second);
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(read_clock(), 0u);
  EXPECT_GT(sample(), first);
}

TEST_F(GpuDeviceGfx950, FlushesEmptyHubThenPublishesOnlyAnEnabledValidGart) {
  const auto gart = soc_.gpu_vm().gart_address_space();
  ASSERT_TRUE(gart);
  const auto epoch = soc_.gpu_vm().lookup(gart)->translation_epoch;
  write_register_at(gc(0x883 + 17), 1);
  EXPECT_EQ(read_register_at(gc(0x895 + 17)), 1u);
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, epoch);
  write_register_at((0x18000 + 0xbc3 + 17) * 4, 2);
  EXPECT_EQ(read_register_at((0x18000 + 0xbd5 + 17) * 4), 2u);
  enable_gart();
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, epoch + 1);
  write_register_at(gc(0x90b), 0);
  write_register_at(gc(0x883 + 17), 1);
  EXPECT_EQ(read_register_at(gc(0x895 + 17)), 0u);
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, epoch + 1);
}

TEST_F(GpuDeviceGfx950, DisablingContextRevokesTranslationWhileQueueRetainsTheGart) {
  enable_gart();
  auto &vm = soc_.gpu_vm();
  const auto gart = vm.gart_address_space();
  auto queue = vm.retain_queue_address_space(gart);
  ASSERT_TRUE(queue);
  const auto before = vm.snapshot(gart);
  ASSERT_TRUE(before);
  write_register_at(gc(0x860), 0);
  EXPECT_EQ(read_register_at(gc(0x860)) & 1u, 0u);
  std::array<std::byte, 4> data{};
  EXPECT_EQ(before->read(kRingGpu, data), rocjitsu::amdgpu::VmAccessOutcome::Revoked);
  EXPECT_FALSE(vm.translate(gart, kRingGpu, 4, rocjitsu::amdgpu::VmAccessKind::Read));
  write_register_at(gc(0x860), 1);
  EXPECT_TRUE(vm.lookup(gart)->ready);
  EXPECT_TRUE(vm.release_queue(gart));
}

class GpuDeviceGfx950RelocatedNbif : public GpuDeviceGfx950 {
protected:
  static constexpr uint32_t kNbifBase = 0xd60;

  rocjitsu::amdgpu::L2Cache l2_{"sdma44-l2", soc_.cache_coherence()};
  void SetUp() override {
    GpuDeviceGfx950::SetUp();
    l2_.set_backing_memory(&memory_);
    l2_.set_legacy_maintenance_memory(&memory_);
    l2_.set_legacy_maintenance_vm(&soc_.gpu_vm());
    l2_.set_gpu_vm(&soc_.gpu_vm());
    xcd_.set_l2_cache(&l2_);
  }
  void TearDown() override {
    GpuDeviceGfx950::TearDown();
    EXPECT_TRUE(device_.shutdown_frontend());
    xcd_.set_l2_cache(nullptr);
  }

  GpuDeviceGfx950RelocatedNbif()
      : GpuDeviceGfx950([] {
          auto config = spec();
          for (auto &block : config.discovery.blocks) {
            if (block.hardware_id == rocjitsu::IpHardwareId::Nbif) {
              block.register_bases.at(2) = kNbifBase;
            }
          }
          return config;
        }()) {}
};

TEST_F(GpuDeviceGfx950RelocatedNbif, BothKernelRingsFlushBeforeTrapAndWriteback) {
  enable_gart();
  const auto ring = soc_.gpu_vm().translate(soc_.gpu_vm().gart_address_space(), kRingGpu, 4,
                                            rocjitsu::amdgpu::VmAccessKind::Execute);
  ASSERT_TRUE(ring);
  EXPECT_EQ(ring.translation.gfx_pte_mtype, rocjitsu::amdgpu::GfxPteMtype::UC);
  program_ih();
  for (uint32_t engine : {0u, 1u}) {
    const auto reg = [engine](uint32_t offset) { return (0x1260 + engine * 0x600 + offset) * 4; };
    const uint32_t doorbell = 0x800 + engine * 8;
    const uint32_t payload = 0x1234abcd + engine;
    write_register_at(reg(0x81), static_cast<uint32_t>(kRingGpu >> 8));
    write_register_at(reg(0x82), static_cast<uint32_t>(kRingGpu >> 40));
    write_register_at(reg(0x88), static_cast<uint32_t>(kReadPointerGpu >> 32));
    write_register_at(reg(0x89), static_cast<uint32_t>(kReadPointerGpu));
    write_register_at(reg(0x92), 0x10000000);
    write_register_at(reg(0xab), doorbell);
    write_register_at(reg(0x80), (10u << 1) | 1u);
    store_qword(kReadPointerPhysical, 0);
    store_dword(kRingPhysical, 2); // WRITE_LINEAR
    store_qword(kRingPhysical + 4, kApiStatusGpu);
    store_dword(kRingPhysical + 12, 0);
    store_dword(kRingPhysical + 16, payload);
    ring_doorbell(doorbell, 20);
    ASSERT_TRUE(device_.synchronize_sdma_queue_for_test(engine));
    const uint64_t dirty_line = 0x50000 + engine * 0x100;
    std::array<uint8_t, rocjitsu::amdgpu::L2Cache::LINE_SIZE> dirty{};
    dirty.fill(0xa5);
    ASSERT_EQ(l2_.writeback_line(dirty_line, dirty.data(), rocjitsu::amdgpu::Mtype::RW, 0),
              rocjitsu::amdgpu::VmAccessOutcome::Complete);
    ASSERT_EQ(memory_.read32(dirty_line), 0u);
    std::atomic<uint32_t> backing_at_trap{0};
    transport_.set_before_write([&](uint64_t address) {
      if (address == kInterruptRing + 32 * engine) {
        backing_at_trap.store(memory_.read32(dirty_line));
      }
    });
    const uint32_t mask = 0x400u << engine;
    const std::array<uint32_t, 6> flush = {
        0x34000008, (kNbifBase + 0x107) * 4, (kNbifBase + 0x106) * 4, mask, mask, 10};
    for (std::size_t i = 0; i < flush.size(); ++i) {
      store_dword(kRingPhysical + 20 + i * 4, flush[i]);
    }
    store_dword(kRingPhysical + 44, 6); // TRAP
    store_dword(kRingPhysical + 48, payload);
    ring_doorbell(doorbell, 52);
    const bool retired = device_.synchronize_sdma_queue_for_test(engine);
    transport_.set_before_write({});
    ASSERT_TRUE(retired);
    EXPECT_EQ(backing_at_trap.load(), 0xa5a5a5a5u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 52u);
    EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), (engine + 1) * 32);
    EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 * engine), 0xe008u + engine);
    EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 * engine + 12), 0u);
    EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 * engine + 16), payload & 0x0fffffffu);
    EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), payload);
    write_register_at(reg(0x80), 0);
  }
}

TEST_F(GpuDeviceGfx950, Sdma4UserQueuesWriteThroughTheirVmidAndTrapOnTheirOwnRing) {
  program_process(false);
  write_register_at(ih(0xec), 1);
  write_register_at(ih(3), 0x8000002b); // GC PASID 43, MMHUB PASID 42.
  write_register_at(ih(0xec), 0);
  program_ih();
  for (uint32_t engine : {0u, 1u}) {
    const uint32_t slot = engine * 8 + 7;
    const uint32_t doorbell = 0x600 + engine * 8;
    const uint32_t value = 0xcafe + engine;
    store_qword(kReadPointerPhysical, 0);
    ASSERT_NO_FATAL_FAILURE(program_rlc(slot, doorbell));
    ASSERT_EQ(soc_.sdma_queue_scheduler().active_queues(), 1u);
    store_dword(kRingPhysical, 2); // WRITE_LINEAR
    store_qword(kRingPhysical + 4, 0x12000);
    store_dword(kRingPhysical + 12, 0);
    store_dword(kRingPhysical + 16, value);
    store_dword(kRingPhysical + 20, 6); // TRAP
    store_dword(kRingPhysical + 24, value);
    ring_doorbell(doorbell, 28);
    ASSERT_TRUE(drain_until([&] { return transport_.dword_at(kReadPointerPhysical) == 28; }));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), value);
    EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), (engine + 1) * 32);
    EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 * engine), 0x0309e008u + engine);
    EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 * engine + 12), 42u);
    EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 * engine + 16), value);
    write_register_at(rlc(slot, 0), 0);
    EXPECT_EQ(read_register_at(rlc(slot, 0x11)) & 4u, 4u);
    EXPECT_EQ(read_register_at(rlc(slot, 3)), 28u);
    EXPECT_EQ(read_register_at(rlc(slot, 4)), 0u);
    EXPECT_EQ(soc_.sdma_queue_scheduler().active_queues(), 0u);
    // KFD turns RB_ENABLE back on with the doorbell disabled after destroy.
    write_register_at(rlc(slot, 0x12), 0);
    write_register_at(rlc(slot, 0), 1);
    EXPECT_EQ(soc_.sdma_queue_scheduler().active_queues(), 0u);
  }
}

TEST_F(GpuDeviceGfx950, Sdma4RestoresFaultAndCursorBeforeQueuedProgressIsDelivered) {
  constexpr uint32_t doorbell = 0x620;
  constexpr uint32_t next_doorbell = 0x628;
  constexpr uint32_t control = (3u << 24) | (1u << 12) | (10u << 1);
  program_process();
  const std::array<uint32_t, 7> first{1, 3, 0, 0x12008, 0, 0x12000, 0};
  const std::array<uint32_t, 4> completion{5, 0x12004, 0, 1};
  transport_.store_value(kRingPhysical, first);
  transport_.store_value(kRingPhysical + sizeof(first), completion);
  for (bool fail_writeback : {true, false}) {
    SCOPED_TRACE(fail_writeback);
    store_qword(kReadPointerPhysical, 0);
    store_dword(kRingFencePhysical, 7);
    store_dword(kRingFencePhysical + 4, 0);
    store_dword(kRingFencePhysical + 8, 17);
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell));
    transport_.fail_next_write(fail_writeback ? kReadPointerPhysical : kRingFencePhysical,
                               simdojo::DmaAccessOutcome::Faulted);
    ring_doorbell(doorbell, sizeof(first) + sizeof(completion));
    ASSERT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    ASSERT_EQ(transport_.dword_at(kRingFencePhysical), fail_writeback ? 17u : 7u);
    ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), fail_writeback ? 0u : sizeof(first));
    write_register_at(rlc(0, 0), control);
    ASSERT_EQ(read_register_at(rlc(0, 0x11)) & 4u, 4u);
    ASSERT_EQ(read_register_at(rlc(0, 3)), sizeof(first));
    store_dword(kRingFencePhysical, 23);
    write_register_at(rlc(0, 0x12), 0);
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
    write_register_at(rlc(0, 3), sizeof(first));
    write_register_at(rlc(0, 5), sizeof(first) + sizeof(completion));
    write_register_at(rlc(0, 0), control | 1);
    ring_doorbell(doorbell, sizeof(first) + sizeof(completion));
    EXPECT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 23u);
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 4), 0u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), fail_writeback ? 0u : sizeof(first));

    write_register_at(rlc(0, 0), control);
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, next_doorbell));
    ring_doorbell(next_doorbell, sizeof(first) + sizeof(completion));
    ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 17u);
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 4), 1u);
    write_register_at(rlc(0, 0), control);
  }
}

TEST_F(GpuDeviceGfx950, Sdma4RestoresConditionalSkipOnlyForTheEvictedMqd) {
  constexpr uint32_t doorbell = 0x620;
  constexpr uint32_t control = (3u << 24) | (1u << 12) | (10u << 1);
  const std::array<uint32_t, 4> fence{5, 0x12004, 0, 17};
  const std::array<uint32_t, 5> conditional{9, 0x12000, 0, 1, fence.size()};
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_sdma_sibling());

  for (bool restore : {true, false}) {
    SCOPED_TRACE(restore);
    transport_.store_value(kRingPhysical, conditional);
    transport_.store_value(kRingPhysical + sizeof(conditional), fence);
    store_dword(kRingFencePhysical, 0);
    store_dword(kRingFencePhysical + 4, 0);
    store_qword(kReadPointerPhysical, 0);
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell));
    ring_doorbell(doorbell, sizeof(conditional));
    ASSERT_TRUE(soc_.sdma_queue_scheduler().wait_for_blocked_packet_for_test(
        3, 0xfffd0000u, std::chrono::seconds(2)));
    write_register_at(rlc(0, 0), control);
    const uint32_t saved = read_register_at(rlc(0, 3));
    ASSERT_EQ(saved, sizeof(conditional));
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
    store_dword(kRingFencePhysical, 1);

    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
    uint32_t producer = sizeof(conditional) + sizeof(fence);
    if (restore) {
      write_register_at(rlc(0, 3), saved);
      // The doorbell arrives after KFD samples WPTR and before it enables RB.
      write_register_at(rlc(0, 5), sizeof(conditional));
      ring_doorbell(doorbell, producer);
    } else {
      // Work was published while the new MQD was inactive. It uses the
      // identical slot, doorbell, ring, RPTR backing and VM generation.
      const std::array<uint32_t, 9> copy_and_nops{1, 3, 0, 0x1200c, 0, 0x12008, 0, 0, 0};
      store_dword(kRingFencePhysical + 8, 0);
      store_dword(kRingFencePhysical + 12, 42);
      transport_.store_value(kRingPhysical, copy_and_nops);
      transport_.store_value(kRingPhysical + sizeof(copy_and_nops), fence);
      producer = sizeof(copy_and_nops) + sizeof(fence);
      write_register_at(rlc(0, 5), producer);
    }
    write_register_at(rlc(0, 0), control | 1);
    ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), producer);
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 4), restore ? 0u : 17u);
    if (!restore) {
      EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 8), 42u);
    }
    write_register_at(rlc(0, 0), control);
  }
}

TEST_F(GpuDeviceGfx950, Sdma4RetriesTheFirstRootFetchOnlyAfterRlcReprogramming) {
  constexpr uint32_t doorbell = 0x620;
  constexpr uint32_t control = (3u << 24) | (1u << 12) | (10u << 1);
  const std::array<uint32_t, 4> fence{5, 0x12000, 0, 17};
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_sdma_sibling());
  transport_.store_value(kRingPhysical, fence);
  for (const auto address : {kRingPhysical, kRingPhysical + sizeof(uint32_t)}) {
    SCOPED_TRACE(address);
    store_dword(kRingFencePhysical, 0);
    store_qword(kReadPointerPhysical, 0);
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell));
    transport_.fail_next_read(address, simdojo::DmaAccessOutcome::Faulted);
    ring_doorbell(doorbell, sizeof(fence));
    ASSERT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    ring_doorbell(doorbell, sizeof(fence));
    ASSERT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
    write_register_at(rlc(0, 0), control);
    ASSERT_EQ(read_register_at(rlc(0, 3)), 0u);

    // Neither a header fetch nor a fetch of the remaining operands executed
    // the command. Both may restart when KFD reloads the MQD.
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
    write_register_at(rlc(0, 5), sizeof(fence));
    write_register_at(rlc(0, 0), control | 1);
    ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), sizeof(fence));
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 17u);
    write_register_at(rlc(0, 0), control);
  }
}

TEST_F(GpuDeviceGfx950, Sdma4RestoresExecutionFaultOnlyForTheSamePublishedQueue) {
  enum class Reload {
    Eviction,
    UnreadableWritePointer,
    EmptyReplacement,
    PublishedReplacement,
    NewAddressSpace
  };
  constexpr uint32_t doorbell = 0x620;
  constexpr uint32_t control = (3u << 24) | (1u << 12) | (10u << 1);
  const std::array<uint32_t, 4> fence{5, 0x12000, 0, 17};
  constexpr uint32_t producer = sizeof(uint32_t) + sizeof(fence);
  program_process();
  for (Reload reload : {Reload::Eviction, Reload::UnreadableWritePointer, Reload::EmptyReplacement,
                        Reload::PublishedReplacement, Reload::NewAddressSpace}) {
    SCOPED_TRACE(testing::PrintToString(reload));
    if (reload != Reload::NewAddressSpace) {
      ASSERT_NO_FATAL_FAILURE(program_sdma_sibling());
    }
    store_dword(kRingFencePhysical, 0);
    store_qword(kReadPointerPhysical, 0);
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell));
    store_dword(kRingPhysical, UINT32_MAX); // Malformed command, fetched successfully.
    transport_.store_value(kRingPhysical + sizeof(uint32_t), fence);
    ring_doorbell(doorbell, producer);
    ASSERT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
    write_register_at(rlc(0, 0), control);
    const uint32_t saved = read_register_at(rlc(0, 3));
    EXPECT_EQ(saved, sizeof(uint32_t));
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
    store_dword(kRingPhysical, 0); // A NOP followed by the fence from either cursor.

    if (reload == Reload::NewAddressSpace) {
      write_register_at(atc(0x42), 0);
      program_process();
    }
    ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
    const bool evicted = reload == Reload::Eviction || reload == Reload::UnreadableWritePointer;
    write_register_at(rlc(0, 3), evicted || reload == Reload::NewAddressSpace ? saved : 0);
    // KFD programs the saved RPTR as WPTR if it cannot read the user WPTR.
    if (reload == Reload::UnreadableWritePointer) {
      write_register_at(rlc(0, 5), saved);
    } else if (reload != Reload::EmptyReplacement) {
      write_register_at(rlc(0, 5), producer);
    }
    write_register_at(rlc(0, 0), control | 1);
    ring_doorbell(doorbell, producer);
    EXPECT_EQ(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u), !evicted);
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical), evicted ? 0u : 17u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), evicted ? 0u : producer);
    write_register_at(rlc(0, 0), control);
    if (evicted) {
      EXPECT_EQ(read_register_at(rlc(0, 3)), saved);
    }
    if (reload != Reload::NewAddressSpace) {
      write_register_at(rlc(1, 0), control);
    }
  }
}

TEST_F(GpuDeviceGfx950, Sdma4MergesRestoreDoorbellsWithTheSampledWritePointer) {
  constexpr uint32_t doorbell = 0x620;
  constexpr uint32_t control = (3u << 24) | (1u << 12) | (10u << 1);
  program_process();
  const std::array<uint32_t, 4> fence{5, 0x12000, 0, 17};
  transport_.store_value(kRingPhysical + 4, fence);
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
  write_register_at(rlc(0, 5), 4);
  ring_doorbell(doorbell, 4 + sizeof(fence));
  std::function<void()> bind;
  auto raw = std::bit_cast<std::array<std::byte, 4>>(control | 1);
  ASSERT_EQ(
      device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, rlc(0, 0), true, bind),
      4);
  ASSERT_TRUE(bind);
  ring_doorbell(doorbell, 4);
  bind();
  ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 17u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 4 + sizeof(fence));

  write_register_at(rlc(0, 0), control);
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
  ring_doorbell(doorbell, 4 + sizeof(fence));
  write_register_at(rlc(0, 0x12), 0);
  write_register_at(rlc(0, 0x12), 1u << 28);
  store_qword(kReadPointerPhysical, 0);
  write_register_at(rlc(0, 0), control | 1);
  ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
}

TEST_F(GpuDeviceGfx950, Sdma4UserRegisterBanksMustFitTheRegisterBar) {
  auto config = spec();
  for (auto &block : config.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::Sdma0) {
      // The second driver ring fits, but its last user banks exceed the BAR.
      block.register_bases[0] = config.register_aperture_bytes / 4 - 0x860 + block.instance * 0x600;
    }
  }
  rocjitsu::GpuPciDevice device("relocated", config, nullptr);
  EXPECT_FALSE(device.usable());
}

TEST_F(GpuDeviceGfx950, LocalGpuDoorbellRetriesBeforeTheRlcBindingIsReady) {
  using rocjitsu::GpuPciDevice;
  using simdojo::DmaAccessOutcome;
  constexpr uint32_t doorbell = 0x620;
  constexpr uint32_t control = (3u << 24) | (1u << 12) | (10u << 1);
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, doorbell, 3, false));
  const std::array<uint32_t, 5> write{2, 0x12000, 0, 0, 17};
  transport_.store_value(kRingPhysical, write);
  std::function<void()> bind;
  auto rb_enable = std::bit_cast<std::array<std::byte, 4>>(control | 1);
  ASSERT_EQ(device_.begin_bar_access(GpuPciDevice::kRegisterBar, rb_enable, rlc(0, 0), true, bind),
            4);
  ASSERT_TRUE(bind);
  auto producer = std::bit_cast<std::array<std::byte, 8>>(uint64_t{sizeof(write)});
  std::function<void()> completion;
  ASSERT_EQ(device_.begin_gpu_bar_access(GpuPciDevice::kDoorbellBar, producer, doorbell, true,
                                         completion),
            DmaAccessOutcome::Unavailable);
  std::array<std::byte, 8> shadow{};
  ASSERT_EQ(device_.bar_access(GpuPciDevice::kDoorbellBar, shadow, doorbell, false), 8);
  EXPECT_EQ(std::bit_cast<uint64_t>(shadow), 0u);
  EXPECT_FALSE(completion);
  bind();
  ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
  ASSERT_EQ(device_.begin_gpu_bar_access(GpuPciDevice::kDoorbellBar, producer, doorbell, true,
                                         completion),
            DmaAccessOutcome::Complete);
  device_.drain_doorbell_inbox_for_test();
  ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), sizeof(write));
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 17u);
}

TEST_F(GpuDeviceGfx950, Sdma4CopyRewalksAfterAProcessTlbFlushWithoutReplayingThePrefix) {
  using rocjitsu::amdgpu::SdmaRingStatus;
  program_process();
  program_compute_queue(true);
  const auto handle = command_processor_.queue_address_space_for_test(0xfffe0000, 3);
  ASSERT_TRUE(handle);
  auto &vm = soc_.gpu_vm();
  // Copy two dwords, one to each of two pages.
  constexpr std::array<uint32_t, 7> copy{1, 7, 0, 0x10100, 0, 0x12ffc, 0};
  for (std::size_t index = 0; index < copy.size(); ++index) {
    store_dword(kRingPhysical + index * sizeof(uint32_t), copy[index]);
  }
  store_dword(kRingPhysical + 0x100, 10);
  store_dword(kRingPhysical + 0x104, 20);
  constexpr uint64_t second_pte = kDefaultProcessPtb + 0x13 * 8;
  constexpr uint64_t original = kApiStatusPhysical;
  constexpr uint64_t replacement = original + 0x1000;
  for (bool writable : {true, false}) {
    SCOPED_TRACE(writable);
    store_vram_qword(second_pte, original | 0x63);
    store_dword(replacement, 0);
    store_qword(kReadPointerPhysical, 0);
    const auto ordinary = vm.snapshot(handle);
    const auto dispatch = vm.snapshot_pinned(handle);
    ASSERT_TRUE(ordinary && dispatch);
    rocjitsu::amdgpu::SdmaRingConsumer ring(
        vm,
        {.address_space = handle,
         .ring_base = 0x10000,
         .ring_bytes = 4096,
         .read_pointer_address = 0x11000,
         .initial_cursor = 0},
        rocjitsu::amdgpu::SdmaPacketDialect::LegacyExtendedCount);
    transport_.fail_next_write(original, simdojo::DmaAccessOutcome::Unavailable);
    ASSERT_EQ(ring.service(sizeof(copy)), SdmaRingStatus::Blocked);
    ASSERT_EQ(transport_.dword_at(kRingFencePhysical + 0xffc), 10u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
    store_dword(kRingFencePhysical + 0xffc, 11);
    store_vram_qword(second_pte, replacement | (writable ? 0x63 : 0x23));
    write_register_at(gc(0x894), 0x7c0008);
    ASSERT_EQ(read_register_at(gc(0x8a6)), 8u);
    EXPECT_TRUE(ordinary->revoked());
    EXPECT_TRUE(dispatch->revoked());
    EXPECT_EQ(ring.service(sizeof(copy)),
              writable ? SdmaRingStatus::Idle : SdmaRingStatus::Faulted);
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical + 0xffc), 11u);
    EXPECT_EQ(transport_.dword_at(original), 0u);
    EXPECT_EQ(transport_.dword_at(replacement), writable ? 20u : 0u);
    EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), sizeof(copy));
  }
}

TEST_F(GpuDeviceGfx1250Mes, MesInvalidateTlbsResumesPartiallyWrittenSdmaCopy) {
  using namespace rocjitsu::amdgpu;
  constexpr uint32_t kPasid = 3;
  constexpr uint32_t kPage = 0x20000;
  constexpr uint64_t kPhysical = 0x2b0000;
  map_sdma_queue_page(kPage, kPhysical);
  store_vram_qword(kDefaultProcessPtb + ((kPage >> 12) + 1) * sizeof(uint64_t),
                   (kPhysical + 0x1000) | kGfx12SystemLeafPteFlags);
  const auto handle = submit_sdma_queue(kPasid, 0x4808, kPage, kPage + 0x80, kPage + 0x88,
                                        kDefaultProcessPageTable);
  ASSERT_TRUE(handle);
  const std::array<uint32_t, 7> copy{1, 7, 0, kPage + 0x100, 0, kPage + 0xffc, 0};
  transport_.store_value(kPhysical, copy);
  store_dword(kPhysical + 0x100, 17);
  store_dword(kPhysical + 0x104, 23);
  SdmaRingConsumer ring(soc_.gpu_vm(),
                        {.address_space = *handle,
                         .ring_base = kPage,
                         .ring_bytes = 4096,
                         .read_pointer_address = kPage + 0x80,
                         .initial_cursor = 0},
                        SdmaPacketDialect::Gfx1250);
  transport_.fail_next_write(kPhysical + 0x1000, simdojo::DmaAccessOutcome::Unavailable);
  ASSERT_EQ(ring.service(sizeof(copy)), SdmaRingStatus::Blocked);
  ASSERT_EQ(transport_.dword_at(kPhysical + 0xffc), 17u);
  store_dword(kPhysical + 0xffc, 42);
  constexpr uint64_t frame = kRingPhysical + 64 * sizeof(uint32_t);
  store_dword(frame, 0x00040141); // MES INVALIDATE_TLBS
  store_qword(frame + 2 * sizeof(uint32_t), kApiStatusGpu);
  store_qword(frame + 4 * sizeof(uint32_t), 2);
  store_dword(frame + 6 * sizeof(uint32_t), kPasid << 16);
  ring_doorbell(0x60, 128);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 2u);
  ASSERT_EQ(ring.service(sizeof(copy)), SdmaRingStatus::Idle);
  EXPECT_EQ(transport_.dword_at(kPhysical + 0xffc), 42u);
  EXPECT_EQ(transport_.dword_at(kPhysical + 0x1000), 23u);
  EXPECT_EQ(transport_.dword_at(kPhysical + 0x80), sizeof(copy));
}

TEST_F(GpuDeviceGfx950, Sdma4DoorbellDoesNotCrossUnbindOrReset) {
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x620, 0));
  EXPECT_EQ(soc_.sdma_queue_scheduler().active_queues(), 0u);
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x620, 5));
  EXPECT_EQ(soc_.sdma_queue_scheduler().active_queues(), 0u);
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x620));
  ASSERT_EQ(soc_.sdma_queue_scheduler().active_queues(), 1u);
  auto raw = std::bit_cast<std::array<std::byte, 8>>(uint64_t{4});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, raw, 0x620, true), 8);
  write_register_at(rlc(0, 0), 0);
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x620));
  device_.drain_doorbell_inbox_for_test();
  ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(3, 0xfffd0000u));
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
  ring_doorbell(0x620, 4);
  ASSERT_TRUE(drain_until([&] { return transport_.dword_at(kReadPointerPhysical) == 4; }));
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(soc_.sdma_queue_scheduler().active_queues(), 0u);
  EXPECT_EQ(read_register_at(rlc(0, 0x11)), 4u);
}

TEST_F(GpuDeviceGfx950, Sdma4UserRingCannotIssueDriverRegisterWrites) {
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x600));
  ASSERT_EQ(soc_.sdma_queue_scheduler().active_queues(), 1u);
  store_dword(kRingPhysical, 0xf000000eu); // SRBM_WRITE with all four byte enables.
  store_dword(kRingPhysical + 4, static_cast<uint32_t>(rlc(0, 0x2b) / 4));
  store_dword(kRingPhysical + 8, 0x800);
  ring_doorbell(0x600, 12);
  EXPECT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(
      3, 0xfffd0000u, [&] { device_.drain_doorbell_inbox_for_test(); }));
  EXPECT_EQ(read_register_at(rlc(0, 0x2b)), 0x600u);
  EXPECT_EQ(device_.sdma_pci_effect_count_for_test(), 0u);
  write_register_at(rlc(0, 0), 0);
  EXPECT_EQ(soc_.sdma_queue_scheduler().active_queues(), 0u);
}

TEST_F(GpuDeviceGfx950, Sdma4UserRingRejectsRegisterPollBeforeIssuingPciEffects) {
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x600));
  ASSERT_EQ(soc_.sdma_queue_scheduler().active_queues(), 1u);
  // An unconditional register-mode poll must fault before consulting PCI.
  const std::array<uint32_t, 6> poll{8, 0, 0, 0, 0, 0};
  const std::array<uint32_t, 4> fence{5, 0x12000, 0, 17};
  transport_.store_value(kRingPhysical, poll);
  transport_.store_value(kRingPhysical + sizeof(poll), fence);
  store_dword(kRingFencePhysical, 7);
  ring_doorbell(0x600, sizeof(poll) + sizeof(fence));
  EXPECT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(
      3, 0xfffd0000u, [&] { device_.drain_doorbell_inbox_for_test(); }));
  EXPECT_EQ(device_.sdma_pci_effect_count_for_test(), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 7u);
}

TEST_F(GpuDeviceGfx950, Sdma4ActivationCannotOutliveItsResetEpoch) {
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x600));
  const uint32_t control = read_register_at(rlc(0, 0));
  write_register_at(rlc(0, 0), 0);
  auto raw = std::bit_cast<std::array<std::byte, 4>>(control);
  std::function<void()> activate;
  ASSERT_EQ(device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, rlc(0, 0), true,
                                     activate),
            4);
  ASSERT_TRUE(activate);
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  program_process();
  ASSERT_NO_FATAL_FAILURE(program_rlc(0, 0x700));
  activate();
  ASSERT_EQ(soc_.sdma_queue_scheduler().active_queues(), 1u);
  EXPECT_EQ(read_register_at(rlc(0, 0x2b)), 0x700u);
  ring_doorbell(0x700, 4);
  ASSERT_TRUE(drain_until([&] { return transport_.dword_at(kReadPointerPhysical) == 4; }));
}

TEST_F(GpuDeviceGfx950, UsesOss4RingAddressAndBusEncoding) {
  constexpr uint64_t base = (0x10a0 + 0x80) * 4;
  write_register_at(base + 4, 0x12345678);
  write_register_at(base + 8, 0x9a);
  write_register_at(base + 0xc, 0x20);
  write_register_at(base + 0x10, 0x80);
  write_register_at(base, (1u << 28) | 0x20021);
  const auto ring = device_.interrupt_ring();
  EXPECT_TRUE(ring.enabled);
  EXPECT_TRUE(ring.raises_messages);
  EXPECT_EQ(ring.base, 0x9a1234567800ULL);
  EXPECT_EQ(ring.space, rocjitsu::InterruptRingSpace::BusAddress);
}

TEST_F(GpuDeviceGfx1250Mes, ExecutesTheKernelQueueAndPublishesBothCompletionFences) {
  // SET_HW_RESOURCES: status begins at dword 50 in its 64-dword frame.
  store_dword(kRingPhysical, 0x00040001);
  store_qword(kRingPhysical + 50 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 52 * 4, 1);

  // QUERY_SCHEDULER_STATUS follows it and carries the ring fence at dword 2.
  constexpr uint64_t kQuery = kRingPhysical + 64 * 4;
  store_dword(kQuery, 0x000400b1);
  store_qword(kQuery + 2 * 4, kRingFenceGpu);
  store_qword(kQuery + 4 * 4, 7);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u)
      << "a transport callback executed semantic doorbell work inline";

  device_.drain_doorbell_inbox_for_test();

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 7u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);
}

TEST_F(GpuDeviceGfx1250Mes, AqlQueuesDoNotUseXcdsHiddenFromPciDiscovery) {
  const rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
  ASSERT_EQ(std::ranges::count(spec.discovery.blocks, rocjitsu::IpHardwareId::Gc,
                               &rocjitsu::IpBlock::hardware_id),
            1);
  add_hidden_xcd();
  ASSERT_EQ(soc_.num_xcds(), 2u);

  submit_default_compute_queue(/*aql=*/true);
  submit_default_compute_queue(/*aql=*/true, /*second=*/true);

  EXPECT_EQ(command_processor_.registered_queue_count_for_test(), 2u);
  EXPECT_EQ(hidden_command_processor_.registered_queue_count_for_test(), 0u)
      << "both queue owners must stay on the advertised XCC";
}

TEST_F(GpuDeviceGfx1250Mes, Pm4QueuesDoNotUseXcdsHiddenFromPciDiscovery) {
  const rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
  ASSERT_EQ(std::ranges::count(spec.discovery.blocks, rocjitsu::IpHardwareId::Gc,
                               &rocjitsu::IpBlock::hardware_id),
            1);
  add_hidden_xcd();
  ASSERT_EQ(soc_.num_xcds(), 2u);

  submit_default_compute_queue(/*aql=*/false);
  submit_default_compute_queue(/*aql=*/false, /*second=*/true);

  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 2u);
  EXPECT_EQ(hidden_command_processor_.registered_pm4_queue_count_for_test(), 0u)
      << "both queue owners must stay on the advertised XCC";
}

TEST_F(GpuDeviceGfx1250Mes, DropsADoorbellQueuedByARevokedTransportGeneration) {
  store_dword(kRingPhysical, 0x00040001);
  store_qword(kRingPhysical + 50 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 52 * 4, 1);

  const uint64_t old_generation = device_.transport_session_generation();
  ASSERT_NE(old_generation, 0u);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);

  ASSERT_TRUE(device_.detach_transport(&attached_));
  ASSERT_TRUE(device_.attach_transport(&attached_));
  ASSERT_NE(device_.transport_session_generation(), old_generation);
  device_.drain_doorbell_inbox_for_test();

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u)
      << "work captured for the old peer generation reached its replacement";
}

TEST_F(GpuDeviceGfx1250Mes, SmuMode2ReportsFailedTeardownAndRetriesOnTheSameTransport) {
  ASSERT_NO_FATAL_FAILURE(submit_default_compute_queue());
  ASSERT_EQ(soc_.queue_registry().active_queues(), 1u);
  const uint64_t generation = device_.transport_session_generation();
  ASSERT_NE(generation, 0u);
  const auto gart = soc_.gpu_vm().gart_address_space();
  auto retained = soc_.gpu_vm().retain_binding(gart);
  ASSERT_TRUE(retained);

  write_register_at(kSmuArg0, 2);
  write_register_at(kSmuMessage, 3);
  EXPECT_EQ(read_register_at(kSmuResponse), 0xffu);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(device_.transport_session_generation(), generation);

  retained.reset();
  write_register_at(kSmuMessage, 3);
  ASSERT_EQ(read_register_at(kSmuResponse), 1u);
  EXPECT_EQ(device_.transport_session_generation(), generation);
  ASSERT_NO_FATAL_FAILURE(configure_gart());
  ASSERT_NO_FATAL_FAILURE(submit_default_compute_queue());
}

TEST_F(GpuDeviceGfx1250Mes, ResetReturnsFailureWhileGartBindingIsRetained) {
  constexpr uint64_t kScratchRegister = (0xa000 + 0x2040) * sizeof(uint32_t);
  write_register_at(kScratchRegister, 0x12345678);
  const rocjitsu::amdgpu::AddressSpaceHandle gart = soc_.gpu_vm().gart_address_space();
  std::optional<rocjitsu::amdgpu::GpuVmBindingLease> binding = soc_.gpu_vm().retain_binding(gart);
  ASSERT_TRUE(binding);
  const uint64_t generation = device_.transport_session_generation();
  const uint64_t translation_epoch = soc_.gpu_vm().lookup(gart)->translation_epoch;
  util::StringDiagnostic diagnostic;
  util::Result result;
  result = device_.reset(simdojo::ResetKind::FunctionLevel, diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_EQ(diagnostic.message(), "VMID-0 GART binding could not be cleared");
  EXPECT_EQ(soc_.gpu_vm().lookup(gart)->translation_epoch, translation_epoch);
  EXPECT_EQ(read_register_at(kScratchRegister), 0x12345678u);
  EXPECT_NE(device_.transport_session_generation(), generation);
  EXPECT_NE(device_.transport_session_generation(), 0u);
  binding.reset();
  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(read_register_at(kScratchRegister), 0u);
}

TEST_F(GpuDeviceGfx1250Mes, ResetReturnsFailureAfterPartialQueueTeardown) {
  constexpr uint64_t kScratchRegister = (0xa000 + 0x2040) * sizeof(uint32_t);
  write_register_at(kScratchRegister, 0x12345678);
  const std::optional<rocjitsu::amdgpu::AddressSpaceHandle> address_space =
      submit_sdma_queue(3, 0x4808, 0x20000, 0x21000, 0x22000, 0x30000);
  ASSERT_TRUE(address_space);
  ASSERT_TRUE(soc_.gpu_vm().retain_queue(*address_space));
  const uint64_t generation = device_.transport_session_generation();
  util::StringDiagnostic diagnostic;
  util::Result result;
  result = device_.reset(simdojo::ResetKind::FunctionLevel, diagnostic.emitter());
  EXPECT_TRUE(result.failed());
  EXPECT_EQ(diagnostic.message(), "PCI queue state could not be cleared");
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(read_register_at(kScratchRegister), 0x12345678u);
  EXPECT_NE(device_.transport_session_generation(), generation);
  EXPECT_NE(device_.transport_session_generation(), 0u);
  EXPECT_TRUE(soc_.gpu_vm().release_queue(*address_space));
}

TEST_F(GpuDeviceGfx1250Mes, ResetDropsDoorbellsQueuedInTheSameTransportGeneration) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-reset-doorbell-"));
  auto created = rocjitsu::StatisticsSession::create(
      {.enabled = true, .directory = temporary.path()}, "node", "functional");
  ASSERT_TRUE(created.succeeded());
  auto session = std::move(created).value();
  soc_.set_statistics(session, 0);
  session->value.mark_run_complete();
  store_dword(kRingPhysical, 0x00040001);
  store_qword(kRingPhysical + 50 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 52 * 4, 1);

  const uint64_t generation = device_.transport_session_generation();
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  ASSERT_NE(device_.transport_session_generation(), generation);
  device_.drain_doorbell_inbox_for_test();

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u)
      << "pre-reset semantic work crossed the reset epoch";
  session->value.finish();
  std::ifstream input(session->value.output_path());
  const std::string output{std::istreambuf_iterator<char>(input), {}};
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
}

TEST_F(GpuDeviceGfx1250Mes, LostConnectionKeepsCancelledPm4WorkIncomplete) {
  rocjitsu::test::ScopedTempDirectory temporary;
  ASSERT_TRUE(temporary.initialize("rocjitsu-stats-reset-pm4-"));
  auto created = rocjitsu::StatisticsSession::create(
      {.enabled = true, .directory = temporary.path()}, "node", "functional");
  ASSERT_TRUE(created.succeeded());
  auto session = std::move(created).value();
  soc_.set_statistics(session, 0);
  ASSERT_NO_FATAL_FAILURE(submit_default_compute_queue());
  constexpr uint32_t kQueueId = uint32_t{1} << 31;
  command_processor_.set_queue_debug_suspended(kQueueId, 3, true);
  ASSERT_TRUE(command_processor_.queue_debug_suspended_for_test(kQueueId, 3));
  store_dword(kDefaultComputeRingPhysical, 0x80000000);
  auto doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{1});
  ring_doorbell(kDefaultComputeDoorbell, doorbell);
  ASSERT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u);
  ASSERT_FALSE(command_processor_.has_pending_aql_dispatch_work());

  ASSERT_TRUE(device_.reset(simdojo::ResetKind::LostConnection).succeeded());
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);
  session->value.mark_run_complete();
  session->value.finish();
  std::ifstream input(session->value.output_path());
  const std::string output{std::istreambuf_iterator<char>(input), {}};
  EXPECT_NE(output.find("\"record\":\"session_end\",\"complete\":false"), std::string::npos);
}

TEST_F(GpuDeviceGfx1250Mes, MesInitializationRewalksAfterReset) {
  const uint64_t before = device_.transport_session_generation();
  ASSERT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_NE(device_.transport_session_generation(), before);

  configure_gart();
  submit_default_compute_queue();
}

TEST_F(GpuDeviceGfx1250Mes, RetainsADoorbellQueuedWhileAnEarlierNotificationIsDraining) {
  store_dword(kRingPhysical, 0x00040001);
  store_qword(kRingPhysical + 50 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 52 * 4, 1);

  constexpr uint64_t kQuery = kRingPhysical + 64 * 4;
  store_dword(kQuery, 0x000400b1);
  store_qword(kQuery + 2 * 4, kRingFenceGpu);
  store_qword(kQuery + 4 * 4, 7);

  transport_.block_next_read_at(kRingPhysical);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);

  auto draining =
      std::async(std::launch::async, [this]() { device_.drain_doorbell_inbox_for_test(); });
  const bool blocked = transport_.wait_for_blocked_read(std::chrono::seconds(1));
  if (!blocked) {
    transport_.release_read();
  }
  ASSERT_TRUE(blocked);

  doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);
  transport_.release_read();
  EXPECT_EQ(draining.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  draining.get();

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 7u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u)
      << "a notification accepted during a drain was lost";
}

TEST_F(GpuDeviceGfx1250Mes, ResetWaitsForAnAdmittedDoorbellObserver) {
  store_dword(kRingPhysical, 0x00040001);
  store_qword(kRingPhysical + 50 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 52 * 4, 1);

  transport_.block_next_read_at(kRingPhysical);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);

  auto draining =
      std::async(std::launch::async, [this]() { device_.drain_doorbell_inbox_for_test(); });
  const bool blocked = transport_.wait_for_blocked_read(std::chrono::seconds(1));
  if (!blocked) {
    transport_.release_read();
  }
  ASSERT_TRUE(blocked);
  auto resetting = std::async(std::launch::async, [this]() {
    EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  });

  EXPECT_EQ(resetting.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout)
      << "reset did not wait for the admitted observer";
  transport_.release_read();
  EXPECT_EQ(draining.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  EXPECT_EQ(resetting.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  draining.get();
  resetting.get();
}

TEST_F(GpuDeviceGfx1250Mes, ShutdownWaitsForAdmittedDoorbellObserver) {
  store_dword(kRingPhysical, 0x00040001);
  store_qword(kRingPhysical + 50 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 52 * 4, 1);

  transport_.block_next_read_at(kRingPhysical);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);

  auto draining =
      std::async(std::launch::async, [this]() { device_.drain_doorbell_inbox_for_test(); });
  const bool blocked = transport_.wait_for_blocked_read(std::chrono::seconds(1));
  if (!blocked) {
    transport_.release_read();
  }
  ASSERT_TRUE(blocked);
  auto shutting_down =
      std::async(std::launch::async, [this]() { return device_.shutdown_frontend(); });

  EXPECT_EQ(shutting_down.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout)
      << "shutdown did not wait for the admitted observer";
  transport_.release_read();
  EXPECT_EQ(draining.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  EXPECT_EQ(shutting_down.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  draining.get();
  EXPECT_TRUE(shutting_down.get());
}

TEST_F(GpuDeviceGfx1250Mes, HonorsTheAlignedStatusInSetHardwareResourcesOne) {
  // The second-generation resource packet puts its first 64-bit member after
  // a four-byte header, so the ABI inserts one dword of padding before status.
  store_dword(kRingPhysical, 0x00040131);
  store_qword(kRingPhysical + 2 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 4 * 4, 1);

  constexpr uint64_t kQuery = kRingPhysical + 64 * 4;
  store_dword(kQuery, 0x000400b1);
  store_qword(kQuery + 2 * 4, kRingFenceGpu);
  store_qword(kQuery + 4 * 4, 8);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, doorbell);

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 8u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);
}

TEST_F(GpuDeviceGfx1250Mes, InvalidatingAPasidDoesNotTargetAnUnownedRoutedVmid) {
  constexpr uint32_t kPasid = 5;
  auto access = std::make_shared<AlwaysAvailableAddressSpace>();
  const rocjitsu::amdgpu::AddressSpaceHandle address_space =
      soc_.gpu_vm().register_translated(kPasid, access, access);
  ASSERT_TRUE(address_space);
  const uint64_t old_epoch = soc_.gpu_vm().lookup(address_space)->translation_epoch;

  // INV_TLBS puts its API status at dword 2 and the packed selector at dword 6.
  // inv_sel=0 selects a PASID; inv_sel_id occupies the high 16 bits.
  store_dword(kRingPhysical, 0x00040141);
  store_qword(kRingPhysical + 2 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 4 * 4, 0x31);
  store_dword(kRingPhysical + 6 * 4, kPasid << 16);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, doorbell);

  ASSERT_TRUE(soc_.gpu_vm().lookup(address_space));
  EXPECT_EQ(soc_.gpu_vm().lookup(address_space)->translation_epoch, old_epoch);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
}

TEST_F(GpuDeviceGfx1250Mes, UpdatingRootPreservesAddressSpaceIdentityAndRedirectsExistingQueues) {
  constexpr uint32_t kPasid = 3;
  constexpr uint64_t kProcessContext = 0x12345000;
  constexpr uint64_t kVirtualAddress = 0x10000;
  constexpr uint64_t kRootA = 0x30000;
  constexpr uint64_t kPdb2A = 0x31000;
  constexpr uint64_t kPdb1A = 0x32000;
  constexpr uint64_t kPdb0A = 0x33000;
  constexpr uint64_t kPtbA = 0x34000;
  constexpr uint64_t kRootB = 0x35000;
  constexpr uint64_t kPdb2B = 0x36000;
  constexpr uint64_t kPdb1B = 0x37000;
  constexpr uint64_t kPdb0B = 0x38000;
  constexpr uint64_t kPtbB = 0x39000;
  constexpr uint64_t kPhysicalA = 0x2a0000;
  constexpr uint64_t kPhysicalB = 0x2b0000;

  const auto program_root = [&](uint64_t root, uint64_t pdb2, uint64_t pdb1, uint64_t pdb0,
                                uint64_t ptb, uint64_t physical) {
    store_vram_qword(root, pdb2 | 1);
    store_vram_qword(pdb2, pdb1 | 1);
    store_vram_qword(pdb1, pdb0 | 1);
    store_vram_qword(pdb0, ptb | 1);
    store_vram_qword(ptb + 0x10 * sizeof(uint64_t), physical | kGfx12SystemLeafPteFlags);
  };
  program_root(kRootA, kPdb2A, kPdb1A, kPdb0A, kPtbA, kPhysicalA);
  program_root(kRootB, kPdb2B, kPdb1B, kPdb0B, kPtbB, kPhysicalB);
  store_dword(kPhysicalA, 0xaaaaaaaa);
  store_dword(kPhysicalB, 0xbbbbbbbb);

  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 1 * 4, kPasid);
  store_qword(kRingPhysical + 2 * 4, kRootA);
  store_qword(kRingPhysical + 10 * 4, kProcessContext);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 1);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 0);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kVirtualAddress >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kVirtualAddress >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kVirtualAddress));
  store_dword(kSchedulerMqdPhysical + 140 * 4, static_cast<uint32_t>(kVirtualAddress >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x900);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, doorbell);
  const std::optional<rocjitsu::amdgpu::AddressSpaceHandle> address_space =
      soc_.mes_engine()->process_address_space_for_test(kPasid);
  ASSERT_TRUE(address_space);
  const uint64_t old_epoch = soc_.gpu_vm().lookup(*address_space)->translation_epoch;
  std::array<std::byte, sizeof(uint32_t)> value{};
  ASSERT_EQ(soc_.gpu_vm().read(*address_space, kVirtualAddress, value),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(std::bit_cast<uint32_t>(value), 0xaaaaaaaau);

  constexpr uint64_t kUpdate = kRingPhysical + 64 * 4;
  store_dword(kUpdate, 0x000400f1);
  store_qword(kUpdate + 2 * 4, kRootB);
  store_qword(kUpdate + 4 * 4, kProcessContext);
  store_qword(kUpdate + 6 * 4, kRingFenceGpu);
  store_qword(kUpdate + 8 * 4, 0x44);

  doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, doorbell);

  ASSERT_TRUE(soc_.gpu_vm().lookup(*address_space));
  EXPECT_EQ(soc_.gpu_vm().lookup(*address_space)->translation_epoch, old_epoch + 1);
  ASSERT_EQ(soc_.gpu_vm().read(*address_space, kVirtualAddress, value),
            rocjitsu::amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(std::bit_cast<uint32_t>(value), 0xbbbbbbbbu);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0x44u);
}

TEST_F(GpuDeviceGfx1250Mes, RemoveQueueStopsAFormerSchedulerDoorbell) {
  // Map a scheduler queue, then remove the same doorbell in the following MES
  // frame. The remove API carries the doorbell in dword units.
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  constexpr uint64_t kRemove = kRingPhysical + 64 * 4;
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + 1 * 4, 0x58 / sizeof(uint32_t));
  store_qword(kRemove + 6 * 4, kRingFenceGpu);
  store_qword(kRemove + 8 * 4, 2);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 2u);

  EXPECT_EQ(soc_.mes_engine()->active_queues(), 0u);

  store_dword(kSchedulerRingPhysical, 0x000400b1);
  store_qword(kSchedulerRingPhysical + 2 * 4, kSchedulerApiStatusGpu);
  store_qword(kSchedulerRingPhysical + 4 * 4, 3);
  auto scheduler_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x58, scheduler_doorbell);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);
}

TEST_F(GpuDeviceGfx1250Mes, RetriesRemoveQueueCompletionWithoutReplayingRemoval) {
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  constexpr uint64_t kRemove = kRingPhysical + 64 * 4;
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + 1 * 4, 0x58 / sizeof(uint32_t));
  store_qword(kRemove + 6 * 4, kRingFenceGpu);
  store_qword(kRemove + 8 * 4, 2);

  store_dword(kSchedulerRingPhysical, 0x000400b1);
  store_qword(kSchedulerRingPhysical + 2 * 4, kSchedulerApiStatusGpu);
  store_qword(kSchedulerRingPhysical + 4 * 4, 3);

  transport_.clear_writes();
  transport_.fail_next_write(kRingFencePhysical, simdojo::DmaAccessOutcome::Unavailable);
  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);

  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u)
      << "the transient completion failure required another guest doorbell";
  EXPECT_EQ(
      std::ranges::count_if(transport_.writes(),
                            [](const auto &write) { return write.first == kRingFencePhysical; }),
      1u);

  auto scheduler_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x58, scheduler_doorbell);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u)
      << "retry replayed the already-committed REMOVE_QUEUE semantic";
}

TEST_F(GpuDeviceGfx1250Mes, RejectsUnsupportedGraphicsQueueWithoutChangingCoreState) {
  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 28 * sizeof(uint32_t), 0);
  store_qword(kRingPhysical + 38 * sizeof(uint32_t), kApiStatusGpu);
  store_qword(kRingPhysical + 40 * sizeof(uint32_t), 1);

  auto doorbell = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(uint64_t{64});
  ring_doorbell(0x60, doorbell);

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 0u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
}

TEST_F(GpuDeviceGfx1250Mes, RetriesUnavailableAddQueueMqdBeforeCommittingTheQueue) {
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  constexpr uint64_t kMqdFirstDword = 130;
  transport_.fail_next_read(kSchedulerMqdPhysical + kMqdFirstDword * sizeof(uint32_t),
                            simdojo::DmaAccessOutcome::Unavailable);
  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 0u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u)
      << "the transient MQD read required another guest doorbell";

  store_dword(kSchedulerRingPhysical, 0x000400b1);
  store_qword(kSchedulerRingPhysical + 2 * 4, kSchedulerApiStatusGpu);
  store_qword(kSchedulerRingPhysical + 4 * 4, 3);
  auto scheduler_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x58, scheduler_doorbell);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 3u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u);
}

TEST_F(GpuDeviceGfx1250Mes, RetriesRemoveQueueReadPointerWithoutReplayingRemovalOrCompletion) {
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  constexpr uint64_t kRemove = kRingPhysical + 64 * 4;
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + 1 * 4, 0x58 / sizeof(uint32_t));
  store_qword(kRemove + 6 * 4, kRingFenceGpu);
  store_qword(kRemove + 8 * 4, 2);

  transport_.clear_writes();
  transport_.fail_next_write(kReadPointerPhysical, simdojo::DmaAccessOutcome::Unavailable);
  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);

  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);
  EXPECT_EQ(
      std::ranges::count_if(transport_.writes(),
                            [](const auto &write) { return write.first == kRingFencePhysical; }),
      1u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u)
      << "the transient read-pointer failure required another guest doorbell";
  EXPECT_EQ(
      std::ranges::count_if(transport_.writes(),
                            [](const auto &write) { return write.first == kRingFencePhysical; }),
      1u)
      << "retry replayed an already-published completion";
}

TEST_F(GpuDeviceGfx1250Mes, TerminalRemoveQueueCompletionFailureDoesNotRetryOrReplayRemoval) {
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  constexpr uint64_t kRemove = kRingPhysical + 64 * 4;
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + 1 * 4, 0x58 / sizeof(uint32_t));
  store_qword(kRemove + 6 * 4, kRingFenceGpu);
  store_qword(kRemove + 8 * 4, 2);

  transport_.clear_writes();
  transport_.fail_next_write(kRingFencePhysical, simdojo::DmaAccessOutcome::Faulted);
  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u)
      << "a terminal completion failure was retried";

  ring_doorbell(0x60, mes_doorbell);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u)
      << "a terminal journal replayed the committed REMOVE_QUEUE semantic";

  store_dword(kSchedulerRingPhysical, 0x000400b1);
  store_qword(kSchedulerRingPhysical + 2 * 4, kSchedulerApiStatusGpu);
  store_qword(kSchedulerRingPhysical + 4 * 4, 3);
  auto scheduler_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x58, scheduler_doorbell);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u)
      << "REMOVE_QUEUE did not commit before its terminal completion failure";
}

TEST_F(GpuDeviceGfx1250Mes, ResetInvalidatesScheduledRemoveQueueRetry) {
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  constexpr uint64_t kRemove = kRingPhysical + 64 * 4;
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + 1 * 4, 0x58 / sizeof(uint32_t));
  store_qword(kRemove + 6 * 4, kRingFenceGpu);
  store_qword(kRemove + 8 * 4, 2);

  transport_.fail_next_write(kRingFencePhysical, simdojo::DmaAccessOutcome::Unavailable);
  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u)
      << "a retry scheduled before reset crossed the reset epoch";
}

TEST_F(GpuDeviceGfx1250Mes, MapsAndExecutesTheSchedulerQueueCreatedByAddQueue) {
  // ADD_QUEUE maps the scheduler queue from its MQD. Its status follows the
  // queue metadata at dword 38.
  store_dword(kRingPhysical, 0x00040021);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 3);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kSchedulerReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4,
              static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, 0x40000058);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  constexpr uint64_t kQuery = kRingPhysical + 64 * 4;
  store_dword(kQuery, 0x000400b1);
  store_qword(kQuery + 2 * 4, kRingFenceGpu);
  store_qword(kQuery + 4 * 4, 9);

  // Queue the scheduler work before ADD_QUEUE has been observed. FIFO delivery
  // is load-bearing: reversing or coalescing these notifications would ring an
  // unmapped scheduler queue and lose its work.
  store_dword(kSchedulerRingPhysical, 0x00040001);
  store_qword(kSchedulerRingPhysical + 50 * 4, kSchedulerApiStatusGpu);
  store_qword(kSchedulerRingPhysical + 52 * 4, 1);

  constexpr uint64_t kSchedulerQuery = kSchedulerRingPhysical + 64 * 4;
  store_dword(kSchedulerQuery, 0x000400b1);
  store_qword(kSchedulerQuery + 2 * 4, kSchedulerRingFenceGpu);
  store_qword(kSchedulerQuery + 4 * 4, 10);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60,
                               /*write=*/true),
            8);
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x58,
                               /*write=*/true),
            8);

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);

  device_.drain_doorbell_inbox_for_test();

  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 9u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 1u);
  EXPECT_EQ(transport_.dword_at(kSchedulerRingFencePhysical), 10u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 128u);
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 1u)
      << "MES-created queue state belongs to the SoC engine";
}

TEST_F(GpuDeviceGfx1250Mes, ExecutesTheFirmwareFreePm4ComputeRing) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * 4;
  constexpr uint64_t kComputeDoorbell = 0x900;
  constexpr uint64_t kComputeRingGpu = 0x10000;
  constexpr uint64_t kComputeReadPointerGpu = 0x11ff0;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kProcessPdb2 = 0x31000;
  constexpr uint64_t kProcessPdb1 = 0x32000;
  constexpr uint64_t kProcessPdb0 = 0x33000;
  constexpr uint64_t kProcessPtb = 0x34000;
  constexpr uint64_t kComputeRingPhysical = 0x290000;
  constexpr uint64_t kComputeSecondPagePhysical = 0x2a0000;

  write_register_at(kScratchRegister, 0xcafedead);

  // GC 12.1 uses five 9-bit page-table levels. The test queue spans virtual
  // pages 0x10 and 0x11, both backed by guest system memory.
  store_vram_qword(kProcessPageTable, kProcessPdb2 | 1);
  store_vram_qword(kProcessPdb2, kProcessPdb1 | 1);
  store_vram_qword(kProcessPdb1, kProcessPdb0 | 1);
  store_vram_qword(kProcessPdb0, kProcessPtb | 1);
  store_vram_qword(kProcessPtb + 0x10 * sizeof(uint64_t),
                   kComputeRingPhysical | kGfx12SystemLeafPteFlags);
  store_vram_qword(kProcessPtb + 0x11 * sizeof(uint64_t),
                   kComputeSecondPagePhysical | kGfx12SystemLeafPteFlags);

  // ADD_QUEUE classifies this MQD as a compute queue and maps its doorbell.
  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 1 * 4, 3);
  store_qword(kRingPhysical + 2 * 4, kProcessPageTable);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 1);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 0);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kComputeRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kComputeRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kComputeReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4, static_cast<uint32_t>(kComputeReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, kComputeDoorbell);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);

  constexpr uint64_t kQuery = kRingPhysical + 64 * 4;
  store_dword(kQuery, 0x000400b1);
  store_qword(kQuery + 2 * 4, kRingFenceGpu);
  store_qword(kQuery + 4 * 4, 11);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, doorbell);

  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 11u);

  // The driver self-test emits SET_UCONFIG_REG followed by special one-dword
  // NOPs until the compute ring reaches its 256-dword alignment.
  store_dword(kComputeRingPhysical, 0xc0017900);
  store_dword(kComputeRingPhysical + 4, 0x40);
  store_dword(kComputeRingPhysical + 8, 0xdeadbeef);
  for (uint32_t dword = 3; dword < 256; ++dword) {
    store_dword(kComputeRingPhysical + dword * sizeof(uint32_t), 0xffff1000);
  }

  auto split_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{256});
  ring_doorbell(kComputeDoorbell, split_doorbell);

  EXPECT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kComputeSecondPagePhysical + 0xff0), 256u);
}

TEST_F(GpuDeviceGfx1250Mes, RetriesComputeRingFetchWithoutReplayingCompletedPackets) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * 4;
  constexpr uint64_t kComputeDoorbell = 0x900;
  constexpr uint64_t kComputeRingGpu = 0x10000;
  constexpr uint64_t kComputeReadPointerGpu = 0x11ff0;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kProcessPdb2 = 0x31000;
  constexpr uint64_t kProcessPdb1 = 0x32000;
  constexpr uint64_t kProcessPdb0 = 0x33000;
  constexpr uint64_t kProcessPtb = 0x34000;
  constexpr uint64_t kComputeRingPhysical = 0x290000;
  constexpr uint64_t kComputeSecondPagePhysical = 0x2a0000;

  write_register_at(kScratchRegister, 0xcafedead);
  store_vram_qword(kProcessPageTable, kProcessPdb2 | 1);
  store_vram_qword(kProcessPdb2, kProcessPdb1 | 1);
  store_vram_qword(kProcessPdb1, kProcessPdb0 | 1);
  store_vram_qword(kProcessPdb0, kProcessPtb | 1);
  store_vram_qword(kProcessPtb + 0x10 * sizeof(uint64_t),
                   kComputeRingPhysical | kGfx12SystemLeafPteFlags);
  store_vram_qword(kProcessPtb + 0x11 * sizeof(uint64_t),
                   kComputeSecondPagePhysical | kGfx12SystemLeafPteFlags);

  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 1 * 4, 3);
  store_qword(kRingPhysical + 2 * 4, kProcessPageTable);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 1);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 130 * 4, 0);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kComputeRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kComputeRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kComputeReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4, static_cast<uint32_t>(kComputeReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, kComputeDoorbell);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);
  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);

  store_dword(kComputeRingPhysical, 0xc0017900);
  store_dword(kComputeRingPhysical + 4, 0x40);
  store_dword(kComputeRingPhysical + 8, 0xdeadbeef);
  for (uint32_t dword = 3; dword < 256; ++dword) {
    store_dword(kComputeRingPhysical + dword * sizeof(uint32_t), 0xffff1000);
  }

  // Let SET_UCONFIG_REG commit, then make the following NOP fetch unavailable.
  // The retry must resume at dword 3 instead of applying the register write twice.
  transport_.fail_next_read(kComputeRingPhysical + 3 * sizeof(uint32_t),
                            simdojo::DmaAccessOutcome::Unavailable);
  auto compute_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{256});
  ring_doorbell(kComputeDoorbell, compute_doorbell);
  EXPECT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kComputeSecondPagePhysical + 0xff0), 3u);

  constexpr uint32_t kAfterFirstPacketSentinel = 0x13579bdf;
  write_register_at(kScratchRegister, kAfterFirstPacketSentinel);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterFirstPacketSentinel)
      << "retry replayed an already-executed PM4 register write";
  EXPECT_EQ(transport_.dword_at(kComputeSecondPagePhysical + 0xff0), 256u);
}

TEST_F(GpuDeviceGfx1250Mes, RetriesComputeReadPointerWithoutReplayingRegisterWrites) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * 4;
  constexpr uint64_t kComputeDoorbell = 0x900;
  constexpr uint64_t kComputeRingGpu = 0x10000;
  constexpr uint64_t kComputeReadPointerGpu = 0x11ff0;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kProcessPdb2 = 0x31000;
  constexpr uint64_t kProcessPdb1 = 0x32000;
  constexpr uint64_t kProcessPdb0 = 0x33000;
  constexpr uint64_t kProcessPtb = 0x34000;
  constexpr uint64_t kComputeRingPhysical = 0x290000;
  constexpr uint64_t kComputeSecondPagePhysical = 0x2a0000;
  constexpr uint32_t kAfterExecutionSentinel = 0x13579bdf;

  store_vram_qword(kProcessPageTable, kProcessPdb2 | 1);
  store_vram_qword(kProcessPdb2, kProcessPdb1 | 1);
  store_vram_qword(kProcessPdb1, kProcessPdb0 | 1);
  store_vram_qword(kProcessPdb0, kProcessPtb | 1);
  store_vram_qword(kProcessPtb + 0x10 * sizeof(uint64_t),
                   kComputeRingPhysical | kGfx12SystemLeafPteFlags);
  store_vram_qword(kProcessPtb + 0x11 * sizeof(uint64_t),
                   kComputeSecondPagePhysical | kGfx12SystemLeafPteFlags);

  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 1 * 4, 3);
  store_qword(kRingPhysical + 2 * 4, kProcessPageTable);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 1);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 130 * 4, 0);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kComputeRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kComputeRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kComputeReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4, static_cast<uint32_t>(kComputeReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, kComputeDoorbell);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);
  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);

  store_dword(kComputeRingPhysical, 0xc0017900);
  store_dword(kComputeRingPhysical + 4, 0x40);
  store_dword(kComputeRingPhysical + 8, 0xdeadbeef);
  for (uint32_t dword = 3; dword < 256; ++dword) {
    store_dword(kComputeRingPhysical + dword * sizeof(uint32_t), 0xffff1000);
  }

  transport_.fail_next_write(kComputeSecondPagePhysical + 0xff0,
                             simdojo::DmaAccessOutcome::Unavailable);
  auto compute_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{256});
  ring_doorbell(kComputeDoorbell, compute_doorbell);
  ASSERT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  ASSERT_EQ(transport_.dword_at(kComputeSecondPagePhysical + 0xff0), 0u);

  write_register_at(kScratchRegister, kAfterExecutionSentinel);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterExecutionSentinel)
      << "retry replayed an already-executed PM4 register write";
  EXPECT_EQ(transport_.dword_at(kComputeSecondPagePhysical + 0xff0), 256u);
}

TEST_F(GpuDeviceGfx1250Mes, DefersComputeQueueRemovalUntilCommittedProgressIsPublished) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * 4;
  constexpr uint64_t kComputeDoorbell = 0x900;
  constexpr uint64_t kComputeRingGpu = 0x10000;
  constexpr uint64_t kComputeReadPointerGpu = 0x11ff0;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kProcessPdb2 = 0x31000;
  constexpr uint64_t kProcessPdb1 = 0x32000;
  constexpr uint64_t kProcessPdb0 = 0x33000;
  constexpr uint64_t kProcessPtb = 0x34000;
  constexpr uint64_t kComputeRingPhysical = 0x290000;
  constexpr uint64_t kComputeSecondPagePhysical = 0x2a0000;
  constexpr uint64_t kComputeReadPointerPhysical = kComputeSecondPagePhysical + 0xff0;
  constexpr uint32_t kAfterExecutionSentinel = 0x13579bdf;

  store_vram_qword(kProcessPageTable, kProcessPdb2 | 1);
  store_vram_qword(kProcessPdb2, kProcessPdb1 | 1);
  store_vram_qword(kProcessPdb1, kProcessPdb0 | 1);
  store_vram_qword(kProcessPdb0, kProcessPtb | 1);
  store_vram_qword(kProcessPtb + 0x10 * sizeof(uint64_t),
                   kComputeRingPhysical | kGfx12SystemLeafPteFlags);
  store_vram_qword(kProcessPtb + 0x11 * sizeof(uint64_t),
                   kComputeSecondPagePhysical | kGfx12SystemLeafPteFlags);

  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 1 * 4, 3);
  store_qword(kRingPhysical + 2 * 4, kProcessPageTable);
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 1);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 130 * 4, 0);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kComputeRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kComputeRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kComputeReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4, static_cast<uint32_t>(kComputeReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, kComputeDoorbell);
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);
  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(soc_.mes_engine()->active_queues(), 1u);

  store_dword(kComputeRingPhysical, 0xc0017900);
  store_dword(kComputeRingPhysical + 4, 0x40);
  store_dword(kComputeRingPhysical + 8, 0xdeadbeef);
  transport_.fail_next_write(kComputeReadPointerPhysical, simdojo::DmaAccessOutcome::Unavailable);
  auto compute_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{3});
  ring_doorbell(kComputeDoorbell, compute_doorbell);
  ASSERT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  ASSERT_EQ(transport_.dword_at(kComputeReadPointerPhysical), 0u);

  write_register_at(kScratchRegister, kAfterExecutionSentinel);
  constexpr uint64_t kRemove = kRingPhysical + 64 * sizeof(uint32_t);
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + sizeof(uint32_t), kComputeDoorbell / sizeof(uint32_t));
  store_qword(kRemove + 6 * sizeof(uint32_t), kRingFenceGpu);
  store_qword(kRemove + 8 * sizeof(uint32_t), 2);

  // Keep the PM4 cursor publication blocked while REMOVE_QUEUE is attempted.
  // The registry must leave the same queue handle live until that publication
  // completes, rather than destroying the only state that prevents replay.
  transport_.fail_next_write(kComputeReadPointerPhysical, simdojo::DmaAccessOutcome::Unavailable);
  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 1u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kComputeReadPointerPhysical), 0u);
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterExecutionSentinel)
      << "queue removal replayed a committed PM4 register write";

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kComputeReadPointerPhysical), 3u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 0u);
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterExecutionSentinel)
      << "publishing and removing the queue replayed its committed packet";
}

TEST_F(GpuDeviceGfx1250Mes, PermanentPm4CursorFaultMakesRemoveQueueTerminalUntilReset) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * sizeof(uint32_t);
  constexpr uint32_t kAfterExecutionSentinel = 0x13579bdf;

  submit_default_compute_queue();

  store_dword(kDefaultComputeRingPhysical, 0xc0017900);
  store_dword(kDefaultComputeRingPhysical + sizeof(uint32_t), 0x40);
  store_dword(kDefaultComputeRingPhysical + 2 * sizeof(uint32_t), 0xdeadbeef);
  transport_.fail_next_write(kDefaultComputeReadPointerPhysical,
                             simdojo::DmaAccessOutcome::Faulted);
  auto compute_doorbell = std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(uint32_t{3});
  ring_doorbell(kDefaultComputeDoorbell, compute_doorbell);
  ASSERT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  ASSERT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u);

  write_register_at(kScratchRegister, kAfterExecutionSentinel);
  constexpr uint64_t kRemove = kRingPhysical + 64 * sizeof(uint32_t);
  store_dword(kRemove, 0x00040031);
  store_dword(kRemove + sizeof(uint32_t), kDefaultComputeDoorbell / sizeof(uint32_t));
  store_qword(kRemove + 6 * sizeof(uint32_t), kRingFenceGpu);
  store_qword(kRemove + 8 * sizeof(uint32_t), 2);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 1u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 1u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 1u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u)
      << "a permanently faulted PM4 cursor publication was retried";
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterExecutionSentinel)
      << "failed graceful removal replayed the committed PM4 packet";

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 0u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);
}

TEST_F(GpuDeviceGfx1250Mes, ResetForceCancelsPm4QueueWithPendingCursorPublication) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * sizeof(uint32_t);
  constexpr uint32_t kAfterResetSentinel = 0x13579bdf;

  submit_default_compute_queue();

  store_dword(kDefaultComputeRingPhysical, 0xc0017900);
  store_dword(kDefaultComputeRingPhysical + sizeof(uint32_t), 0x40);
  store_dword(kDefaultComputeRingPhysical + 2 * sizeof(uint32_t), 0xdeadbeef);
  transport_.fail_next_write(kDefaultComputeReadPointerPhysical,
                             simdojo::DmaAccessOutcome::Unavailable);
  auto compute_doorbell = std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(uint32_t{3});
  ring_doorbell(kDefaultComputeDoorbell, compute_doorbell);
  ASSERT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  ASSERT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u);

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 0u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);

  write_register_at(kScratchRegister, kAfterResetSentinel);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u)
      << "reset published a cursor that force cancellation discarded";
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterResetSentinel)
      << "a scheduled PM4 retry invoked a frontend callback after reset";

  configure_gart();
  submit_default_compute_queue();
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 1u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 1u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 1u);
}

TEST_F(GpuDeviceGfx1250Mes, ShutdownForceCancelsPm4StateBeforeDetachingFrontendCallbacks) {
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * sizeof(uint32_t);
  constexpr uint32_t kAfterExecutionSentinel = 0x13579bdf;

  submit_default_compute_queue();

  store_dword(kDefaultComputeRingPhysical, 0xc0017900);
  store_dword(kDefaultComputeRingPhysical + sizeof(uint32_t), 0x40);
  store_dword(kDefaultComputeRingPhysical + 2 * sizeof(uint32_t), 0xdeadbeef);
  transport_.fail_next_write(kDefaultComputeReadPointerPhysical,
                             simdojo::DmaAccessOutcome::Unavailable);
  auto compute_doorbell = std::bit_cast<std::array<std::byte, sizeof(uint32_t)>>(uint32_t{3});
  ring_doorbell(kDefaultComputeDoorbell, compute_doorbell);
  ASSERT_EQ(read_register_at(kScratchRegister), 0xdeadbeefu);
  ASSERT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u);

  write_register_at(kScratchRegister, kAfterExecutionSentinel);
  ASSERT_TRUE(device_.shutdown_frontend());
  EXPECT_EQ(soc_.mes_engine()->active_queues(), 0u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(command_processor_.registered_pm4_queue_count_for_test(), 0u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kDefaultComputeReadPointerPhysical), 0u)
      << "shutdown published a cursor that force cancellation discarded";
  EXPECT_EQ(read_register_at(kScratchRegister), kAfterExecutionSentinel)
      << "a scheduled PM4 retry invoked a frontend callback after shutdown";

  rocjitsu::GpuPciDevice replacement("replacement", gfx1250_spec(), &trace_, &soc_);
  ASSERT_TRUE(replacement.usable());
  ASSERT_TRUE(replacement.attach_transport(&attached_));
  EXPECT_TRUE(replacement.detach_transport(&attached_));
}

TEST_F(GpuDeviceGfx1250Mes, TranslatedComputeBackingFaultReachesTheGuestAtTheProcessAddress) {
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr uint32_t kPasid = 3;
  constexpr uint64_t kGpuAddress = kDefaultComputeRingGpu + 0x808;
  constexpr uint64_t kBacking = kDefaultComputeRingPhysical + 0x808;
  submit_default_compute_queue(/*aql=*/true);
  const auto handle = soc_.mes_engine()->process_address_space_for_test(kPasid);
  ASSERT_TRUE(handle);
  const auto access = soc_.gpu_vm().snapshot(*handle);
  ASSERT_TRUE(access);
  enable_interrupt_ring();

  const auto bytes = std::bit_cast<std::array<std::byte, 8>>(uint64_t{0x1c});
  transport_.fail_next_write(kBacking, simdojo::DmaAccessOutcome::Unavailable);
  EXPECT_EQ(access->write(kGpuAddress, bytes), VmAccessOutcome::Unavailable);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_TRUE(transport_.triggered().empty());

  transport_.fail_next_write(kBacking, simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(access->write(kGpuAddress, bytes), VmAccessOutcome::Faulted);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 32u);
  EXPECT_EQ(transport_.triggered(), (std::vector<uint32_t>{0}));
  EXPECT_EQ(transport_.dword_at(kInterruptRing) & 0xffffu, 0x001bu);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 12) & 0xffffu, kPasid);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 16), kGpuAddress >> 12);

  // Atomic loads use a distinct translated path. Fault the backing of the
  // adjacent GPU page and check the second interrupt's address independently.
  constexpr uint64_t kAtomicGpuAddress = kGpuAddress + 0x1000;
  transport_.fail_next_read(kDefaultComputeSecondPagePhysical + 0x808,
                            simdojo::DmaAccessOutcome::Faulted);
  EXPECT_EQ(access->atomic_load(kAtomicGpuAddress, sizeof(uint64_t)).outcome,
            VmAccessOutcome::Faulted);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 64u);
  EXPECT_EQ(transport_.triggered(), (std::vector<uint32_t>{0, 0}));
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 32 + 16), kAtomicGpuAddress >> 12);
}

TEST_F(GpuDeviceGfx1250Mes, SdmaCopyToUnmappedPageReportsFaultWithoutSignalingCompletion) {
  constexpr uint32_t kPasid = 0x123;
  constexpr uint32_t kDoorbell = 0x4808;
  constexpr uint32_t kQueuePage = 0x20000;
  constexpr uint32_t kSource = kQueuePage + 0x1000;
  constexpr uint64_t kQueuePhysical = 0x2b0000;
  constexpr uint64_t kDestination = 0x7e9f66400000;
  constexpr uint32_t kReadPointerOffset = 0x80;
  constexpr uint32_t kWritePointerOffset = 0x88;
  constexpr uint32_t kSignalOffset = 0x90;
  constexpr uint32_t kFenceOffset = 0x98;

  // Map the queue metadata and the entire source page in this PASID's VM.
  map_sdma_queue_page(kQueuePage, kQueuePhysical);
  store_vram_qword(kDefaultProcessPtb + (kSource >> 12) * sizeof(uint64_t),
                   (kQueuePhysical + 0x1000) | kGfx12SystemLeafPteFlags);
  ASSERT_TRUE(submit_sdma_queue(kPasid, kDoorbell, kQueuePage, kQueuePage + kReadPointerOffset,
                                kQueuePage + kWritePointerOffset, kDefaultProcessPageTable));

  enable_interrupt_ring();

  // GFX1250 COPY_LINEAR with an inline signal decrement, followed by FENCE.
  const std::array<uint32_t, 12> copy = {0x80000001,
                                         4095,
                                         0,
                                         kSource,
                                         0,
                                         static_cast<uint32_t>(kDestination),
                                         static_cast<uint32_t>(kDestination >> 32),
                                         0x70,
                                         kQueuePage + kSignalOffset,
                                         0,
                                         1,
                                         0};
  const std::array<uint32_t, 4> fence = {5, kQueuePage + kFenceOffset, 0, 0xdeadbeef};
  transport_.store_value(kQueuePhysical, copy);
  transport_.store_value(kQueuePhysical + sizeof(copy), fence);
  store_qword(kQueuePhysical + kSignalOffset, 1);
  ring_doorbell(kDoorbell, sizeof(copy) + sizeof(fence));

  // The SDMA worker publishes the read pointer and the PCI owner delivers the IRQ.
  ASSERT_TRUE(drain_until([&] {
    return transport_.dword_at(kQueuePhysical + kReadPointerOffset) != 0 &&
           !transport_.triggered().empty();
  }));
  EXPECT_EQ(transport_.dword_at(kQueuePhysical + kReadPointerOffset), sizeof(copy));
  EXPECT_EQ(transport_.dword_at(kQueuePhysical + kSignalOffset), 1u);
  EXPECT_EQ(transport_.dword_at(kQueuePhysical + kFenceOffset), 0u);
  EXPECT_EQ(transport_.triggered(), (std::vector<uint32_t>{0}));
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 32u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing) & 0xffffu, 0x001bu); // UTCL2 VM fault
  EXPECT_EQ((transport_.dword_at(kInterruptRing) >> 24) & 0xfu, 3u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 12) & 0xffffu, kPasid);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 16), static_cast<uint32_t>(kDestination >> 12));
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 20), (kDestination >> 44) & 0xf);
}

TEST_F(GpuDeviceGfx1250Mes, FusedSdmaCounterWriteFaultRetiresCopyAndReportsSignalAddress) {
  constexpr uint32_t kPasid = 0x123;
  constexpr uint32_t kDoorbell = 0x4808;
  constexpr uint32_t kPage = 0x20000;
  constexpr uint64_t kPhysical = 0x2b0000;
  constexpr uint32_t kRptr = 0x80;
  constexpr uint32_t kWptr = 0x88;
  constexpr uint32_t kSource = 0x90;
  constexpr uint32_t kDestination = 0x94;
  constexpr uint32_t kCounter = 0x1098;
  map_sdma_queue_page(kPage, kPhysical);
  store_vram_qword(kDefaultProcessPtb + ((kPage >> 12) + 1) * sizeof(uint64_t),
                   (kPhysical + 0x1000) | kGfx12SystemLeafPteFlags);
  ASSERT_TRUE(submit_sdma_queue(kPasid, kDoorbell, kPage, kPage + kRptr, kPage + kWptr,
                                kDefaultProcessPageTable));
  enable_interrupt_ring();

  // The transport accepts the counter load but rejects its compare/exchange.
  const std::array<uint32_t, 12> copy = {
      0x80000001, 3, 0, kPage + kSource, 0, kPage + kDestination, 0, 0x6f, kPage + kCounter,
      0,          1, 0};
  transport_.store_value(kPhysical, copy);
  store_dword(kPhysical + kSource, 17);
  store_qword(kPhysical + kCounter, 4);
  ring_doorbell(kDoorbell, sizeof(copy));
  ASSERT_TRUE(drain_until([&] {
    return transport_.dword_at(kPhysical + kRptr) != 0 && !transport_.triggered().empty();
  }));
  EXPECT_EQ(transport_.dword_at(kPhysical + kRptr), sizeof(copy));
  EXPECT_EQ(transport_.dword_at(kPhysical + kDestination), 17u);
  EXPECT_EQ(transport_.dword_at(kPhysical + kCounter), 4u);
  EXPECT_EQ(transport_.triggered(), (std::vector<uint32_t>{0}));
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 32u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing) & 0xffffu, 0x001bu);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 12) & 0xffffu, kPasid);
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 16), (kPage + kCounter) >> 12);
}

TEST_F(GpuDeviceGfx1250Mes, RestoringFaultedSdmaQueueDoesNotReplayCopyOrSignalSuccess) {
  constexpr uint32_t kDoorbell = 0x4808;
  constexpr uint32_t kPage = 0x20000;
  constexpr uint64_t kPhysical = 0x2b0000;
  constexpr uint32_t kRptr = 0x80;
  constexpr uint32_t kWptr = 0x88;
  constexpr uint32_t kSource = 0x90;
  constexpr uint32_t kDestination = 0x94;
  constexpr uint32_t kSignal = 0x98;
  constexpr uint64_t kMqdRptr = kSchedulerMqdPhysical + 3 * sizeof(uint32_t);
  constexpr uint64_t kMqdStatus = kSchedulerMqdPhysical + 30 * sizeof(uint32_t);

  map_sdma_queue_page(kPage, kPhysical);
  enable_interrupt_ring();
  store_dword(kMqdStatus, 1);
  store_dword(kMqdStatus + sizeof(uint32_t), 0x12345678);
  const auto add = [&] {
    return submit_sdma_queue(3, kDoorbell, kPage, kPage + kRptr, kPage + kWptr,
                             kDefaultProcessPageTable, kSdmaWritePointerMc);
  };
  ASSERT_TRUE(add());

  // A profiled ROCr COPY has a separate completion packet. A transport
  // fault after translation retires the COPY and reports the destination VA.
  const std::array<uint32_t, 7> copy = {1, 3, 0, kPage + kSource, 0, kPage + kDestination, 0};
  const std::array<uint32_t, 5> fence64 = {0x205, kPage + kSignal, 0, 0, 0};
  constexpr uint64_t kProducer = sizeof(copy) + sizeof(fence64);
  transport_.store_value(kPhysical, copy);
  transport_.store_value(kPhysical + sizeof(copy), fence64);
  store_dword(kPhysical + kSource, 42);
  store_dword(kPhysical + kDestination, 7);
  store_qword(kPhysical + kSignal, 1);
  store_qword(kSdmaWritePointerBacking, kProducer);
  transport_.fail_next_write(kPhysical + kDestination, simdojo::DmaAccessOutcome::Faulted);
  ring_doorbell(kDoorbell, kProducer);
  ASSERT_TRUE(drain_until([&] { return transport_.dword_at(kPhysical + kRptr) == sizeof(copy); }));

  // A stalled stop-state write must not expose a resumable cursor.
  transport_.fail_next_write(kMqdStatus, simdojo::DmaAccessOutcome::Unavailable);
  remove_sdma_queue(kDoorbell);
  EXPECT_EQ(transport_.dword_at(kMqdRptr), 0u);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  device_.drain_doorbell_inbox_for_test();
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  ASSERT_EQ(transport_.dword_at(kMqdRptr), sizeof(copy));
  EXPECT_EQ(transport_.dword_at(kMqdStatus), 0x21u);
  EXPECT_EQ(transport_.dword_at(kMqdStatus + sizeof(uint32_t)), 0x12345678u);
  restore_sdma_queue();
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 192u);

  // The one-shot fault has cleared. Submit one more NOP and observe the
  // scheduler's rejection directly so the negative checks cannot race it.
  store_dword(kPhysical + kProducer, 0);
  store_qword(kSdmaWritePointerBacking, kProducer + sizeof(uint32_t));
  EXPECT_EQ(soc_.mes_engine()->notify_doorbell(kDoorbell, kProducer + sizeof(uint32_t),
                                               std::nullopt, {{}, 0, 0}),
            rocjitsu::amdgpu::DoorbellDisposition::Faulted);
  remove_sdma_queue(kDoorbell, 3);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 4u);
  EXPECT_EQ(transport_.dword_at(kMqdRptr), sizeof(copy));
  EXPECT_EQ(transport_.dword_at(kPhysical + kDestination), 7u);
  EXPECT_EQ(transport_.dword_at(kPhysical + kSignal), 1u);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 32u);
  EXPECT_EQ(transport_.triggered(), (std::vector<uint32_t>{0}));
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 16), (kPage + kDestination) >> 12);

  // Reinitialize the same MQD as a fresh queue. Both packets must now run.
  store_qword(kMqdRptr, 0);
  store_dword(kMqdStatus, 0);
  ASSERT_TRUE(add());
  ASSERT_TRUE(drain_until([&] { return transport_.dword_at(kPhysical + kSignal) == 0; }));
  EXPECT_EQ(transport_.dword_at(kPhysical + kDestination), 42u);
}

TEST_F(GpuDeviceGfx1250Mes, RetriesAddQueueCompletionAfterResumedSdmaCopyFaults) {
  constexpr uint32_t kPasid = 3;
  constexpr uint32_t kDoorbell = 0x4808;
  constexpr uint32_t kPage = 0x20000;
  constexpr uint64_t kPhysical = 0x2b0000;
  constexpr uint32_t kRptr = 0x80;
  constexpr uint32_t kWptr = 0x88;
  constexpr uint32_t kSource = 0x90;
  constexpr uint32_t kDestination = 0x94;

  map_sdma_queue_page(kPage, kPhysical);
  ASSERT_TRUE(submit_sdma_queue(kPasid, kDoorbell, kPage, kPage + kRptr, kPage + kWptr,
                                kDefaultProcessPageTable, kSdmaWritePointerMc));
  remove_sdma_queue(kDoorbell);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 2u);

  const std::array<uint32_t, 7> copy = {1, 3, 0, kPage + kSource, 0, kPage + kDestination, 0};
  transport_.store_value(kPhysical, copy);
  store_dword(kPhysical + kSource, 42);
  store_qword(kSdmaWritePointerBacking, sizeof(copy));
  store_qword(kApiStatusPhysical, 0);
  transport_.fail_next_read(kPhysical + kSource, simdojo::DmaAccessOutcome::Faulted);
  transport_.fail_next_write(kApiStatusPhysical, simdojo::DmaAccessOutcome::Unavailable);
  restore_sdma_queue();
  ASSERT_EQ(soc_.queue_registry().active_queues(), 1u);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 0u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);

  // Wait for the second MES binding to stop before retrying the ADD_QUEUE
  // fence. Resubmitting its producer would now fail and block REMOVE_QUEUE.
  constexpr uint32_t kRestoredQueueId = (uint32_t{1} << 31) | 1u;
  ASSERT_FALSE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(kPasid, kRestoredQueueId));
  ASSERT_EQ(transport_.dword_at(kPhysical + kRptr), sizeof(copy));
  device_.drain_doorbell_inbox_for_test();
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 192u);
  remove_sdma_queue(kDoorbell, 3);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 4u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerMqdPhysical + 30 * sizeof(uint32_t)), 0x20u);
  EXPECT_EQ(transport_.dword_at(kPhysical + kDestination), 0u);
}

TEST_F(GpuDeviceGfx1250Mes, SavesSdmaReadPointerBeforeAcknowledgingRemoveAndResumesFromMqd) {
  constexpr uint32_t kPasid = 3;
  constexpr uint32_t kDoorbell = 0x4808;
  constexpr uint32_t kQueuePage = 0x20000;
  constexpr uint64_t kQueuePhysical = 0x2b0000;
  constexpr uint32_t kReadPointerOffset = 0x80;
  constexpr uint32_t kWritePointerOffset = 0x88;
  constexpr uint32_t kFirstFenceOffset = 0x90;
  constexpr uint32_t kSecondFenceOffset = 0x94;
  constexpr uint64_t kMqdReadPointer = kSchedulerMqdPhysical + 3 * sizeof(uint32_t);
  constexpr uint64_t kStart = 0xfffffff0;
  constexpr uint64_t kRetired = kStart + 5 * sizeof(uint32_t);

  map_sdma_queue_page(kQueuePage, kQueuePhysical);
  store_qword(kMqdReadPointer, kStart);
  store_qword(kSdmaWritePointerBacking, kStart);
  ASSERT_TRUE(submit_sdma_queue(kPasid, kDoorbell, kQueuePage, kQueuePage + kReadPointerOffset,
                                kQueuePage + kWritePointerOffset, kDefaultProcessPageTable,
                                kSdmaWritePointerMc));

  // FENCE occupies the last four dwords of the 64-byte ring. A NOP at its
  // beginning carries retirement into the high dword of the saved pointer.
  const std::array<uint32_t, 4> fence = {5, kQueuePage + kFirstFenceOffset, 0, 1};
  transport_.store_value(kQueuePhysical + 48, fence);
  store_dword(kQueuePhysical, 0);
  store_qword(kSdmaWritePointerBacking, kRetired);
  ring_doorbell(kDoorbell, kRetired);
  ASSERT_TRUE(
      drain_until([&] { return transport_.dword_at(kQueuePhysical + kReadPointerOffset) == 4; }));
  ASSERT_EQ(transport_.dword_at(kQueuePhysical + kFirstFenceOffset), 1u);

  // KFD removes the queue on eviction and later submits the same MQD.
  // Its user-visible RPTR is only a writeback destination.
  store_qword(kQueuePhysical + kReadPointerOffset, 0);
  transport_.fail_next_write(kMqdReadPointer, simdojo::DmaAccessOutcome::Unavailable);
  remove_sdma_queue(kDoorbell);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 64u);

  // A new VMID-0 root redirects the same MQD address while REMOVE is stalled.
  constexpr uint64_t kOtherRoot = kPageTable + 0x1000;
  constexpr uint64_t kOtherMqd = 0x2c0000;
  constexpr uint64_t kOtherCursor = kOtherMqd + 3 * sizeof(uint32_t);
  store_qword(kOtherCursor, 0x1122334455667788);
  store_vram_qword(kOtherRoot + 4 * sizeof(uint64_t), kOtherMqd | kGfx12SystemLeafPteFlags);
  const auto switch_root = [this](uint32_t root) {
    write_register_at((0x1260 + 0x169f) * 4, root);
    write_register_at((0x1260 + 0x1657 + 17) * 4, 1);
  };
  switch_root(kOtherRoot);
  const auto translated =
      soc_.gpu_vm().translate(soc_.gpu_vm().gart_address_space(), kSchedulerMqdGpu,
                              sizeof(uint32_t), rocjitsu::amdgpu::VmAccessKind::Write);
  ASSERT_TRUE(translated);
  ASSERT_EQ(translated.translation.address, kOtherMqd);
  device_.drain_doorbell_inbox_for_test();
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 2u);
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);
  ASSERT_EQ(transport_.dword_at(kMqdReadPointer), 4u);
  ASSERT_EQ(transport_.dword_at(kMqdReadPointer + sizeof(uint32_t)), 1u);
  EXPECT_EQ(transport_.dword_at(kOtherCursor), 0x55667788u);
  EXPECT_EQ(transport_.dword_at(kOtherCursor + sizeof(uint32_t)), 0x11223344u);
  switch_root(kPageTable);

  // ROCr publishes WPTR and rings once while the queue is evicted. Restore
  // must find the new work through ADD_QUEUE's VMID-0 WPTR buffer.
  store_dword(kQueuePhysical + kFirstFenceOffset, 0);
  const std::array<uint32_t, 4> next_fence = {5, kQueuePage + kSecondFenceOffset, 0, 2};
  transport_.store_value(kQueuePhysical + sizeof(uint32_t), next_fence);
  store_qword(kSdmaWritePointerBacking, kRetired + sizeof(next_fence));
  ring_doorbell(kDoorbell, kRetired + sizeof(next_fence));
  EXPECT_EQ(transport_.dword_at(kQueuePhysical + kSecondFenceOffset), 0u);
  transport_.fail_next_read(kSdmaWritePointerBacking, simdojo::DmaAccessOutcome::Unavailable);
  restore_sdma_queue();
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  device_.drain_doorbell_inbox_for_test();
  ASSERT_EQ(transport_.dword_at(kReadPointerPhysical), 192u);
  ASSERT_TRUE(drain_until([&] {
    return transport_.dword_at(kQueuePhysical + kReadPointerOffset) ==
           static_cast<uint32_t>(kRetired + sizeof(next_fence));
  }));
  EXPECT_EQ(transport_.dword_at(kQueuePhysical + kSecondFenceOffset), 2u);
  EXPECT_EQ(transport_.dword_at(kQueuePhysical + kFirstFenceOffset), 0u)
      << "restoring the queue replayed its retired packet";
}

TEST_F(GpuDeviceGfx1250Mes, SdmaToComputeSameDoorbellReplacesThePriorBinding) {
  constexpr uint64_t kSdmaDoorbell = 0x4808;
  constexpr uint64_t kSdmaRingGpu = 0x20000;
  constexpr uint64_t kSdmaReadPointerGpu = 0x21000;
  constexpr uint64_t kSdmaWritePointerGpu = 0x22000;
  constexpr uint64_t kSdmaDestinationGpu = 0x23000;
  constexpr uint64_t kComputeRingGpu = 0x24000;
  constexpr uint64_t kComputeReadPointerGpu = 0x25000;
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * 4;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kProcessPdb2 = 0x31000;
  constexpr uint64_t kProcessPdb1 = 0x32000;
  constexpr uint64_t kProcessPdb0 = 0x33000;
  constexpr uint64_t kProcessPtb = 0x34000;
  constexpr uint64_t kSdmaRingPhysical = 0x2b0000;
  constexpr uint64_t kSdmaReadPointerPhysical = 0x2c0000;
  constexpr uint64_t kSdmaWritePointerPhysical = 0x2d0000;
  constexpr uint64_t kSdmaDestinationPhysical = 0x2e0000;
  constexpr uint64_t kComputeRingPhysical = 0x2f0000;
  constexpr uint64_t kComputeReadPointerPhysical = 0x300000;

  store_vram_qword(kProcessPageTable, kProcessPdb2 | 1);
  store_vram_qword(kProcessPdb2, kProcessPdb1 | 1);
  store_vram_qword(kProcessPdb1, kProcessPdb0 | 1);
  store_vram_qword(kProcessPdb0, kProcessPtb | 1);
  for (const auto &[page, physical] :
       {std::pair{0x20u, kSdmaRingPhysical}, std::pair{0x21u, kSdmaReadPointerPhysical},
        std::pair{0x22u, kSdmaWritePointerPhysical}, std::pair{0x23u, kSdmaDestinationPhysical},
        std::pair{0x24u, kComputeRingPhysical}, std::pair{0x25u, kComputeReadPointerPhysical}}) {
    store_vram_qword(kProcessPtb + page * sizeof(uint64_t), physical | kGfx12SystemLeafPteFlags);
  }

  // The v12.1 SDMA MQD starts at dword zero. MES supplies the byte doorbell,
  // write-pointer address, and dword ring size separately in ADD_QUEUE.
  store_dword(kRingPhysical, 0x00040021);
  store_dword(kRingPhysical + 1 * 4, 3);
  store_qword(kRingPhysical + 2 * 4, kProcessPageTable);
  store_dword(kRingPhysical + 18 * 4, kSdmaDoorbell / sizeof(uint32_t));
  store_qword(kRingPhysical + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRingPhysical + 28 * 4, 2);
  // KFD converts queue_size from bytes to dwords before MES sees it. This
  // five-dword ring wraps after byte offset 20 because SDMA pointers are bytes.
  store_dword(kRingPhysical + 30 * 4, 5);
  store_qword(kRingPhysical + 38 * 4, kApiStatusGpu);
  store_qword(kRingPhysical + 40 * 4, 1);

  store_dword(kSchedulerMqdPhysical + 1 * 4, static_cast<uint32_t>(kSdmaRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 2 * 4, static_cast<uint32_t>(kSdmaRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 7 * 4, static_cast<uint32_t>(kSdmaReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 8 * 4, static_cast<uint32_t>(kSdmaReadPointerGpu >> 32));
  store_qword(kSchedulerMqdPhysical + 24 * 4, kSdmaWritePointerGpu);
  store_dword(kSchedulerMqdPhysical + 126 * 4, 1);
  store_dword(kSchedulerMqdPhysical + 127 * 4, 7);

  constexpr uint64_t kQuery = kRingPhysical + 64 * 4;
  store_dword(kQuery, 0x000400b1);
  store_qword(kQuery + 2 * 4, kRingFenceGpu);
  store_qword(kQuery + 4 * 4, 12);

  auto mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x60, mes_doorbell);
  ASSERT_EQ(transport_.dword_at(kApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kRingFencePhysical), 12u);
  ASSERT_EQ(soc_.queue_registry().active_queues(), 1u);

  store_dword(kSdmaRingPhysical + 0 * 4, 2);
  store_qword(kSdmaRingPhysical + 1 * 4, kSdmaDestinationGpu);
  store_dword(kSdmaRingPhysical + 3 * 4, 0);
  store_dword(kSdmaRingPhysical + 4 * 4, 0xdeadbeef);

  auto sdma_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{20});
  ring_doorbell(kSdmaDoorbell, sdma_doorbell);

  EXPECT_EQ(transport_.dword_at(kSdmaDestinationPhysical), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kSdmaReadPointerPhysical), 20u);

  store_dword(kSdmaRingPhysical + 4 * 4, 0xcafebabe);
  sdma_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{40});
  ring_doorbell(kSdmaDoorbell, sdma_doorbell);
  EXPECT_EQ(transport_.dword_at(kSdmaDestinationPhysical), 0xcafebabeu)
      << "the dword-sized ring did not wrap at its declared byte boundary";
  EXPECT_EQ(transport_.dword_at(kSdmaReadPointerPhysical), 40u);

  const std::optional<rocjitsu::amdgpu::AddressSpaceHandle> original_address_space =
      soc_.mes_engine()->process_address_space_for_test(3);
  ASSERT_TRUE(original_address_space);
  const uint64_t original_epoch = soc_.gpu_vm().lookup(*original_address_space)->translation_epoch;

  // ADD_QUEUE does not own an already-live PASID's root transition. Reject a
  // replacement that tries to smuggle one in, and leave the old queue and its
  // translation generation fully operational.
  constexpr uint64_t kRejectedAdd = kRingPhysical + 128 * sizeof(uint32_t);
  store_dword(kRejectedAdd, 0x00040021);
  store_dword(kRejectedAdd + 1 * 4, 3);
  store_qword(kRejectedAdd + 2 * 4, kProcessPageTable + 0x1000);
  store_dword(kRejectedAdd + 18 * 4, kSdmaDoorbell / sizeof(uint32_t));
  store_qword(kRejectedAdd + 20 * 4, kSchedulerMqdGpu);
  store_dword(kRejectedAdd + 28 * 4, 2);
  store_dword(kRejectedAdd + 30 * 4, 5);
  store_qword(kRejectedAdd + 38 * 4, kApiStatusGpu);
  store_qword(kRejectedAdd + 40 * 4, 2);

  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{192});
  ring_doorbell(0x60, mes_doorbell);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 1u)
      << "a rejected ADD_QUEUE published success";
  EXPECT_EQ(transport_.dword_at(kReadPointerPhysical), 128u) << "a rejected ADD_QUEUE was retired";
  EXPECT_EQ(soc_.queue_registry().active_queues(), 1u)
      << "a failed replacement detached the old queue binding";
  EXPECT_EQ(soc_.mes_engine()->process_address_space_for_test(3), original_address_space);
  ASSERT_TRUE(soc_.gpu_vm().lookup(*original_address_space));
  EXPECT_EQ(soc_.gpu_vm().lookup(*original_address_space)->translation_epoch, original_epoch)
      << "ADD_QUEUE changed an existing PASID's translation generation";

  store_dword(kSdmaRingPhysical + 4 * 4, 0x87654321);
  sdma_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{60});
  ring_doorbell(kSdmaDoorbell, sdma_doorbell);
  EXPECT_EQ(transport_.dword_at(kSdmaDestinationPhysical), 0x87654321u)
      << "the old SDMA queue stopped after a failed replacement";
  EXPECT_EQ(transport_.dword_at(kSdmaReadPointerPhysical), 60u);

  // Replace the SDMA queue with a compute queue on the same doorbell.
  // GpuQueueRegistry must detach the old SDMA binding exactly once; otherwise
  // both queue owners keep observing the same write.
  constexpr uint64_t kSecondAdd = kRejectedAdd;
  store_dword(kSecondAdd, 0x00040021);
  store_dword(kSecondAdd + 1 * 4, 3);
  store_qword(kSecondAdd + 2 * 4, kProcessPageTable);
  store_qword(kSecondAdd + 20 * 4, kSchedulerMqdGpu);
  store_dword(kSecondAdd + 28 * 4, 1);
  store_qword(kSecondAdd + 38 * 4, kApiStatusGpu);
  store_qword(kSecondAdd + 40 * 4, 2);

  store_dword(kSchedulerMqdPhysical + 130 * 4, 0);
  store_dword(kSchedulerMqdPhysical + 136 * 4, static_cast<uint32_t>(kComputeRingGpu >> 8));
  store_dword(kSchedulerMqdPhysical + 137 * 4, static_cast<uint32_t>(kComputeRingGpu >> 40));
  store_dword(kSchedulerMqdPhysical + 139 * 4, static_cast<uint32_t>(kComputeReadPointerGpu));
  store_dword(kSchedulerMqdPhysical + 140 * 4, static_cast<uint32_t>(kComputeReadPointerGpu >> 32));
  store_dword(kSchedulerMqdPhysical + 143 * 4, static_cast<uint32_t>(kSdmaDoorbell));
  store_dword(kSchedulerMqdPhysical + 145 * 4, 9);
  store_dword(kSchedulerMqdPhysical + 181 * 4, 0);

  mes_doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{192});
  ring_doorbell(0x60, mes_doorbell);
  EXPECT_EQ(transport_.dword_at(kApiStatusPhysical), 2u);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 1u)
      << "the replacement PM4 queue did not take ownership through the registry";

  write_register_at(kScratchRegister, 0);
  store_dword(kComputeRingPhysical, 0xc0017900);
  store_dword(kComputeRingPhysical + 4, 0x40);
  store_dword(kComputeRingPhysical + 8, 0xfeedface);
  for (uint32_t dword = 3; dword < 60; ++dword) {
    store_dword(kComputeRingPhysical + dword * sizeof(uint32_t), 0xffff1000);
  }
  store_dword(kSdmaRingPhysical + 4 * 4, 0x12345678);
  sdma_doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{60});
  ring_doorbell(kSdmaDoorbell, sdma_doorbell);
  EXPECT_EQ(read_register_at(kScratchRegister), 0xfeedfaceu);
  EXPECT_EQ(transport_.dword_at(kSdmaDestinationPhysical), 0x87654321u)
      << "the replaced SDMA binding still observed the shared doorbell";
}

TEST_F(GpuDeviceGfx1250Mes, LostConnectionReleasesOnlyPciQueuesAndAllowsPasidReuse) {
  constexpr uint32_t kPasid = 3;
  constexpr uint64_t kSdmaDoorbell = 0x4808;
  constexpr uint64_t kSdmaRingGpu = 0x20000;
  constexpr uint64_t kSdmaReadPointerGpu = 0x21000;
  constexpr uint64_t kSdmaWritePointerGpu = 0x22000;
  constexpr uint64_t kProcessPageTable = 0x30000;

  rocjitsu::amdgpu::CommandProcessor legacy_cp("legacy-cp");
  legacy_cp.set_gpu_vm(&soc_.gpu_vm());
  rocjitsu::amdgpu::LegacyPageTable legacy_page_table;
  util::DistributedSharedMutex legacy_page_table_mutex;
  rocjitsu::amdgpu::LegacyGpuVmAdapter legacy_vm(soc_.gpu_vm(), soc_.memory());
  const rocjitsu::amdgpu::AddressSpaceHandle legacy_address_space =
      legacy_vm.register_address_space(9, &legacy_page_table, &legacy_page_table_mutex);
  ASSERT_TRUE(legacy_address_space);
  const rocjitsu::amdgpu::QueueHandle legacy_queue = soc_.queue_registry().register_queue({
      .identity = {.address_space = legacy_address_space, .process_id = 9, .queue_id = 77},
      .ring = {.base_address = 0x1000,
               .size_bytes = 4096,
               .consumer_pointer_address = 0x2000,
               .producer_pointer_address = 0x3000},
      .doorbell = {},
      .binding_factory = rocjitsu::amdgpu::make_compute_queue_binding_factory(legacy_cp),
      .type = rocjitsu::amdgpu::QueueType::Compute,
      .packet_format = rocjitsu::amdgpu::QueuePacketFormat::Aql,
  });
  ASSERT_TRUE(legacy_queue);

  const std::optional<rocjitsu::amdgpu::AddressSpaceHandle> first_address_space =
      submit_sdma_queue(kPasid, kSdmaDoorbell, kSdmaRingGpu, kSdmaReadPointerGpu,
                        kSdmaWritePointerGpu, kProcessPageTable);
  ASSERT_TRUE(first_address_space);
  ASSERT_EQ(soc_.queue_registry().active_queues(), 2u);
  const rocjitsu::amdgpu::AddressSpaceHandle gart = soc_.gpu_vm().gart_address_space();
  ASSERT_TRUE(gart);
  ASSERT_TRUE(soc_.gpu_vm().lookup(gart)->ready);

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::LostConnection).succeeded());

  EXPECT_TRUE(soc_.queue_registry().contains(legacy_queue));
  EXPECT_EQ(soc_.queue_registry().active_queues(), 1u);
  EXPECT_EQ(soc_.gpu_vm().find_vmid(9), legacy_address_space);
  EXPECT_FALSE(soc_.mes_engine()->process_address_space_for_test(kPasid));
  ASSERT_TRUE(soc_.gpu_vm().lookup(gart));
  EXPECT_FALSE(soc_.gpu_vm().lookup(gart)->ready);

  ASSERT_TRUE(device_.detach_transport(&attached_));
  ASSERT_TRUE(device_.attach_transport(&attached_));
  configure_gart();
  const std::optional<rocjitsu::amdgpu::AddressSpaceHandle> replacement_address_space =
      submit_sdma_queue(kPasid, kSdmaDoorbell, kSdmaRingGpu, kSdmaReadPointerGpu,
                        kSdmaWritePointerGpu, kProcessPageTable);
  ASSERT_TRUE(replacement_address_space);
  EXPECT_EQ(replacement_address_space->slot, first_address_space->slot);
  EXPECT_NE(replacement_address_space->generation, first_address_space->generation);
  EXPECT_EQ(soc_.queue_registry().active_queues(), 2u);

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::LostConnection).succeeded());
  EXPECT_TRUE(soc_.queue_registry().unregister_queue(legacy_queue));
  EXPECT_TRUE(legacy_vm.unregister_address_space(legacy_address_space));
}

TEST_F(GpuDeviceGfx1250Mes, PartialMesTeardownStillDrainsRegisterSdmaCallbacks) {
  constexpr uint32_t kPasid = 3;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kSdmaDoorbell = 0x4808;
  constexpr uint64_t kSdmaRingGpu = 0x20000;
  constexpr uint64_t kSdmaReadPointerGpu = 0x21000;
  constexpr uint64_t kSdmaWritePointerGpu = 0x22000;
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * sizeof(uint32_t); };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);
  store_dword(kSchedulerRingPhysical, 0);
  auto register_doorbell = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(uint64_t{4});
  ring_doorbell(0x800, register_doorbell);
  ASSERT_EQ(soc_.queue_registry().active_queues(), 1u);

  const std::optional<rocjitsu::amdgpu::AddressSpaceHandle> process_address_space =
      submit_sdma_queue(kPasid, kSdmaDoorbell, kSdmaRingGpu, kSdmaReadPointerGpu,
                        kSdmaWritePointerGpu, kProcessPageTable);
  ASSERT_TRUE(process_address_space);
  ASSERT_EQ(soc_.queue_registry().active_queues(), 2u);

  ASSERT_TRUE(soc_.gpu_vm().retain_queue(*process_address_space));
  EXPECT_FALSE(device_.shutdown_frontend())
      << "the injected process-address-space retention should make MES cleanup partial";
  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u)
      << "partial MES cleanup skipped the independent register-backed SDMA owner";

  EXPECT_TRUE(soc_.gpu_vm().release_queue(*process_address_space));

  rocjitsu::GpuPciDevice replacement("replacement", gfx1250_spec(), &trace_, &soc_);
  EXPECT_TRUE(replacement.usable())
      << "orphaned teardown metadata prevented a replacement frontend from binding MES";
  EXPECT_FALSE(soc_.gpu_vm().lookup(*process_address_space))
      << "replacement attachment did not reap the released orphan binding";
  ASSERT_TRUE(replacement.attach_transport(&attached_));
  EXPECT_TRUE(replacement.detach_transport(&attached_));
}

TEST(GpuDeviceLifetime, ReplacementFrontendReusesPasidAndDoorbellAfterDestruction) {
  constexpr uint32_t kPasid = 3;
  constexpr uint64_t kPageTable = 0x10000;
  constexpr uint64_t kGartStart = 0x100000000ULL;
  constexpr uint64_t kMesRingGpu = kGartStart;
  constexpr uint64_t kMesReadPointerGpu = kGartStart + 0x1000;
  constexpr uint64_t kApiStatusGpu = kGartStart + 0x2000;
  constexpr uint64_t kSdmaMqdGpu = kGartStart + 0x4000;
  constexpr uint64_t kMesRingPhysical = 0x200000;
  constexpr uint64_t kMesReadPointerPhysical = 0x210000;
  constexpr uint64_t kApiStatusPhysical = 0x220000;
  constexpr uint64_t kSdmaMqdPhysical = 0x240000;
  constexpr uint64_t kProcessPageTable = 0x30000;
  constexpr uint64_t kSdmaRingGpu = 0x20000;
  constexpr uint64_t kSdmaReadPointerGpu = 0x21000;
  constexpr uint64_t kSdmaWritePointerGpu = 0x22000;
  constexpr uint64_t kSdmaDoorbell = 0x4808;
  constexpr uint64_t kGcBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kGcBase + reg) * sizeof(uint32_t); };

  rocjitsu::RegisterSymbols symbols;
  rocjitsu::BarAccessTrace trace(symbols);
  rocjitsu::amdgpu::GpuMemory memory("memory");
  rocjitsu::SoC soc("soc", &memory, rocjitsu::IsaFamily::Cdna5);
  RecordingTransport transport;
  simdojo::PciDevice::Transport endpoints{.irq = &transport, .dma = &transport};

  const auto write_register = [](rocjitsu::GpuPciDevice &device, uint64_t offset, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, sizeof(value)>>(value);
    return device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, offset, true) ==
           static_cast<int64_t>(raw.size());
  };
  const auto write_vram_qword = [](rocjitsu::GpuPciDevice &device, uint64_t offset,
                                   uint64_t value) {
    auto raw = std::bit_cast<std::array<std::byte, sizeof(value)>>(value);
    return device.bar_access(rocjitsu::GpuPciDevice::kVramBar, raw, offset, true) ==
           static_cast<int64_t>(raw.size());
  };
  const auto store_dword = [&transport](uint64_t address, uint32_t value) {
    transport.store_value(address, value);
  };
  const auto store_qword = [&transport](uint64_t address, uint64_t value) {
    transport.store_value(address, value);
  };
  const auto configure_and_add_queue = [&](rocjitsu::GpuPciDevice &device) {
    if (!write_register(device, absolute(0x169f), static_cast<uint32_t>(kPageTable)) ||
        !write_register(device, absolute(0x16a0), static_cast<uint32_t>(kPageTable >> 32)) ||
        !write_register(device, absolute(0x16bf), static_cast<uint32_t>(kGartStart >> 12)) ||
        !write_register(device, absolute(0x16c0), static_cast<uint32_t>(kGartStart >> 44)) ||
        !write_register(device, absolute(0x16df),
                        static_cast<uint32_t>((kGartStart + 0x4fff) >> 12)) ||
        !write_register(device, absolute(0x16e0),
                        static_cast<uint32_t>((kGartStart + 0x4fff) >> 44))) {
      return std::optional<rocjitsu::amdgpu::AddressSpaceHandle>{};
    }
    for (const auto &[page, physical] :
         {std::pair{0u, kMesRingPhysical}, std::pair{1u, kMesReadPointerPhysical},
          std::pair{2u, kApiStatusPhysical}, std::pair{4u, kSdmaMqdPhysical}}) {
      if (!write_vram_qword(device, kPageTable + page * sizeof(uint64_t),
                            physical | kGfx12SystemLeafPteFlags)) {
        return std::optional<rocjitsu::amdgpu::AddressSpaceHandle>{};
      }
    }
    if (!write_register(device, absolute(0x1657 + 17), 1) ||
        !write_register(device, absolute(0x1fb1), static_cast<uint32_t>(kMesRingGpu >> 8)) ||
        !write_register(device, absolute(0x1fb2), static_cast<uint32_t>(kMesRingGpu >> 40)) ||
        !write_register(device, absolute(0x1fb4), static_cast<uint32_t>(kMesReadPointerGpu)) ||
        !write_register(device, absolute(0x1fb5),
                        static_cast<uint32_t>(kMesReadPointerGpu >> 32)) ||
        !write_register(device, absolute(0x1fb8), 0x40000060) ||
        !write_register(device, absolute(0x1fba), 9) ||
        !write_register(device, absolute(0x1fab), 1)) {
      return std::optional<rocjitsu::amdgpu::AddressSpaceHandle>{};
    }

    store_qword(kMesReadPointerPhysical, 0);
    store_dword(kApiStatusPhysical, 0);
    store_dword(kMesRingPhysical, 0x00040021);
    store_dword(kMesRingPhysical + 1 * 4, kPasid);
    store_qword(kMesRingPhysical + 2 * 4, kProcessPageTable);
    store_dword(kMesRingPhysical + 18 * 4, kSdmaDoorbell / sizeof(uint32_t));
    store_qword(kMesRingPhysical + 20 * 4, kSdmaMqdGpu);
    store_dword(kMesRingPhysical + 28 * 4, 2);
    store_dword(kMesRingPhysical + 30 * 4, 16);
    store_qword(kMesRingPhysical + 38 * 4, kApiStatusGpu);
    store_qword(kMesRingPhysical + 40 * 4, 1);
    store_dword(kSdmaMqdPhysical + 1 * 4, static_cast<uint32_t>(kSdmaRingGpu >> 8));
    store_dword(kSdmaMqdPhysical + 2 * 4, static_cast<uint32_t>(kSdmaRingGpu >> 40));
    store_dword(kSdmaMqdPhysical + 7 * 4, static_cast<uint32_t>(kSdmaReadPointerGpu));
    store_dword(kSdmaMqdPhysical + 8 * 4, static_cast<uint32_t>(kSdmaReadPointerGpu >> 32));
    store_qword(kSdmaMqdPhysical + 24 * 4, kSdmaWritePointerGpu);
    store_dword(kSdmaMqdPhysical + 126 * 4, 1);
    store_dword(kSdmaMqdPhysical + 127 * 4, 7);

    auto doorbell = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(uint64_t{64});
    if (device.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x60, true) !=
        static_cast<int64_t>(doorbell.size())) {
      return std::optional<rocjitsu::amdgpu::AddressSpaceHandle>{};
    }
    device.drain_doorbell_inbox_for_test();
    return soc.mes_engine()->process_address_space_for_test(kPasid);
  };

  rocjitsu::amdgpu::AddressSpaceHandle first_address_space;
  {
    auto device = std::make_unique<rocjitsu::GpuPciDevice>("first", gfx1250_spec(), &trace, &soc);
    ASSERT_TRUE(device->attach_transport(&endpoints));
    const auto address_space = configure_and_add_queue(*device);
    ASSERT_TRUE(address_space);
    first_address_space = *address_space;
    ASSERT_EQ(soc.queue_registry().active_queues(), 1u);
    ASSERT_TRUE(device->detach_transport(&endpoints));
  }
  EXPECT_EQ(soc.queue_registry().active_queues(), 0u);
  EXPECT_FALSE(soc.mes_engine()->process_address_space_for_test(kPasid));

  {
    auto device =
        std::make_unique<rocjitsu::GpuPciDevice>("replacement", gfx1250_spec(), &trace, &soc);
    ASSERT_TRUE(device->attach_transport(&endpoints));
    const auto address_space = configure_and_add_queue(*device);
    ASSERT_TRUE(address_space);
    EXPECT_EQ(address_space->slot, first_address_space.slot);
    EXPECT_NE(address_space->generation, first_address_space.generation);
    EXPECT_EQ(soc.queue_registry().active_queues(), 1u);
    ASSERT_TRUE(device->detach_transport(&endpoints));
  }
  EXPECT_EQ(soc.queue_registry().active_queues(), 0u);
  EXPECT_FALSE(soc.mes_engine()->process_address_space_for_test(kPasid));
}

TEST(GpuDeviceLifetime, ExplicitShutdownSurvivesCoreOwnerDestruction) {
  rocjitsu::RegisterSymbols symbols;
  rocjitsu::BarAccessTrace trace(symbols);
  rocjitsu::amdgpu::GpuMemory memory("memory");
  auto soc = std::make_unique<rocjitsu::SoC>("soc", &memory, rocjitsu::IsaFamily::Cdna5);
  auto device = std::make_unique<rocjitsu::GpuPciDevice>("gpu", gfx1250_spec(), &trace, soc.get());
  ASSERT_TRUE(device->usable());

  EXPECT_TRUE(device->shutdown_frontend());
  EXPECT_TRUE(device->shutdown_frontend()) << "explicit shutdown must be idempotent";

  soc.reset();
  device.reset();
}

class GpuDeviceSdma : public GpuDeviceQueues {
protected:
  static constexpr uint32_t kDriverControl = (10u << 1) | 0x1000u;
  static constexpr uint32_t driver_reg(uint32_t reg) { return (0x1260u + reg) * 4; }

  void program_driver_ring(uint64_t base, uint32_t cursor) {
    write_register_at(driver_reg(0x0200), kDriverControl);
    write_register_at(driver_reg(0x0203), cursor);
    write_register_at(driver_reg(0x0204), 0);
    write_register_at(driver_reg(0x0201), static_cast<uint32_t>(base >> 8));
    write_register_at(driver_reg(0x0202), static_cast<uint32_t>(base >> 40));
    write_register_at(driver_reg(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
    write_register_at(driver_reg(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
    write_register_at(driver_reg(0x020f), 0x10000000);
    write_register_at(driver_reg(0x0211), 0x800);
    store_qword(kSchedulerReadPointerPhysical, cursor);
    write_register_at(driver_reg(0x0200), kDriverControl | 1u);
  }

  void write_driver_poll(uint64_t physical) {
    store_dword(physical, 0xb0000008);
    store_qword(physical + 4, kSchedulerRingFenceGpu);
    store_dword(physical + 12, 1);
    store_dword(physical + 16, UINT32_MAX);
    store_dword(physical + 20, 0);
  }

  void store_driver_write(uint64_t physical, uint32_t value) {
    store_dword(physical, 2); // WRITE_LINEAR with one payload dword
    store_qword(physical + 4, kSchedulerApiStatusGpu);
    store_dword(physical + 12, 0);
    store_dword(physical + 16, value);
  }

  void check_disabling_during_fetch(uint64_t physical, uint32_t producer) {
    transport_.block_next_read_at(physical);
    auto owner = std::async(std::launch::async, [&] { ring_doorbell(0x800, producer); });
    const bool blocked = transport_.wait_for_blocked_read(std::chrono::seconds(2));
    if (!blocked) {
      transport_.release_read();
      FAIL() << "the command buffer was never fetched";
    }

    auto bytes = std::bit_cast<std::array<std::byte, 4>>(kDriverControl);
    std::function<void()> finish;
    EXPECT_EQ(device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, bytes,
                                       driver_reg(0x0200), true, finish),
              4);
    // The fetch returns the replacement bytes, but its generation stopped
    // before those bytes could be decoded.
    store_driver_write(physical, 1);
    transport_.release_read();
    ASSERT_TRUE(finish);
    finish();
    owner.get();
    EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
    EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);
  }
};

class GpuDeviceSdmaWithL2 : public GpuDeviceSdma {
protected:
  void SetUp() override {
    GpuDeviceSdma::SetUp();
    l2_.set_backing_memory(&memory_);
    l2_.set_legacy_maintenance_memory(&memory_);
    l2_.set_legacy_maintenance_vm(&soc_.gpu_vm());
    l2_.set_gpu_vm(&soc_.gpu_vm());
    xcd_.set_l2_cache(&l2_);
  }

  void TearDown() override {
    GpuDeviceSdma::TearDown();
    EXPECT_TRUE(device_.shutdown_frontend());
    xcd_.set_l2_cache(nullptr);
  }

  rocjitsu::amdgpu::L2Cache l2_{"pci-sdma-l2", soc_.cache_coherence()};
};

TEST_F(GpuDeviceSdmaWithL2, RegisterQueueKeepsLegacyWritebackAndGcrDiscardSemantics) {
  using rocjitsu::amdgpu::L2Cache;
  using rocjitsu::amdgpu::Mtype;
  using rocjitsu::amdgpu::VmAccessOutcome;
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kFenceDirtyLine = 0x50000;
  constexpr uint64_t kTimestampDirtyLine = 0x50100;
  constexpr uint64_t kGcrDirtyLine = 0x50200;
  constexpr uint64_t kDiscardDirtyLine = 0x50300;
  constexpr uint32_t kDiscardBacking = 0x11223344;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * sizeof(uint32_t); };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  const auto submit = [&](uint64_t bytes) {
    auto doorbell = std::bit_cast<std::array<std::byte, sizeof(uint64_t)>>(bytes);
    ring_doorbell(0x800, doorbell);
    EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), bytes);
  };
  std::array<uint8_t, L2Cache::LINE_SIZE> dirty{};
  std::atomic<uint32_t> backing_at_fence{0};
  std::atomic<uint32_t> backing_at_timestamp{0};
  transport_.set_before_write([&](uint64_t address) {
    if (address == kSchedulerApiStatusPhysical) {
      backing_at_fence.store(memory_.read32(kFenceDirtyLine));
    }
    if (address == kSchedulerRingFencePhysical) {
      backing_at_timestamp.store(memory_.read32(kTimestampDirtyLine));
    }
  });
  struct ClearObserver {
    RecordingTransport &transport;
    ~ClearObserver() { transport.set_before_write({}); }
  } clear_observer{transport_};

  // The VMID-0 PCI queue uses the factory's default lease-only callback.
  // Its legacy L2 backing is the SoC memory, distinct from the PCI VRAM BAR.
  // Observe that backing in the DMA write itself, before the fence takes effect.
  dirty.fill(0xa1);
  ASSERT_EQ(l2_.writeback_line(kFenceDirtyLine, dirty.data(), Mtype::RW, 0),
            VmAccessOutcome::Complete);
  ASSERT_EQ(memory_.read32(kFenceDirtyLine), 0u);
  store_dword(kSchedulerRingPhysical, 5);
  store_qword(kSchedulerRingPhysical + 4, kSchedulerApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 12, 0xdeadbeef);
  submit(4 * sizeof(uint32_t));
  EXPECT_EQ(backing_at_fence.load(), 0xa1a1a1a1u);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0xdeadbeefu);

  dirty.fill(0xb2);
  ASSERT_EQ(l2_.writeback_line(kTimestampDirtyLine, dirty.data(), Mtype::RW, 0),
            VmAccessOutcome::Complete);
  ASSERT_EQ(memory_.read32(kTimestampDirtyLine), 0u);
  store_dword(kSchedulerRingPhysical + 16, 13);
  store_qword(kSchedulerRingPhysical + 20, kSchedulerRingFenceGpu);
  submit(7 * sizeof(uint32_t));
  EXPECT_EQ(backing_at_timestamp.load(), 0xb2b2b2b2u);
  EXPECT_NE(transport_.dword_at(kSchedulerRingFencePhysical), 0u);

  dirty.fill(0xc3);
  ASSERT_EQ(l2_.writeback_line(kGcrDirtyLine, dirty.data(), Mtype::RW, 0),
            VmAccessOutcome::Complete);
  ASSERT_EQ(memory_.read32(kGcrDirtyLine), 0u);
  store_dword(kSchedulerRingPhysical + 28, 17);
  store_dword(kSchedulerRingPhysical + 40, 1u << 15); // gfx1250 GL2 writeback
  submit(13 * sizeof(uint32_t));
  EXPECT_EQ(memory_.read32(kGcrDirtyLine), 0xc3c3c3c3u);

  memory_.write32(kDiscardDirtyLine, kDiscardBacking);
  dirty.fill(0xd4);
  ASSERT_EQ(l2_.writeback_line(kDiscardDirtyLine, dirty.data(), Mtype::RW, 0),
            VmAccessOutcome::Complete);
  store_dword(kSchedulerRingPhysical + 52, 17);
  store_dword(kSchedulerRingPhysical + 64, 1u << 14); // gfx1250 GL2 invalidate
  submit(19 * sizeof(uint32_t));
  EXPECT_EQ(memory_.read32(kDiscardDirtyLine), kDiscardBacking);
  uint32_t refetched = 0;
  ASSERT_EQ(l2_.read(kDiscardDirtyLine, reinterpret_cast<uint8_t *>(&refetched), sizeof(refetched),
                     Mtype::RW, 0),
            VmAccessOutcome::Complete);
  EXPECT_EQ(refetched, kDiscardBacking);
}

TEST_F(GpuDeviceSdma, ExecutesTheFirmwareFreeSdmaRingAfterA32BitDoorbell) {
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };
  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0203), 0);
  write_register_at(absolute(0x0204), 0);
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  // The driver ring test emits one linear write followed by NOP padding to
  // the ring's 16-dword alignment.
  store_dword(kSchedulerRingPhysical, 2);
  store_qword(kSchedulerRingPhysical + 4, kSchedulerApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 12, 0);
  store_dword(kSchedulerRingPhysical + 16, 0xdeadbeef);

  auto doorbell = std::bit_cast<std::array<std::byte, 4>>(uint32_t{64});
  ring_doorbell(0x800, doorbell);

  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u);
  EXPECT_EQ(read_register_at(absolute(0x0203)), 64u);
}

TEST_F(GpuDeviceSdma, RestartsTheDriverRingAtZeroAfterItWasDisabled) {
  const auto program = [&](uint64_t ring_gpu, uint64_t ring_physical, uint32_t cursor,
                           uint32_t value) {
    program_driver_ring(ring_gpu, cursor);
    store_driver_write(ring_physical + cursor, value);
  };
  const auto notify = [&](uint32_t cursor) {
    auto doorbell = std::bit_cast<std::array<std::byte, 4>>(cursor);
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x800, true), 4);
  };
  const auto check = [&](uint32_t cursor, uint32_t value) {
    device_.drain_doorbell_inbox_for_test();
    EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), value);
    EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), cursor);
    EXPECT_EQ(read_register_at(driver_reg(0x0203)), cursor);
  };

  program(kSchedulerRingGpu, kSchedulerRingPhysical, 0, 1);
  notify(20);
  check(20, 1);

  // The second notification is queued before disable. The replacement ring
  // reuses the BAR offset and backing but has not published its first packet.
  notify(40);
  program(kSchedulerRingGpu, kSchedulerRingPhysical, 0, 2);
  check(0, 1);
  notify(20);
  check(20, 2);

  // Retire a memory poll on the SDMA worker while the PCI owner is idle.
  // The old ring has completed its DMA writeback, but its register RPTR
  // update will only be delivered after the driver has restored the ring.
  constexpr uint64_t kPoll = kSchedulerRingPhysical + 20;
  store_dword(kPoll, 0xb0000008);
  store_qword(kPoll + 4, kSchedulerApiStatusGpu);
  store_dword(kPoll + 12, 3);
  store_dword(kPoll + 16, UINT32_MAX);
  store_dword(kPoll + 20, 0);
  notify(44);
  check(20, 2);
  store_dword(kSchedulerApiStatusPhysical, 3);
  ASSERT_TRUE(soc_.sdma_queue_scheduler().synchronize_queue_for_test(0, 0xffff0000u));
  ASSERT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 44u);
  ASSERT_EQ(read_register_at(driver_reg(0x0203)), 20u);

  // A driver restore can resume at a nonzero cursor on different backing.
  notify(80);
  program(kSchedulerRingFenceGpu, kSchedulerRingFencePhysical, 32, 4);
  check(32, 3);
  notify(52);
  check(52, 4);
}

TEST_F(GpuDeviceSdma, DisableStopsWrappedPollBeforeRingReuseAndLeavesMesBound) {
  ASSERT_TRUE(submit_sdma_queue(3, 0x4808, 0x20000, 0x21000, 0x22000, 0x30000));
  constexpr uint32_t kPoll = 4096 - 24;
  program_driver_ring(kSchedulerRingGpu, kPoll);
  write_driver_poll(kSchedulerRingPhysical + kPoll);
  ring_doorbell(0x800, 4096 + 64);
  auto &scheduler = soc_.sdma_queue_scheduler();
  ASSERT_TRUE(scheduler.wait_for_blocked_packet_for_test(0, 0xffff0000u, std::chrono::seconds(1)));

  // Model a posted disable whose transport completion has not run yet.
  // Even an autonomous retry must not consume the replaced NOPs after wrap.
  auto disable = std::bit_cast<std::array<std::byte, 4>>(kDriverControl);
  std::function<void()> finish;
  ASSERT_EQ(device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, disable,
                                     driver_reg(0x0200), true, finish),
            4);
  ASSERT_TRUE(finish);
  store_driver_write(kSchedulerRingPhysical, 0xdeadbeef);
  store_dword(kSchedulerRingFencePhysical, 1);
  EXPECT_FALSE(
      scheduler.synchronize_queue_for_test(0, 0xffff0000u, {}, std::chrono::milliseconds(20)));
  finish();
  ASSERT_EQ(scheduler.active_queues(), 1u);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), kPoll);

  program_driver_ring(kSchedulerRingGpu, 0);
  ring_doorbell(0x800, 20);
  ASSERT_TRUE(device_.synchronize_sdma_queue_for_test(0));
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 20u);
}

TEST_F(GpuDeviceSdma, DisableRejectsReplacedBytesFromAnAdmittedRingFetch) {
  program_driver_ring(kSchedulerRingGpu, 0);
  check_disabling_during_fetch(kSchedulerRingPhysical, 20);
}

TEST_F(GpuDeviceSdma, DisableRejectsReplacedBytesFromAnIndirectBufferFetch) {
  program_driver_ring(kSchedulerRingGpu, 0);
  store_dword(kSchedulerRingPhysical, 4); // INDIRECT
  store_qword(kSchedulerRingPhysical + 4, kSchedulerRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 12, 8);
  check_disabling_during_fetch(kSchedulerRingFencePhysical, 24);
}

TEST_F(GpuDeviceSdma, DisableReleasesBindingAfterReadPointerWritebackFails) {
  program_driver_ring(kSchedulerRingGpu, 0);
  store_driver_write(kSchedulerRingPhysical, 1);
  transport_.fail_next_write(kSchedulerReadPointerPhysical, simdojo::DmaAccessOutcome::Faulted);
  ring_doorbell(0x800, 20);
  ASSERT_FALSE(device_.synchronize_sdma_queue_for_test(0));
  ASSERT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 1u);
  ASSERT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);

  program_driver_ring(kSchedulerRingFenceGpu, 0);
  store_driver_write(kSchedulerRingFencePhysical, 2);
  ring_doorbell(0x800, 20);
  ASSERT_TRUE(device_.synchronize_sdma_queue_for_test(0));
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 2u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 20u);
}

TEST_F(GpuDeviceSdma, DisableDiscardsTrapQueuedForThePreviousInterruptRing) {
  enable_interrupt_ring();
  program_driver_ring(kSchedulerRingGpu, 0);
  write_driver_poll(kSchedulerRingPhysical);
  store_dword(kSchedulerRingPhysical + 24, 6); // TRAP
  store_dword(kSchedulerRingPhysical + 28, 9);
  ring_doorbell(0x800, 32);

  // Let the worker reach the trap while the PCI owner is idle. The writeback
  // distinguishes a blocked trap from the earlier blocked poll.
  store_dword(kSchedulerRingFencePhysical, 1);
  const auto timeout = std::chrono::seconds(1);
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (transport_.dword_at(kSchedulerReadPointerPhysical) != 24 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  ASSERT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 24u);
  ASSERT_TRUE(
      soc_.sdma_queue_scheduler().wait_for_blocked_packet_for_test(0, 0xffff0000u, timeout));
  write_register_at(driver_reg(0x0200), kDriverControl);
  constexpr uint64_t kNewRing = kInterruptRing + 0x2000;
  write_register_at(0x448c, static_cast<uint32_t>(kNewRing >> 8));
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kNewRing), 0u);
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 0u);
  EXPECT_TRUE(transport_.triggered().empty());
}

TEST_F(GpuDeviceSdma, DisableWaitsForAdmittedTrapOutsideTheRegisterLock) {
  enable_interrupt_ring();
  program_driver_ring(kSchedulerRingGpu, 0);
  store_dword(kSchedulerRingPhysical, 6);
  store_dword(kSchedulerRingPhysical + 4, 9);
  std::promise<void> admitted;
  std::promise<void> release;
  auto released = release.get_future();
  device_.set_sdma_pci_effect_admitted_hook_for_test([&] {
    admitted.set_value();
    EXPECT_EQ(released.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  });
  auto owner = std::async(std::launch::async, [&] { ring_doorbell(0x800, 8); });
  EXPECT_EQ(admitted.get_future().wait_for(std::chrono::seconds(2)), std::future_status::ready);
  auto bytes = std::bit_cast<std::array<std::byte, 4>>(kDriverControl);
  std::function<void()> finish;
  EXPECT_EQ(device_.begin_bar_access(rocjitsu::GpuPciDevice::kRegisterBar, bytes,
                                     driver_reg(0x0200), true, finish),
            4);
  EXPECT_TRUE(finish);
  if (finish) {
    auto drain = std::async(std::launch::async, std::move(finish));
    EXPECT_EQ(drain.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    EXPECT_EQ(read_register_at(driver_reg(0x0200)), kDriverControl);
    release.set_value();
    drain.get();
  } else {
    release.set_value();
  }
  owner.get();
  device_.set_sdma_pci_effect_admitted_hook_for_test({});
  EXPECT_TRUE(transport_.triggered().empty());
}

TEST_F(GpuDeviceSdma, RegisterPacketCanDisableItsOwnRing) {
  program_driver_ring(kSchedulerRingGpu, 0);
  store_dword(kSchedulerRingPhysical, 14); // SRBM_WRITE
  store_dword(kSchedulerRingPhysical + 4, driver_reg(0x0200));
  store_dword(kSchedulerRingPhysical + 8, kDriverControl);
  store_driver_write(kSchedulerRingPhysical + 12, 1);
  ring_doorbell(0x800, 32);
  EXPECT_TRUE(drain_until([&] { return soc_.sdma_queue_scheduler().active_queues() == 0; }));
  EXPECT_EQ(read_register_at(driver_reg(0x0200)), kDriverControl);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
}

TEST_F(GpuDeviceSdma, AppliesRegisterEffectsOnlyOnTheDoorbellOwnerThread) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * sizeof(uint32_t);
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * sizeof(uint32_t); };
  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);
  write_register_at(kScratchRegister, 0);

  store_dword(kSchedulerRingPhysical, 14);
  store_dword(kSchedulerRingPhysical + sizeof(uint32_t), static_cast<uint32_t>(kScratchRegister));
  store_dword(kSchedulerRingPhysical + 2 * sizeof(uint32_t), 0xdecafbad);

  const std::thread::id owner_thread = std::this_thread::get_id();
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{3 * sizeof(uint32_t)});
  ring_doorbell(0x800, doorbell);

  EXPECT_EQ(read_register_at(kScratchRegister), 0xdecafbadu);
  EXPECT_EQ(device_.sdma_pci_effect_count_for_test(), 1u);
  EXPECT_EQ(device_.last_sdma_pci_effect_thread_for_test(), owner_thread);
}

TEST_F(GpuDeviceSdma, ConcurrentResetCancelsQueuedPciEffectsWithoutDeadlock) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * sizeof(uint32_t);
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * sizeof(uint32_t); };
  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerRingPhysical, 14);
  store_dword(kSchedulerRingPhysical + sizeof(uint32_t), static_cast<uint32_t>(kScratchRegister));
  store_dword(kSchedulerRingPhysical + 2 * sizeof(uint32_t), 0xdecafbad);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{3 * sizeof(uint32_t)});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x800,
                               /*write=*/true),
            static_cast<int64_t>(doorbell.size()));

  std::jthread drain([this]() { device_.drain_doorbell_inbox_for_test(); });
  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  drain.join();

  EXPECT_EQ(soc_.queue_registry().active_queues(), 0u);
  EXPECT_EQ(read_register_at(kScratchRegister), 0u);
}

TEST_F(GpuDeviceSdma, ResetWaitsForAdmittedPciEffectBeforeResettingRegisters) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kGcControlBase = 0xa000;
  constexpr uint64_t kScratchRegister = (kGcControlBase + 0x2040) * sizeof(uint32_t);
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * sizeof(uint32_t); };
  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerRingPhysical, 14);
  store_dword(kSchedulerRingPhysical + sizeof(uint32_t), static_cast<uint32_t>(kScratchRegister));
  store_dword(kSchedulerRingPhysical + 2 * sizeof(uint32_t), 0xdecafbad);

  std::mutex gate_mutex;
  std::condition_variable gate_changed;
  bool admitted = false;
  bool release = false;
  device_.set_sdma_pci_effect_admitted_hook_for_test([&] {
    std::unique_lock lock(gate_mutex);
    admitted = true;
    gate_changed.notify_all();
    gate_changed.wait(lock, [&] { return release; });
  });

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{3 * sizeof(uint32_t)});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, doorbell, 0x800,
                               /*write=*/true),
            static_cast<int64_t>(doorbell.size()));

  std::jthread drain([this]() { device_.drain_doorbell_inbox_for_test(); });
  std::future<void> reset;
  struct ScopedGateRelease {
    rocjitsu::GpuPciDevice &device;
    std::jthread &drain;
    std::mutex &mutex;
    std::condition_variable &changed;
    bool &release;

    ~ScopedGateRelease() {
      {
        const std::lock_guard lock(mutex);
        release = true;
      }
      changed.notify_all();
      if (drain.joinable()) {
        drain.join();
      }
      device.set_sdma_pci_effect_admitted_hook_for_test({});
    }
  } cleanup{device_, drain, gate_mutex, gate_changed, release};
  {
    std::unique_lock lock(gate_mutex);
    ASSERT_TRUE(gate_changed.wait_for(lock, std::chrono::seconds(1), [&] { return admitted; }));
  }

  reset = std::async(std::launch::async, [this]() {
    EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  });
  EXPECT_EQ(reset.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout)
      << "reset crossed an admitted PCI effect";

  {
    const std::lock_guard lock(gate_mutex);
    release = true;
  }
  gate_changed.notify_all();
  drain.join();

  ASSERT_EQ(reset.wait_for(std::chrono::seconds(1)), std::future_status::ready);
  reset.get();
  EXPECT_EQ(read_register_at(kScratchRegister), 0u)
      << "a pre-reset SDMA effect mutated the reset register state";
}

TEST_F(GpuDeviceSdma, RetriesUnavailableRingFetchWithoutAnotherDoorbell) {
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };
  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerRingPhysical, 2);
  store_qword(kSchedulerRingPhysical + 4, kSchedulerApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 12, 0);
  store_dword(kSchedulerRingPhysical + 16, 0xdeadbeef);
  transport_.fail_next_read(kSchedulerRingPhysical, simdojo::DmaAccessOutcome::Unavailable);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u)
      << "the transient ring fetch required another guest doorbell";
}

TEST_F(GpuDeviceSdma, RetriesUnsatisfiedMemoryPollWithoutAnotherDoorbell) {
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };
  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerApiStatusPhysical, 0);
  store_dword(kSchedulerRingPhysical + 0 * 4, 0xb0000008);
  store_qword(kSchedulerRingPhysical + 1 * 4, kSchedulerApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 3 * 4, 1);
  store_dword(kSchedulerRingPhysical + 4 * 4, UINT32_MAX);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);

  store_dword(kSchedulerApiStatusPhysical, 1);
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u)
      << "the transient SDMA poll required another guest doorbell";
}

TEST_F(GpuDeviceSdma, RegisterBackedQueueRejectsANonSystemGartRingPage) {
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  // VMID-0 GART entries must select system memory. A merely valid local entry
  // is not a different route to the same bytes, so the queue must remain at
  // its old read pointer rather than consume a ring from guest RAM.
  store_vram_qword(kPageTable + 5 * sizeof(uint64_t), kSchedulerRingPhysical | 0x1);
  store_dword(kSchedulerRingPhysical, 2);
  store_qword(kSchedulerRingPhysical + 4, kSchedulerApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 12, 0);
  store_dword(kSchedulerRingPhysical + 16, 0xdeadbeef);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);

  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);
  EXPECT_EQ(read_register_at(absolute(0x0203)), 0u);
}

TEST_F(GpuDeviceSdma, RegisterBackedQueueRoutesAddressesOutsideTheGartApertureToVram) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kLocalRing = 0x40000;
  constexpr uint64_t kLocalReadPointer = 0x41000;
  constexpr uint64_t kLocalDestination = 0x42000;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kLocalRing >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kLocalRing >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kLocalReadPointer));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kLocalReadPointer >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  // VMID 0 routes the programmed GART aperture through system-memory PTEs and
  // treats addresses outside it as local-memory physical offsets.
  store_vram_dword(kLocalRing, 2);
  store_vram_qword(kLocalRing + 4, kLocalDestination);
  store_vram_dword(kLocalRing + 12, 0);
  store_vram_dword(kLocalRing + 16, 0xdeadbeef);

  const auto coherence = soc_.cache_coherence();
  coherence->mark_translated_local_cache_used();
  const uint64_t before_write = coherence->current_local_line_epoch(kLocalDestination);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);

  EXPECT_EQ(vram_dword_at(kLocalDestination), 0xdeadbeefu);
  EXPECT_EQ(vram_dword_at(kLocalReadPointer), 64u);
  EXPECT_GT(coherence->current_local_line_epoch(kLocalDestination), before_write)
      << "SDMA local writes must retire owner cache tags while maintenance is held";
  EXPECT_EQ(transport_.dword_at(kLocalDestination), 0u);
  EXPECT_EQ(transport_.dword_at(kLocalReadPointer), 0u);
}

TEST_F(GpuDeviceSdma, TerminalFaultSurvivesUnavailableReadPointerPublication) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kFaultSourceGpu = kGartStart + 0x7000;
  constexpr uint64_t kLaterDestinationGpu = kGartStart + 0x8000;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  // A terminal copy fault retires the seven-dword packet. Its read-pointer
  // publication stalls once, and the following valid write must remain
  // unexecuted when publication is retried autonomously.
  store_dword(kSchedulerRingPhysical + 0 * 4, 1);
  store_dword(kSchedulerRingPhysical + 1 * 4, 0);
  store_qword(kSchedulerRingPhysical + 3 * 4, kFaultSourceGpu);
  store_qword(kSchedulerRingPhysical + 5 * 4, kLaterDestinationGpu);
  store_dword(kSchedulerRingPhysical + 7 * 4, 2);
  store_qword(kSchedulerRingPhysical + 8 * 4, kLaterDestinationGpu);
  store_dword(kSchedulerRingPhysical + 10 * 4, 0);
  store_dword(kSchedulerRingPhysical + 11 * 4, 0xdeadbeef);

  transport_.fail_next_read(kSchedulerApiStatusPhysical, simdojo::DmaAccessOutcome::Faulted);
  transport_.fail_next_write(kSchedulerReadPointerPhysical, simdojo::DmaAccessOutcome::Unavailable);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{48});
  ring_doorbell(0x800, doorbell);
  // Wait for the terminal scheduler turn, including its retried publication.
  // The doorbell drain's idle window can end before that asynchronous work.
  EXPECT_FALSE(device_.synchronize_sdma_queue_for_test(/*engine=*/0));
  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 28u);
  EXPECT_EQ(transport_.dword_at(kSchedulerRingFencePhysical), 0u);

  device_.drain_doorbell_inbox_for_test();
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 28u);
  EXPECT_EQ(transport_.dword_at(kSchedulerRingFencePhysical), 0u)
      << "a terminal packet outcome was forgotten after publication retried";
}

TEST_F(GpuDeviceSdma, RegisterReconfigurationWithPendingPacketFailsClosed) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kPollGpu = kGartStart + 0x7000;
  constexpr uint64_t kReplacementRingGpu = kGartStart + 0x8000;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerApiStatusPhysical, 0);
  store_dword(kSchedulerRingPhysical + 0 * 4, 0xb0000008);
  store_qword(kSchedulerRingPhysical + 1 * 4, kPollGpu);
  store_dword(kSchedulerRingPhysical + 3 * 4, 1);
  store_dword(kSchedulerRingPhysical + 4 * 4, UINT32_MAX);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{24});
  ring_doorbell(0x800, doorbell);
  ASSERT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);

  // Repoint the MMIO queue while the unsatisfied poll is retained. Replacing
  // that runtime would lose the old packet state and execute this new ring as
  // though the old queue had reached a clean lifetime boundary.
  store_dword(kSchedulerRingFencePhysical + 0 * 4, 2);
  store_qword(kSchedulerRingFencePhysical + 1 * 4, kRingFenceGpu);
  store_dword(kSchedulerRingFencePhysical + 3 * 4, 0);
  store_dword(kSchedulerRingFencePhysical + 4 * 4, 0xdeadbeef);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kReplacementRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kReplacementRingGpu >> 40));

  doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{20});
  ring_doorbell(0x800, doorbell);
  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 0u);
}

TEST_F(GpuDeviceSdma, ExecutesAnIndirectBufferAndSignalsItsFence) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kInterruptRing = 0x300000;
  constexpr uint64_t kInterruptWritePointer = 0x301000;
  constexpr uint64_t kHdpFlush = 0x44000;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  // The interrupt ring is in guest-physical memory. A trap after the fence must
  // publish one SDMA entry and raise the device's sole MSI-X vector.
  write_register_at(0x448c, static_cast<uint32_t>(kInterruptRing >> 8));
  write_register_at(0x4490, static_cast<uint32_t>(kInterruptRing >> 40));
  write_register_at(0x4498, static_cast<uint32_t>(kInterruptWritePointer));
  write_register_at(0x4494, static_cast<uint32_t>(kInterruptWritePointer >> 32));
  write_register_at(0x4480, (10u << 1) | (1u << 0) | (1u << 17) | (2u << 28));
  write_register_at(kHdpFlush, 0xfeedface);

  // The IB writes the self-test sentinel and is padded to its required
  // eight-dword boundary with one burst NOP packet.
  store_dword(kApiStatusPhysical + 0 * 4, 2);
  store_qword(kApiStatusPhysical + 1 * 4, kRingFenceGpu);
  store_dword(kApiStatusPhysical + 3 * 4, 0);
  store_dword(kApiStatusPhysical + 4 * 4, 0xdeadbeef);
  store_dword(kApiStatusPhysical + 5 * 4, 2u << 16);

  // A complete amdgpu IB submission begins with the driver's five-dword
  // conditional envelope. The polling word is initialized to CONTINUE (one),
  // so the following 27 dwords execute: the HDP register write, INDIRECT
  // packet, cache request, fence, trap, and final alignment padding.
  store_dword(kSchedulerRingFencePhysical, 1);
  store_dword(kSchedulerRingPhysical + 0 * 4, 9);
  store_qword(kSchedulerRingPhysical + 1 * 4, kSchedulerRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 3 * 4, 1);
  store_dword(kSchedulerRingPhysical + 4 * 4, 27);
  store_dword(kSchedulerRingPhysical + 5 * 4, 14);
  store_dword(kSchedulerRingPhysical + 6 * 4, kHdpFlush);
  store_dword(kSchedulerRingPhysical + 7 * 4, 0);
  store_dword(kSchedulerRingPhysical + 8 * 4, 1u << 16);
  store_dword(kSchedulerRingPhysical + 10 * 4, 4);
  store_qword(kSchedulerRingPhysical + 11 * 4, kApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 13 * 4, 8);
  store_dword(kSchedulerRingPhysical + 16 * 4, 17);
  store_dword(kSchedulerRingPhysical + 22 * 4, 5);
  store_qword(kSchedulerRingPhysical + 23 * 4, kSchedulerApiStatusGpu);
  store_dword(kSchedulerRingPhysical + 25 * 4, 7);
  store_dword(kSchedulerRingPhysical + 26 * 4, 6);
  store_dword(kSchedulerRingPhysical + 28 * 4, 3u << 16);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{128});
  ring_doorbell(0x800, doorbell);
  // The inbox drain can return between asynchronous SDMA service turns.
  // The trap can also reach the owner before the final alignment NOP retires.
  // Wait for the submitted work before checking fences and the trap.
  ASSERT_TRUE(device_.synchronize_sdma_queue_for_test(/*engine=*/0));

  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0xdeadbeefu);
  EXPECT_EQ(transport_.dword_at(kSchedulerApiStatusPhysical), 7u);
  EXPECT_EQ(read_register_at(kHdpFlush), 0u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 128u);
  EXPECT_EQ(transport_.dword_at(kInterruptRing), 0x0000310au)
      << "client 0x0a and source 49 identify the SDMA trap";
  EXPECT_EQ(transport_.dword_at(kInterruptRing + 3 * sizeof(uint32_t)), 2u << 16)
      << "node two identifies the first XCC to the driver";
  EXPECT_EQ(transport_.dword_at(kInterruptWritePointer), 32u);
  ASSERT_EQ(transport_.triggered().size(), 1u);
  EXPECT_EQ(transport_.triggered().front(), 0u);
}

TEST_F(GpuDeviceSdma, SkipsAConditionalRegionWhenTheReferenceDoesNotMatch) {
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerRingFencePhysical, 0);
  store_dword(kSchedulerRingPhysical + 0 * 4, 9);
  store_qword(kSchedulerRingPhysical + 1 * 4, kSchedulerRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 3 * 4, 1);
  store_dword(kSchedulerRingPhysical + 4 * 4, 5);

  // This first write is the skipped five-dword region. The second write must
  // still execute, proving that COND_EXE resumes at the declared boundary.
  store_dword(kSchedulerRingPhysical + 5 * 4, 2);
  store_qword(kSchedulerRingPhysical + 6 * 4, kRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 8 * 4, 0);
  store_dword(kSchedulerRingPhysical + 9 * 4, 0x11111111);
  store_dword(kSchedulerRingPhysical + 10 * 4, 2);
  store_qword(kSchedulerRingPhysical + 11 * 4, kRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 13 * 4, 0);
  store_dword(kSchedulerRingPhysical + 14 * 4, 0x22222222);
  store_dword(kSchedulerRingPhysical + 15 * 4, 0);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);

  EXPECT_EQ(transport_.dword_at(kRingFencePhysical), 0x22222222u);
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u);
}

TEST_F(GpuDeviceSdma, CompletesSatisfiedRegisterAndMemoryPolls) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kHdpFlush = 0x44000;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  write_register_at(kHdpFlush, 0x5a);
  store_dword(kRingFencePhysical, 0xa5);

  // Function three is masked equality. The first packet polls MMIO and the
  // second polls GPU memory; both are already satisfied in this synchronous
  // model, as the driver's VM-flush and pipeline-sync packets require.
  store_dword(kSchedulerRingPhysical + 0 * 4, 0x30000008);
  store_dword(kSchedulerRingPhysical + 1 * 4, kHdpFlush);
  store_dword(kSchedulerRingPhysical + 3 * 4, 0x5a);
  store_dword(kSchedulerRingPhysical + 4 * 4, 0xff);
  store_dword(kSchedulerRingPhysical + 6 * 4, 0xb0000008);
  store_qword(kSchedulerRingPhysical + 7 * 4, kRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 9 * 4, 0xa5);
  store_dword(kSchedulerRingPhysical + 10 * 4, 0xff);
  // Hardware accepts writes to registers outside this stage's behavioural
  // model. Like a direct guest MMIO write, the packet is consumed and the
  // absent register continues to read as zero rather than stalling the ring.
  store_dword(kSchedulerRingPhysical + 12 * 4, 14);
  store_dword(kSchedulerRingPhysical + 13 * 4, 0x4280);
  store_dword(kSchedulerRingPhysical + 14 * 4, 0x12345678);
  store_dword(kSchedulerRingPhysical + 15 * 4, 0);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);

  // Satisfied polls still complete asynchronously after the inbox drain.
  ASSERT_TRUE(device_.synchronize_sdma_queue_for_test(/*engine=*/0));
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u);
}

TEST_F(GpuDeviceSdma, AppliesEveryRegisterPollComparisonInTheSdmaPacketProcessor) {
  constexpr uint64_t kSdmaBase = 0x1260;
  constexpr uint64_t kHdpFlush = 0x44000;
  constexpr uint32_t kObserved = 5;
  constexpr uint32_t kMask = 0xff;
  constexpr uint32_t kPacketDwords = 6;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);
  write_register_at(kHdpFlush, kObserved);

  struct RegisterPollCase {
    uint32_t function;
    uint32_t reference;
  };
  constexpr std::array<RegisterPollCase, 6> kCases = {{
      {.function = 1, .reference = kObserved + 1},
      {.function = 2, .reference = kObserved},
      {.function = 3, .reference = kObserved},
      {.function = 4, .reference = kObserved + 1},
      {.function = 5, .reference = kObserved},
      {.function = 6, .reference = kObserved - 1},
  }};

  for (std::size_t case_index = 0; case_index < kCases.size(); ++case_index) {
    const uint64_t packet_dword = case_index * kPacketDwords;
    store_dword(kSchedulerRingPhysical + (packet_dword + 0) * sizeof(uint32_t),
                8u | (kCases[case_index].function << 28));
    store_dword(kSchedulerRingPhysical + (packet_dword + 1) * sizeof(uint32_t), kHdpFlush);
    store_dword(kSchedulerRingPhysical + (packet_dword + 2) * sizeof(uint32_t), 0);
    store_dword(kSchedulerRingPhysical + (packet_dword + 3) * sizeof(uint32_t),
                kCases[case_index].reference);
    store_dword(kSchedulerRingPhysical + (packet_dword + 4) * sizeof(uint32_t), kMask);
    store_dword(kSchedulerRingPhysical + (packet_dword + 5) * sizeof(uint32_t), 0);
  }

  constexpr uint64_t kWritePointer = kCases.size() * kPacketDwords * sizeof(uint32_t);
  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(kWritePointer);
  ring_doorbell(0x800, doorbell);
  ASSERT_TRUE(device_.synchronize_sdma_queue_for_test(/*engine=*/0));

  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), kWritePointer);
}

TEST_F(GpuDeviceSdma, FillsGpuMemoryWithARepeatedDword) {
  constexpr uint64_t kSdmaBase = 0x1260;
  const auto absolute = [](uint64_t reg) { return (kSdmaBase + reg) * 4; };

  write_register_at(absolute(0x0200), (10u << 1) | 0x1001u);
  write_register_at(absolute(0x0201), static_cast<uint32_t>(kSchedulerRingGpu >> 8));
  write_register_at(absolute(0x0202), static_cast<uint32_t>(kSchedulerRingGpu >> 40));
  write_register_at(absolute(0x0207), static_cast<uint32_t>(kSchedulerReadPointerGpu));
  write_register_at(absolute(0x0208), static_cast<uint32_t>(kSchedulerReadPointerGpu >> 32));
  write_register_at(absolute(0x020f), 0x10000000);
  write_register_at(absolute(0x0211), 0x800);

  store_dword(kSchedulerRingPhysical + 0 * 4, 11);
  store_qword(kSchedulerRingPhysical + 1 * 4, kRingFenceGpu);
  store_dword(kSchedulerRingPhysical + 3 * 4, 0xa1b2c3d4);
  store_dword(kSchedulerRingPhysical + 4 * 4, 15);
  store_dword(kSchedulerRingPhysical + 5 * 4, 10u << 16);

  auto doorbell = std::bit_cast<std::array<std::byte, 8>>(uint64_t{64});
  ring_doorbell(0x800, doorbell);

  for (uint64_t offset = 0; offset < 16; offset += sizeof(uint32_t)) {
    EXPECT_EQ(transport_.dword_at(kRingFencePhysical + offset), 0xa1b2c3d4u);
  }
  EXPECT_EQ(transport_.dword_at(kSchedulerReadPointerPhysical), 64u);
}

// Delivering an interrupt is three things that mean nothing apart: the entry
// goes into the ring, the write pointer is published so the driver knows it is
// there, and the message is raised so the driver looks. The driver reads that
// pointer out of *guest memory* rather than out of the register, so publishing
// it only to the register would leave the driver waiting forever.
class GpuDeviceDelivery : public GpuDevice {
protected:
  static constexpr uint64_t kRingBase = 0x900000000;
  static constexpr uint64_t kWptrAddress = 0x900001000;
  static constexpr uint64_t kRingBytes = 4096;
  static constexpr uint64_t kInterruptEntryBytes = 32;

  RecordingTransport transport_;
  simdojo::PciDevice::Transport attached_;

  void SetUp() override {
    ASSERT_TRUE(device_.usable());
    attached_ = {.irq = &transport_, .dma = &transport_};
    ASSERT_TRUE(device_.attach_transport(&attached_));
    program_ring();
  }

  void program_ring() {
    // A 4 KiB ring above the 32-bit boundary, its write pointer published just
    // past it, switched on and at a bus address. 4 KiB is 1024 dwords, so the
    // size field is 10.
    write_register_at(0x448c, static_cast<uint32_t>(kRingBase >> 8));
    write_register_at(0x4490, static_cast<uint32_t>(kRingBase >> 40) & 0xff);
    write_register_at(0x4498, static_cast<uint32_t>(kWptrAddress));
    write_register_at(0x4494, static_cast<uint32_t>(kWptrAddress >> 32) & 0xffff);
    write_register_at(0x4480, (10u << 1) | (1u << 0) | (1u << 17) | (2u << 28));
  }

  void TearDown() override { device_.detach_transport(&attached_); }
};

TEST_F(GpuDeviceDelivery, PutsTheEntryInTheRingThenPointsAtItThenRaises) {
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34, .data = {0xaaaa}}));

  // The two identifiers the driver looks a handler up by share the first dword.
  EXPECT_EQ(transport_.dword_at(kRingBase) & 0xffff, 0x3412u);
  EXPECT_EQ(transport_.dword_at(kRingBase + 16), 0xaaaau) << "the source's own data";
  // Everything describing work this device does not run stays zero.
  EXPECT_EQ(transport_.dword_at(kRingBase + 4), 0u) << "timestamp";
  EXPECT_EQ(transport_.dword_at(kRingBase + 12), 0u) << "process and node";

  EXPECT_EQ(transport_.dword_at(kWptrAddress), 32u)
      << "the driver reads the write pointer from memory, not from the register";
  ASSERT_EQ(transport_.triggered().size(), 1u);
  EXPECT_EQ(transport_.triggered()[0], 0u) << "the one vector the device advertises";
}

TEST_F(GpuDeviceDelivery, MarshalsCommandProcessorInterruptsOntoThePciOwnerThread) {
  const std::thread::id owner_thread = std::this_thread::get_id();
  std::thread::id producer_thread;
  std::jthread producer([&] {
    producer_thread = std::this_thread::get_id();
    device_.deliver_cp_interrupt_for_test(7, 0xfeedface);
  });
  producer.join();

  EXPECT_TRUE(transport_.triggered().empty())
      << "the command processor delivered through PCI from its producer thread";
  device_.drain_doorbell_inbox_for_test();

  EXPECT_EQ(device_.last_cp_interrupt_thread_for_test(), owner_thread);
  EXPECT_NE(device_.last_cp_interrupt_thread_for_test(), producer_thread);
  ASSERT_EQ(transport_.triggered().size(), 1u);
  EXPECT_EQ(transport_.dword_at(kRingBase + 3 * sizeof(uint32_t)) & 0xffffu, 7u);
  EXPECT_EQ(transport_.dword_at(kRingBase + 4 * sizeof(uint32_t)), 0xfeedfaceu);
}

TEST_F(GpuDeviceDelivery, MarshalsVmFaultInterruptWithProcessAndPage) {
  constexpr uint64_t kFaultAddress = 0x123456789abcdeu;
  std::jthread producer([&] {
    device_.report_vm_fault_for_test(7, kFaultAddress, rocjitsu::amdgpu::VmAccessKind::Write);
  });
  producer.join();

  EXPECT_TRUE(transport_.triggered().empty());
  device_.drain_doorbell_inbox_for_test();

  ASSERT_EQ(transport_.triggered().size(), 1u);
  EXPECT_EQ(transport_.dword_at(kRingBase) & 0x0fffu, 0x001bu);
  EXPECT_EQ((transport_.dword_at(kRingBase) >> 24) & 0xfu, 3u);
  EXPECT_EQ(transport_.dword_at(kRingBase + 12), (2u << 16) | 7u);
  EXPECT_EQ(transport_.dword_at(kRingBase + 16), static_cast<uint32_t>(kFaultAddress >> 12));
  EXPECT_EQ(transport_.dword_at(kRingBase + 20),
            static_cast<uint32_t>((kFaultAddress >> 44) & 0xf));
  EXPECT_EQ(transport_.dword_at(kWptrAddress), kInterruptEntryBytes);
}

TEST_F(GpuDeviceDelivery, SerializesFaultAndCompletionInterruptsOnThePciOwnerThread) {
  std::jthread fault([&] {
    device_.report_vm_fault_for_test(7, 0x1234000, rocjitsu::amdgpu::VmAccessKind::Write);
  });
  std::jthread completion([&] { device_.deliver_cp_interrupt_for_test(7, 0x22222222); });
  fault.join();
  completion.join();

  EXPECT_TRUE(transport_.triggered().empty())
      << "neither external producer may publish the multi-step ring transaction";

  device_.drain_doorbell_inbox_for_test();

  ASSERT_EQ(transport_.triggered().size(), 2u);
  EXPECT_EQ(transport_.dword_at(kWptrAddress), 2 * kInterruptEntryBytes);
  const uint32_t first = transport_.dword_at(kRingBase) & 0xffffu;
  const uint32_t second = transport_.dword_at(kRingBase + kInterruptEntryBytes) & 0xffffu;
  EXPECT_TRUE((first == 0x001bu && second == 0xb514u) || (first == 0xb514u && second == 0x001bu))
      << "both requests must occupy distinct entries regardless of producer order";
}

// The write pointer says where the next entry goes, so an entry must land at
// it. A device that always wrote to the start of the ring would pass every
// other test here.
TEST_F(GpuDeviceDelivery, PlacesEachEntryAtTheCurrentWritePointer) {
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 1, .source_id = 1}));
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 2, .source_id = 2}));

  EXPECT_EQ(transport_.dword_at(kRingBase) & 0xffff, 0x0101u) << "the first entry stays put";
  EXPECT_EQ(transport_.dword_at(kRingBase + 32) & 0xffff, 0x0202u)
      << "the second follows it rather than overwriting it";
  EXPECT_EQ(transport_.dword_at(kWptrAddress), 64u);
  EXPECT_EQ(read_register_at(0x4488), 64u) << "the register shadows the published pointer";
}

// The write pointer is a register the guest can write, and this is where its
// value becomes an address. The driver's own pointer shadows sit immediately
// after the ring, so an entry placed at an unaligned offset would run off the
// end and overwrite exactly the words the interrupt protocol depends on.
TEST_F(GpuDeviceDelivery, NeverWritesPastTheRingHoweverTheGuestSetsThePointer) {
  for (const uint32_t hostile : {static_cast<uint32_t>(kRingBytes - 1),
                                 static_cast<uint32_t>(kRingBytes - 4), 0xffffffffu, 0x7u}) {
    // All three, so a failure names the pointer that actually caused it rather
    // than re-reporting an earlier iteration's write against this one's value.
    transport_.clear_memory();
    transport_.clear_writes();
    transport_.clear_triggered();
    write_register_at(0x4488, hostile);

    ASSERT_TRUE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}))
        << "pointer " << hostile;

    // Checked per write rather than by highest address touched: the driver puts
    // its pointer shadows immediately after the ring, so an entry that overran
    // would land on exactly the address the pointer is legitimately published
    // to, and the two are indistinguishable by address alone.
    for (const auto &[address, length] : transport_.writes()) {
      if (length != kInterruptEntryBytes) {
        continue;
      }
      EXPECT_LE(address + length, kRingBase + kRingBytes)
          << "an entry written at " << std::hex << address << " with the pointer set to " << hostile
          << " runs past the ring, onto the driver's own pointer shadows";
    }
  }
}

TEST_F(GpuDeviceDelivery, WrapsTheWritePointerAtTheEndOfTheRing) {
  constexpr std::size_t kEntries = kRingBytes / 32;
  for (std::size_t i = 0; i < kEntries; ++i) {
    ASSERT_TRUE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));
  }

  EXPECT_EQ(transport_.dword_at(kWptrAddress), 0u) << "a filled ring wraps to its start";
  EXPECT_EQ(transport_.triggered().size(), kEntries);
}

// Nothing partial: a delivery that cannot finish must not leave a pointer
// naming an entry that was never written, which the driver would decode out of
// whatever the ring happened to contain.
// The registers are separate and the driver writes them in whatever order it
// likes, so a ring can be switched on before its base has been given. Zero
// there means unset, not "the ring is at address zero" -- delivering anyway
// would write entries over whatever the guest keeps in its first page.
TEST_F(GpuDeviceDelivery, DeclinesARingEnabledBeforeItsBaseWasProgrammed) {
  write_register_at(0x448c, 0);
  write_register_at(0x4490, 0);
  ASSERT_EQ(device_.interrupt_ring().base, 0u) << "the base must be unset for this to prove it";
  ASSERT_TRUE(device_.interrupt_ring().enabled) << "and the ring still switched on";

  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34, .data = {0xaaaa}}));
  EXPECT_TRUE(transport_.writes().empty()) << "an entry was written into guest-physical zero";
  EXPECT_TRUE(transport_.triggered().empty()) << "a message was raised for an entry never written";
}

TEST_F(GpuDeviceDelivery, PublishesNothingWhenGuestMemoryCannotBeReached) {
  transport_.refuse_writes(true);

  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));

  EXPECT_TRUE(transport_.triggered().empty()) << "a message with nothing behind it";
  EXPECT_EQ(transport_.dword_at(kWptrAddress), 0u);
}

// Publishing the pointer is the second of two writes. If it fails, the entry is
// already in the ring -- harmless, since nothing points at it -- but the message
// must not go out, or the driver would read a pointer that never moved.
TEST_F(GpuDeviceDelivery, RaisesNothingWhenThePointerCannotBePublished) {
  transport_.accept_writes_before_refusing(1);

  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));

  EXPECT_TRUE(transport_.triggered().empty());
  EXPECT_EQ(transport_.dword_at(kWptrAddress), 0u) << "the pointer never moved";
  EXPECT_NE(transport_.dword_at(kRingBase), 0u)
      << "the entry stays in the ring with nothing pointing at it, to be overwritten";
}

// The third outcome the contract describes: everything is published and only
// the message fails. The entry and the pointer must stay, so the next message
// covers them -- rolling them back would lose an entry the driver may already
// have seen.
TEST_F(GpuDeviceDelivery, LeavesTheEntryPublishedWhenTheMessageIsRefused) {
  transport_.refuse_trigger(true);

  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));

  EXPECT_EQ(transport_.dword_at(kWptrAddress), 32u) << "the pointer stays advanced";
  EXPECT_NE(transport_.dword_at(kRingBase), 0u) << "and the entry stays in the ring";
}

// A ring may be switched on with messages switched off, in which case entries
// accumulate for the driver to find when it next looks. The device decodes that
// field, so it has to act on it.
TEST_F(GpuDeviceDelivery, FillsTheRingWithoutRaisingWhenMessagesAreOff) {
  write_register_at(0x4480, (10u << 1) | (1u << 0) | (2u << 28));

  EXPECT_TRUE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));

  EXPECT_NE(transport_.dword_at(kRingBase), 0u) << "the entry is written";
  EXPECT_EQ(transport_.dword_at(kWptrAddress), 32u) << "and pointed at";
  EXPECT_TRUE(transport_.triggered().empty()) << "but no message goes out";
}

// A ring the driver has not switched on, one whose addresses are in a space
// this device cannot resolve, one too small to hold an entry, or one with
// nowhere to publish its pointer, is declined rather than written to: such an
// address still names a real guest page and would quietly corrupt it.
TEST_F(GpuDeviceDelivery, DeclinesARingItCannotSafelyWriteTo) {
  write_register_at(0x4480, (10u << 1) | (1u << 17) | (2u << 28));
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2})) << "not enabled";

  write_register_at(0x4480, (10u << 1) | (1u << 0) | (1u << 17) | (4u << 28));
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2})) << "translated";

  write_register_at(0x4480, (2u << 1) | (1u << 0) | (1u << 17) | (2u << 28));
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}))
      << "a ring too small to hold one entry";

  // The size field is five bits, so a guest can ask for a ring far larger than
  // the sixteen-bit write-pointer field can name. Accepting one would have the
  // device wrap at the field width while the driver wrapped at the ring size,
  // and the driver would decode the never-written remainder as entries.
  write_register_at(0x4480, (17u << 1) | (1u << 0) | (1u << 17) | (2u << 28));
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}))
      << "a ring with entries the write pointer could never name";

  write_register_at(0x4480, (10u << 1) | (1u << 0) | (1u << 17) | (2u << 28));
  write_register_at(0x4498, 0);
  write_register_at(0x4494, 0);
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}))
      << "nowhere to publish the pointer";

  EXPECT_TRUE(transport_.triggered().empty());
  EXPECT_TRUE(transport_.memory_empty()) << "nothing was written anywhere";
}

// Without a transport there is no guest to reach and no line to raise, which is
// the state between construction and being served.
TEST_F(GpuDeviceDelivery, DeclinesWithNoTransportAttached) {
  // A transport that can raise a line but cannot reach memory, and then one
  // that can reach memory but cannot raise a line. Neither can deliver, and
  // neither may write a partial entry on the way to finding that out.
  device_.detach_transport(&attached_);
  simdojo::PciDevice::Transport no_engine{.irq = &transport_, .dma = nullptr};
  ASSERT_TRUE(device_.attach_transport(&no_engine));
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));

  ASSERT_TRUE(device_.detach_transport(&no_engine));
  simdojo::PciDevice::Transport no_sink{.irq = nullptr, .dma = &transport_};
  ASSERT_TRUE(device_.attach_transport(&no_sink));
  EXPECT_FALSE(device_.deliver_interrupt({.client_id = 1, .source_id = 2}));
  ASSERT_TRUE(device_.detach_transport(&no_sink));
  ASSERT_TRUE(device_.attach_transport(&attached_));

  EXPECT_TRUE(transport_.memory_empty());
}

// A device serves one transport at a time. An unchecked store let a second one
// take a live device from the first silently: the first kept its pointers and
// its belief that it owned the function, while every interrupt the device
// raised went to the second. The refusal is what makes that a reported error at
// the moment it happens rather than a device that answers reads for a transport
// nobody is behind.
TEST_F(GpuDeviceDelivery, RefusesASecondTransportAndKeepsServingTheFirst) {
  // SetUp already attached transport_, so the device is spoken for.
  RecordingTransport interloper;
  simdojo::PciDevice::Transport rival{.irq = &interloper, .dma = &interloper};
  EXPECT_FALSE(device_.attach_transport(&rival))
      << "a second transport was allowed to take an attached device";
  EXPECT_FALSE(device_.detach_transport(&rival))
      << "a transport that never won the device was allowed to release it";
  EXPECT_TRUE(device_.transport_attached());

  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  EXPECT_TRUE(interloper.memory_empty()) << "the refused transport was still reached";
  EXPECT_TRUE(interloper.triggered().empty()) << "the refused transport was still raised";
  EXPECT_FALSE(transport_.memory_empty()) << "the owning transport stopped being served";

  // And the device is attachable again once its owner lets go, so a refusal is
  // not a device permanently locked to a transport that has gone away.
  EXPECT_TRUE(device_.detach_transport(&attached_));
  EXPECT_FALSE(device_.transport_attached());
  EXPECT_TRUE(device_.attach_transport(&rival));
  EXPECT_TRUE(device_.detach_transport(&rival));
}

// The HDP flush is a write to a hole the bus reserves rather than to any block's
// register. An unmodelled register drops writes and reads back zero, so reading
// back what was written is a positive check that the hole is answered -- and
// unlike inspecting the unmodelled report, it cannot pass because the report
// happens to be empty or its formatting changed.
TEST_F(GpuDevice, AcceptsTheHdpFlushTheDriverIssues) {
  ASSERT_TRUE(device_.usable());
  constexpr uint64_t kFlushHole = 0x44000;
  const auto coherence = soc_.cache_coherence();
  coherence->mark_translated_local_cache_used();
  const uint64_t before_flush = coherence->current_local_backing_epoch();

  write_register_at(kFlushHole, 0xdeadbeef);

  EXPECT_EQ(read_register_at(kFlushHole), 0xdeadbeefu)
      << "the flush hole is not modelled, so the write was dropped";
  EXPECT_GT(coherence->current_local_backing_epoch(), before_flush)
      << "the stock HDP handshake must retire cached local data";

  const uint64_t before_vram_write = coherence->current_local_line_epoch(0x1000);
  auto data = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0x12345678});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kVramBar, data, 0x1000, true), 4);
  EXPECT_GT(coherence->current_local_line_epoch(0x1000), before_vram_write)
      << "a trapped local-memory write must also retire cached local data";
}

// The pinned driver binds every NBIF revision from 7.11.0 through 7.11.3 to
// the same implementation and remap. Exact matching therefore needs one row
// for each supported revision rather than treating the .0 profile as a range.
TEST(GpuDeviceHdpFlush, AnswersTheHoleForEverySupportedNbifRevision) {
  for (const uint8_t revision : {uint8_t{0}, uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
    rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
    bool changed_revision = false;
    for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
      if (block.hardware_id == rocjitsu::IpHardwareId::Nbif) {
        block.revision = revision;
        changed_revision = true;
      }
    }
    ASSERT_TRUE(changed_revision) << "the profile has no NBIF record to exercise";

    rocjitsu::GpuPciDevice device("revision", spec, nullptr);
    ASSERT_TRUE(device.usable());
    constexpr uint64_t kFlushHole = 0x44000;
    auto written = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0xdeadbeef});
    ASSERT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, written, kFlushHole,
                                /*write=*/true),
              4);

    std::array<std::byte, 4> read_back{};
    ASSERT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, read_back, kFlushHole,
                                /*write=*/false),
              4);
    EXPECT_EQ(std::bit_cast<uint32_t>(read_back), 0xdeadbeefu)
        << "NBIF 7.11." << static_cast<uint16_t>(revision);
  }
}

// The driver's NBIF selection uses the complete IP version. It groups 7.11.0
// through 7.11.3 under this remap, but a revision beyond those exact arms must
// not silently inherit their flush hole.
TEST(GpuDeviceHdpFlush, DoesNotAnswerAHoleForAnUnknownNbifRevision) {
  rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
  bool changed_revision = false;
  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::Nbif) {
      ASSERT_EQ(block.revision, 0);
      block.revision = 4;
      changed_revision = true;
    }
  }
  ASSERT_TRUE(changed_revision) << "the profile has no NBIF record to exercise";

  rocjitsu::GpuPciDevice mismatched("mismatched", spec, nullptr);
  ASSERT_TRUE(mismatched.usable()) << "an unknown bus hole does not invalidate the whole device";
  constexpr uint64_t kFlushHole = 0x44000;
  auto written = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0xdeadbeef});
  ASSERT_EQ(mismatched.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, written, kFlushHole,
                                  /*write=*/true),
            4);

  std::array<std::byte, 4> read_back{};
  ASSERT_EQ(mismatched.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, read_back, kFlushHole,
                                  /*write=*/false),
            4);
  EXPECT_EQ(std::bit_cast<uint32_t>(read_back), 0u)
      << "NBIF 7.11.4 was answered with the flush hole verified only through 7.11.3";
}

// The driver asks the bus for one vector of any kind and treats not getting one
// as fatal rather than as doing without: `pci_alloc_irq_vectors` returning
// negative fails the interrupt block's initialization, which fails the probe.
// So a function advertising no interrupt capability at all is refused before it
// has raised, or failed to raise, anything.
TEST_F(GpuDevice, AdvertisesAnInterruptTheDriverCanAllocate) {
  const simdojo::InterruptSpec interrupts = device_.interrupts();

  EXPECT_NE(interrupts.kind, simdojo::InterruptKind::None)
      << "a device with no interrupt capability fails the driver's probe";
  // The kind is deliberately not asserted: this stage advertises a pin and a
  // later one advertises MSI-X, and freezing the kind here would only record
  // which stage this is. That the transport can actually advertise whichever
  // kind is asked for is checked next to the transport, in bus_plan_test: this
  // device is modelled whether or not the vfio-user backend is built, so a test
  // here that called into it would leave the whole suite unlinkable without it.
}

// The message table is memory the guest writes to say where an interrupt should
// be delivered, so it needs a BAR of its own that traps. Putting it in a corner
// of the register aperture would let a table entry and a register land on the
// same address, and the two are read by entirely different machinery.
TEST_F(GpuDevice, CarriesTheMessageTableInATrappedBarOfItsOwn) {
  ASSERT_TRUE(device_.usable());
  const simdojo::InterruptSpec interrupts = device_.interrupts();
  ASSERT_EQ(interrupts.kind, simdojo::InterruptKind::MsiX);

  const simdojo::BarSpec *table = bar(interrupts.table_bar);
  ASSERT_NE(table, nullptr) << "the table is advertised in a BAR that does not exist";
  EXPECT_LT(table->backing_fd, 0) << "a mapped table would let the guest change it unobserved";
  EXPECT_TRUE(table->mmap_areas.empty());
  EXPECT_NE(interrupts.table_bar, rocjitsu::GpuPciDevice::kRegisterBar);

  // Both structures have to fit, and the pending bits must not start inside the
  // table: one vector's entry is 16 bytes and its pending bit is in the first 8.
  const uint64_t table_bytes = interrupts.vectors * 16;
  EXPECT_LE(interrupts.table_offset + table_bytes, interrupts.pending_offset);
  EXPECT_LE(interrupts.pending_offset + 8, table->size);
}

// The table is plain storage, but it has to be storage: a write the device
// dropped would leave the guest believing it had programmed a destination.
TEST_F(GpuDevice, RemembersWhatTheGuestWritesIntoTheMessageTable) {
  ASSERT_TRUE(device_.usable());
  const simdojo::InterruptSpec interrupts = device_.interrupts();
  const int table_bar = interrupts.table_bar;
  auto raw = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0xfeedface});

  ASSERT_EQ(device_.bar_access(table_bar, raw, interrupts.table_offset, /*write=*/true), 4);

  std::array<std::byte, 4> read_back{};
  ASSERT_EQ(device_.bar_access(table_bar, read_back, interrupts.table_offset, /*write=*/false), 4);
  EXPECT_EQ(std::bit_cast<uint32_t>(read_back), 0xfeedfaceu);
}

TEST_F(GpuDevice, ExposesNoPrivatePageTableMailboxInBar4) {
  ASSERT_TRUE(device_.usable());
  const simdojo::BarSpec *table = bar(rocjitsu::GpuPciDevice::kMsixBar);
  ASSERT_NE(table, nullptr);
  EXPECT_EQ(table->size, rocjitsu::GpuPciDevice::kMsixBarBytes);
  std::array<std::byte, 4> bytes{};
  EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kMsixBar, bytes, 0x2000,
                               /*write=*/false),
            -1);
  EXPECT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kMsixBar, bytes, 0x2000,
                               /*write=*/true),
            -1);
}

TEST_F(GpuDevice, PresentsTheClassAmdgpuBindsOn) {
  const simdojo::PciId id = device_.pci_id();

  EXPECT_EQ(id.vendor, 0x1002);
  EXPECT_EQ(id.cls, 0x12) << "processing accelerator";
  EXPECT_EQ(id.subcls, 0x00);
}

TEST_F(GpuDevice, ExposesAMappableVideoMemoryAperture) {
  ASSERT_TRUE(device_.usable());
  const simdojo::BarSpec *vram = bar(rocjitsu::GpuPciDevice::kVramBar);

  ASSERT_NE(vram, nullptr);
  EXPECT_EQ(vram->size, kVramBytes);
  EXPECT_TRUE(vram->is_64bit);
  EXPECT_TRUE(vram->prefetch);
  if (!rocjitsu::VramStore::kCanMapAperture) {
    // This host serves the aperture by file offset, so the BAR traps.
    EXPECT_LT(vram->backing_fd, 0);
    EXPECT_TRUE(vram->mmap_areas.empty());
    return;
  }
  EXPECT_GE(vram->backing_fd, 0) << "the guest must be able to map video memory";
  ASSERT_EQ(vram->mmap_areas.size(), 1u);
  EXPECT_EQ(vram->mmap_areas[0].length, kVramBytes);
}

// Registers must trap even though memory does not: a read has to be answered by
// the model rather than served from a page the guest mapped.
TEST_F(GpuDevice, TrapsEveryRegisterAccess) {
  const simdojo::BarSpec *registers = bar(rocjitsu::GpuPciDevice::kRegisterBar);

  ASSERT_NE(registers, nullptr);
  EXPECT_LT(registers->backing_fd, 0);
  EXPECT_TRUE(registers->mmap_areas.empty());
}

// The aperture has to reach the furthest register the driver reads before
// discovery, or that read silently goes through the indirect window instead.
TEST_F(GpuDevice, SizesTheRegisterApertureToCoverThePreDiscoveryRegisters) {
  const simdojo::BarSpec *registers = bar(rocjitsu::GpuPciDevice::kRegisterBar);

  ASSERT_NE(registers, nullptr);
  EXPECT_GT(registers->size, rocjitsu::byte_offset_of(rocjitsu::MmioRegister::Mp0SmnC2pmsg33));
}

TEST_F(GpuDevice, ReportsItsMemorySizeInMegabytes) {
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::RccConfigMemsize), kVramBytes >> 20);
}

// Reporting no memory, or all-ones, makes the driver abandon discovery before
// it starts.
TEST_F(GpuDevice, NeverReportsAMemorySizeThatAbortsDiscovery) {
  const uint32_t size = read_register(rocjitsu::MmioRegister::RccConfigMemsize);

  EXPECT_NE(size, 0u);
  EXPECT_NE(size, 0xffffffffu);
}

// The driver polls this for up to two seconds waiting for firmware to finish
// starting. An emulated device has nothing to wait for.
TEST_F(GpuDevice, ReportsFirmwareInitialisationAlreadyFinished) {
  EXPECT_NE(read_register(rocjitsu::MmioRegister::Mp0SmnC2pmsg33) & rocjitsu::kFirmwareInitDoneBit,
            0u);
}

// Zero tells the driver the discovery table is not published through these
// registers, sending it to the top of video memory instead.
TEST_F(GpuDevice, PublishesNoDiscoveryTableThroughTheScratchRegisters) {
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::DriverScratch0), 0u);
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::DriverScratch1), 0u);
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::DriverScratch2), 0u);
}

TEST_F(GpuDevice, RecordsARegisterItDoesNotModel) {
  constexpr uint64_t kUnmodelled = 0x28a04;
  std::array<std::byte, 4> raw{};

  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, kUnmodelled,
                               /*write=*/false),
            4);

  EXPECT_EQ(std::bit_cast<uint32_t>(raw), 0u) << "an unmodelled register reads as absent hardware";
  EXPECT_NE(trace_.unmodeled_report().find("0x00028a04"), std::string::npos);
}

TEST_F(GpuDevice, RejectsARegisterAccessNoHardwareWouldAnswer) {
  std::array<std::byte, 2> narrow{};
  EXPECT_LT(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, narrow, 0, false), 0);

  std::array<std::byte, 4> unaligned{};
  EXPECT_LT(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, unaligned, 2, false), 0);
}

TEST_F(GpuDevice, KeepsDoorbellWritesForTheCommandProcessorToFind) {
  constexpr uint64_t kDoorbell = 0x1000;
  auto written = std::bit_cast<std::array<std::byte, 8>>(uint64_t{0x1234});

  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, written, kDoorbell, true), 8);

  std::array<std::byte, 8> read{};
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, read, kDoorbell, false), 8);
  EXPECT_EQ(std::bit_cast<uint64_t>(read), 0x1234u);
}

// Build the small guest-shaped topology in the default test target.
std::string shader_aperture_test_config() {
  return R"({"config_version":1,"num_threads":1,"cpu_dispatch_threads":1,"async_helper_threads":0,
    "exec_mode":"functional",
    "vm":{"arch":"cdna5","target":"gfx1250","gpu":{"num_gpus":1,"device":{
      "gpu_id":1250,"gfx_target_version":120500,"vendor_id":4098,
      "device_id":30145,"unique_id":1250,"local_mem_size":67108864,
      "simd_count":4,"num_shader_engines":1,"num_shader_arrays_per_engine":1,
      "num_cu_per_sh":1,"simd_per_cu":4,"max_waves_per_simd":16,
      "wave_front_size":32,"max_slots_scratch_cu":32,"lds_size_kb":320,
      "num_sdma_engines":1,"num_sdma_queues_per_engine":2
    },"pci":{"vram_aperture_bytes":16777216}}},
    "topology":{"root":{"name":"soc","type":"soc","children":[
      {"name":"vram","type":"gpu_memory"},
      {"name":"xcd0","type":"xcd","children":[
        {"name":"l2","type":"l2_cache"},
        {"name":"cp","type":"command_processor"},
        {"name":"se0","type":"shader_engine","children":[
          {"name":"cu0","type":"compute_unit","config":[
            {"key":"num_wf_slots","value":"64"},
            {"key":"sgprs_per_wf","value":"128"},
            {"key":"vgprs_per_wf","value":"1024"},
            {"key":"lds_size_kb","value":"320"}]}]}]}]},
      "links":[
        {"src":"xcd0.cp.req_0","dst":"xcd0.se0.cu0.cpl","latency":1,"weight":2},
        {"src":"xcd0.se0.cu0.req","dst":"xcd0.l2.cpl_0","latency":1,"weight":10}
      ]}}
  )";
}

TEST(GpuDeviceShaderApertures, ProgramsGfx950ScratchAndLdsForTheSelectedVmid) {
  rocjitsu::config::LoadedConfig loaded;
  ASSERT_TRUE(
      rocjitsu::test::load_valid_config(rocjitsu::test::config_path("gfx950_mi350x.json"), loaded));
  auto *soc = loaded.soc();
  ASSERT_NE(soc, nullptr);
  auto spec = rocjitsu::gpu_pci_spec_from_config(loaded.device, loaded.pci);
  spec.vram_bytes = kVramBytes;
  spec.vram_aperture_bytes = kVramBytes;
  rocjitsu::GpuPciDevice device("gfx950", spec, nullptr, soc);
  ASSERT_TRUE(device.usable());
  const auto write = [&](uint32_t reg, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(value);
    ASSERT_EQ(
        device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, (0x2000 + reg) * 4, true), 4);
  };
  write(0x22, 3u << 4);
  write(0x30d, 0);
  write(0x30a, 0x00010002);
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  auto *wave = cu->dispatch_wf_at(0, 0, 0, 104, 32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(3, rocjitsu::amdgpu::ProcessIdentityKind::Vmid);
  EXPECT_EQ(wave->private_aperture_base(), 2ull << 48);
  EXPECT_EQ(wave->private_aperture_limit(), (2ull << 48) + UINT32_MAX);
  EXPECT_EQ(wave->shared_aperture_base(), 1ull << 48);
  EXPECT_EQ(wave->shared_aperture_limit(), (1ull << 48) + UINT32_MAX);
  wave->halt();
}

TEST(GpuDeviceShaderApertures, ProgramsGfx1250GuestRegistersByVmid) {
  util::StringDiagnostic diagnostic;
  auto loaded_result = rocjitsu::config::load_config_from_string(
      shader_aperture_test_config(), rocjitsu::kEmbeddedSchema, diagnostic.emitter());
  ASSERT_TRUE(loaded_result.succeeded()) << diagnostic.message();
  auto loaded = std::move(loaded_result.value());
  ASSERT_EQ(loaded.device.gfx_target_version, 120500u);
  simdojo::SimulationEngine engine(loaded.engine_config);
  auto machine_result = rocjitsu::assemble_virtual_machine_topology(
      loaded, engine.topology(), /*daemon_mode=*/false, diagnostic.emitter());
  ASSERT_TRUE(machine_result.succeeded()) << diagnostic.message();
  auto *machine = machine_result.value();
  ASSERT_NE(machine, nullptr);
  auto *soc = machine->soc(0);
  ASSERT_NE(soc, nullptr);
  auto *cu = soc->xcd(0)->shader_engine(0)->compute_unit(0);
  ASSERT_NE(cu, nullptr);

  rocjitsu::GpuPciDevice device(
      "pci", rocjitsu::gpu_pci_spec_from_config(loaded.device, loaded.pci), nullptr, soc);
  ASSERT_TRUE(device.usable());
  ASSERT_TRUE(engine.create().succeeded());
  constexpr uint64_t kGcControlBase = 0xA000;
  const auto register_offset = [](uint64_t dword) { return (kGcControlBase + dword) * 4; };
  const auto write_register = [&](uint64_t dword, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(value);
    EXPECT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, register_offset(dword),
                                /*write=*/true),
              4);
  };
  const auto read_register = [&](uint64_t dword) {
    std::array<std::byte, 4> raw{};
    EXPECT_EQ(device.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw, register_offset(dword),
                                /*write=*/false),
              4);
    return std::bit_cast<uint32_t>(raw);
  };
  constexpr uint32_t kVmid3Bases = 0x20001000;
  constexpr uint32_t kVmid4Bases = 0x30001400;
  write_register(0x0900, 3u << 4); // GRBM_GFX_CNTL.VMID
  write_register(0x09e4, 0);       // SH_MEM_CONFIG: 64-bit address mode
  write_register(0x09e3, kVmid3Bases);
  write_register(0x0900, 4u << 4);
  write_register(0x09e4, 0);
  write_register(0x09e3, kVmid4Bases);
  EXPECT_EQ(read_register(0x09e3), kVmid4Bases);
  write_register(0x0900, 3u << 4);
  EXPECT_EQ(read_register(0x09e3), kVmid3Bases);

  auto *wave = cu->dispatch_wf_at(/*wf_id=*/0, /*wg_id=*/0, /*pc=*/0,
                                  /*num_sgprs=*/104, /*num_vgprs=*/32);
  ASSERT_NE(wave, nullptr);
  wave->set_process_id(3, rocjitsu::amdgpu::ProcessIdentityKind::Vmid);
  constexpr uint64_t kSharedBase = 0x2000'0000'0000'0000ULL;
  constexpr uint64_t kSharedLimit = 0x2000'0000'ffff'ffffULL;
  constexpr uint64_t kPrivateBase = 0x1000'0000'0000'0000ULL;
  constexpr uint64_t kPrivateLimit = 0x11ff'ffff'ffff'ffffULL;
  EXPECT_EQ(wave->shared_aperture_base(), kSharedBase);
  EXPECT_EQ(wave->shared_aperture_limit(), kSharedLimit);
  EXPECT_EQ(wave->private_aperture_base(), kPrivateBase);
  EXPECT_EQ(wave->private_aperture_limit(), kPrivateLimit);
  EXPECT_EQ(rocjitsu::amdgpu::resolve_src_scalar64(*wave, /*selector=*/235, /*m0_ev=*/125),
            kSharedBase)
      << "src_shared_base must form the high half of RCCL's flat LDS pointer";
  EXPECT_EQ(rocjitsu::amdgpu::resolve_src_scalar(*wave, /*selector=*/235, /*m0_ev=*/125),
            0x2000'0000u);
  wave->halt();

  auto *other_wave = cu->dispatch_wf_at(/*wf_id=*/0, /*wg_id=*/0, /*pc=*/0,
                                        /*num_sgprs=*/104, /*num_vgprs=*/32);
  ASSERT_NE(other_wave, nullptr);
  other_wave->set_process_id(4, rocjitsu::amdgpu::ProcessIdentityKind::Vmid);
  EXPECT_EQ(other_wave->shared_aperture_base(), 0x3000'0000'0000'0000ULL);
  EXPECT_EQ(other_wave->private_aperture_base(), 0x1400'0000'0000'0000ULL);
  other_wave->halt();

  // A MES PASID can be a small integer that matches a programmed VMID. The
  // divergent banks provide no safe choice, so retain the CU's base apertures.
  constexpr uint64_t kFallbackShared = 0x5000'0000'0000'0000ULL;
  cu->set_apertures(kFallbackShared, kFallbackShared + 0xffff, 0, 0);
  auto *ambiguous_wave = cu->dispatch_wf_at(/*wf_id=*/0, /*wg_id=*/0, /*pc=*/0,
                                            /*num_sgprs=*/104, /*num_vgprs=*/32);
  ASSERT_NE(ambiguous_wave, nullptr);
  testing::internal::CaptureStderr();
  ambiguous_wave->set_process_id(3, rocjitsu::amdgpu::ProcessIdentityKind::Pasid);
  const std::string aperture_warning = testing::internal::GetCapturedStderr();
  EXPECT_NE(aperture_warning.find("no unambiguous guest shader aperture for PASID 3"),
            std::string::npos);
  EXPECT_EQ(ambiguous_wave->shared_aperture_base(), kFallbackShared);
  ambiguous_wave->halt();

  // MES exposes the PASID before firmware assigns a hardware VMID. When all
  // programmed KFD banks agree, the chosen VMID does not change this value.
  write_register(0x0900, 4u << 4);
  write_register(0x09e3, kVmid3Bases);
  auto *mes_wave = cu->dispatch_wf_at(/*wf_id=*/0, /*wg_id=*/0, /*pc=*/0,
                                      /*num_sgprs=*/104, /*num_vgprs=*/32);
  ASSERT_NE(mes_wave, nullptr);
  mes_wave->set_process_id(3, rocjitsu::amdgpu::ProcessIdentityKind::Pasid);
  EXPECT_EQ(mes_wave->shared_aperture_base(), kSharedBase);
  EXPECT_EQ(mes_wave->private_aperture_base(), kPrivateBase);
  mes_wave->halt();

  ASSERT_TRUE(device.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  EXPECT_FALSE(
      cu->resolve_shader_apertures(3, rocjitsu::amdgpu::ProcessIdentityKind::Vmid).has_value());
  EXPECT_FALSE(
      cu->resolve_shader_apertures(4, rocjitsu::amdgpu::ProcessIdentityKind::Vmid).has_value());

  auto *reset_wave = cu->dispatch_wf_at(0, 0, 0, 104, 32);
  ASSERT_NE(reset_wave, nullptr);
  testing::internal::CaptureStderr();
  reset_wave->set_process_id(3, rocjitsu::amdgpu::ProcessIdentityKind::Vmid);
  EXPECT_TRUE(testing::internal::GetCapturedStderr().empty());
  EXPECT_EQ(reset_wave->shared_aperture_base(), kFallbackShared);
  write_register(0x0900, 3u << 4);
  write_register(0x09e4, 0);
  write_register(0x09e3, kVmid3Bases);
  reset_wave->set_process_id(3, rocjitsu::amdgpu::ProcessIdentityKind::Vmid);
  EXPECT_EQ(reset_wave->shared_aperture_base(), kSharedBase);
  reset_wave->halt();
}

// Which GPU is presented comes from the config, so a different part is a
// different config file rather than a different class.
TEST(GpuDeviceFromConfig, PresentsTheConfiguredIdentityAndApertures) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.vendor_id = 0x1002;
  device.device_id = 0x74a1;
  device.pci_revision_id = 0x02;
  device.local_mem_size = 192ULL * 1024 * 1024 * 1024;

  rocjitsu::config::PciDeviceConfig pci;
  pci.class_code = 0x030000;
  pci.subsystem_vendor_id = 0x1028;
  pci.subsystem_id = 0x0c34;
  pci.vram_aperture_bytes = 32ULL * 1024 * 1024;
  pci.doorbell_aperture_bytes = 4ULL * 1024 * 1024;
  pci.register_aperture_bytes = 1024ULL * 1024;

  rocjitsu::GpuPciDevice configured("configured", rocjitsu::gpu_pci_spec_from_config(device, pci),
                                    nullptr);
  ASSERT_TRUE(configured.usable());

  const simdojo::PciId id = configured.pci_id();
  EXPECT_EQ(id.device, 0x74a1);
  EXPECT_EQ(id.cls, 0x03) << "the configured class must reach the bus, not a built-in one";
  EXPECT_EQ(id.subsys_vendor, 0x1028);
  EXPECT_EQ(id.revision, 0x02);

  const std::vector<simdojo::BarSpec> bars = configured.bars();
  const auto aperture = [&bars](int index) {
    return std::ranges::find(bars, index, &simdojo::BarSpec::index)->size;
  };
  EXPECT_EQ(aperture(rocjitsu::GpuPciDevice::kVramBar), 32ULL * 1024 * 1024)
      << "a small window onto large memory is the normal case";
  EXPECT_EQ(aperture(rocjitsu::GpuPciDevice::kDoorbellBar), 4ULL * 1024 * 1024);
  EXPECT_EQ(aperture(rocjitsu::GpuPciDevice::kRegisterBar), 1024ULL * 1024);
}

// An unset subsystem follows the device rather than reading as an unrelated one.
TEST(GpuDeviceFromConfig, DefaultsTheSubsystemToTheDeviceItself) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.vendor_id = 0x1002;
  device.device_id = 0x1250;
  device.local_mem_size = kVramBytes;

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});

  EXPECT_EQ(spec.id.subsys_vendor, 0x1002);
  EXPECT_EQ(spec.id.subsys, 0x1250);
}

// A register aperture too small to reach the pre-discovery registers would make
// the driver read them through a window this device does not model, so the
// device refuses rather than answering wrongly.
TEST(GpuDeviceFromConfig, RefusesARegisterApertureThatCannotReachThoseRegisters) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = kVramBytes;
  rocjitsu::config::PciDeviceConfig pci;
  pci.register_aperture_bytes = 4096;

  const rocjitsu::GpuPciDevice tiny("tiny", rocjitsu::gpu_pci_spec_from_config(device, pci),
                                    nullptr);

  EXPECT_FALSE(tiny.usable());
}

// A part whose memory is larger than its window is the normal case, and the
// discovery table the driver looks for sits at the top of memory, outside it.
// Reaching that means the indirect window has to work, and has to use the same
// address encoding the driver does.
class GpuDeviceWindow : public ::testing::Test {
public:
  static constexpr uint64_t kMemoryBytes = 8ULL * 1024 * 1024 * 1024;

protected:
  explicit GpuDeviceWindow(uint64_t capacity = kMemoryBytes)
      : gpu_{"gpu", spec(capacity), nullptr} {}

  rocjitsu::GpuPciDevice gpu_;

  static rocjitsu::GpuPciDeviceSpec spec(uint64_t capacity) {
    rocjitsu::config::KfdDeviceConfig device;
    device.gfx_target_version = kGfx1250Target;
    device.local_mem_size = capacity;
    rocjitsu::config::PciDeviceConfig pci;
    pci.vram_aperture_bytes = 1024 * 1024;
    return rocjitsu::gpu_pci_spec_from_config(device, pci);
  }

  void write_register(rocjitsu::MmioRegister reg, uint32_t value) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(value);
    ASSERT_EQ(gpu_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                              rocjitsu::byte_offset_of(reg), /*write=*/true),
              4);
  }

  uint32_t read_register(rocjitsu::MmioRegister reg) {
    std::array<std::byte, 4> raw{};
    EXPECT_EQ(gpu_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                              rocjitsu::byte_offset_of(reg), /*write=*/false),
              4);
    return std::bit_cast<uint32_t>(raw);
  }

  // The sequence amdgpu_device_mm_access uses: the low register carries address
  // bits 0 to 30 with the memory-select bit set on top, and the high register
  // starts at address bit 31.
  void select(uint64_t address) {
    write_register(rocjitsu::MmioRegister::MmIndex, static_cast<uint32_t>(address) | 0x80000000);
    write_register(rocjitsu::MmioRegister::MmIndexHi, static_cast<uint32_t>(address >> 31));
  }
};

// The scratch registers all read zero, which tells the driver the table is at
// the top of memory rather than somewhere the device names. Nothing else checks
// that anything is actually there: a device that answers every register
// correctly and leaves that address empty looks healthy right up until the
// driver reads a zero signature and refuses it.
TEST_F(GpuDeviceWindow, PublishesADiscoveryTableWhereTheRegistersPromiseOne) {
  ASSERT_TRUE(gpu_.usable());
  ASSERT_EQ(read_register(rocjitsu::MmioRegister::DriverScratch2), 0u)
      << "the device names its own discovery address, so it is not at the top of memory";

  select(kMemoryBytes - rocjitsu::GpuPciDevice::kDiscoveryOffsetFromTopOfVram);

  EXPECT_EQ(read_register(rocjitsu::MmioRegister::MmData), 0x28211407u);
}

// The driver never learns the byte count. It reads a count of megabytes out of
// RCC_CONFIG_MEMSIZE and computes the address itself, so a capacity that is not
// a whole number of megabytes has two candidate addresses and only the rounded
// one is ever read. Publishing at the true top instead misses by the remainder,
// and the driver then reports a bad signature rather than a bad address. Some
// of the shipped configs have exactly such a capacity.
class GpuDeviceUnroundedMemory : public GpuDeviceWindow {
protected:
  /// @brief A capacity whose last megabyte is incomplete, by half of one.
  static constexpr uint64_t kUnroundedBytes = kMemoryBytes + 512 * 1024;

  GpuDeviceUnroundedMemory() : GpuDeviceWindow(kUnroundedBytes) {}
};

// The invalidation registers move between versions of the same block, so the
// hardware ID alone does not identify a layout: GC 12.0 puts SEM/REQ/ACK
// 0x10 below where 12.1 does. Answering a 12.0 profile with 12.1's addresses
// leaves the driver polling registers the device never defined, which presents
// as hardware that never completes a flush.
TEST(GpuDeviceFlushes, RefusesAHubVersionWithNoKnownRegisterLayout) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

  rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr).usable())
      << "the unmodified profile must be usable, or this proves nothing";

  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::Gc) {
      block.minor = 0; // GC 12.0: a real version, with a different layout.
    }
  }

  const rocjitsu::GpuPciDevice mismatched("mismatched", spec, nullptr);
  EXPECT_FALSE(mismatched.usable())
      << "a hub version with no known layout was answered with another version's addresses";
}

TEST(GpuDeviceDiscovery, RejectsQueueFrontendsFromADifferentArchitecture) {
  rocjitsu::amdgpu::GpuMemory memory("memory");
  rocjitsu::SoC gfx950("gfx950", &memory, rocjitsu::IsaFamily::Cdna4);
  EXPECT_EQ(gfx950.mes_engine(), nullptr);
  auto &vm = gfx950.gpu_vm();
  const auto gart = vm.initialize_gart_address_space();
  ASSERT_TRUE(gart);
  const auto epoch = vm.lookup(gart)->translation_epoch;
  {
    rocjitsu::GpuPciDevice rejected("wrong-mes", gfx1250_spec(), nullptr, &gfx950);
    EXPECT_FALSE(rejected.usable());
    EXPECT_TRUE(rejected.reset(simdojo::ResetKind::FunctionLevel).failed());
  }
  EXPECT_EQ(vm.lookup(gart)->translation_epoch, epoch);

  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = 90500;
  device.local_mem_size = kVramBytes;
  const auto spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr, &gfx950).usable());
  rocjitsu::SoC gfx1250("gfx1250", &memory, rocjitsu::IsaFamily::Cdna5);
  EXPECT_FALSE(rocjitsu::GpuPciDevice("wrong-hqd", spec, nullptr, &gfx1250).usable());
}

TEST(GpuDeviceDiscovery, DirectQueueRegistersRequireAMatchingFrontend) {
  for (const uint32_t target : {90402u, 90500u}) {
    SCOPED_TRACE(target);
    rocjitsu::config::KfdDeviceConfig device;
    device.gfx_target_version = target;
    device.local_mem_size = kVramBytes;
    const auto direct = rocjitsu::gpu_pci_spec_from_config(device, {});
    ASSERT_TRUE(rocjitsu::GpuPciDevice("direct", direct, nullptr).usable());
    const auto mes = gfx1250_spec();
    ASSERT_TRUE(rocjitsu::GpuPciDevice("mes", mes, nullptr).usable());
    for (const auto id : {rocjitsu::IpHardwareId::AtHub, rocjitsu::IpHardwareId::Sdma0}) {
      SCOPED_TRACE(static_cast<uint16_t>(id));
      // Give each frontend the other one's register protocol, keeping its own
      // register bases and instance count.
      for (const auto *destination : {&direct, &mes}) {
        auto mixed = *destination;
        const auto &source = destination == &direct ? mes : direct;
        const auto *other = rocjitsu::IpBlockIndex(source.discovery).find(id, 0);
        ASSERT_NE(other, nullptr);
        for (auto &block : mixed.discovery.blocks) {
          if (block.hardware_id == id) {
            block.major = other->major;
            block.minor = other->minor;
            block.revision = other->revision;
          }
        }
        EXPECT_FALSE(rocjitsu::GpuPciDevice("mixed", mixed, nullptr).usable());
      }
    }
  }
}

TEST(GpuDeviceDiscovery, BindsOnlyTheAtHubRevisionSelectedByTheTarget) {
  rocjitsu::config::KfdDeviceConfig device;
  device.local_mem_size = kVramBytes;
  device.gfx_target_version = 90402;
  auto gfx942 = rocjitsu::gpu_pci_spec_from_config(device, {});
  device.gfx_target_version = 90500;
  const auto gfx950 = rocjitsu::gpu_pci_spec_from_config(device, {});
  ASSERT_TRUE(rocjitsu::GpuPciDevice("gfx942", gfx942, nullptr).usable());
  const auto *other_hub =
      rocjitsu::IpBlockIndex(gfx950.discovery).find(rocjitsu::IpHardwareId::AtHub, 0);
  ASSERT_NE(other_hub, nullptr);
  for (auto &block : gfx942.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::AtHub) {
      block = *other_hub;
    }
  }
  EXPECT_FALSE(rocjitsu::GpuPciDevice("gfx942-with-gfx950-at-hub", gfx942, nullptr).usable());
}

TEST(GpuDeviceDiscovery, RequiresGraphicsInstanceZeroForTheQueueFrontend) {
  auto spec = gfx1250_spec();
  ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr).usable());
  for (auto &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::Gc) {
      block.instance = 1;
    }
  }
  EXPECT_FALSE(rocjitsu::GpuPciDevice("missing-gc0", spec, nullptr).usable());
}

// A revision is part of IP_VERSION too. The current rows were read from GC
// 12.1.0 and MMHUB 4.1.0 headers, so accepting 12.1.1 or 4.1.1 would extend
// those offsets to a version whose layout has not been established.
TEST(GpuDeviceFlushes, RefusesHubRevisionsWithNoKnownRegisterLayout) {
  for (const rocjitsu::IpHardwareId hardware_id :
       {rocjitsu::IpHardwareId::Gc, rocjitsu::IpHardwareId::MmHub}) {
    rocjitsu::config::KfdDeviceConfig device;
    device.gfx_target_version = kGfx1250Target;
    device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

    rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
    ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr).usable())
        << "the unmodified profile must be usable, or this proves nothing";

    bool changed_revision = false;
    for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
      if (block.hardware_id == hardware_id) {
        ASSERT_EQ(block.revision, 0);
        block.revision = 1;
        changed_revision = true;
      }
    }
    ASSERT_TRUE(changed_revision) << "the profile has no matching hub record to exercise";

    const rocjitsu::GpuPciDevice mismatched("mismatched", spec, nullptr);
    EXPECT_FALSE(mismatched.usable())
        << "hardware id " << static_cast<uint16_t>(hardware_id)
        << " revision 1 was answered with the layout verified only for revision 0";
  }
}

// A hub whose registers fall outside the register aperture cannot be answered
// at all. Publishing the table and reporting usable anyway makes the device
// look correct right up until the driver waits on a flush.
TEST(GpuDeviceFlushes, RefusesWhenAHubFallsOutsideTheRegisterAperture) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

  rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  // Far enough out that engine 0's acknowledge lands past the aperture.
  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::MmHub) {
      block.register_bases.front() = 0x1fc00;
    }
  }

  const rocjitsu::GpuPciDevice unreachable("unreachable", spec, nullptr);
  EXPECT_FALSE(unreachable.usable())
      << "the device published a table and reported usable while its flushes cannot be answered";
}

TEST(GpuDeviceFlushes, RefusesARequiredPublishedBlockWithoutRegisterBases) {
  rocjitsu::GpuPciDeviceSpec spec = gfx1250_spec();
  bool removed_bases = false;
  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::MmHub) {
      block.register_bases.clear();
      removed_bases = true;
    }
  }
  ASSERT_TRUE(removed_bases) << "the profile has no MMHUB record to exercise";

  const rocjitsu::GpuPciDevice incomplete("incomplete", spec, nullptr);
  EXPECT_FALSE(incomplete.usable())
      << "the device advertised a required block whose registers cannot be addressed";
}

// A reset republishes the table. Without that, a guest that resets the device
// and re-reads the signature finds whatever the previous guest left there, and
// the failure surfaces as a driver that will not attach for no visible reason.
TEST_F(GpuDeviceWindow, RestoresTheDiscoveryTableOnReset) {
  const uint64_t table_at =
      (static_cast<uint64_t>(read_register(rocjitsu::MmioRegister::RccConfigMemsize)) << 20) -
      rocjitsu::GpuPciDevice::kDiscoveryOffsetFromTopOfVram;

  select(table_at);
  ASSERT_EQ(read_register(rocjitsu::MmioRegister::MmData), 0x28211407u);

  // Corrupt it the only way a guest can: through the indirect window.
  select(table_at);
  write_register(rocjitsu::MmioRegister::MmData, 0xdeadbeefu);
  select(table_at);
  ASSERT_EQ(read_register(rocjitsu::MmioRegister::MmData), 0xdeadbeefu)
      << "the signature was not actually overwritten, so this proves nothing";

  EXPECT_TRUE(gpu_.reset(simdojo::ResetKind::FunctionLevel).succeeded());

  select(table_at);
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::MmData), 0x28211407u)
      << "reset left the previous guest's bytes where the driver looks for the table";
}

TEST_F(GpuDeviceUnroundedMemory, PublishesWhereTheReportedCapacityPointsNotAtTheRealTop) {
  ASSERT_TRUE(gpu_.usable());

  const uint64_t reported_top =
      static_cast<uint64_t>(read_register(rocjitsu::MmioRegister::RccConfigMemsize)) << 20;
  ASSERT_LT(reported_top, kUnroundedBytes) << "this capacity does not round down, so it proves "
                                              "nothing about which address is used";

  select(reported_top - rocjitsu::GpuPciDevice::kDiscoveryOffsetFromTopOfVram);
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::MmData), 0x28211407u)
      << "nothing is where the driver computes the address from the capacity it was given";

  select(kUnroundedBytes - rocjitsu::GpuPciDevice::kDiscoveryOffsetFromTopOfVram);
  EXPECT_NE(read_register(rocjitsu::MmioRegister::MmData), 0x28211407u)
      << "the table is at the true top of memory, which the driver never reads";
}

class GpuDeviceIndirectWindow : public GpuDeviceWindow,
                                public ::testing::WithParamInterface<uint64_t> {};

TEST_P(GpuDeviceIndirectWindow, ReachesMemoryTheApertureCannot) {
  const uint64_t address = GetParam();
  ASSERT_TRUE(gpu_.usable());
  constexpr uint32_t kMarker = 0x5a5a1234;

  select(address);
  write_register(rocjitsu::MmioRegister::MmData, kMarker);

  // Point the window somewhere else first, so a stale address cannot pass.
  select(0);
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::MmData), 0u);

  select(address);
  EXPECT_EQ(read_register(rocjitsu::MmioRegister::MmData), kMarker);
}

// Below, at and above the bit where the address splits between the two index
// registers, plus high memory the aperture cannot reach. The last address stays
// clear of the discovery table at the very top, which this test would otherwise
// overwrite.
INSTANTIATE_TEST_SUITE_P(AcrossTheIndexRegisterBoundary, GpuDeviceIndirectWindow,
                         ::testing::Values(0x1000ULL, 0x7ffffffcULL, 0x80000000ULL, 0x80000004ULL,
                                           0x1'0000'0000ULL,
                                           GpuDeviceIndirectWindow::kMemoryBytes - 0x20000));

// Bit 31 of MM_INDEX chooses the space the indirect window addresses. Only the
// memory side is modelled, and answering a register-side request out of the
// framebuffer would hand the driver bytes from an unrelated address while
// looking like working hardware.
TEST(GpuDeviceIndirectWindow, RefusesAnAccessToTheRegisterSpace) {
  rocjitsu::RegisterSymbols symbols;
  rocjitsu::BarAccessTrace trace(symbols);
  rocjitsu::GpuPciDevice gpu("gpu", gfx1250_spec(), &trace);
  ASSERT_TRUE(gpu.usable());

  const auto write_reg = [&](rocjitsu::MmioRegister reg, uint32_t value) {
    std::array<std::byte, 4> raw{};
    std::memcpy(raw.data(), &value, sizeof(value));
    ASSERT_EQ(gpu.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                             rocjitsu::byte_offset_of(reg), /*write=*/true),
              4);
  };

  // Memory select clear: a register-space request this stage does not model.
  write_reg(rocjitsu::MmioRegister::MmIndexHi, 0);
  write_reg(rocjitsu::MmioRegister::MmIndex, 0x1000);
  std::array<std::byte, 4> raw{};
  EXPECT_LT(gpu.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                           rocjitsu::byte_offset_of(rocjitsu::MmioRegister::MmData),
                           /*write=*/false),
            0);
  EXPECT_TRUE(trace.unmodeled_report().empty())
      << "a refused access was reported as a register still to be modeled";

  // Memory select set: the modelled path, which answers.
  write_reg(rocjitsu::MmioRegister::MmIndex, 0x80000000u | 0x1000u);
  EXPECT_EQ(gpu.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                           rocjitsu::byte_offset_of(rocjitsu::MmioRegister::MmData),
                           /*write=*/false),
            4);
}

// The driver reads the capacity as a count of megabytes, so a finer size rounds
// down. The device stays usable: what matters is that the reported value is the
// one it derives everything else from, so the guest is never pointed at an
// address the device did not use. The remainder is simply unreachable.
TEST(GpuDeviceFromConfig, ReportsACapacityTheDriverCanReadAndStaysUsable) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = kVramBytes + 512;

  const rocjitsu::GpuPciDevice odd("odd", rocjitsu::gpu_pci_spec_from_config(device, {}), nullptr);

  EXPECT_TRUE(odd.usable())
      << "an unreportable remainder is not a reason to refuse the whole device";
}

TEST(GpuDeviceFromConfig, RefusesAnApertureThatIsNotALegalBarSize) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = kVramBytes;
  rocjitsu::config::PciDeviceConfig pci;
  pci.doorbell_aperture_bytes = 3 * 1024 * 1024;

  const rocjitsu::GpuPciDevice odd("odd", rocjitsu::gpu_pci_spec_from_config(device, pci), nullptr);

  EXPECT_FALSE(odd.usable()) << "a BAR must be a power of two";
}

// The smallest accepted register aperture has to reach every register the
// device claims to answer, and the device has to actually answer them: a
// constant comparison would still pass if reset_registers() stopped defining
// one, which is the way this breaks in practice.
TEST(GpuDeviceFromConfig, AcceptsTheMinimumApertureAndReachesEveryPreDiscoveryRegister) {
  EXPECT_GT(rocjitsu::GpuPciDevice::kMinRegisterApertureBytes,
            rocjitsu::byte_offset_of(rocjitsu::MmioRegister::IpDiscoveryVersion));
  EXPECT_EQ(rocjitsu::GpuPciDevice::kMinRegisterApertureBytes &
                (rocjitsu::GpuPciDevice::kMinRegisterApertureBytes - 1),
            0u)
      << "the advertised minimum must itself be a legal BAR size";

  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = kVramBytes;
  rocjitsu::config::PciDeviceConfig pci;
  pci.register_aperture_bytes = rocjitsu::GpuPciDevice::kMinRegisterApertureBytes;

  rocjitsu::RegisterSymbols symbols;
  rocjitsu::BarAccessTrace trace(symbols);
  rocjitsu::GpuPciDevice gpu("gpu", rocjitsu::gpu_pci_spec_from_config(device, pci), &trace);
  ASSERT_TRUE(gpu.usable());

  for (const rocjitsu::MmioRegister reg :
       {rocjitsu::MmioRegister::RccConfigMemsize, rocjitsu::MmioRegister::Mp0SmnC2pmsg33,
        rocjitsu::MmioRegister::DriverScratch0, rocjitsu::MmioRegister::DriverScratch1,
        rocjitsu::MmioRegister::DriverScratch2, rocjitsu::MmioRegister::MmIndex,
        rocjitsu::MmioRegister::MmIndexHi, rocjitsu::MmioRegister::IpDiscoveryVersion}) {
    std::array<std::byte, 4> raw{};
    EXPECT_EQ(gpu.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, raw,
                             rocjitsu::byte_offset_of(reg), /*write=*/false),
              4)
        << "register at " << rocjitsu::byte_offset_of(reg);
  }
  EXPECT_TRUE(trace.unmodeled_report().empty())
      << "a register the device claims to answer before discovery read as absent:\n"
      << trace.unmodeled_report();
}

// Most parts report a capacity that is not a power of two and say nothing about
// the bus, so an omitted section has to yield a BAR that is legal anyway.
TEST(GpuDeviceFromConfig, DerivesALegalApertureForAConfigWithNoBusSection) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 192ULL * 1024 * 1024 * 1024;

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  const rocjitsu::GpuPciDevice gpu("gpu", spec, nullptr);

  EXPECT_EQ(spec.vram_aperture_bytes, 256ULL * 1024 * 1024);
  EXPECT_TRUE(gpu.usable()) << "a capacity that is not a power of two must still be presentable";
}

// A config with no usable device description must not produce a device that
// claims to be presentable; the transport would reject it moments later.
TEST(GpuDeviceFromConfig, RefusesAConfigThatDescribesNoMemory) {
  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config({}, {});

  EXPECT_EQ(spec.vram_aperture_bytes, 0u) << "no memory has no legal aperture";

  const rocjitsu::GpuPciDevice gpu("gpu", spec, nullptr);
  EXPECT_FALSE(gpu.usable());
}

// PCI sets a floor on a memory BAR, and a device that accepts less would be
// refused by the transport instead, after it had already reported itself fine.
class GpuDeviceApertureBoundary : public ::testing::TestWithParam<uint64_t> {};

TEST_P(GpuDeviceApertureBoundary, AgreesWithThePciMinimumForAMemoryBar) {
  const uint64_t aperture = GetParam();
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 64 * 1024 * 1024;
  rocjitsu::config::PciDeviceConfig pci;
  pci.vram_aperture_bytes = aperture;

  const rocjitsu::GpuPciDevice gpu("gpu", rocjitsu::gpu_pci_spec_from_config(device, pci), nullptr);

  EXPECT_EQ(gpu.usable(), aperture >= rocjitsu::GpuPciDevice::kMinMemoryBarBytes);
}

INSTANTIATE_TEST_SUITE_P(AroundThePciFloor, GpuDeviceApertureBoundary,
                         ::testing::Values(1ULL, 8ULL, 16ULL, 32ULL));

// The driver reads memory size as megabytes in a 32-bit register and rejects
// zero and all-ones, so not every byte capacity can be presented at all.
struct CapacityCase {
  uint64_t bytes;
  bool presentable;
  const char *why;
};

class GpuDeviceCapacityBoundary : public ::testing::TestWithParam<CapacityCase> {};

TEST_P(GpuDeviceCapacityBoundary, OnlyAcceptsACapacityTheDriverCanRead) {
  const CapacityCase &capacity = GetParam();
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = capacity.bytes;

  const rocjitsu::GpuPciDevice gpu("gpu", rocjitsu::gpu_pci_spec_from_config(device, {}), nullptr);

  EXPECT_EQ(gpu.usable(), capacity.presentable) << capacity.why;
}

INSTANTIATE_TEST_SUITE_P(
    AroundTheMegabyteEncoding, GpuDeviceCapacityBoundary,
    ::testing::Values(
        CapacityCase{16, false, "sixteen bytes rounds to zero megabytes"},
        CapacityCase{(1ULL << 20) - 1, false, "just under a megabyte still rounds to zero"},
        CapacityCase{1ULL << 20, true, "exactly one megabyte is the smallest sayable size"},
        CapacityCase{static_cast<uint64_t>(0xffffffffULL) << 20, false,
                     "all-ones megabytes is how the driver spells no memory"},
        CapacityCase{static_cast<uint64_t>(0x100000000ULL) << 20, false,
                     "beyond the register, which would narrow to zero"}));

// A part smaller than the default window gets the largest legal window that
// fits inside it, rather than one larger than its own memory.
TEST(GpuDeviceFromConfig, CapsTheDerivedApertureAtTheMemoryItHas) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 100ULL * 1024 * 1024;

  const rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});

  EXPECT_EQ(spec.vram_aperture_bytes, 64ULL * 1024 * 1024);
  EXPECT_LE(spec.vram_aperture_bytes, device.local_mem_size);
}

// Reset returns everything a client could have changed to power-on state.
TEST_F(GpuDevice, RestoresPowerOnRegisterStateOnReset) {
  const rocjitsu::amdgpu::AddressSpaceHandle old_gart = soc_.gpu_vm().gart_address_space();
  ASSERT_TRUE(old_gart);
  const uint64_t old_gart_epoch = soc_.gpu_vm().lookup(old_gart)->translation_epoch;
  auto changed = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, changed,
                               rocjitsu::byte_offset_of(rocjitsu::MmioRegister::DriverScratch0),
                               /*write=*/true),
            4);
  auto marker = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0xdeadbeef});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, marker,
                               rocjitsu::byte_offset_of(rocjitsu::MmioRegister::DriverScratch1),
                               /*write=*/true),
            4);

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::LostConnection).succeeded());

  EXPECT_EQ(read_register(rocjitsu::MmioRegister::DriverScratch1), 0u);
  EXPECT_NE(read_register(rocjitsu::MmioRegister::Mp0SmnC2pmsg33) & rocjitsu::kFirmwareInitDoneBit,
            0u);
  const rocjitsu::amdgpu::AddressSpaceHandle new_gart = soc_.gpu_vm().gart_address_space();
  EXPECT_TRUE(new_gart);
  EXPECT_EQ(new_gart, old_gart);
  ASSERT_TRUE(soc_.gpu_vm().lookup(new_gart));
  EXPECT_FALSE(soc_.gpu_vm().lookup(new_gart)->ready);
  EXPECT_EQ(soc_.gpu_vm().lookup(new_gart)->translation_epoch, old_gart_epoch + 1);
}

} // namespace

// A block's registers move between versions of that block, and the driver binds
// an entirely different implementation per version -- OSSSYS 7.1 gets ih_v7_0
// while 4.4 gets vega20_ih. So answering one version's ring addresses for
// another does not model the hardware slightly wrong; it programs registers the
// device never reads, which presents as a GPU that accepts an interrupt ring and
// then never reports anything through it. Refusing is what makes that a message
// instead of a silence.
TEST(GpuDeviceInterruptRing, RefusesAnOsssysVersionWithNoKnownLayout) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

  rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr).usable())
      << "the unmodified profile must be usable, or this proves nothing";

  bool changed_version = false;
  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::OssSys) {
      // 4.4.0 has no layout, even though gfx950's 4.4.5 does.
      block.major = 4;
      block.minor = 4;
      block.revision = 0;
      changed_version = true;
    }
  }
  ASSERT_TRUE(changed_version) << "the profile has no OSSSYS record to exercise";

  rocjitsu::GpuPciDevice mismatched("mismatched", spec, nullptr);
  const rocjitsu::InterruptRing ring = mismatched.interrupt_ring();
  EXPECT_FALSE(ring.programmed())
      << "a ring was reported for an OSSSYS version whose registers were never modelled";
  EXPECT_FALSE(mismatched.deliver_interrupt({.client_id = 1, .source_id = 2}))
      << "an interrupt was delivered through a ring this device could not have located";
}

// Revision is part of the driver's OSSSYS implementation selection. A layout
// verified for 7.1.0 must not be reused for 7.1.1 merely because its first two
// version components happen to match.
TEST(GpuDeviceInterruptRing, RefusesAnOsssysRevisionWithNoKnownLayout) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

  rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr).usable())
      << "the unmodified profile must be usable, or this proves nothing";

  bool changed_revision = false;
  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::OssSys) {
      ASSERT_EQ(block.revision, 0);
      block.revision = 1;
      changed_revision = true;
    }
  }
  ASSERT_TRUE(changed_revision) << "the profile has no OSSSYS record to exercise";

  rocjitsu::GpuPciDevice mismatched("mismatched", spec, nullptr);
  auto control = std::bit_cast<std::array<std::byte, 4>>(uint32_t{1});
  ASSERT_EQ(mismatched.bar_access(rocjitsu::GpuPciDevice::kRegisterBar, control, 0x4480,
                                  /*write=*/true),
            4);
  const rocjitsu::InterruptRing ring = mismatched.interrupt_ring();
  EXPECT_FALSE(ring.programmed())
      << "OSSSYS 7.1.1 was answered with the ring layout verified only for 7.1.0";
}

// The ring holds a finite number of entries and the driver acknowledges them by
// writing a doorbell. Until this was modelled the device never looked: it wrote
// an entry and advanced the pointer regardless, so a ring filled faster than it
// was drained overwrote entries the driver had not seen and said nothing about
// it. Occasional deliveries survive that; a command processor producing
// completions does not, and the failure would present as interrupts that were
// raised and never handled.
//
// Real hardware reports it in the write pointer itself, and the driver already
// knows how to read that: ih_v7_0_get_wptr checks the overflow bit in the copy
// it reads from memory, confirms against the register, warns, and resumes from
// wptr + 32 having accepted the loss.
TEST_F(GpuDeviceDelivery, ReportsAnOverflowRatherThanSilentlyOverwriting) {
  // Point the doorbell at index 4 of the doorbell page and enable it, which is
  // how the driver says where it will publish what it has consumed.
  constexpr uint32_t kDoorbellIndex = 4;
  constexpr uint32_t kIhDoorbellEnable = 0x10000000;
  constexpr uint32_t kIhRingControl = (10u << 1) | (1u << 0) | (1u << 17) | (2u << 28);
  constexpr uint32_t kIhWritePointerOverflowClear = 1u << 31;
  write_register_at(0x449c, kDoorbellIndex | kIhDoorbellEnable);

  // The driver has read nothing, so the ring is empty at zero and fills after
  // kRingBytes / kInterruptEntryBytes entries.
  const auto acknowledge = [this](uint32_t byte_offset) {
    auto raw = std::bit_cast<std::array<std::byte, 4>>(byte_offset);
    ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, raw, kDoorbellIndex * 4,
                                 /*write=*/true),
              4);
  };
  acknowledge(0);

  const auto entries = static_cast<uint32_t>(kRingBytes / kInterruptEntryBytes);
  // One short of full: the pointers being equal is how empty is spelled, so a
  // ring of N entries holds N-1 before it must report a loss.
  for (uint32_t entry_index = 0; entry_index + 1 < entries; ++entry_index) {
    ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}))
        << "entry " << entry_index << " of a ring that is not yet full";
    EXPECT_EQ(transport_.dword_at(kWptrAddress) & 1u, 0u)
        << "an overflow was reported at entry " << entry_index << ", before the ring was full";
  }

  // The one that closes the gap must say so, in the published pointer where the
  // driver looks and in the register it confirms against.
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  EXPECT_EQ(transport_.dword_at(kWptrAddress) & 1u, 1u)
      << "the ring wrapped onto an unread entry and did not report an overflow";

  // The indication is sticky until the driver explicitly clears it. A later
  // delivery must not erase an overflow before the guest has had a chance to
  // observe it, and making room in the ring is not the hardware's clear
  // protocol.
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  EXPECT_EQ(transport_.dword_at(kWptrAddress) & 1u, 1u)
      << "a later delivery erased an overflow the driver had not acknowledged";

  acknowledge(static_cast<uint32_t>(kInterruptEntryBytes * 8));
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  EXPECT_EQ(transport_.dword_at(kWptrAddress) & 1u, 1u)
      << "advancing the read pointer cleared overflow without the control-register handshake";

  // ih_v7_0_get_wptr acknowledges the loss by pulsing
  // IH_RB_CNTL.WPTR_OVERFLOW_CLEAR. The register indication clears immediately,
  // and the next pointer publication no longer carries the bit.
  ASSERT_TRUE(
      device_.write_register_for_test(0x4480, kIhRingControl | kIhWritePointerOverflowClear))
      << "the packet-side register path rejected the IH overflow-clear write";
  EXPECT_EQ(read_register_at(0x4488) & 1u, 0u)
      << "the overflow-clear pulse left the write-pointer register latched";
  write_register_at(0x4480, kIhRingControl);

  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  EXPECT_EQ(transport_.dword_at(kWptrAddress) & 1u, 0u)
      << "the device kept reporting an overflow after the driver's clear handshake";
}

TEST_F(GpuDeviceDelivery, ResetClearsAnUnacknowledgedOverflow) {
  constexpr uint32_t kDoorbellIndex = 4;
  constexpr uint32_t kIhDoorbellEnable = 0x10000000;
  write_register_at(0x449c, kDoorbellIndex | kIhDoorbellEnable);
  auto read_pointer = std::bit_cast<std::array<std::byte, 4>>(uint32_t{0});
  ASSERT_EQ(device_.bar_access(rocjitsu::GpuPciDevice::kDoorbellBar, read_pointer,
                               kDoorbellIndex * 4, /*write=*/true),
            4);

  const auto entries = static_cast<uint32_t>(kRingBytes / kInterruptEntryBytes);
  for (uint32_t entry_index = 0; entry_index < entries; ++entry_index) {
    ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  }
  ASSERT_EQ(transport_.dword_at(kWptrAddress) & 1u, 1u)
      << "the test did not establish a latched overflow before reset";

  EXPECT_TRUE(device_.reset(simdojo::ResetKind::FunctionLevel).succeeded());
  program_ring();
  ASSERT_TRUE(device_.deliver_interrupt({.client_id = 0x12, .source_id = 0x34}));
  EXPECT_EQ(transport_.dword_at(kWptrAddress) & 1u, 0u)
      << "reset carried the previous guest's overflow into the reprogrammed ring";
}

// Two blocks answering one register is silent damage: whichever model defined
// it last wins, and the one that lost stalls the driver on a register reading
// as somebody else's. It cannot be ruled out by inspection either, because
// blocks legitimately share whole segments on this family -- GC and SDMA0
// publish identical bases, as do the two management processors -- and stay
// apart only in the offsets they claim inside them. So the device lays every
// model's claims into one absolute-dword map at construction and refuses a
// profile whose blocks collide.
//
// MMHUB's invalidation registers sit 0x575 dwords into its first segment and
// GC's sit 0x1645 into its own, so a MMHUB segment of 0x1260 + 0x1645 - 0x575
// puts the two engine-0 semaphores on the same dword.
TEST(GpuDeviceFlushes, RefusesAProfileWhereTwoBlocksClaimTheSameRegister) {
  rocjitsu::config::KfdDeviceConfig device;
  device.gfx_target_version = kGfx1250Target;
  device.local_mem_size = 8ULL * 1024 * 1024 * 1024;

  rocjitsu::GpuPciDeviceSpec spec = rocjitsu::gpu_pci_spec_from_config(device, {});
  ASSERT_TRUE(rocjitsu::GpuPciDevice("baseline", spec, nullptr).usable())
      << "the unmodified profile must be usable, or this proves nothing";

  for (rocjitsu::IpBlock &block : spec.discovery.blocks) {
    if (block.hardware_id == rocjitsu::IpHardwareId::MmHub) {
      block.register_bases.front() = 0x1260 + 0x1645 - 0x575;
    }
  }

  const rocjitsu::GpuPciDevice colliding("colliding", spec, nullptr);
  EXPECT_FALSE(colliding.usable())
      << "two blocks were allowed to answer one register, and the later one won silently";
}
