// Copyright (c) 2025-2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "amdgpu_vm_test_util.h"

#include "legacy_gpu_memory_fixture.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/kernel_descriptor_scan.h"
#include "rocjitsu/code/kernel_symbol.h"
#include "rocjitsu/kmd/linux/host_mapping_lock.h"
#include "rocjitsu/kmd/linux/kfd_process.h"
#include "rocjitsu/kmd/linux/private_kfd_fd.h"
#include "rocjitsu/vm/amdgpu/gpu_memory_access.h"
#include "rocjitsu/vm/amdgpu/l1_scalar_cache.h"
#include "rocjitsu/vm/amdgpu/l2_cache.h"
#include "rocjitsu/vm/amdgpu/request_mtype_resolver.h"
#include "util/unique_handle.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <string_view>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "uapi/linux/kfd_ioctl.h"
RJ_DIAGNOSTIC_POP

#if defined(__SANITIZE_ADDRESS__)
#define RJ_AMDGPU_VM_TEST_WITH_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define RJ_AMDGPU_VM_TEST_WITH_ASAN 1
#endif
#endif

#if defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
#include <sanitizer/asan_interface.h>
#endif

namespace rocjitsu::amdgpu {

using GpuMemoryTestAccess = LegacyAddressSpaceTestAccess;

} // namespace rocjitsu::amdgpu

namespace {

using namespace rocjitsu;
using namespace rocjitsu::vm_test;

/// @brief Records the addresses a memory violation was reported against.
class RecordingFaultReporter : public rocjitsu::amdgpu::MemoryFaultReporter {
public:
  void report_memory_fault(uint32_t, uint64_t addr,
                           rocjitsu::amdgpu::MemoryFaultCause cause) override {
    addresses.push_back(addr);
    causes.push_back(cause);
  }
  std::vector<uint64_t> addresses;
  std::vector<rocjitsu::amdgpu::MemoryFaultCause> causes;
};

/// @brief One anonymous host page usable as an identity translation target.
/// @details Passthrough resolves a GPU address to the identical host address,
/// so a test that wants a *valid* identity translation needs a page it really
/// owns, and one that wants an invalid one needs that page released or made
/// inaccessible. Both start here.
struct IdentityHostPage {
  uint8_t *data = nullptr;

  IdentityHostPage() {
    void *raw = mmap(nullptr, rocjitsu::KfdProcess::kPageSize, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    data = raw == MAP_FAILED ? nullptr : static_cast<uint8_t *>(raw);
  }
  IdentityHostPage(const IdentityHostPage &) = delete;
  IdentityHostPage &operator=(const IdentityHostPage &) = delete;
  ~IdentityHostPage() { release(); }

  uint64_t addr() const { return reinterpret_cast<uint64_t>(data); }

  /// @brief Unmap the page, turning its address into a hole that outlives it.
  void release() {
    if (data) {
      munmap(data, rocjitsu::KfdProcess::kPageSize);
    }
    data = nullptr;
  }
};

std::vector<uint8_t> make_loaded_kernel_symbol_elf(uint64_t kernel_descriptor_offset,
                                                   std::string_view symbol_name,
                                                   bool include_symbol_terminator = true) {
  constexpr uint64_t dyn_offset = 0x100;
  constexpr uint64_t symtab_offset = 0x200;
  constexpr uint64_t strtab_offset = 0x300;
  constexpr uint64_t hash_offset = 0x380;

  std::vector<uint8_t> image(4096, 0);

  Elf64_Ehdr ehdr{};
  std::memcpy(ehdr.e_ident, EI_MAGIC, EI_MAGIC_SIZE);
  ehdr.e_ident[EI_CLASS] = ELFCLASS64;
  ehdr.e_ident[EI_OSABI] = ELFOSABI_AMDGPU_HSA;
  ehdr.e_type = ET_DYN;
  ehdr.e_machine = EM_AMDGPU;
  ehdr.e_version = 1;
  ehdr.e_phoff = sizeof(Elf64_Ehdr);
  ehdr.e_ehsize = sizeof(Elf64_Ehdr);
  ehdr.e_phentsize = sizeof(Elf64_Phdr);
  ehdr.e_phnum = 1;
  std::memcpy(image.data(), &ehdr, sizeof(ehdr));

  Elf64_Phdr phdr{};
  phdr.p_type = PT_DYNAMIC;
  phdr.p_vaddr = dyn_offset;
  phdr.p_memsz = 5 * sizeof(Elf64_Dyn);
  std::memcpy(image.data() + ehdr.e_phoff, &phdr, sizeof(phdr));

  auto *dyn = reinterpret_cast<Elf64_Dyn *>(image.data() + dyn_offset);
  dyn[0].d_tag = DT_SYMTAB;
  dyn[0].d_un.d_val = symtab_offset;
  dyn[1].d_tag = DT_STRTAB;
  dyn[1].d_un.d_val = strtab_offset;
  dyn[2].d_tag = DT_STRSZ;
  dyn[2].d_un.d_val = 1 + symbol_name.size() + (include_symbol_terminator ? 1 : 0);
  dyn[3].d_tag = DT_HASH;
  dyn[3].d_un.d_val = hash_offset;
  dyn[4].d_tag = DT_NULL;

  image[strtab_offset] = '\0';
  std::memcpy(image.data() + strtab_offset + 1, symbol_name.data(), symbol_name.size());

  auto *sym = reinterpret_cast<Elf64_Sym *>(image.data() + symtab_offset);
  sym[1].st_name = 1;
  sym[1].st_value = kernel_descriptor_offset;

  auto *hash = reinterpret_cast<uint32_t *>(image.data() + hash_offset);
  hash[1] = 2; // nchain: null symbol + kernel descriptor symbol.

  return image;
}

TEST(KernelSymbolTest, RejectsDynstrSymbolWithoutTerminator) {
  constexpr uint64_t kernel_descriptor_offset = 0x800;
  constexpr std::string_view symbol_name = "unterminated_kernel.kd";
  auto image = make_loaded_kernel_symbol_elf(kernel_descriptor_offset, symbol_name,
                                             /*include_symbol_terminator=*/false);

  EXPECT_TRUE(
      find_kernel_symbol(image.data() + kernel_descriptor_offset, image.data(), image.size())
          .empty());
}

TEST(GpuMemoryTest, ReadWriteRoundTrip) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize());
  auto *mem = f.mem();

  mem->write32(0x1000, 0xDEADBEEF);
  EXPECT_EQ(mem->read32(0x1000), 0xDEADBEEF);

  mem->write64(0x2000, 0x0123456789ABCDEFULL);
  EXPECT_EQ(mem->read64(0x2000), 0x0123456789ABCDEFULL);
}

TEST(GpuMemoryTest, LoadImage) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize());
  auto *mem = f.mem();

  const uint32_t program[] = {SOPP_S_NOP, SOPP_S_ENDPGM};
  mem->load_image(reinterpret_cast<const uint8_t *>(program), sizeof(program), 0x0);

  EXPECT_EQ(mem->read32(0x0), SOPP_S_NOP);
  EXPECT_EQ(mem->read32(0x4), SOPP_S_ENDPGM);
}

TEST(GpuMemoryTest, SparsePages) {
  VmFixture f;
  ASSERT_NO_FATAL_FAILURE(f.initialize());
  auto *mem = f.mem();

  mem->write32(0x0, 42);
  mem->write32(0x100000, 99);
  EXPECT_EQ(mem->read32(0x0), 42u);
  EXPECT_EQ(mem->read32(0x100000), 99u);
  EXPECT_EQ(mem->read32(0x50000), 0u);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
// A direct atomic lets the guarded host access perform the permission check as
// part of the operation. Split atomics still validate every destination before
// modifying any of them, while driver-owned extents can trust their backing:
// it is a memfd this process mapped read-write and holds open, so no other party
// can change its protection.
TEST(GpuMemoryTest, AtomicsValidateApplicationPagesAndTrustDriverPages) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("owner_mem");
  KfdProcess process(/*process_id=*/321);
  mem.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_);

  auto *pages =
      static_cast<uint8_t *>(mmap(nullptr, 2 * KfdProcess::kPageSize, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(pages, MAP_FAILED);
  constexpr uint64_t kAppVa = 0x200000;
  constexpr uint64_t kDriverVa = 0x300000;
  process.map_pages(kAppVa, pages, KfdProcess::kPageSize, amdgpu::Mtype::RW,
                    KfdProcess::HostExtentOwner::Application);
  process.map_pages(kDriverVa, pages + KfdProcess::kPageSize, KfdProcess::kPageSize,
                    amdgpu::Mtype::RW, KfdProcess::HostExtentOwner::Driver);

  EXPECT_EQ(mem.atomic_store(kAppVa, sizeof(uint32_t), 7, process.process_id()),
            amdgpu::AccessOutcome::Complete);
  EXPECT_EQ(mem.atomic_store(kDriverVa, sizeof(uint32_t), 9, process.process_id()),
            amdgpu::AccessOutcome::Complete);

  // The application revokes write permission on its own page. The atomic must
  // report a fault rather than store through it and take down the simulator.
  ASSERT_EQ(mprotect(pages, KfdProcess::kPageSize, PROT_READ), 0);
  EXPECT_EQ(mem.atomic_store(kAppVa, sizeof(uint32_t), 11, process.process_id()),
            amdgpu::AccessOutcome::Faulted);

  // The driver page is unaffected by anything the application did to its own.
  EXPECT_EQ(mem.atomic_store(kDriverVa, sizeof(uint32_t), 13, process.process_id()),
            amdgpu::AccessOutcome::Complete);

  ASSERT_EQ(mprotect(pages, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);
  munmap(pages, 2 * KfdProcess::kPageSize);
  mem.unregister_process(process.process_id());
}
#endif

/// @brief Common host-backed stores must not open procfs on their hot path.
/// @details Strict writes and direct atomics used to scan /proc/self/maps before
/// every application-backed store. Besides making ordinary kernel stores much
/// slower than the operation they emulate, descriptor exhaustion then rejected
/// a valid writable page. The guarded access lets the host MMU validate these
/// single-page operations without opening a file.
TEST(GpuMemoryTest, SinglePageApplicationStoresDoNotDependOnProcMaps) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("proc_independent_mem");
  KfdProcess process(/*process_id=*/323);
  mem.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_);

  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  constexpr uint64_t kVa = 0x500000;
  constexpr size_t kWriteOffset = 32;
  constexpr size_t kAtomicOffset = 64;
  process.map_pages(kVa, page.data, KfdProcess::kPageSize, amdgpu::Mtype::RW,
                    KfdProcess::HostExtentOwner::Application);

  amdgpu::GpuMemoryTestAccess::set_proc_maps_open_failure(true);
  const std::array<uint8_t, 4> payload{1, 2, 3, 4};
  const auto write_outcome =
      mem.legacy_address_space(process.process_id())
          .write_block_strict(kVa + kWriteOffset, payload, process.process_id());
  const auto atomic_outcome =
      mem.atomic_store(kVa + kAtomicOffset, sizeof(uint32_t), 0x12345678, process.process_id());
  amdgpu::GpuMemoryTestAccess::set_proc_maps_open_failure(false);

  EXPECT_EQ(write_outcome, amdgpu::CopyOutcome::Complete);
  EXPECT_EQ(atomic_outcome, amdgpu::AccessOutcome::Complete);
  EXPECT_TRUE(std::ranges::equal(payload, std::span(page.data + kWriteOffset, payload.size())));
  uint32_t atomic_value = 0;
  std::memcpy(&atomic_value, page.data + kAtomicOffset, sizeof(atomic_value));
  EXPECT_EQ(atomic_value, 0x12345678u);

  mem.unregister_process(process.process_id());
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
// The application can revoke a page the GPU page table still describes -- it is
// the application's own memory, registered through USERPTR. Nothing checks
// beforehand, because checking costs more than the access; the access is
// attempted and the host fault it takes is turned into a GPU memory violation.
// Without that, this test kills the process instead of failing.
TEST(GpuMemoryTest, RevokedApplicationPagesFaultInsteadOfKillingTheProcess) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("guarded_mem");
  KfdProcess process(/*process_id=*/322);
  mem.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_,
                       process.page_table_generation(), process.page_table_request_mutex(),
                       process.page_table_mutation_epoch(), process.page_table_cache_state());
  const amdgpu::GpuVmAccessBatchGuard batch;

  auto *page = static_cast<uint8_t *>(mmap(nullptr, KfdProcess::kPageSize, PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(page, MAP_FAILED);
  constexpr uint64_t kVa = 0x400000;
  process.map_pages(kVa, page, KfdProcess::kPageSize, amdgpu::Mtype::RW,
                    KfdProcess::HostExtentOwner::Application);

  const std::array<uint8_t, 4> payload{1, 2, 3, 4};
  ASSERT_EQ(mem.write_block(kVa, std::span<const uint8_t>(payload), process.process_id()),
            amdgpu::AccessOutcome::Complete);

  // Write permission withdrawn: the store faults, and the fault is reported.
  ASSERT_EQ(mprotect(page, KfdProcess::kPageSize, PROT_READ), 0);
  EXPECT_EQ(mem.write_block(kVa, std::span<const uint8_t>(payload), process.process_id()),
            amdgpu::AccessOutcome::Faulted);
  // Reading it is still legitimate, so it must still work.
  std::array<uint8_t, 4> readback{};
  EXPECT_EQ(mem.read_block(kVa, std::span<uint8_t>(readback), process.process_id()),
            amdgpu::AccessOutcome::Complete);
  EXPECT_EQ(readback, payload);

  // Withdrawn entirely: the read faults too, and hands back nothing.
  ASSERT_EQ(mprotect(page, KfdProcess::kPageSize, PROT_NONE), 0);
  EXPECT_EQ(mem.read_block(kVa, std::span<uint8_t>(readback), process.process_id()),
            amdgpu::AccessOutcome::Faulted);
  EXPECT_EQ(readback, (std::array<uint8_t, 4>{0, 0, 0, 0}))
      << "a refused read must not hand back bytes it could not fetch";

  // The guard is not a one-shot: the thread keeps working afterwards.
  ASSERT_EQ(mprotect(page, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);
  EXPECT_EQ(mem.write_block(kVa, std::span<const uint8_t>(payload), process.process_id()),
            amdgpu::AccessOutcome::Complete);

  munmap(page, KfdProcess::kPageSize);
  mem.unregister_process(process.process_id());
}
#endif

TEST(GpuMemoryTest, FindHostRangeUsesVmidPageTable) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("vmid_range_mem");
  KfdProcess process(/*process_id=*/123);
  alignas(4096) std::array<uint8_t, 3 * amdgpu::GpuMemory::PAGE_SIZE> backing{};
  constexpr uint64_t kGpuVa = 0x100000;

  mem.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_);
  process.map_pages(kGpuVa, backing.data(), backing.size());

  auto [host_base, size] =
      mem.find_host_range(kGpuVa + amdgpu::GpuMemory::PAGE_SIZE + 0x123, process.process_id());
  EXPECT_EQ(host_base, reinterpret_cast<uint64_t>(backing.data()));
  EXPECT_EQ(size, backing.size());

  mem.unregister_process(process.process_id());
}

TEST(GpuMemoryTest, FindHostRangeStopsAtNonContiguousVmidHostPages) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("vmid_noncontiguous_range_mem");
  KfdProcess process(/*process_id=*/124);
  alignas(4096) std::array<uint8_t, 3 * amdgpu::GpuMemory::PAGE_SIZE> backing{};
  constexpr uint64_t kGpuVa = 0x200000;

  mem.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_);
  process.map_pages(kGpuVa, backing.data(), amdgpu::GpuMemory::PAGE_SIZE);
  process.map_pages(kGpuVa + amdgpu::GpuMemory::PAGE_SIZE,
                    backing.data() + 2 * amdgpu::GpuMemory::PAGE_SIZE,
                    amdgpu::GpuMemory::PAGE_SIZE);

  auto [first_host_base, first_size] = mem.find_host_range(kGpuVa, process.process_id());
  EXPECT_EQ(first_host_base, reinterpret_cast<uint64_t>(backing.data()));
  EXPECT_EQ(first_size, amdgpu::GpuMemory::PAGE_SIZE);

  auto [second_host_base, second_size] =
      mem.find_host_range(kGpuVa + amdgpu::GpuMemory::PAGE_SIZE, process.process_id());
  EXPECT_EQ(second_host_base,
            reinterpret_cast<uint64_t>(backing.data() + 2 * amdgpu::GpuMemory::PAGE_SIZE));
  EXPECT_EQ(second_size, amdgpu::GpuMemory::PAGE_SIZE);

  mem.unregister_process(process.process_id());
}

TEST(GpuMemoryTest, VmidMappedKernelSymbolUsesTranslatedHostPointer) {
  rocjitsu::test::LegacyGpuMemoryFixture mem("vmid_kernel_symbol_mem");
  KfdProcess process(/*process_id=*/125);
  constexpr uint64_t gpu_va = 0x5400200000;
  constexpr uint64_t kernel_descriptor_offset = 0x800;
  auto image = make_loaded_kernel_symbol_elf(kernel_descriptor_offset, "vmid_kernel.kd");

  mem.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_);
  process.map_pages(gpu_va, image.data(), image.size());

  uint64_t kernel_object = gpu_va + kernel_descriptor_offset;
  auto [host_base, host_size] = mem.find_host_range(kernel_object, process.process_id());
  ASSERT_NE(host_base, 0u);

  // Kernel descriptors arrive as GPU VAs. Symbol lookup needs the translated
  // host pointer so pointer subtraction against the loaded ELF image produces
  // the descriptor offset recorded in .dynsym.
  auto *mapped_page = mem.translate_debug(kernel_object, process.process_id());
  ASSERT_NE(mapped_page, nullptr);
  auto *kernel_object_host = mapped_page;

  EXPECT_NE(reinterpret_cast<uint64_t>(kernel_object_host), kernel_object);
  EXPECT_EQ(find_kernel_symbol(kernel_object_host, reinterpret_cast<const uint8_t *>(host_base),
                               host_size),
            "vmid_kernel");

  mem.unregister_process(process.process_id());
}

TEST(GpuMemoryTest, HostBackingProbeDoesNotFaultBeforeAllocation) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("scratch_probe");
  KfdProcess process(7);
  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  const uint64_t va = reinterpret_cast<uint64_t>(page.data);
  ASSERT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_NONE), 0);
  memory.set_passthrough(true);
  memory.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  RecordingFaultReporter reporter;
  memory.set_memory_fault_reporter(&reporter);

  {
    amdgpu::LegacyAddressSpace::FaultScope faults;
    EXPECT_FALSE(memory.has_host_backing(va, process.process_id(), KfdProcess::kPageSize));
    EXPECT_FALSE(faults.observed());
    EXPECT_TRUE(reporter.addresses.empty());
  }
  // An actual access to the same absent range must still report the fault.
  EXPECT_EQ(memory.resolve_host_ptr(va, process.process_id()), nullptr);
  EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{va}));
  reporter.addresses.clear();

  std::array<uint8_t, KfdProcess::kPageSize> backing{};
  process.map_pages(va, backing.data(), backing.size());
  EXPECT_TRUE(memory.has_host_backing(va, process.process_id(), backing.size()));
  EXPECT_TRUE(reporter.addresses.empty());
  memory.set_memory_fault_reporter(nullptr);
  memory.unregister_process(process.process_id());
}

TEST(GpuMemoryTest, HostBackingProbeChecksWholeRangeAndAcceptsIdentityPages) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("scratch_probe_range");
  KfdProcess process(7);
  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  memory.set_passthrough(true);
  const uint64_t identity_va = reinterpret_cast<uint64_t>(page.data);
  EXPECT_TRUE(memory.has_host_backing(identity_va, 0, KfdProcess::kPageSize));
  EXPECT_FALSE(memory.has_host_backing(identity_va, 0, 0));
  EXPECT_FALSE(memory.has_host_backing(UINT64_MAX, 0, 2));

  memory.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  EXPECT_TRUE(memory.has_host_backing(identity_va, process.process_id(), KfdProcess::kPageSize));
  EXPECT_FALSE(memory.is_mapped(identity_va, process.process_id()));

  constexpr uint64_t kVa = 0x40000000;
  memory.set_passthrough(false);
  process.map_pages(kVa, page.data, KfdProcess::kPageSize);
  EXPECT_TRUE(memory.has_host_backing(kVa, process.process_id(), KfdProcess::kPageSize));
  EXPECT_FALSE(memory.has_host_backing(kVa, process.process_id(), KfdProcess::kPageSize + 1));
  std::array<uint8_t, 16> tail{};
  process.map_pages(kVa + KfdProcess::kPageSize, tail.data(), tail.size());
  EXPECT_TRUE(
      memory.has_host_backing(kVa, process.process_id(), KfdProcess::kPageSize + tail.size()));
  EXPECT_FALSE(
      memory.has_host_backing(kVa, process.process_id(), KfdProcess::kPageSize + tail.size() + 1));
  memory.unregister_process(process.process_id());
}

TEST(GpuMemoryTest, HostBackingProbeAcceptsAdjacentSubpageExtents) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("scratch_probe_extents");
  KfdProcess process(7);
  memory.register_process(process.process_id(), &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  constexpr uint64_t kVa = 0x40000100;
  std::array<uint8_t, 4> first{};
  std::array<uint8_t, 4> second{};
  process.map_pages(kVa, first.data(), first.size());
  process.map_pages(kVa + first.size(), second.data(), second.size());
  EXPECT_TRUE(memory.has_host_backing(kVa, process.process_id(), first.size() + second.size()));
  EXPECT_FALSE(
      memory.has_host_backing(kVa, process.process_id(), first.size() + second.size() + 1));
  EXPECT_FALSE(
      memory.has_host_backing(kVa - 1, process.process_id(), first.size() + second.size()));
  memory.unregister_process(process.process_id());
}

TEST(GpuMemoryTest, CommandTranslationCachesReleaseAndRestoreNestedOwners) {
  const auto translate = [](uint32_t pid) {
    rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
    KfdProcess process(pid);
    constexpr uint64_t kAddress = 0x40000000;
    std::array<uint8_t, KfdProcess::kPageSize> page{};
    page[0] = 0x5a;
    process.map_pages(kAddress, page.data(), page.size(), amdgpu::Mtype::UC);
    memory.register_process(pid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation(), process.page_table_request_mutex(),
                            process.page_table_mutation_epoch(), process.page_table_cache_state());
    EXPECT_EQ(memory.read8(kAddress, pid), 0x5a);
    std::weak_ptr<amdgpu::LegacyPageTableCacheState> state = process.page_table_cache_state();
    memory.unregister_process(pid);
    return state;
  };
  std::weak_ptr<amdgpu::LegacyPageTableCacheState> outer_state;
  std::weak_ptr<amdgpu::LegacyPageTableCacheState> inner_state;
  {
    const amdgpu::LegacyAddressSpace::ScopedPteCache outer;
    outer_state = translate(7);
    EXPECT_FALSE(outer_state.expired());
    {
      const amdgpu::LegacyAddressSpace::ScopedPteCache inner;
      inner_state = translate(8);
      EXPECT_FALSE(inner_state.expired());
      EXPECT_FALSE(outer_state.expired());
    }
    EXPECT_TRUE(inner_state.expired());
    EXPECT_FALSE(outer_state.expired());
    inner_state = translate(9);
    EXPECT_FALSE(inner_state.expired());
  }
  EXPECT_TRUE(outer_state.expired());
  EXPECT_TRUE(inner_state.expired());
}

TEST(GpuMemoryTest, UnregisterInvalidatesThreadLocalTranslationCaches) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  const amdgpu::GpuVmAccessBatchGuard batch;
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint64_t kOffset = 0x123;
  constexpr uint64_t kAddr = kBaseVa + kOffset;

  KfdProcess process(kPid);
  std::array<uint8_t, KfdProcess::kPageSize> page{};
  page[kOffset] = 0x5a;
  process.map_pages(kBaseVa, page.data(), page.size(), amdgpu::Mtype::UC);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex(),
                          process.page_table_mutation_epoch(), process.page_table_cache_state());

  EXPECT_EQ(memory.resolve_host_ptr(kAddr, kPid), page.data() + kOffset);
  EXPECT_EQ(memory.read8(kAddr, kPid), page[kOffset]);
  EXPECT_EQ(memory.pte_mtype(kAddr, kPid), amdgpu::Mtype::UC);

  memory.unregister_process(kPid);

  EXPECT_EQ(memory.resolve_host_ptr(kAddr, kPid), nullptr);
  EXPECT_EQ(memory.pte_mtype(kAddr, kPid), amdgpu::Mtype::RW);
}

TEST(GpuMemoryTest, ReregisterProcessInvalidatesThreadLocalTranslationCaches) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  const amdgpu::GpuVmAccessBatchGuard batch;
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint64_t kOffset = 0x123;
  constexpr uint64_t kAddr = kBaseVa + kOffset;

  KfdProcess first_process(kPid);
  KfdProcess second_process(kPid);
  std::array<uint8_t, KfdProcess::kPageSize> first_page{};
  std::array<uint8_t, KfdProcess::kPageSize> second_page{};
  first_page[kOffset] = 0x11;
  second_page[kOffset] = 0x22;
  first_process.map_pages(kBaseVa, first_page.data(), first_page.size(), amdgpu::Mtype::UC);
  second_process.map_pages(kBaseVa, second_page.data(), second_page.size(), amdgpu::Mtype::CC);

  memory.register_process(
      kPid, &first_process.page_table_, &first_process.page_table_mutex_,
      first_process.page_table_generation(), first_process.page_table_request_mutex(),
      first_process.page_table_mutation_epoch(), first_process.page_table_cache_state());
  ASSERT_EQ(memory.resolve_host_ptr(kAddr, kPid), first_page.data() + kOffset);
  ASSERT_EQ(memory.read8(kAddr, kPid), first_page[kOffset]);
  ASSERT_EQ(memory.pte_mtype(kAddr, kPid), amdgpu::Mtype::UC);

  memory.register_process(
      kPid, &second_process.page_table_, &second_process.page_table_mutex_,
      second_process.page_table_generation(), second_process.page_table_request_mutex(),
      second_process.page_table_mutation_epoch(), second_process.page_table_cache_state());
  EXPECT_EQ(memory.resolve_host_ptr(kAddr, kPid), second_page.data() + kOffset);
  EXPECT_EQ(memory.read8(kAddr, kPid), second_page[kOffset]);
  EXPECT_EQ(memory.pte_mtype(kAddr, kPid), amdgpu::Mtype::CC);
}

TEST(GpuMemoryTest, PageTableEntryMutationsInvalidateCachedPtes) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  const amdgpu::GpuVmAccessBatchGuard batch;
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint64_t kOffset = 0x123;
  constexpr uint64_t kAddr = kBaseVa + kOffset;

  KfdProcess process(kPid);
  std::array<uint8_t, KfdProcess::kPageSize> old_page{};
  std::array<uint8_t, KfdProcess::kPageSize> new_page{};
  old_page[kOffset] = 0x11;
  new_page[kOffset] = 0x22;
  process.map_pages(kBaseVa, old_page.data(), old_page.size(), amdgpu::Mtype::UC);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex(),
                          process.page_table_mutation_epoch(), process.page_table_cache_state());

  ASSERT_EQ(memory.read8(kAddr, kPid), old_page[kOffset]);
  ASSERT_EQ(memory.pte_mtype(kAddr, kPid), amdgpu::Mtype::UC);

  process.remap_page_host_ptrs(kBaseVa, old_page.data(), new_page.data(), new_page.size());
  EXPECT_EQ(memory.read8(kAddr, kPid), new_page[kOffset]);

  process.set_page_mtype(kBaseVa, new_page.size(), amdgpu::Mtype::CC);
  EXPECT_EQ(memory.pte_mtype(kAddr, kPid), amdgpu::Mtype::CC);
}

TEST(GpuMemoryTest, TranslationPolicyCombinesLiveExtentAndPageMtype) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000040;
  KfdProcess process(kPid);
  std::array<uint8_t, 128> allocation{};
  process.map_pages(kAddress, allocation.data(), allocation.size(), amdgpu::Mtype::UC);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  auto access = memory.gpu_vm().snapshot_vmid(kPid);
  ASSERT_TRUE(access);
  auto translated = access->translate(kAddress + 16, 4, amdgpu::VmAccessKind::Read);
  ASSERT_TRUE(translated);
  EXPECT_EQ(translated.translation.contiguous_bytes, 112u);
  EXPECT_EQ(translated.translation.mtype, amdgpu::Mtype::UC);

  process.set_page_mtype(kAddress, allocation.size(), amdgpu::Mtype::CC);
  translated = access->translate(kAddress + 16, 4, amdgpu::VmAccessKind::Read);
  ASSERT_TRUE(translated);
  EXPECT_EQ(translated.translation.contiguous_bytes, 112u);
  EXPECT_EQ(translated.translation.mtype, amdgpu::Mtype::CC);
  EXPECT_EQ(access->translate(kAddress + 124, 8, amdgpu::VmAccessKind::Read).outcome,
            amdgpu::VmAccessOutcome::Faulted);
}

TEST(GpuMemoryTest, AccessBatchObservesRemappedPteBeforeQuantumExit) {
  // Isolate the writer-waits-for-reader protocol so a lock-order regression is
  // a bounded test failure rather than a hung suite.
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    rocjitsu::test::LegacyGpuMemoryFixture memory("batched_pte_memory");
    constexpr uint32_t kPid = 17;
    constexpr uint64_t kBaseVa = 0x41000000;
    constexpr size_t kOffset = 0x123;
    constexpr uint64_t kAddr = kBaseVa + kOffset;

    KfdProcess process(kPid);
    alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> old_page{};
    alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> new_page{};
    old_page[kOffset] = 0x11;
    new_page[kOffset] = 0x22;
    process.map_pages(kBaseVa, old_page.data(), old_page.size(), amdgpu::Mtype::RW,
                      KfdProcess::HostExtentOwner::Driver);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation(), process.page_table_request_mutex(),
                            process.page_table_mutation_epoch(), process.page_table_cache_state());

    // Populate the copied-PTE cache before the quantum to exercise admission
    // on a hit, then require the next operation to see a completed mutation.
    if (memory.read8(kAddr, kPid) != old_page[kOffset]) {
      _exit(1);
    }

    auto state = process.page_table_cache_state();
    std::atomic<bool> mutation_complete{false};
    std::thread mutator;
    {
      const amdgpu::GpuVmAccessBatchGuard batch;
      if (memory.read8(kAddr, kPid) != old_page[kOffset]) {
        _exit(2);
      }
      const uint64_t admitted_generation = state->generation();
      mutator = std::thread([&] {
        process.remap_page_host_ptrs(kBaseVa, old_page.data(), new_page.data(), new_page.size());
        mutation_complete.store(true, std::memory_order_release);
      });

      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (state->generation() == admitted_generation) {
        if (std::chrono::steady_clock::now() >= deadline) {
          _exit(3);
        }
        std::this_thread::yield();
      }
      mutator.join();
      if (!mutation_complete.load(std::memory_order_acquire)) {
        _exit(4);
      }

      // No admission survives the preceding read, so the writer can finish
      // before quantum exit and its replacement is visible immediately.
      if (memory.read8(kAddr, kPid) != new_page[kOffset]) {
        _exit(5);
      }
    }

    if (!mutation_complete.load(std::memory_order_acquire)) {
      _exit(6);
    }
    if (memory.read8(kAddr, kPid) != new_page[kOffset]) {
      _exit(7);
    }
    memory.unregister_process(kPid);
    _exit(0);
  }

  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child status: " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(GpuMemoryTest, AccessBatchDropsAdmissionsBeforeMtypeLookup) {
  for (const bool copied_policy : {false, true}) {
    SCOPED_TRACE(copied_policy ? "policy snapshot miss" : "direct policy lookup");
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      alarm(10);
      rocjitsu::test::LegacyGpuMemoryFixture memory("batched_policy_memory");
      constexpr uint32_t kPid = 19;
      constexpr uint64_t kAddress = 0x43000000;
      KfdProcess process(kPid);
      alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> page{};
      page[0] = 0x37;
      process.map_pages(kAddress, page.data(), page.size(), amdgpu::Mtype::RW,
                        KfdProcess::HostExtentOwner::Driver);
      memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                              process.page_table_generation(), process.page_table_request_mutex(),
                              process.page_table_mutation_epoch(),
                              process.page_table_cache_state());
      auto access = memory.gpu_vm().snapshot_vmid(kPid);
      if (!access || memory.read8(kAddress, kPid) != page[0]) {
        _exit(1);
      }
      auto state = process.page_table_cache_state();
      std::thread mutator;
      {
        const amdgpu::GpuVmAccessBatchGuard batch;
        if (memory.read8(kAddress, kPid) != page[0]) {
          _exit(2);
        }
        const uint64_t generation = state->generation();
        mutator =
            std::thread([&] { process.set_page_mtype(kAddress, page.size(), amdgpu::Mtype::CC); });
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (state->generation() == generation) {
          if (std::chrono::steady_clock::now() >= deadline) {
            _exit(3);
          }
          std::this_thread::yield();
        }
        // The earlier hit must leave no admission that would block this
        // writer while the policy miss waits for its page-table locks.
        amdgpu::VmMtypeCache cache;
        const auto policy =
            copied_policy ? access->query_mtype(kAddress, cache) : access->query_mtype(kAddress);
        if (policy != amdgpu::Mtype::CC) {
          _exit(4);
        }
        mutator.join();
        if (memory.read8(kAddress, kPid) != page[0]) {
          _exit(5);
        }
      }
      memory.unregister_process(kPid);
      _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status)) << "child status: " << status;
    if (WIFEXITED(status)) {
      EXPECT_EQ(WEXITSTATUS(status), 0);
    }
  }
}

TEST(GpuMemoryTest, AccessBatchAllowsMutatingCallbacks) {
  for (const int mutation : {0, 1, 2}) {
    SCOPED_TRACE(mutation == 0 ? "VM invalidation" : mutation == 1 ? "PTE policy" : "host mapping");
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      alarm(5);
      rocjitsu::test::LegacyGpuMemoryFixture memory("reentrant_batch_memory");
      constexpr uint32_t kPid = 20;
      constexpr uint64_t kAddress = 0x44000000;
      KfdProcess process(kPid);
      alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> page{};
      page[0] = 0x49;
      process.map_pages(kAddress, page.data(), page.size(), amdgpu::Mtype::RW,
                        KfdProcess::HostExtentOwner::Driver);
      memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                              process.page_table_generation(), process.page_table_request_mutex(),
                              process.page_table_mutation_epoch(),
                              process.page_table_cache_state());
      auto access = memory.gpu_vm().snapshot_vmid(kPid);
      if (!access) {
        _exit(1);
      }
      {
        const amdgpu::GpuVmAccessBatchGuard vm_batch;
        std::array<std::byte, 1> value{};
        if (access->read(kAddress, value) != amdgpu::VmAccessOutcome::Complete ||
            value[0] != std::byte{0x49} ||
            access->read(kAddress, value) != amdgpu::VmAccessOutcome::Complete) {
          _exit(2);
        }
        const auto callback = [&] {
          if (mutation == 0) {
            if (!memory.gpu_vm().invalidate(access->cache_namespace().address_space)) {
              _exit(3);
            }
          } else if (mutation == 1) {
            process.set_page_mtype(kAddress, page.size(), amdgpu::Mtype::CC);
          } else {
            auto writer = rocjitsu::host_mapping_lock().lock_exclusive();
          }
        };
        callback();
      }
      memory.unregister_process(kPid);
      _exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status)) << "child status: " << status;
    if (WIFEXITED(status)) {
      EXPECT_EQ(WEXITSTATUS(status), 0);
    }
  }
}

TEST(GpuMemoryTest, AccessBatchDropsAdmissionsBeforeLockedPteRefill) {
  // A mutation may acquire the page-table lock between a cached hit and a
  // miss. No admission may survive the hit and block the following refill.
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    rocjitsu::test::LegacyGpuMemoryFixture memory("batched_pte_refill_memory");
    constexpr uint32_t kPid = 18;
    constexpr uint64_t kFirstVa = 0x42000000;
    constexpr uint64_t kSecondVa = kFirstVa + KfdProcess::kPageSize;
    constexpr size_t kOffset = 0x45;

    KfdProcess process(kPid);
    alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> old_page{};
    alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> new_page{};
    alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> second_page{};
    old_page[kOffset] = 0x31;
    new_page[kOffset] = 0x32;
    second_page[kOffset] = 0x41;
    process.map_pages(kFirstVa, old_page.data(), old_page.size(), amdgpu::Mtype::RW,
                      KfdProcess::HostExtentOwner::Driver);
    process.map_pages(kSecondVa, second_page.data(), second_page.size(), amdgpu::Mtype::RW,
                      KfdProcess::HostExtentOwner::Driver);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation(), process.page_table_request_mutex(),
                            process.page_table_mutation_epoch(), process.page_table_cache_state());

    if (memory.read8(kFirstVa + kOffset, kPid) != old_page[kOffset]) {
      _exit(1);
    }
    auto state = process.page_table_cache_state();
    std::atomic<bool> mutation_complete{false};
    std::thread mutator;
    {
      const amdgpu::GpuVmAccessBatchGuard batch;
      if (memory.read8(kFirstVa + kOffset, kPid) != old_page[kOffset]) {
        _exit(2);
      }
      const uint64_t admitted_generation = state->generation();
      mutator = std::thread([&] {
        process.remap_page_host_ptrs(kFirstVa, old_page.data(), new_page.data(), new_page.size());
        mutation_complete.store(true, std::memory_order_release);
      });
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (state->generation() == admitted_generation) {
        if (std::chrono::steady_clock::now() >= deadline) {
          _exit(3);
        }
        std::this_thread::yield();
      }
      // This uncached page forces the slow refill while the writer may still
      // own the lock. It must make progress and observe stable data.
      if (memory.read8(kSecondVa + kOffset, kPid) != second_page[kOffset]) {
        _exit(5);
      }
      mutator.join();
      if (!mutation_complete.load(std::memory_order_acquire)) {
        _exit(6);
      }
      if (memory.read8(kFirstVa + kOffset, kPid) != new_page[kOffset]) {
        _exit(7);
      }
    }

    memory.unregister_process(kPid);
    _exit(0);
  }

  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status)) << "child status: " << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(GpuMemoryTest, UnalignedMappingUsesGpuPageOffsetForHostTranslation) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000800;
  constexpr size_t kMappingSize = KfdProcess::kPageSize;

  KfdProcess process(kPid);
  std::array<uint8_t, kMappingSize> allocation{};
  allocation.front() = 0x11;
  allocation.back() = 0x22;
  process.map_pages(kBaseVa, allocation.data(), allocation.size());
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.read8(kBaseVa, kPid), 0x11);
  EXPECT_EQ(memory.read8(kBaseVa + kMappingSize - 1, kPid), 0x22);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa, kPid, kMappingSize), allocation.data());
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa, kPid), allocation.data());
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kMappingSize - 1, kPid),
            allocation.data() + kMappingSize - 1);
  EXPECT_EQ(memory.find_host_range(kBaseVa + kMappingSize - 1, kPid),
            std::make_pair(reinterpret_cast<uint64_t>(allocation.data()),
                           static_cast<uint64_t>(kMappingSize)));

  memory.write8(kBaseVa + kMappingSize - 1, 0x33, kPid);
  EXPECT_EQ(allocation.back(), 0x33);

  process.unmap_pages(kBaseVa, kMappingSize);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kMappingSize - 1, kPid), nullptr);
}

TEST(GpuMemoryTest, PartialMappedPageReadsZeroFillAndWritesClipToAllocation) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  const amdgpu::GpuVmAccessBatchGuard batch;
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kAllocationSize = 24;
  constexpr size_t kCacheLineSize = 64;

  KfdProcess process(kPid);
  std::array<uint8_t, kAllocationSize> allocation{};
  for (size_t i = 0; i < allocation.size(); ++i) {
    allocation[i] = static_cast<uint8_t>(i + 1);
  }
  process.map_pages(kBaseVa, allocation.data(), allocation.size());
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex(),
                          process.page_table_mutation_epoch(), process.page_table_cache_state());

  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kAllocationSize - 1, kPid),
            allocation.data() + kAllocationSize - 1);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kAllocationSize - 1, kPid, 2), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kAllocationSize, kPid), nullptr);
  EXPECT_EQ(memory.find_host_range(kBaseVa + kAllocationSize - 1, kPid),
            std::make_pair(reinterpret_cast<uint64_t>(allocation.data()),
                           static_cast<uint64_t>(kAllocationSize)));
  EXPECT_EQ(memory.find_host_range(kBaseVa + kAllocationSize, kPid),
            (std::pair<uint64_t, uint64_t>{0, 0}));

  constexpr size_t kAtomicOffset = 8;
  uint32_t atomic_value = 7;
  std::memcpy(allocation.data() + kAtomicOffset, &atomic_value, sizeof(atomic_value));
  memory.atomic_rmw(
      kBaseVa + kAtomicOffset, sizeof(atomic_value),
      [](uint8_t *storage) {
        uint32_t value = 0;
        std::memcpy(&value, storage, sizeof(value));
        ++value;
        std::memcpy(storage, &value, sizeof(value));
      },
      kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kAtomicOffset, kPid), 8u);

  uint32_t invalid_atomic_read = std::numeric_limits<uint32_t>::max();
  memory.atomic_rmw(
      kBaseVa + kAllocationSize, sizeof(invalid_atomic_read),
      [&](uint8_t *storage) {
        std::memcpy(&invalid_atomic_read, storage, sizeof(invalid_atomic_read));
        const uint32_t replacement = 0xa5a5a5a5;
        std::memcpy(storage, &replacement, sizeof(replacement));
      },
      kPid);
  EXPECT_EQ(invalid_atomic_read, 0u);
  EXPECT_EQ(memory.read32(kBaseVa + kAllocationSize, kPid), 0u);

  constexpr size_t kStraddlingAtomicOffset = kAllocationSize - 2;
  allocation[kStraddlingAtomicOffset] = 0x11;
  allocation[kStraddlingAtomicOffset + 1] = 0x22;
  std::array<uint8_t, sizeof(uint32_t)> straddling_atomic_read{};
  memory.atomic_rmw(
      kBaseVa + kStraddlingAtomicOffset, sizeof(uint32_t),
      [&](uint8_t *storage) {
        std::memcpy(straddling_atomic_read.data(), storage, straddling_atomic_read.size());
        const std::array<uint8_t, sizeof(uint32_t)> replacement = {0x31, 0x32, 0x33, 0x34};
        std::memcpy(storage, replacement.data(), replacement.size());
      },
      kPid);
  // An atomic straddling the end of the backing is refused outright rather
  // than applied to the bytes that exist: a torn fence or signal is worse than
  // a reported fault, because the owner reads it as whole.
  EXPECT_EQ(straddling_atomic_read, (std::array<uint8_t, sizeof(uint32_t)>{0, 0, 0, 0}));
  EXPECT_EQ(allocation[kStraddlingAtomicOffset], 0x11);
  EXPECT_EQ(allocation[kStraddlingAtomicOffset + 1], 0x22);

  std::array<uint8_t, kCacheLineSize> cache_line{};
  memory.read_block(kBaseVa, std::span<uint8_t>(cache_line), kPid);
  EXPECT_TRUE(std::ranges::equal(allocation, std::span(cache_line).first(allocation.size())));
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin() + kAllocationSize, cache_line.end(),
                                  [](uint8_t value) { return value == 0; }));

  std::array<uint8_t, kCacheLineSize> replacement{};
  replacement.fill(0xa5);
  memory.write_block(kBaseVa, std::span<const uint8_t>(replacement), kPid);
  EXPECT_TRUE(std::ranges::all_of(allocation, [](uint8_t value) { return value == 0xa5; }));
}

TEST(GpuMemoryTest, PageTableNormalizationMergesOnlyEqualOwners) {
  using Owner = amdgpu::LegacyHostExtentOwner;
  constexpr std::array owners{Owner::Application, Owner::Driver, Owner::DriverSealedRam};
  constexpr uint64_t base = 0x40000000;
  std::array<uint8_t, 32> backing{};
  for (const auto first : owners) {
    for (const auto second : owners) {
      for (const bool reverse : {false, true}) {
        SCOPED_TRACE(static_cast<int>(first));
        SCOPED_TRACE(static_cast<int>(second));
        SCOPED_TRACE(reverse);
        KfdProcess process(7);
        const auto map_first = [&] {
          process.map_pages(base, backing.data(), 16, amdgpu::Mtype::UC, first);
        };
        const auto map_second = [&] {
          process.map_pages(base + 16, backing.data() + 16, 16, amdgpu::Mtype::UC, second);
        };
        if (reverse) {
          map_second();
          map_first();
        } else {
          map_first();
          map_second();
        }
        const auto &extents = process.page_table_.at(base >> KfdProcess::kPageShift).host_extents;
        if (first == second) {
          EXPECT_EQ(extents,
                    (std::vector<amdgpu::LegacyHostExtent>{{backing.data(), 32, 0, first}}));
        } else {
          EXPECT_EQ(extents,
                    (std::vector<amdgpu::LegacyHostExtent>{{backing.data(), 16, 0, first},
                                                           {backing.data() + 16, 16, 16, second}}));
        }
      }
    }
  }
}

TEST(GpuMemoryTest, PageTableReplacementPreservesSurvivingOwners) {
  using Owner = amdgpu::LegacyHostExtentOwner;
  constexpr std::array owners{Owner::Application, Owner::Driver, Owner::DriverSealedRam};
  constexpr uint64_t base = 0x40000000;
  std::array<uint8_t, 64> backing{};
  std::array<uint8_t, 16> replacement{};
  for (const auto original : owners) {
    for (const auto inserted : owners) {
      SCOPED_TRACE(static_cast<int>(original));
      SCOPED_TRACE(static_cast<int>(inserted));
      KfdProcess process(7);
      process.map_pages(base, backing.data(), backing.size(), amdgpu::Mtype::UC, original);
      process.map_pages(base + 16, replacement.data(), replacement.size(), amdgpu::Mtype::UC,
                        inserted);
      const auto &extents = process.page_table_.at(base >> KfdProcess::kPageShift).host_extents;
      EXPECT_EQ(extents,
                (std::vector<amdgpu::LegacyHostExtent>{{backing.data(), 16, 0, original},
                                                       {replacement.data(), 16, 16, inserted},
                                                       {backing.data() + 32, 32, 32, original}}));
    }
  }
}

TEST(GpuMemoryTest, PageTableUnmapPreservesSurvivingOwners) {
  using Owner = amdgpu::LegacyHostExtentOwner;
  constexpr uint64_t base = 0x40000000;
  std::array<uint8_t, 64> backing{};
  for (const auto owner : {Owner::Application, Owner::Driver, Owner::DriverSealedRam}) {
    SCOPED_TRACE(static_cast<int>(owner));
    KfdProcess process(7);
    process.map_pages(base, backing.data(), backing.size(), amdgpu::Mtype::UC, owner);
    process.unmap_pages(base + 16, 16);
    const auto &extents = process.page_table_.at(base >> KfdProcess::kPageShift).host_extents;
    EXPECT_EQ(extents, (std::vector<amdgpu::LegacyHostExtent>{
                           {backing.data(), 16, 0, owner}, {backing.data() + 32, 32, 32, owner}}));
    process.map_pages(base + 16, backing.data() + 16, 16, amdgpu::Mtype::UC, owner);
    EXPECT_EQ(extents, (std::vector<amdgpu::LegacyHostExtent>{{backing.data(), 64, 0, owner}}));
  }
}

TEST(GpuMemoryTest, PageTableRejectsCrossInterfaceSubpageOverlapAtomically) {
  using Result = KfdProcess::PageTableMutationResult;
  using VaOwner = KfdProcess::VaOwner;
  using VaKind = KfdProcess::VaOwnerKind;
  constexpr uint64_t base = 0x40000000;
  std::array<uint8_t, 64> backing{};
  KfdProcess process(7);

  ASSERT_EQ(process.map_pages(base, backing.data(), 16), Result::Applied);
  ASSERT_EQ(process.map_pages(base + 16, backing.data() + 16, 16, amdgpu::Mtype::RW,
                              KfdProcess::HostExtentOwner::Application, VaOwner{VaKind::Gem, 91}),
            Result::Applied);
  const auto original = process.page_table_.at(base >> KfdProcess::kPageShift);
  const uint64_t generation = *process.page_table_generation();

  // A late conflict cannot leave the earlier bytes partially replaced.
  EXPECT_EQ(process.map_pages(base + 32, backing.data() + 32, 16, amdgpu::Mtype::UC),
            Result::ForeignOwnerCollision);
  EXPECT_EQ(process.map_pages(base, backing.data() + 32, 32), Result::ForeignOwnerCollision);
  EXPECT_EQ(process.unmap_pages(base, 32), Result::ForeignOwnerCollision);
  EXPECT_EQ(process.map_pages(base + 8, backing.data() + 8, 16, amdgpu::Mtype::RW,
                              KfdProcess::HostExtentOwner::Application, VaOwner{VaKind::Gem, 92}),
            Result::ForeignOwnerCollision);
  EXPECT_EQ(process.remap_page_host_ptrs(base, backing.data(), backing.data() + 32, 32),
            Result::ForeignOwnerCollision);
  // MTYPE is stored once per page, so even disjoint extents share its policy.
  EXPECT_EQ(process.set_page_mtype(base, 16, amdgpu::Mtype::UC), Result::ForeignOwnerCollision);
  EXPECT_EQ(process.page_table_.at(base >> KfdProcess::kPageShift), original);
  EXPECT_EQ(*process.page_table_generation(), generation);

  EXPECT_EQ(process.unmap_pages(base, 16), Result::Applied);
  const auto &remaining = process.page_table_.at(base >> KfdProcess::kPageShift).host_extents;
  ASSERT_EQ(remaining.size(), 1u);
  EXPECT_EQ(remaining.front().va_owner, (VaOwner{VaKind::Gem, 91}));
  EXPECT_EQ(remaining.front().gpu_page_offset, 16u);
}

TEST(GpuMemoryTest, PageTableGemIdentitySurvivesSplitAndRejectsStaleTeardown) {
  using Result = KfdProcess::PageTableMutationResult;
  using VaOwner = KfdProcess::VaOwner;
  using VaKind = KfdProcess::VaOwnerKind;
  constexpr uint64_t base = 0x40000000;
  std::array<uint8_t, 64> backing{};
  KfdProcess process(7);
  const VaOwner old_owner{VaKind::Gem, 91};
  const VaOwner replacement_owner{VaKind::Gem, 92};

  auto transaction = process.begin_page_table_transaction();
  ASSERT_EQ(process.has_foreign_resident_overlap(transaction, base, backing.size(), old_owner),
            Result::Applied);
  ASSERT_EQ(process.map_pages(transaction, base, backing.data(), backing.size(), amdgpu::Mtype::RW,
                              KfdProcess::HostExtentOwner::Application, old_owner),
            Result::Applied);
  ASSERT_EQ(process.map_pages(transaction, base + 16, backing.data() + 16, 16, amdgpu::Mtype::RW,
                              KfdProcess::HostExtentOwner::Application, replacement_owner),
            Result::Applied);
  const auto original = process.page_table_.at(base >> KfdProcess::kPageShift);
  ASSERT_EQ(original.host_extents.size(), 3u);
  EXPECT_EQ(original.host_extents.front().va_owner, old_owner);
  EXPECT_EQ(original.host_extents[1].va_owner, replacement_owner);
  EXPECT_EQ(original.host_extents.back().va_owner, old_owner);

  EXPECT_EQ(process.unmap_pages(transaction, base, backing.size(), old_owner),
            Result::ForeignOwnerCollision);
  EXPECT_EQ(process.page_table_.at(base >> KfdProcess::kPageShift), original);
  EXPECT_EQ(process.unmap_pages(transaction, base + 16, 16, replacement_owner), Result::Applied);
  EXPECT_EQ(process.unmap_pages(transaction, base, 16, old_owner), Result::Applied);
  EXPECT_EQ(process.unmap_pages(transaction, base + 32, 32, old_owner), Result::Applied);
  EXPECT_FALSE(process.page_table_.contains(base >> KfdProcess::kPageShift));
}

TEST(GpuMemoryTest, PageTableTransactionObservesPublishedActiveKfdGrants) {
  constexpr uint64_t base = 0x40000000;
  KfdProcess process(7);
  KfdProcess::GpuAllocation allocation;
  allocation.gpu_va = base;
  allocation.size = 32;
  process.allocations_.emplace(1, std::move(allocation));
  auto transaction = process.begin_page_table_transaction();

  const auto publish = [&] {
    std::lock_guard lock(process.alloc_mutex_);
    process.publish_gpu_grants_locked(transaction);
  };
  publish();
  EXPECT_FALSE(process.active_gpu_grant_overlaps(transaction, base, 32));
  EXPECT_FALSE(process.active_gpu_grant_overlaps(transaction, base + 32, 1));

  process.allocations_.at(1).admission_generations[42] = 1;
  publish();
  EXPECT_TRUE(process.active_gpu_grant_overlaps(transaction, base + 31, 2));
  EXPECT_FALSE(process.active_gpu_grant_overlaps(transaction, base + 32, 1));

  process.allocations_.at(1).admission_generations.clear();
  process.allocations_.at(1).driver_gpu_mapping = true;
  publish();
  EXPECT_TRUE(process.active_gpu_grant_overlaps(transaction, base, 1));
  EXPECT_TRUE(process.active_gpu_grant_overlaps(transaction, UINT64_MAX, 2));
}

TEST(GpuMemoryTest, SamePageMappingsRemainIndependent) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kPageVa = 0x40000000;
  constexpr uint64_t kFirstVa = kPageVa + 0x100;
  constexpr uint64_t kSecondVa = kPageVa + 0x300;

  KfdProcess process(kPid);
  std::array<uint8_t, 32> first{};
  std::array<uint8_t, 32> second{};
  first.fill(0x11);
  second.fill(0x22);
  process.map_pages(kFirstVa, first.data(), first.size());
  process.map_pages(kSecondVa, second.data(), second.size());
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.read8(kFirstVa, kPid), 0x11);
  EXPECT_EQ(memory.read8(kSecondVa, kPid), 0x22);
  EXPECT_EQ(memory.resolve_host_ptr(kFirstVa, kPid, first.size()), first.data());
  EXPECT_EQ(memory.resolve_host_ptr(kSecondVa, kPid, second.size()), second.data());

  process.unmap_pages(kFirstVa, first.size());
  EXPECT_EQ(memory.resolve_host_ptr(kFirstVa, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kSecondVa, kPid, second.size()), second.data());
  memory.write8(kSecondVa, 0x33, kPid);
  EXPECT_EQ(second.front(), 0x33);
}

TEST(GpuMemoryTest, UnmapRangePreservesPartialBoundaryPages) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kPageSize = KfdProcess::kPageSize;
  constexpr uint64_t kFirstMiddleVa = kBaseVa + kPageSize + 128;
  constexpr uint64_t kSecondMiddleVa = kBaseVa + kPageSize + 1024;
  constexpr size_t kExtentSize = 64;

  KfdProcess process(kPid);
  std::array<uint8_t, kPageSize> first{};
  std::array<uint8_t, kPageSize> last{};
  std::array<uint8_t, kExtentSize> middle_first{};
  std::array<uint8_t, kExtentSize> middle_second{};
  first.fill(0x11);
  last.fill(0x22);
  middle_first.fill(0x33);
  middle_second.fill(0x44);
  process.map_pages(kBaseVa, first.data(), first.size());
  process.map_pages(kFirstMiddleVa, middle_first.data(), middle_first.size());
  process.map_pages(kSecondMiddleVa, middle_second.data(), middle_second.size());
  process.map_pages(kBaseVa + 2 * kPageSize, last.data(), last.size());
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  // Populate translation caches before removing both extents of the middle page.
  ASSERT_EQ(memory.read8(kFirstMiddleVa, kPid), 0x33);
  ASSERT_EQ(memory.read8(kSecondMiddleVa, kPid), 0x44);
  process.unmap_pages(kBaseVa + kPageSize / 2, 2 * kPageSize);

  EXPECT_EQ(process.page_table_.size(), 2u);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa, kPid, kPageSize / 2), first.data());
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kPageSize / 2, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kPageSize - 1, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kFirstMiddleVa, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kSecondMiddleVa, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + 2 * kPageSize, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + 2 * kPageSize + kPageSize / 2 - 1, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + 2 * kPageSize + kPageSize / 2, kPid, kPageSize / 2),
            last.data() + kPageSize / 2);
  EXPECT_EQ(memory.read8(kBaseVa + kPageSize / 2 - 1, kPid), 0x11);
  EXPECT_EQ(memory.read8(kBaseVa + 3 * kPageSize - 1, kPid), 0x22);
}

TEST(GpuMemoryTest, FullPageUnmapAndRemapRefreshesCachedBacking) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kPageSize = KfdProcess::kPageSize;
  constexpr uint64_t kRemapVa = kBaseVa + 128;
  constexpr size_t kRemapBytes = 64;

  KfdProcess process(kPid);
  std::array<uint8_t, kPageSize> old_backing{};
  std::array<uint8_t, kPageSize> new_backing{};
  old_backing.fill(0x11);
  new_backing.fill(0x22);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  for (uint32_t iteration = 0; iteration < 16; ++iteration) {
    SCOPED_TRACE(iteration);
    process.map_pages(kBaseVa, old_backing.data(), old_backing.size(), amdgpu::Mtype::CC);
    ASSERT_EQ(memory.read8(kBaseVa, kPid), 0x11);
    ASSERT_EQ(memory.pte_mtype(kBaseVa, kPid), amdgpu::Mtype::CC);
    process.unmap_pages(kBaseVa, kPageSize);
    EXPECT_TRUE(process.page_table_.empty());
    EXPECT_EQ(memory.resolve_host_ptr(kBaseVa, kPid), nullptr);

    // Reuse node storage without retaining the old backing, MTYPE, or extents.
    process.map_pages(kRemapVa, new_backing.data(), kRemapBytes, amdgpu::Mtype::UC);
    EXPECT_EQ(memory.read8(kRemapVa, kPid), 0x22);
    EXPECT_EQ(memory.pte_mtype(kRemapVa, kPid), amdgpu::Mtype::UC);
    EXPECT_EQ(memory.resolve_host_ptr(kBaseVa, kPid), nullptr);
    EXPECT_EQ(memory.resolve_host_ptr(kRemapVa + kRemapBytes, kPid), nullptr);
    process.unmap_pages(kBaseVa, kPageSize);
  }
}

TEST(GpuMemoryThreadingTest, ExclusiveProbeDrainsContendedBackingReaders) {
  using Access = amdgpu::LegacyAddressSpaceTestAccess;
  uint64_t storage = 0;
  auto &stripe = *Access::backing_atomic_mutex_for(&storage);
  // Enter the contended reader path without depending on a scheduling race.
  auto first = Access::lock_contended_reader(stripe);
  auto *primary = first.mutex();
  first.unlock();
  auto reader = stripe.lock_copy(/*write=*/false);
  ASSERT_NE(reader.mutex(), primary);
  auto probe = std::async(std::launch::async,
                          [&] { return std::unique_lock(stripe, std::try_to_lock).owns_lock(); });
  EXPECT_FALSE(probe.get());
  reader.unlock();

  // A refused probe must keep reading open on the shards. A successful
  // writer must close it and return subsequent readers to the primary.
  EXPECT_NE(stripe.lock_copy(/*write=*/false).mutex(), primary);
  {
    std::unique_lock writer(stripe, std::try_to_lock);
    ASSERT_TRUE(writer.owns_lock());
  }
  EXPECT_EQ(stripe.lock_copy(/*write=*/false).mutex(), primary);
}

TEST(GpuMemoryThreadingTest, ConcurrentWritersWaitForTheSameRowLease) {
  using Access = amdgpu::LegacyAddressSpaceTestAccess;
  constexpr size_t width = amdgpu::kMaxMemoryTransactionBytes;
  rocjitsu::test::ScopedHostMappingObservation unobserved(false);
  alignas(KfdProcess::kPageSize) std::array<uint8_t, 2 * width> storage{};
  auto *first = Access::backing_atomic_mutex_for(storage.data());
  auto *second = Access::backing_atomic_mutex_for(storage.data() + width);
  ASSERT_NE(first, second);
  const auto first_key = Access::backing_key_for(storage.data());
  const auto second_key = Access::backing_key_for(storage.data() + width);
  Access::RowLease reader;
  ASSERT_TRUE(reader.try_admit(first_key));
  ASSERT_TRUE(reader.try_admit(second_key));
  // A failed exclusive probe must leave admission visible to the next writer.
  EXPECT_FALSE(std::unique_lock(*first, std::try_to_lock).owns_lock());
  EXPECT_FALSE(std::unique_lock(*second, std::try_to_lock).owns_lock());
  std::barrier start(3);
  const auto write = [&](auto *stripe, uint8_t *destination) {
    start.arrive_and_wait();
    std::unique_lock writer(*stripe);
    *destination = 1;
  };
  auto left = std::async(std::launch::async, write, first, storage.data());
  auto right = std::async(std::launch::async, write, second, storage.data() + width);
  start.arrive_and_wait();
  const auto delay = std::chrono::milliseconds(10);
  EXPECT_EQ(left.wait_for(delay), std::future_status::timeout);
  EXPECT_EQ(right.wait_for(delay), std::future_status::timeout);
  // Both writers can be waiting on the same reader slot.
  reader.release();
  left.get();
  right.get();
  ASSERT_TRUE(reader.try_admit(first_key));
  ASSERT_TRUE(reader.try_admit(second_key));
  EXPECT_EQ(storage.front(), 1);
  EXPECT_EQ(storage[width], 1);
}

TEST(GpuMemoryThreadingTest, TaggedStorePreservesExclusionForOtherRowReaders) {
  using Access = amdgpu::LegacyAddressSpaceTestAccess;
  rocjitsu::test::ScopedHostMappingObservation unobserved(false);
  alignas(KfdProcess::kPageSize) std::array<uint8_t, 2 * KfdProcess::kPageSize> storage{};
  auto *host = storage.data() + KfdProcess::kPageSize - 1;
  const auto key = Access::backing_key_for(host);
  const auto other = Access::colliding_row_region(key);
  ASSERT_NE(key, other);
  auto &stripe = *Access::backing_atomic_mutex_for(host);
  { std::lock_guard clear(stripe); }

  // A write crossing two mappings may land on just one hashed stripe.
  // Its exclusion must cover both regions even when the indices match.
  const auto split = Access::split_copy_stripes(host, key, other);
  ASSERT_EQ(split.first, split.last);
  EXPECT_EQ(split.single_granule_key, UINTPTR_MAX);

  Access::RowLease reader;
  // Leave a stale admission for the unrelated store on the same stripe.
  // Changing the region must retire the corresponding reader epoch.
  ASSERT_TRUE(reader.try_admit(other));
  ASSERT_TRUE(reader.try_admit(key));
  auto unrelated = std::async(std::launch::async,
                              [&] { auto writer = stripe.lock_copy(/*write=*/true, other); });
  const auto status = unrelated.wait_for(std::chrono::seconds(2));
  if (status != std::future_status::ready) {
    reader.release();
  }
  unrelated.get();
  ASSERT_EQ(status, std::future_status::ready);

  // The unrelated store must leave the original row gate open. A writer
  // using the row's canonical key must still wait for this live admission.
  std::promise<void> started;
  auto ready = started.get_future();
  auto alias = std::async(std::launch::async, [&] {
    started.set_value();
    auto writer = stripe.lock_copy(/*write=*/true, key);
  });
  ready.wait();
  const auto blocked = alias.wait_for(std::chrono::milliseconds(10));
  reader.release();
  alias.get();
  EXPECT_EQ(blocked, std::future_status::timeout);
}

TEST(GpuMemoryThreadingTest, SplitMappedAtomicLocksEveryBackingStripe) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAtomicVa = 0x40000100;

  KfdProcess process(kPid);
  alignas(8) std::array<uint8_t, sizeof(uint64_t)> first_backing = {1, 2, 3, 4, 5, 6, 7, 8};
  alignas(8) std::array<uint8_t, KfdProcess::kPageSize> second_pool{};
  auto *first_mutex = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(first_backing.data());
  uint8_t *second_backing = nullptr;
  for (size_t offset = 0; offset + sizeof(uint32_t) <= second_pool.size(); offset += 8) {
    auto *candidate = second_pool.data() + offset;
    if (amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(candidate) != first_mutex) {
      second_backing = candidate;
      break;
    }
  }
  ASSERT_NE(second_backing, nullptr);
  std::ranges::copy_n(first_backing.begin() + sizeof(uint32_t), sizeof(uint32_t), second_backing);

  process.map_pages(kAtomicVa, first_backing.data(), sizeof(uint32_t));
  process.map_pages(kAtomicVa + sizeof(uint32_t), second_backing, sizeof(uint32_t));
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  bool second_stripe_locked = false;
  std::array<uint8_t, sizeof(uint64_t)> observed{};
  const std::array<uint8_t, sizeof(uint64_t)> replacement = {8, 7, 6, 5, 4, 3, 2, 1};
  memory.atomic_rmw(
      kAtomicVa, sizeof(uint64_t),
      [&](uint8_t *storage) {
        std::memcpy(observed.data(), storage, observed.size());
        std::thread probe([&] {
          auto *second_mutex =
              amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(second_backing);
          if (second_mutex->try_lock()) {
            second_mutex->unlock();
            return;
          }
          second_stripe_locked = true;
        });
        probe.join();
        std::memcpy(storage, replacement.data(), replacement.size());
      },
      kPid);

  EXPECT_TRUE(second_stripe_locked);
  EXPECT_EQ(observed, (std::array<uint8_t, sizeof(uint64_t)>{1, 2, 3, 4, 5, 6, 7, 8}));
  EXPECT_TRUE(std::ranges::equal(std::span(replacement).first(sizeof(uint32_t)),
                                 std::span(first_backing).first(sizeof(uint32_t))));
  EXPECT_TRUE(std::ranges::equal(std::span(replacement).subspan(sizeof(uint32_t)),
                                 std::span(second_backing, sizeof(uint32_t))));
}

TEST(GpuMemoryTest, SealedSmallCopyRejectsNullBackingWithoutChangingReadDestination) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  KfdProcess process(kPid);
  process.page_table_.emplace(
      kAddress >> KfdProcess::kPageShift,
      amdgpu::LegacyPageTableEntry(nullptr, amdgpu::Mtype::RW, amdgpu::kMaxMemoryTransactionBytes,
                                   0, KfdProcess::HostExtentOwner::DriverSealedRam));
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  std::array<uint32_t, 4> bytes{1, 2, 3, 4};
  auto &space = memory.legacy_address_space(kPid);
  for (bool into_memory : {false, true}) {
    EXPECT_FALSE(space.try_copy_contiguous(kAddress + sizeof(uint32_t), bytes.data(), sizeof(bytes),
                                           kPid, into_memory));
  }
  EXPECT_EQ(bytes, (std::array<uint32_t, 4>{1, 2, 3, 4}));
}

TEST(GpuMemoryThreadingTest, OrdinaryLineTransfersShareAtomicExclusionAcrossMappedAliases) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  constexpr uint64_t kAlias = 0x50000000;
  for (auto owner :
       {KfdProcess::HostExtentOwner::Application, KfdProcess::HostExtentOwner::DriverSealedRam}) {
    for (size_t host_offset : {0u, 4u, 64u}) {
      rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
      KfdProcess process(kPid);
      // Keep the contiguous-copy paths within one host page at every host offset.
      alignas(KfdProcess::kPageSize)
          std::array<uint8_t, KfdProcess::kPageSize + amdgpu::kMaxMemoryTransactionBytes>
              backing{};
      auto *host = backing.data() + host_offset;
      process.map_pages(kAddress, host, amdgpu::kMaxMemoryTransactionBytes, amdgpu::Mtype::RW,
                        owner);
      process.map_pages(kAlias, host, amdgpu::kMaxMemoryTransactionBytes, amdgpu::Mtype::RW, owner);
      memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                              process.page_table_generation());
      memory.set_process_client_pid(kPid, getpid());
      auto &space = memory.legacy_address_space(kPid);
      // Hold the last word's atomic stripe. An ordinary transaction must wait for
      // it even through another GPU alias or when the host range crosses a line.
      for (unsigned path = 0; path < 8; ++path) {
        SCOPED_TRACE(host_offset);
        SCOPED_TRACE(path);
        std::array<uint8_t, amdgpu::kMaxMemoryTransactionBytes> value{};
        std::promise<void> started;
        auto ready = started.get_future();
        std::unique_lock lock(*amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(host + 124));
        auto access = std::async(std::launch::async, [&] {
          started.set_value();
          switch (path) {
          case 0:
            return space.read_step(kAlias, value, kPid).outcome == amdgpu::CopyOutcome::Complete;
          case 1:
            return space.write_step(kAlias, value, kPid).outcome == amdgpu::CopyOutcome::Complete;
          case 2:
            return space.try_copy_contiguous(kAlias, value.data(), value.size(), kPid, false);
          case 3:
            return space.try_copy_contiguous(kAlias, value.data(), value.size(), kPid, true);
          case 4:
            return memory.read_block(kAlias, value, kPid) == amdgpu::AccessOutcome::Complete;
          case 5:
            return memory.write_block(kAlias, value, kPid) == amdgpu::AccessOutcome::Complete;
          case 6:
            return memory.read_block(reinterpret_cast<uint64_t>(host), value, kPid) ==
                   amdgpu::AccessOutcome::Complete;
          default:
            return memory.write_block(reinterpret_cast<uint64_t>(host), value, kPid) ==
                   amdgpu::AccessOutcome::Complete;
          }
        });
        ready.wait();
        const auto blocked = access.wait_for(std::chrono::milliseconds(10));
        lock.unlock();
        EXPECT_EQ(blocked, std::future_status::timeout);
        EXPECT_TRUE(access.get());
      }
    }
  }
}

TEST(GpuMemoryThreadingTest, SharedFileAliasesSerializeCopiesAndAtomics) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  constexpr uint64_t kAlias = 0x50000000;
  constexpr size_t kPageSize = KfdProcess::kPageSize;
  for (const bool observed : {false, true}) {
    SCOPED_TRACE(observed);
    rocjitsu::test::ScopedHostMappingObservation observation(observed);
    const auto map = [&](int fd) {
      if (observed) {
        const auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
        return mmap(nullptr, kPageSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
      }
      return mmap(nullptr, kPageSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    };
    const auto unmap = [](void *view) {
      const auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
      EXPECT_EQ(munmap(view, kPageSize), 0);
    };
    util::UniqueHandle fd(memfd_create("rj-atomic-alias", MFD_CLOEXEC));
    ASSERT_GE(fd.get(), 0);
    ASSERT_EQ(ftruncate(fd.get(), kPageSize), 0);
    void *first = map(fd.get());
    ASSERT_NE(first, MAP_FAILED);
    const std::unique_ptr<void, decltype(unmap)> first_view(first, unmap);
    rocjitsu::test::LegacyGpuMemoryFixture memory("file_alias_atomics");
    KfdProcess process(kPid);
    process.map_pages(kAddress, first, kPageSize);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation());
    auto &space = memory.legacy_address_space(kPid);
    uint64_t value = 0;
    ASSERT_EQ(space.atomic_load(kAddress, sizeof(uint64_t), value, kPid),
              amdgpu::CopyOutcome::Complete);

    // A non-interposed embedder can create its next alias after a first
    // transaction, using libc directly before publishing the GPU address.
    void *second = map(fd.get());
    ASSERT_NE(second, MAP_FAILED);
    const std::unique_ptr<void, decltype(unmap)> second_view(second, unmap);
    process.map_pages(kAlias, second, kPageSize);

    auto *first_stripe = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(first);
    EXPECT_EQ(first_stripe, amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(second));
    auto must_wait_for_alias = [&](auto operation) {
      std::promise<void> started;
      auto ready = started.get_future();
      std::unique_lock lock(*first_stripe);
      auto access = std::async(std::launch::async, [&] {
        started.set_value();
        return operation();
      });
      ready.wait();
      const auto blocked = access.wait_for(std::chrono::milliseconds(10));
      lock.unlock();
      EXPECT_EQ(blocked, std::future_status::timeout);
      EXPECT_TRUE(access.get());
    };

    const uint64_t replacement = 0x12345678;
    must_wait_for_alias([&] {
      return space.atomic_modify_strict(
                 kAlias, sizeof(replacement),
                 [&](uint8_t *target) { std::memcpy(target, &replacement, sizeof(replacement)); },
                 kPid) == amdgpu::CopyOutcome::Complete;
    });
    must_wait_for_alias([&] {
      return space.atomic_load(kAlias, sizeof(value), value, kPid) == amdgpu::CopyOutcome::Complete;
    });
    EXPECT_EQ(value, replacement);
    std::array<uint8_t, amdgpu::kMaxMemoryTransactionBytes> bytes{};
    must_wait_for_alias(
        [&] { return space.try_copy_contiguous(kAlias, bytes.data(), bytes.size(), kPid, false); });
    EXPECT_EQ(std::memcmp(bytes.data(), &replacement, sizeof(replacement)), 0);
#if !defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
    // Hold a stripe through the first mapping and read two rows through the other.
    amdgpu::GpuVm vm;
    amdgpu::LegacyGpuVmAdapter adapter(vm, &memory);
    auto epoch = std::make_shared<std::atomic<uint64_t>>(1);
    const auto binding = adapter.register_address_space(
        kPid, {.page_table = &process.page_table_,
               .page_table_mutex = &process.page_table_mutex_,
               .page_table_generation = process.page_table_generation(),
               .request_mutex = process.page_table_request_mutex(),
               .local_grant_epoch = epoch,
               .local_grant = [](uint64_t, size_t) {
                 return amdgpu::VmLocalGrant{kAlias, kAlias + kPageSize, 1};
               }});
    const auto access = vm.snapshot(binding);
    ASSERT_TRUE(access);
    std::array<std::byte, 2 * sizeof(replacement)> rows{};
    must_wait_for_alias([&] {
      return access->try_read_strided({kAlias, 64, sizeof(replacement), sizeof(replacement)},
                                      rows) == rows.size();
    });
    EXPECT_EQ(std::memcmp(rows.data(), &replacement, sizeof(replacement)), 0);
#endif
  }
}

TEST(GpuMemoryThreadingTest, BulkCopyUsesAliasStripeAcrossHostMappingBoundary) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  constexpr size_t kPageSize = KfdProcess::kPageSize;
  constexpr size_t kTransaction = amdgpu::kMaxMemoryTransactionBytes;
  for (bool observed : {false, true}) {
    SCOPED_TRACE(observed);
    rocjitsu::test::ScopedHostMappingObservation observation(observed);
    util::UniqueHandle fd(memfd_create("rj-bulk-alias", MFD_CLOEXEC));
    ASSERT_GE(fd.get(), 0);
    ASSERT_EQ(ftruncate(fd.get(), 3 * kPageSize), 0);
    const auto unmap = [](size_t size) {
      return [size](void *ptr) {
        const auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
        EXPECT_EQ(munmap(ptr, size), 0);
      };
    };
    auto unmap_pages = unmap(2 * kPageSize);
    auto unmap_alias = unmap(kPageSize);
    std::unique_ptr<void, decltype(unmap_pages)> views(nullptr, unmap_pages);
    std::unique_ptr<void, decltype(unmap_alias)> alias(nullptr, unmap_alias);
    {
      const auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
      auto *pages = static_cast<uint8_t *>(
          mmap(nullptr, 2 * kPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      ASSERT_NE(pages, MAP_FAILED);
      views.reset(pages);
      ASSERT_EQ(mmap(pages, kPageSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd.get(), 0),
                pages);
      // Adjacent host pages refer to nonadjacent offsets in the file.
      ASSERT_EQ(mmap(pages + kPageSize, kPageSize, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                     fd.get(), 2 * kPageSize),
                pages + kPageSize);
      void *second =
          mmap(nullptr, kPageSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd.get(), 2 * kPageSize);
      ASSERT_NE(second, MAP_FAILED);
      alias.reset(second);
    }
    rocjitsu::test::LegacyGpuMemoryFixture memory("bulk_alias");
    KfdProcess process(kPid);
    auto *host = static_cast<uint8_t *>(views.get()) + kPageSize - 3 * kTransaction / 2;
    std::array<uint8_t, 3 * kTransaction> value;
    value.fill(0xa5);
    ASSERT_EQ(process.map_pages(kAddress, host, value.size()),
              KfdProcess::PageTableMutationResult::Applied);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation());

    std::promise<void> started;
    auto ready = started.get_future();
    auto *alias_stripe = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(alias.get());
    std::unique_lock lock(*alias_stripe);
    auto write = std::async(std::launch::async, [&] {
      started.set_value();
      return memory.write_block(kAddress, value, kPid);
    });
    ready.wait();
    const auto blocked = write.wait_for(std::chrono::milliseconds(10));
    lock.unlock();
    EXPECT_EQ(blocked, std::future_status::timeout);
    EXPECT_EQ(write.get(), amdgpu::AccessOutcome::Complete);
    EXPECT_TRUE(
        std::ranges::equal(std::span(static_cast<uint8_t *>(alias.get()), 3 * kTransaction / 2),
                           std::span(value).last(3 * kTransaction / 2)));
  }
}

TEST(GpuMemoryThreadingTest, NarrowTransactionPolicyPublishesSeparateHalvesOfOneCacheLine) {
  using Policy = amdgpu::MemoryTransactionPolicy;
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  for (auto policy : {Policy{}, Policy::unqualified_64()}) {
    for (auto owner :
         {KfdProcess::HostExtentOwner::Application, KfdProcess::HostExtentOwner::DriverSealedRam}) {
      SCOPED_TRACE(policy.bytes());
      rocjitsu::test::LegacyGpuMemoryFixture memory("memory", policy);
      KfdProcess process(kPid);
      // The GPU-aligned 128-byte record starts 64 bytes into a host page,
      // crossing two lock stripes while fitting try_copy_contiguous's
      // single-page limit. Holding the second stripe exposes whether the
      // first 64 bytes publish alone.
      alignas(KfdProcess::kPageSize) std::array<uint8_t, 256> backing{};
      auto *host = backing.data() + 64;
      ASSERT_LE(reinterpret_cast<uintptr_t>(host) % KfdProcess::kPageSize + 128,
                KfdProcess::kPageSize);
      auto *first_mutex = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(host);
      auto *second_mutex = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(host + 64);
      ASSERT_NE(first_mutex, second_mutex);
      process.map_pages(kAddress, host, 128, amdgpu::Mtype::UC, owner);
      memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                              process.page_table_generation());
      std::array<uint8_t, 128> value;
      value.fill(0x5a);
      std::promise<void> started;
      auto ready = started.get_future();
      std::unique_lock second_lock(*second_mutex);
      auto access = std::async(std::launch::async, [&] {
        started.set_value();
        return memory.legacy_address_space(kPid).try_copy_contiguous(kAddress, value.data(),
                                                                     value.size(), kPid, true);
      });
      ready.wait();
      bool first_half_visible = false;
      const auto deadline = std::chrono::steady_clock::now() +
                            std::chrono::milliseconds(policy.bytes() == 64 ? 2000 : 10);
      do {
        std::unique_lock first_lock(*first_mutex, std::try_to_lock);
        if (first_lock.owns_lock()) {
          first_half_visible =
              std::ranges::all_of(std::span(host, 64), [](uint8_t byte) { return byte == 0x5a; });
        }
        if (first_half_visible) {
          break;
        }
        std::this_thread::yield();
      } while (std::chrono::steady_clock::now() < deadline);
      const auto blocked = access.wait_for(std::chrono::milliseconds(0));
      second_lock.unlock();
      // Join before assertions so a failure cannot leave the writer blocked.
      const bool completed = access.get();
      EXPECT_TRUE(completed);
      EXPECT_EQ(blocked, std::future_status::timeout);
      EXPECT_EQ(first_half_visible, policy.bytes() == 64);
      EXPECT_TRUE(std::ranges::equal(std::span(host, 128), value));
    }
  }
}

TEST(GpuMemoryThreadingTest, IndependentL2sReadWholeMappedLinePublications) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kWriteAddress = 0x40000000;
  constexpr uint64_t kReadAddress = 0x50000000;
  constexpr uint32_t kRounds = 20000;
  for (auto owner :
       {KfdProcess::HostExtentOwner::Application, KfdProcess::HostExtentOwner::DriverSealedRam}) {
    for (size_t host_offset : {0u, 4u}) {
      alignas(amdgpu::kMaxMemoryTransactionBytes)
          std::array<uint8_t, KfdProcess::kPageSize + amdgpu::kMaxMemoryTransactionBytes>
              backing{};
      rocjitsu::test::LegacyGpuMemoryFixture writer_memory("writer");
      rocjitsu::test::LegacyGpuMemoryFixture reader_memory("reader");
      KfdProcess writer_process(kPid);
      KfdProcess reader_process(kPid);
      writer_process.map_pages(kWriteAddress, backing.data() + host_offset,
                               amdgpu::kMaxMemoryTransactionBytes, amdgpu::Mtype::UC, owner);
      reader_process.map_pages(kReadAddress, backing.data() + host_offset,
                               amdgpu::kMaxMemoryTransactionBytes, amdgpu::Mtype::UC, owner);
      writer_memory.register_process(kPid, &writer_process.page_table_,
                                     &writer_process.page_table_mutex_,
                                     writer_process.page_table_generation());
      reader_memory.register_process(kPid, &reader_process.page_table_,
                                     &reader_process.page_table_mutex_,
                                     reader_process.page_table_generation());
      amdgpu::L2Cache writer("writer_l2");
      amdgpu::L2Cache reader("reader_l2");
      writer.set_backing_memory(&writer_memory);
      reader.set_backing_memory(&reader_memory);
      writer.set_gpu_vm(&writer_memory.gpu_vm());
      reader.set_gpu_vm(&reader_memory.gpu_vm());
      std::barrier start(2);
      std::atomic<bool> failed{false};
      std::thread producer([&] {
        std::array<uint32_t, 32> value;
        start.arrive_and_wait();
        for (uint32_t epoch = 1; epoch <= kRounds; ++epoch) {
          value.fill(epoch);
          if (writer.write(kWriteAddress, reinterpret_cast<const uint8_t *>(value.data()),
                           amdgpu::kMaxMemoryTransactionBytes, amdgpu::Mtype::UC,
                           kPid) != amdgpu::VmAccessOutcome::Complete) {
            failed.store(true, std::memory_order_relaxed);
          }
        }
      });
      start.arrive_and_wait();
      std::array<uint32_t, 32> observed;
      for (uint32_t i = 0; i < kRounds; ++i) {
        if (reader.read(kReadAddress, reinterpret_cast<uint8_t *>(observed.data()),
                        amdgpu::kMaxMemoryTransactionBytes, amdgpu::Mtype::UC,
                        kPid) != amdgpu::VmAccessOutcome::Complete ||
            !std::ranges::all_of(observed,
                                 [&](uint32_t value) { return value == observed.back(); })) {
          failed.store(true, std::memory_order_relaxed);
        }
      }
      producer.join();
      EXPECT_FALSE(failed.load()) << "host offset " << host_offset;
    }
  }
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST(GpuMemoryTest, WholePageReadFaultAcrossHostPagesPublishesNoPrefix) {
  using namespace amdgpu;
  constexpr uint32_t vmid = 7;
  constexpr uint64_t page = 0x40000000;
  constexpr size_t page_size = KfdProcess::kPageSize;
  constexpr size_t size = kMaxMemoryTransactionBytes;
  constexpr uint64_t address = page + page_size - size;
  auto *storage = static_cast<uint8_t *>(
      mmap(nullptr, 2 * page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(storage, MAP_FAILED);
  const auto unmap = [](uint8_t *p) { EXPECT_EQ(munmap(p, 2 * page_size), 0); };
  std::unique_ptr<uint8_t, decltype(unmap)> pages(storage, unmap);
  KfdProcess process(vmid);
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  process.map_pages(page, storage + size / 2, page_size);
  memory.register_process(vmid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  auto &space = memory.legacy_address_space(vmid);
  std::array<uint8_t, size> dst;
  dst.fill(0xa5);
  const auto original = dst;
  ASSERT_EQ(mprotect(storage + page_size, page_size, PROT_NONE), 0);
  const auto refused = space.read_step(address, dst, vmid);
  EXPECT_EQ(refused.outcome, CopyOutcome::Faulted);
  EXPECT_EQ(refused.completed_bytes, 0u);
  EXPECT_EQ(dst, original);
  ASSERT_EQ(mprotect(storage + page_size, page_size, PROT_READ | PROT_WRITE), 0);
  const auto retried = space.read_step(address, dst, vmid);
  EXPECT_EQ(retried.outcome, CopyOutcome::Complete);
  EXPECT_EQ(retried.completed_bytes, size);
  EXPECT_EQ(dst, (std::array<uint8_t, size>{}));
}

TEST(GpuMemoryThreadingTest, GuardedLineCopyReleasesStripesAfterHostFault) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  const size_t page_size = KfdProcess::kPageSize;
  auto *page = static_cast<uint8_t *>(
      mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(page, MAP_FAILED);
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  KfdProcess process(kPid);
  process.map_pages(kAddress, page, page_size);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  ASSERT_EQ(mprotect(page, page_size, PROT_READ), 0);
  std::array<uint8_t, amdgpu::kMaxMemoryTransactionBytes> value{};
  EXPECT_FALSE(memory.legacy_address_space(kPid).try_copy_contiguous(kAddress, value.data(),
                                                                     value.size(), kPid, true));
  bool unlocked = false;
  std::thread probe([&] {
    auto *mutex = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(page);
    unlocked = mutex->try_lock();
    if (unlocked) {
      mutex->unlock();
    }
  });
  probe.join();
  EXPECT_TRUE(unlocked);
  ASSERT_EQ(mprotect(page, page_size, PROT_READ | PROT_WRITE), 0);
  if (unlocked) {
    EXPECT_TRUE(memory.legacy_address_space(kPid).try_copy_contiguous(kAddress, value.data(),
                                                                      value.size(), kPid, true));
  }
  EXPECT_EQ(munmap(page, page_size), 0);
}
#endif

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST(GpuMemoryThreadingTest, BulkCopyReleasesCurrentStripeAfterLaterPageFault) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddress = 0x40000000;
  constexpr size_t kPageSize = KfdProcess::kPageSize;
  auto *pages = static_cast<uint8_t *>(
      mmap(nullptr, 2 * kPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(pages, MAP_FAILED);
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  KfdProcess process(kPid);
  process.map_pages(kAddress, pages, 2 * kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  ASSERT_EQ(mprotect(pages + kPageSize, kPageSize, PROT_READ), 0);
  std::array<uint8_t, 2 * kPageSize> value;
  value.fill(0xa5);
  EXPECT_NE(memory.write_block(kAddress, value, kPid), amdgpu::AccessOutcome::Complete);
  EXPECT_EQ(pages[0], 0xa5);
  EXPECT_EQ(pages[kPageSize - 1], 0xa5);
  bool unlocked = true;
  std::thread probe([&] {
    for (size_t offset = 0; offset <= kPageSize; offset += amdgpu::kMaxMemoryTransactionBytes) {
      auto *mutex = amdgpu::GpuMemoryTestAccess::backing_atomic_mutex_for(pages + offset);
      if (mutex->try_lock()) {
        mutex->unlock();
      } else {
        unlocked = false;
      }
    }
  });
  probe.join();
  EXPECT_TRUE(unlocked);
  EXPECT_EQ(munmap(pages, 2 * kPageSize), 0);
}
#endif

TEST(GpuMemoryTest, IdentityMappedEntryStillEnforcesItsExtent) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr size_t kAllocationSize = 32;

  KfdProcess process(kPid);
  alignas(KfdProcess::kPageSize) std::array<uint8_t, KfdProcess::kPageSize> backing{};
  const uint64_t gpu_va = reinterpret_cast<uint64_t>(backing.data());
  process.map_pages(gpu_va, backing.data(), kAllocationSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.resolve_host_ptr(gpu_va, kPid, kAllocationSize), backing.data());
  EXPECT_EQ(memory.resolve_host_ptr(gpu_va, kPid, kAllocationSize + 1), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(gpu_va + kAllocationSize, kPid), nullptr);
}

TEST(GpuMemoryTest, RoutedReadRechecksGrantPublicationBeforeAdmission) {
  using namespace amdgpu;
  constexpr uint32_t vmid = 7;
  constexpr uint64_t address = 0x40000000;
  uint8_t backing = 42;
  KfdProcess process(vmid);
  process.map_pages(address, &backing, 1);
  auto epoch = std::make_shared<std::atomic<uint64_t>>(1);
  bool retire = false;
  GpuMemory memory("memory");
  GpuVm vm;
  LegacyGpuVmAdapter adapter(vm, &memory);
  const auto binding = adapter.register_address_space(
      vmid, {.page_table = &process.page_table_,
             .page_table_mutex = &process.page_table_mutex_,
             .page_table_generation = process.page_table_generation(),
             .request_mutex = process.page_table_request_mutex(),
             .access_admission =
                 [](uint64_t, size_t, VmAccessKind) {
                   return VmAccessAdmission{.outcome = VmAccessOutcome::Faulted};
                 },
             .local_grant_epoch = epoch,
             .local_grant =
                 [&](uint64_t, size_t) {
                   if (epoch->load() == 2 && retire) {
                     epoch->store(3);
                     return VmLocalGrant{address, address + 1, 2};
                   }
                   return epoch->load() == 1 ? VmLocalGrant{address, address + 1, 1}
                                             : VmLocalGrant{};
                 },
             .data_route =
                 [&](uint64_t, size_t, VmAccessKind) {
                   // The deferred-route probe sees no grant in epoch 2. Race the
                   // subsequent synchronous route lookup with retirement.
                   retire = true;
                   return LegacyDataRoute{.first_extent_bytes = 1};
                 }});
  const auto access = vm.snapshot(binding);
  ASSERT_TRUE(access);
  std::array<std::byte, 1> dst{};
  ASSERT_EQ(access->read(address, dst), VmAccessOutcome::Complete);
  EXPECT_EQ(dst.front(), std::byte{42});
  epoch->store(2);
  dst.front() = std::byte{23};
  EXPECT_EQ(access->read(address, dst), VmAccessOutcome::Faulted);
  EXPECT_EQ(epoch->load(), 3u);
  EXPECT_EQ(dst.front(), std::byte{23});
}

class StridedReadMemory {
public:
  static constexpr uint32_t kPid = 7;
  static constexpr uint64_t kRead = 0x40000000, kAlias = 0x50000000;
  static constexpr size_t kPage = KfdProcess::kPageSize;
  alignas(kPage) std::array<uint8_t, 2 * kPage> bytes{};
  KfdProcess process{kPid};
  amdgpu::GpuMemory memory;
  amdgpu::GpuVm vm;
  std::shared_ptr<std::atomic<uint64_t>> epoch = std::make_shared<std::atomic<uint64_t>>(1);
  bool allow = true;
  amdgpu::LegacyGpuVmAdapter adapter{vm, &memory};
  amdgpu::AddressSpaceHandle handle;

  explicit StridedReadMemory(amdgpu::MemoryTransactionPolicy transactions = {})
      : memory("memory", transactions) {
    handle = adapter.register_address_space(
        kPid, {.page_table = &process.page_table_,
               .page_table_mutex = &process.page_table_mutex_,
               .page_table_generation = process.page_table_generation(),
               .request_mutex = process.page_table_request_mutex(),
               .mutation_epoch = process.page_table_mutation_epoch(),
               .page_table_cache_state = process.page_table_cache_state(),
               .local_grant_epoch = epoch,
               .local_grant = [this](uint64_t, size_t) {
                 return allow ? amdgpu::VmLocalGrant{kRead, kAlias + kPage, 1}
                              : amdgpu::VmLocalGrant{};
               }});
  }
};

TEST(GpuMemoryTest, MtypeSlotRefillReplacesPrivateHintsAndReadCoverage) {
  using namespace amdgpu;
  StridedReadMemory memory;
  constexpr uint64_t first = StridedReadMemory::kRead;
  constexpr size_t page = StridedReadMemory::kPage;
  // A full private page and a partial application mapping share a policy slot.
  constexpr uint64_t second = first + 488 * page;
  memory.process.map_pages(first, memory.bytes.data(), page, Mtype::UC,
                           KfdProcess::HostExtentOwner::DriverSealedRam);
  memory.process.map_pages(second, memory.bytes.data() + page, 8, Mtype::RW);
  auto access = memory.vm.snapshot(memory.handle);
  ASSERT_TRUE(access);
  VmMtypeCache cache;
  EXPECT_EQ(access->query_mtype(first, cache), Mtype::UC);
  EXPECT_TRUE(access->cached_private_uc_hint(first, cache));
  EXPECT_EQ(access->query_mtype(second, cache), Mtype::RW);
  EXPECT_FALSE(access->cached_private_uc_hint(second, cache));
  EXPECT_FALSE(access->cached_private_ram_mtype(second, cache));
  auto grant = access->local_grant_view(second, page);
  ASSERT_TRUE(grant);
  EXPECT_FALSE(access->has_cached_read_coverage(second, 128, cache, grant));

  EXPECT_EQ(access->query_mtype(first, cache), Mtype::UC);
  memory.process.set_page_mtype(first, page, Mtype::CC);
  EXPECT_FALSE(access->cached_private_ram_mtype(first, cache));
  EXPECT_EQ(access->query_mtype(first, cache), Mtype::CC);
  EXPECT_FALSE(access->cached_private_uc_hint(first, cache));
  EXPECT_EQ(access->cached_private_ram_mtype(first, cache), Mtype::CC);
}

TEST(GpuMemoryTest, CachedReadProbeRequiresLiveGrantAndCompletePage) {
  using namespace amdgpu;
  StridedReadMemory memory;
  constexpr uint64_t address = StridedReadMemory::kRead;
  constexpr size_t page = StridedReadMemory::kPage;
  memory.process.map_pages(address, memory.bytes.data(), page);
  auto access = memory.vm.snapshot(memory.handle);
  ASSERT_TRUE(access);
  auto grant = access->local_grant_view(address, page);
  ASSERT_TRUE(grant);
  VmMtypeCache cache;
  const auto covered = [&] { return access->has_cached_read_coverage(address, 128, cache, grant); };
  EXPECT_FALSE(covered());
  ASSERT_TRUE(access->query_mtype(address, cache));
#if defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
  EXPECT_FALSE(covered());
#else
  ASSERT_TRUE(covered());
  EXPECT_TRUE(access->has_cached_read_coverage(address + page - 128, 128, cache, grant));
#endif
  EXPECT_FALSE(access->has_cached_read_coverage(address + page - 127, 128, cache, grant));
  EXPECT_FALSE(access->has_cached_read_coverage(address, 0, cache, grant));
  EXPECT_FALSE(access->has_cached_read_coverage(address, SIZE_MAX, cache, grant));

  // The grant, MTYPE epoch and copied PTE generation can retire independently.
  memory.epoch->fetch_add(1);
  EXPECT_FALSE(covered());
  grant = access->local_grant_view(address, page);
  {
    std::unique_lock request(*memory.process.page_table_request_mutex());
    memory.process.page_table_cache_state()->invalidate_and_wait();
  }
  EXPECT_FALSE(covered());
  memory.process.unmap_pages(address, page);
  memory.process.map_pages(address, memory.bytes.data(), 8);
  ASSERT_TRUE(access->query_mtype(address, cache));
  EXPECT_FALSE(covered());
  EXPECT_EQ(access->query_access(address, 8, VmAccessKind::Read), VmAccessOutcome::Complete);
  EXPECT_EQ(access->query_access(address, 128, VmAccessKind::Read), VmAccessOutcome::Faulted);

  memory.process.map_pages(address, memory.bytes.data(), page);
  ASSERT_TRUE(access->query_mtype(address, cache));
  ASSERT_TRUE(memory.vm.invalidate(memory.handle));
  EXPECT_FALSE(covered());
  const auto next = memory.vm.snapshot(memory.handle);
  ASSERT_TRUE(next);
  EXPECT_FALSE(
      next->has_cached_read_coverage(address, 128, cache, next->local_grant_view(address, page)));
  ASSERT_TRUE(next->query_mtype(address, cache));
  EXPECT_FALSE(next->has_cached_read_coverage(address, 128, cache, grant));
}

TEST(GpuMemoryTest, LocalIngressRefillCoversWideWriteAndRechecksHole) {
  using namespace amdgpu;
  constexpr uint64_t address = StridedReadMemory::kRead;
  constexpr size_t page = StridedReadMemory::kPage;
  std::vector<uint8_t> bytes(32 * page);
  StridedReadMemory memory;
  memory.process.map_pages(address, bytes.data(), bytes.size(), Mtype::RW,
                           KfdProcess::HostExtentOwner::Driver);
  const auto access = memory.vm.snapshot(memory.handle);
  ASSERT_TRUE(access);
  const auto covered = [&](size_t size) {
    const MemoryIngressSpan span{address, size, VmAccessKind::Write};
    return access->local_ingress_mapped({&span, 1}, address, address + size);
  };
#if defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
  EXPECT_FALSE(covered(4));
#else
  EXPECT_TRUE(covered(4));
  EXPECT_TRUE(covered(bytes.size()));
  memory.process.unmap_pages(address + 24 * page, page);
  EXPECT_FALSE(covered(bytes.size()));
  EXPECT_TRUE(covered(24 * page));

  const std::array sparse{MemoryIngressSpan{address, 4, VmAccessKind::Write},
                          MemoryIngressSpan{address + bytes.size() - 4, 4, VmAccessKind::Write}};
  EXPECT_TRUE(access->local_ingress_mapped(sparse, address, address + bytes.size()));
#endif
}

TEST(GpuMemoryTest, IngressCoveredReadsRecheckRemappedAndDiscontiguousPages) {
  using namespace amdgpu;
  StridedReadMemory memory;
  constexpr size_t page = StridedReadMemory::kPage;
  constexpr uint64_t begin = StridedReadMemory::kRead;
  memory.bytes.front() = 1;
  memory.bytes[page - 1] = 2;
  memory.bytes[page] = 3;
  memory.process.map_pages(begin, memory.bytes.data(), 2 * page);
  const auto access = memory.vm.snapshot(memory.handle);
  ASSERT_TRUE(access);
  const auto probe = [&] {
    const MemoryIngressSpan span{begin, 2 * page, VmAccessKind::Read};
#if defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
    EXPECT_FALSE(access->local_ingress_mapped({&span, 1}, begin, begin + 2 * page));
#else
    EXPECT_TRUE(access->local_ingress_mapped({&span, 1}, begin, begin + 2 * page));
#endif
  };

  std::array<std::byte, 2> dst{};
  probe();
  ASSERT_EQ(access->read(begin + page - 1, dst), VmAccessOutcome::Complete);
  EXPECT_EQ(dst, (std::array{std::byte{2}, std::byte{3}}));

  // The same VMID and GPU pages in a second address space cannot borrow
  // the first one's still-current translation.
  StridedReadMemory other;
  other.process.map_pages(begin, other.bytes.data(), 2 * page);
  const auto other_access = other.vm.snapshot(other.handle);
  ASSERT_TRUE(other_access);
  ASSERT_EQ(other_access->read(begin + page - 1, dst), VmAccessOutcome::Complete);
  EXPECT_EQ(dst, (std::array<std::byte, 2>{}));

  memory.process.map_pages(begin + page, memory.bytes.data(), page);
  // A previously admitted contiguous run has retired.
  ASSERT_EQ(access->read(begin + page - 1, dst), VmAccessOutcome::Complete);
  EXPECT_EQ(dst, (std::array{std::byte{2}, std::byte{1}}));
  // Both GPU pages still have full coverage, but now alias the same host page.
  probe();
  ASSERT_EQ(access->read(begin + page - 1, dst), VmAccessOutcome::Complete);
  EXPECT_EQ(dst, (std::array{std::byte{2}, std::byte{1}}));
}

TEST(GpuMemoryTest, StridedReadStopsAtFirstMissingRowAndRevalidatesOnRetry) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  Mem fixture;
  constexpr size_t width = 128, stride = 2 * Mem::kPage;
  constexpr VmStridedRead read{Mem::kRead, stride, width, width};
  for (unsigned row = 0; row < 2; ++row) {
    std::fill_n(fixture.bytes.data() + row * width, width, row + 1);
    fixture.process.map_pages(Mem::kRead + row * stride, fixture.bytes.data() + row * width, width);
  }
  std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
  ASSERT_TRUE(access);
  std::array<std::byte, 3 * width> dst;
  dst.fill(std::byte{0x5a});
#if defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
  // Sanitized accesses use the ordinary page walk to clip allocator extents.
  EXPECT_EQ(access->try_read_strided(read, dst), 0u);
  EXPECT_TRUE(access->try_read_contiguous(Mem::kRead, std::span(dst).first(width)));
  EXPECT_FALSE(access->try_read_contiguous(Mem::kRead + 2 * stride, std::span(dst).last(width)));
#else
  ASSERT_EQ(access->try_read_strided(read, dst), 2 * width);
  for (size_t i = 0; i < dst.size(); ++i) {
    ASSERT_EQ(dst[i], (i < width ? std::byte{1} : i < 2 * width ? std::byte{2} : std::byte{0x5a}));
  }
  fixture.process.unmap_pages(Mem::kRead, width);
  fixture.process.map_pages(Mem::kRead, fixture.bytes.data() + width, width);
  fixture.process.map_pages(Mem::kRead + 2 * stride, fixture.bytes.data(), width);
  ASSERT_EQ(access->try_read_strided(read, dst), dst.size());
  EXPECT_EQ(dst.front(), std::byte{2});
  EXPECT_EQ(dst.back(), std::byte{1});
#endif
  const auto saved = dst;
  EXPECT_EQ(access->try_read_strided({Mem::kRead + Mem::kPage - 4, stride, width, width}, dst), 0u);
  EXPECT_EQ(access->try_read_strided({Mem::kRead, width, width, width}, dst), 0u);
  EXPECT_EQ(access->try_read_strided({UINT64_MAX - width, stride, width, width}, dst), 0u);
  fixture.allow = false;
  fixture.epoch->fetch_add(1);
  EXPECT_EQ(access->try_read_strided(read, dst), 0u);
  ASSERT_TRUE(fixture.adapter.unregister_address_space(fixture.handle));
  EXPECT_EQ(access->try_read_strided(read, dst), 0u);
  EXPECT_EQ(dst, saved);
}

#if !defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
TEST(GpuMemoryTest, ReplacingRegisteredPagesRetiresIngressReadCoverage) {
  using namespace amdgpu;
  constexpr uint64_t address = 0x40000000;
  constexpr uint32_t vmid = 7;
  std::array<uint8_t, kLegacyPageSize> first{1}, second{2};
  LegacyPageTable old_pages, new_pages;
  old_pages.emplace(address / kLegacyPageSize, LegacyPageTableEntry(first.data(), Mtype::RW));
  new_pages.emplace(address / kLegacyPageSize, LegacyPageTableEntry(second.data(), Mtype::RW));
  util::DistributedSharedMutex table_mutex;
  const auto request = std::make_shared<util::DistributedSharedMutex>();
  const auto policies = std::make_shared<LegacyPageTableCacheState>();
  GpuMemory memory("memory");
  LegacyAddressSpace space(memory);
  ASSERT_TRUE(space.register_process(vmid, &old_pages, &table_mutex, nullptr, request, policies)
                  .succeeded());
  const MemoryIngressSpan span{address, 1, VmAccessKind::Read};
  ASSERT_TRUE(
      space.local_ingress_mapped({&span, 1}, address, address + 1, vmid, request, policies));

  // Keep the VMID, address space, request mutex and policy owner unchanged.
  // Only the registration's generation distinguishes the two translations.
  ASSERT_TRUE(space.register_process(vmid, &new_pages, &table_mutex, nullptr, request, policies)
                  .succeeded());
  std::array<uint8_t, 1> dst{};
  ASSERT_EQ(space.read_step(address, dst, vmid).outcome, CopyOutcome::Complete);
  EXPECT_EQ(dst[0], second[0]);
}

TEST(GpuMemoryTest, LocalUcWordsRequireCurrentPolicyAndStopAtGrantRetirement) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  Mem fixture;
  const std::array<uint32_t, 4> expected{11, 22, 33, 44};
  std::memcpy(fixture.bytes.data(), expected.data(), sizeof(expected));
  fixture.process.map_pages(Mem::kRead, fixture.bytes.data(), Mem::kPage, Mtype::UC);
  const auto access = fixture.vm.snapshot(fixture.handle);
  ASSERT_TRUE(access);
  const auto grant = access->local_grant_view(Mem::kRead, sizeof(expected));
  ASSERT_TRUE(grant);
  std::array<uint32_t, 4> dst{};
  uint32_t attempted = 0;
  const auto count = [&](uint64_t ea) {
    EXPECT_EQ(ea, Mem::kRead + sizeof(uint32_t) * attempted);
    ++attempted;
  };
  ASSERT_EQ(access->try_read_local_uc_words(grant, Mem::kRead, dst, Mtype::RW, count),
            VmAccessOutcome::Complete);
  EXPECT_EQ(dst, expected);
  EXPECT_EQ(attempted, dst.size());

  // A grant can survive a PTE change. The old PTE's UC policy cannot.
  fixture.process.map_pages(Mem::kRead, fixture.bytes.data(), Mem::kPage, Mtype::RW);
  attempted = 0;
  dst.fill(0);
  ASSERT_EQ(access->try_read_local_uc_words(grant, Mem::kRead, dst, Mtype::RW, count),
            VmAccessOutcome::Complete);
  EXPECT_EQ(attempted, 0u);

  // Instruction UC still applies. Retire the grant after the second word
  // has been admitted so subsequent words must take the ordinary path.
  const auto retire = [&](uint64_t ea) {
    count(ea);
    if (attempted == 2) {
      fixture.epoch->fetch_add(1);
    }
  };
  ASSERT_EQ(access->try_read_local_uc_words(grant, Mem::kRead, dst, Mtype::UC, retire),
            VmAccessOutcome::Complete);
  EXPECT_EQ(attempted, 2u);
  EXPECT_EQ(dst, (std::array<uint32_t, 4>{11, 22, 0, 0}));
}

TEST(GpuMemoryTest, WideStridedReadsPreservePageSplitsAndDestinationGaps) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  Mem memory;
  // Reverse the host pages and change ownership at the GPU page boundary.
  auto *host = memory.bytes.data();
  for (size_t i = 0; i < memory.bytes.size(); ++i) {
    host[i] = static_cast<uint8_t>(i + i / 251);
  }
  memory.process.map_pages(Mem::kRead, host + Mem::kPage, Mem::kPage, Mtype::UC,
                           KfdProcess::HostExtentOwner::DriverSealedRam);
  memory.process.map_pages(Mem::kRead + Mem::kPage, host, 256);
  const auto access = memory.vm.snapshot(memory.handle);
  ASSERT_TRUE(access);
  constexpr VmStridedRead read{Mem::kRead + Mem::kPage - 128, 1536, 640, 1024};
  std::array<std::byte, 3 * read.dst_pitch> dst;
  dst.fill(std::byte{0x5a});
  auto expected = dst;
  for (const auto malformed :
       {VmStridedRead{read.address + 1, 1536, 640, 1024},
        VmStridedRead{read.address, 1537, 640, 1024}, VmStridedRead{read.address, 1536, 640, 0},
        VmStridedRead{read.address, 1536, 640, 512},
        VmStridedRead{read.address, UINT64_MAX - 127, 640, 1024}}) {
    EXPECT_EQ(access->try_read_strided(malformed, dst), 0u);
    EXPECT_EQ(dst, expected);
  }
  // The first span ends at the GPU page. The next span starts a fresh
  // 256-byte read there, and the third is outside the partial mapping.
  std::memcpy(expected.data(), host + 2 * Mem::kPage - 128, 128);
  std::memcpy(expected.data() + 128, host, 256);
  EXPECT_EQ(access->try_read_strided(read, dst), 384u);
  EXPECT_EQ(dst, expected);
  memory.process.map_pages(Mem::kRead + Mem::kPage, host, Mem::kPage);
  std::memcpy(expected.data() + 128, host, read.row_bytes - 128);
  for (size_t row = 1; row < 3; ++row) {
    std::memcpy(expected.data() + row * read.dst_pitch, host + row * read.stride - 128,
                read.row_bytes);
  }
  EXPECT_EQ(access->try_read_strided(read, dst), dst.size());
  EXPECT_EQ(dst, expected);
}

TEST(GpuMemoryThreadingTest, StridedReadsObserveWholeL2TransactionsThroughMappedAlias) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t width = 256, stride = 512;
  constexpr unsigned rounds = 2000;
  for (const auto policy : {MemoryTransactionPolicy{}, MemoryTransactionPolicy::unqualified_64()}) {
    for (const auto owner :
         {KfdProcess::HostExtentOwner::Application, KfdProcess::HostExtentOwner::DriverSealedRam}) {
      Mem fixture(policy);
      // Shift host storage so a single GPU transaction needs two backing stripes.
      auto *host = fixture.bytes.data() + 64;
      fixture.process.map_pages(Mem::kRead, host, 1024, Mtype::UC, owner);
      fixture.process.map_pages(Mem::kAlias, host, 1024, Mtype::UC, owner);
      std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
      ASSERT_TRUE(access);
      L2Cache writer("writer");
      writer.set_backing_memory(&fixture.memory);
      writer.set_gpu_vm(&fixture.vm);
      constexpr unsigned num_readers = 4;
      std::barrier start(num_readers + 1);
      std::atomic<bool> failed{false};
      std::thread producer([&] {
        std::array<uint32_t, kMaxMemoryTransactionBytes / sizeof(uint32_t)> words;
        start.arrive_and_wait();
        for (unsigned epoch = 1; epoch <= rounds; ++epoch) {
          words.fill(epoch);
          for (size_t row = 0; row < 2; ++row) {
            for (size_t col = 0; col <= width; col += policy.bytes()) {
              if (writer.write(Mem::kAlias + row * stride + col,
                               reinterpret_cast<const uint8_t *>(words.data()), policy.bytes(),
                               Mtype::UC, Mem::kPid) != VmAccessOutcome::Complete) {
                failed.store(true, std::memory_order_relaxed);
              }
            }
          }
        }
      });
      const auto read = [&] {
        start.arrive_and_wait();
        std::array<uint32_t, 2 * width / sizeof(uint32_t)> dst{};
        for (unsigned i = 0; i < rounds; ++i) {
          const uint64_t address = Mem::kRead + (i % 2) * sizeof(uint32_t);
          if (access->try_read_strided({address, stride, width, width},
                                       std::as_writable_bytes(std::span(dst))) != 2 * width) {
            failed.store(true, std::memory_order_relaxed);
          }
          for (size_t row = 0; row < 2; ++row) {
            for (size_t col = 0; col < width;) {
              const size_t chunk = policy.chunk_size(address + row * stride + col, width - col);
              const auto words = std::span(dst).subspan((row * width + col) / sizeof(uint32_t),
                                                        chunk / sizeof(uint32_t));
              if (!std::ranges::all_of(words,
                                       [&](uint32_t value) { return value == words.front(); })) {
                failed.store(true, std::memory_order_relaxed);
              }
              col += chunk;
            }
          }
        }
      };
      // Repeated reads contend on both stripes while the alias writes
      // require exclusive access to each whole transaction.
      std::array<std::thread, num_readers> readers;
      for (auto &reader : readers) {
        reader = std::thread(read);
      }
      for (auto &reader : readers) {
        reader.join();
      }
      producer.join();
      ASSERT_FALSE(failed.load()) << "transaction bytes " << policy.bytes();
      std::array<uint32_t, 2 * width / sizeof(uint32_t)> dst{};
      ASSERT_EQ(access->try_read_strided({Mem::kRead, stride, width, width},
                                         std::as_writable_bytes(std::span(dst))),
                2 * width);
      EXPECT_TRUE(std::ranges::all_of(dst, [](uint32_t value) { return value == rounds; }));
    }
  }
}

TEST(GpuMemoryThreadingTest, StridedReadStaysOnOneMappingDuringConcurrentRemap) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t width = 128, stride = 256, rows = 8;
  constexpr unsigned rounds = 128;
  Mem fixture;
  auto *first_page = fixture.bytes.data();
  auto *second_page = first_page + Mem::kPage;
  std::fill_n(first_page, Mem::kPage, uint8_t{0x11});
  std::fill_n(second_page, Mem::kPage, uint8_t{0x22});
  ASSERT_EQ(fixture.process.map_pages(Mem::kRead, first_page, Mem::kPage),
            KfdProcess::PageTableMutationResult::Applied);
  const std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
  ASSERT_TRUE(access);
  std::array<std::byte, rows * width> dst{};
  std::barrier phase(2);
  std::thread remap([&] {
    for (unsigned i = 0; i < rounds; ++i) {
      phase.arrive_and_wait();
      EXPECT_EQ(fixture.process.map_pages(Mem::kRead, i % 2 ? first_page : second_page, Mem::kPage),
                KfdProcess::PageTableMutationResult::Applied);
      phase.arrive_and_wait();
    }
  });
  for (unsigned i = 0; i < rounds; ++i) {
    phase.arrive_and_wait();
    EXPECT_EQ(access->try_read_strided({Mem::kRead, stride, width, width}, dst), dst.size());
    phase.arrive_and_wait();
    EXPECT_TRUE(dst.front() == std::byte{0x11} || dst.front() == std::byte{0x22});
    EXPECT_TRUE(std::ranges::all_of(dst, [&](std::byte b) { return b == dst.front(); }));
    // The next remap waits at the first barrier until this read completes.
    EXPECT_EQ(access->try_read_strided({Mem::kRead, stride, width, width}, dst), dst.size());
    const std::byte expected = i % 2 ? std::byte{0x11} : std::byte{0x22};
    EXPECT_TRUE(std::ranges::all_of(dst, [&](std::byte b) { return b == expected; }));
  }
  remap.join();
}

TEST(GpuMemoryThreadingTest, StridedReadWaitsForBothHostStripesOfOneTransaction) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  Mem fixture;
  constexpr size_t width = kMaxMemoryTransactionBytes, stride = 2 * width;
  auto *host = fixture.bytes.data() + width / 2;
  fixture.process.map_pages(Mem::kRead, host, stride + width);
  std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
  ASSERT_TRUE(access);
  const std::array stripes{GpuMemoryTestAccess::backing_atomic_mutex_for(host),
                           GpuMemoryTestAccess::backing_atomic_mutex_for(host + width - 1)};
  ASSERT_NE(stripes[0], stripes[1]);
  for (const size_t half : {0u, 1u}) {
    std::array<std::byte, 2 * width> dst{};
    std::promise<void> started;
    auto ready = started.get_future();
    std::unique_lock lock(*stripes[half]);
    auto read = std::async(std::launch::async, [&] {
      started.set_value();
      return access->try_read_strided({Mem::kRead, stride, width, width}, dst);
    });
    ready.wait();
    const auto status = read.wait_for(std::chrono::milliseconds(10));
    std::fill_n(host + half * width / 2, width / 2, 0x5a);
    lock.unlock();
    ASSERT_EQ(read.get(), dst.size());
    EXPECT_EQ(status, std::future_status::timeout);
    EXPECT_EQ(dst[half * width / 2], std::byte{0x5a});
  }
}

TEST(GpuMemoryThreadingTest, StridedReadWaitsForInteriorStripeOfWideRow) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t granule = kMaxMemoryTransactionBytes;
  constexpr size_t width = 3 * granule, stride = 4 * granule;
  for (const auto owner :
       {KfdProcess::HostExtentOwner::Application, KfdProcess::HostExtentOwner::DriverSealedRam}) {
    Mem fixture;
    auto *host = fixture.bytes.data();
    auto *middle = host + granule;
    fixture.process.map_pages(Mem::kRead, host, stride + width, Mtype::RW, owner);
    const auto access = fixture.vm.snapshot(fixture.handle);
    ASSERT_TRUE(access);
    std::array<std::byte, 2 * width> dst{};
    const auto copy = [&] {
      return access->try_read_strided({Mem::kRead, stride, width, width}, dst);
    };
    // Warm the reader gates before an exclusive update to the middle of
    // the first row. Its first and last backing stripes remain open.
    ASSERT_EQ(copy(), dst.size());
    std::promise<void> started;
    auto ready = started.get_future();
    std::unique_lock lock(*GpuMemoryTestAccess::backing_atomic_mutex_for(middle));
    auto read = std::async(std::launch::async, [&] {
      started.set_value();
      return copy();
    });
    ready.wait();
    const auto status = read.wait_for(std::chrono::milliseconds(10));
    std::fill_n(middle, granule, 0x5a);
    lock.unlock();
    ASSERT_EQ(read.get(), dst.size());
    EXPECT_EQ(status, std::future_status::timeout);
    EXPECT_TRUE(std::ranges::all_of(std::span(dst).subspan(granule, granule),
                                    [](std::byte x) { return x == std::byte{0x5a}; }));
  }
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
TEST(GpuMemoryTest, StridedReadPublishesOnlyRowsBeforeAHostFault) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t width = 256, stride = Mem::kPage / 2, rows = 8;
  // Two rows per page. The third host page loses its protection after mapping.
  auto *host = static_cast<uint8_t *>(
      mmap(nullptr, rows * stride, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(host, MAP_FAILED);
  const auto unmap = [](uint8_t *ptr) { munmap(ptr, rows * stride); };
  const std::unique_ptr<uint8_t, decltype(unmap)> mapping(host, unmap);
  for (size_t i = 0; i < rows * stride; ++i) {
    host[i] = static_cast<uint8_t>(i * 37 + i / stride);
  }
  for (const auto policy : {MemoryTransactionPolicy{}, MemoryTransactionPolicy::unqualified_64()}) {
    Mem fixture(policy);
    fixture.process.map_pages(Mem::kRead, host, rows * stride);
    std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
    ASSERT_TRUE(access);
    std::array<std::byte, rows * width> expected, dst;
    for (size_t row = 0; row < rows; ++row) {
      std::memcpy(expected.data() + row * width, host + row * stride, width);
    }

    const MemoryIngressSpan span{Mem::kRead, rows * stride, VmAccessKind::Read};
    ASSERT_TRUE(access->local_ingress_mapped({&span, 1}, Mem::kRead, Mem::kRead + rows * stride));
    ASSERT_EQ(mprotect(host + 2 * Mem::kPage, Mem::kPage, PROT_NONE), 0);
    dst.fill(std::byte{0x5a});
    // The fifth row is the first on the protected page.
    ASSERT_EQ(access->try_read_strided({Mem::kRead, stride, width, width}, dst), 4 * width);
    for (size_t i = 0; i < dst.size(); ++i) {
      ASSERT_EQ(dst[i], i < 4 * width ? expected[i] : std::byte{0x5a}) << i;
    }
    // The same page boundary can fall in the middle of a wide row.
    // Keep its completed span and publish none of the faulting span.
    constexpr size_t start = 2 * Mem::kPage - 128, bytes = 1024;
    std::array<std::byte, bytes> wide;
    wide.fill(std::byte{0x5a});
    auto prefix = wide;
    std::memcpy(prefix.data(), host + start, 128);
    EXPECT_EQ(access->try_read_strided({Mem::kRead + start, 0, bytes, bytes}, wide), 128u);
    EXPECT_EQ(wide, prefix);
    // A fault must also release reader admission for the failed row.
    {
      std::unique_lock writer(*GpuMemoryTestAccess::backing_atomic_mutex_for(host + 4 * stride),
                              std::try_to_lock);
      EXPECT_TRUE(writer.owns_lock());
    }
    // The refused row reports its fault through the ordinary read.
    EXPECT_NE(access->read(Mem::kRead + 4 * stride, std::span(dst).subspan(4 * width, width)),
              VmAccessOutcome::Complete);
    EXPECT_TRUE(std::ranges::all_of(std::span(dst).subspan(4 * width, width),
                                    [](std::byte value) { return value == std::byte{0x5a}; }));
    // Rows after the protected page are still readable as their own run.
    ASSERT_EQ(access->try_read_strided({Mem::kRead + 6 * stride, stride, width, width},
                                       std::span(dst).subspan(6 * width)),
              2 * width);
    EXPECT_TRUE(std::ranges::equal(std::span(dst).subspan(6 * width),
                                   std::span(expected).subspan(6 * width)));

    ASSERT_EQ(mprotect(host + 2 * Mem::kPage, Mem::kPage, PROT_READ | PROT_WRITE), 0);
    dst.fill(std::byte{0x5a});
    ASSERT_EQ(access->try_read_strided({Mem::kRead, stride, width, width}, dst), dst.size());
    EXPECT_EQ(dst, expected);
  }
}

#endif

TEST(GpuMemoryTest, StridedReadRunsMixOwnersPagesAndExtents) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t width = 96, stride = Mem::kPage / 4, pages = 16, rows = 4 * pages;
  static_assert(rows == GpuVmAccess::kMaxReadRows);
  alignas(Mem::kPage) std::array<uint8_t, (pages + 1) * Mem::kPage> host;
  // Host storage sits 40 bytes into its pages: transactions cross host
  // stripes, and no row crosses a host page.
  uint8_t *base = host.data() + 40;
  for (size_t i = 0; i < pages * Mem::kPage; ++i) {
    base[i] = static_cast<uint8_t>(i * 131 + i / 251);
  }
  for (const auto policy : {MemoryTransactionPolicy{}, MemoryTransactionPolicy::unqualified_64()}) {
    Mem fixture(policy);
    // Alternate guarded and driver-sealed pages, in reverse host order.
    for (size_t page = 0; page < pages; ++page) {
      fixture.process.map_pages(Mem::kRead + page * Mem::kPage,
                                base + (pages - 1 - page) * Mem::kPage, Mem::kPage, Mtype::RW,
                                page % 3 == 1 ? KfdProcess::HostExtentOwner::DriverSealedRam
                                              : KfdProcess::HostExtentOwner::Application);
    }
    std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
    ASSERT_TRUE(access);
    for (const uint64_t offset : {0u, 8u, 100u}) {
      std::vector<std::byte> expected(rows * width), dst(rows * width, std::byte{0x5a});
      for (size_t row = 0; row < rows; ++row) {
        ASSERT_EQ(access->read(Mem::kRead + offset + row * stride,
                               std::span(expected).subspan(row * width, width)),
                  VmAccessOutcome::Complete);
      }
      ASSERT_EQ(access->try_read_strided({Mem::kRead + offset, stride, width, width}, dst),
                dst.size());
      EXPECT_EQ(dst, expected) << "offset " << offset << " transaction " << policy.bytes();
    }

    // A page with two host extents ends the run at its first row.
    constexpr size_t split = 9;
    fixture.process.unmap_pages(Mem::kRead + split * Mem::kPage, Mem::kPage);
    fixture.process.map_pages(Mem::kRead + split * Mem::kPage, base, Mem::kPage / 2);
    fixture.process.map_pages(Mem::kRead + split * Mem::kPage + Mem::kPage / 2,
                              base + 3 * Mem::kPage, Mem::kPage / 2);
    std::vector<std::byte> dst(rows * width, std::byte{0x5a});
    ASSERT_EQ(access->try_read_strided({Mem::kRead, stride, width, width}, dst), 4 * split * width);
    for (size_t row = 0; row < rows; ++row) {
      std::array<std::byte, width> want;
      want.fill(std::byte{0x5a});
      if (row < 4 * split) {
        ASSERT_EQ(access->read(Mem::kRead + row * stride, std::span(want)),
                  VmAccessOutcome::Complete);
      }
      ASSERT_TRUE(std::ranges::equal(std::span(dst).subspan(row * width, width), want)) << row;
    }
  }
}

template <size_t Width> void check_strided_read_retirement(size_t offset = 0) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t width = Width, stride = 4 * kMaxMemoryTransactionBytes, rows = 6;
  for (const auto owner :
       {KfdProcess::HostExtentOwner::Application, KfdProcess::HostExtentOwner::DriverSealedRam}) {
    Mem fixture;
    std::fill(fixture.bytes.begin(), fixture.bytes.end(), 0x33);
    fixture.process.map_pages(Mem::kRead, fixture.bytes.data(), fixture.bytes.size(), Mtype::RW,
                              owner);
    std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
    ASSERT_TRUE(access);
    std::array<std::byte, rows * width> dst;
    dst.fill(std::byte{0x5a});
    const auto copy = [&] {
      return access->try_read_strided({Mem::kRead + offset, stride, width, width}, dst);
    };
    ASSERT_EQ(copy(), dst.size());
    dst.fill(std::byte{0x5a});

    // The read admits the first span and then waits for its backing stripe.
    // Retiring the grant meanwhile must decline every later span, although the
    // whole run resolved while the grant was live.
    std::promise<void> started;
    auto ready = started.get_future();
    std::unique_lock lock(
        *GpuMemoryTestAccess::backing_atomic_mutex_for(fixture.bytes.data() + offset));
    auto read = std::async(std::launch::async, [&] {
      started.set_value();
      return copy();
    });
    ready.wait();
    const auto status = read.wait_for(std::chrono::milliseconds(20));
    // No grant is published at this epoch, and views of older epochs lapse.
    fixture.epoch->store(UINT64_MAX);
    lock.unlock();
    const size_t copied = read.get();
    EXPECT_EQ(status, std::future_status::timeout);
    // A reader that had not yet admitted the first span copies nothing.
    const size_t first_span =
        std::min({width, GpuVmAccess::kMaxContiguousBytes, Mem::kPage - offset});
    ASSERT_TRUE(copied == 0 || copied == first_span);
    for (size_t i = 0; i < dst.size(); ++i) {
      ASSERT_EQ(dst[i], i < copied ? std::byte{0x33} : std::byte{0x5a}) << i;
    }
  }
}

TEST(GpuMemoryThreadingTest, StridedReadStopsAtTheRowAfterItsGrantRetires) {
  check_strided_read_retirement<amdgpu::kMaxMemoryTransactionBytes>();
}

TEST(GpuMemoryThreadingTest, WideStridedReadKeepsOnlyTheAdmittedSpanAfterGrantRetirement) {
  check_strided_read_retirement<amdgpu::GpuVmAccess::kMaxContiguousBytes +
                                amdgpu::kMaxMemoryTransactionBytes>();
}

TEST(GpuMemoryThreadingTest, WideStridedReadRechecksGrantAcrossPageBoundary) {
  // The first admitted span ends early at the GPU page boundary. A retired
  // grant cannot authorize any byte of the next page.
  constexpr size_t prefix = amdgpu::kMaxMemoryTransactionBytes;
  check_strided_read_retirement<amdgpu::GpuVmAccess::kMaxContiguousBytes + prefix>(
      StridedReadMemory::kPage - prefix);
}

TEST(GpuMemoryTest, StridedReadsMatchOrdinaryReadsAcrossL2Writeback) {
  using namespace amdgpu;
  using Mem = StridedReadMemory;
  constexpr size_t width = 128, stride = 512;
  Mem fixture;
  fixture.process.map_pages(Mem::kRead, fixture.bytes.data(), Mem::kPage, Mtype::RW);
  std::optional<GpuVmAccess> access = fixture.vm.snapshot(fixture.handle);
  ASSERT_TRUE(access);
  L2Cache cache("l2");
  cache.set_backing_memory(&fixture.memory);
  cache.set_gpu_vm(&fixture.vm);
  std::array<uint8_t, width> line;
  line.fill(0xa5);
  static_assert(width == L2Cache::LINE_SIZE);
  ASSERT_EQ(cache.write(Mem::kRead, line.data(), width, Mtype::CC, Mem::kPid),
            VmAccessOutcome::Complete);
  ASSERT_EQ(cache.writeback_line(Mem::kRead + stride, line.data(), Mtype::RW, Mem::kPid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(fixture.bytes[stride], 0);
  for (const bool flush : {false, true}) {
    if (flush) {
      ASSERT_EQ(cache.flush_all(Mem::kPid), VmAccessOutcome::Complete);
    }
    std::array<std::byte, 2 * width> expected{}, actual{};
    for (size_t row = 0; row < 2; ++row) {
      ASSERT_EQ(
          access->read(Mem::kRead + row * stride, std::span(expected).subspan(row * width, width)),
          VmAccessOutcome::Complete);
    }
    ASSERT_EQ(access->try_read_strided({Mem::kRead, stride, width, width}, actual), actual.size());
    EXPECT_EQ(expected, actual);
    EXPECT_EQ(actual.front(), std::byte{0xa5});
    if (flush) {
      EXPECT_EQ(actual.back(), std::byte{0xa5});
    }
  }
}
#endif

#if defined(RJ_AMDGPU_VM_TEST_WITH_ASAN)
TEST(GpuMemoryTest, SanitizedLocalGrantReadsLiveBytesBesideAPoisonedGap) {
  using namespace amdgpu;
  constexpr uint32_t kVmid = 7;
  constexpr uint64_t kGpuVa = 0x40000000;
  auto host = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  host[0] = 0x5a;
  KfdProcess process(kVmid);
  process.map_pages(kGpuVa, host.get(), KfdProcess::kPageSize);
  GpuMemory memory("memory");
  GpuVm vm;
  LegacyGpuVmAdapter adapter(vm, &memory);
  const auto handle = adapter.register_address_space(
      kVmid, {.page_table = &process.page_table_,
              .page_table_mutex = &process.page_table_mutex_,
              .page_table_generation = process.page_table_generation(),
              .request_mutex = process.page_table_request_mutex(),
              .mutation_epoch = process.page_table_mutation_epoch(),
              .page_table_cache_state = process.page_table_cache_state(),
              .local_grant_epoch = std::make_shared<std::atomic<uint64_t>>(1),
              .local_grant = [](uint64_t, size_t) {
                return VmLocalGrant{kGpuVa, kGpuVa + KfdProcess::kPageSize, 1};
              }});
  ASSERT_TRUE(handle);
  L2Cache l2("l2");
  l2.set_backing_memory(&memory);
  l2.set_gpu_vm(&vm);
  L1VectorCache l1(&l2);
  l1.set_gpu_vm(&vm);
  ASSERT_TRUE(l2.can_fetch_range(kGpuVa, L2Cache::LINE_SIZE, kVmid));
  __asan_poison_memory_region(host.get() + 16, 16);
  EXPECT_FALSE(l2.can_fetch_range(kGpuVa, L2Cache::LINE_SIZE, kVmid));
  uint8_t value = 0;
  EXPECT_EQ(l1.load(&kGpuVa, 1, 1, 1, &value, Mtype::RW, false, false, 1, kVmid),
            VmAccessOutcome::Complete);
  EXPECT_EQ(value, 0x5a);
  __asan_unpoison_memory_region(host.get() + 16, 16);
  EXPECT_TRUE(l2.can_fetch_range(kGpuVa, L2Cache::LINE_SIZE, kVmid));
}

TEST(GpuMemoryTest, SanitizedCacheLineAccessClipsRoundedMapping) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kAllocationSize = 24;
  constexpr size_t kCacheLineSize = 64;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(kAllocationSize);
  std::ranges::fill_n(allocation.get(), kAllocationSize, 0x5a);
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kAllocationSize - 1, kPid),
            allocation.get() + kAllocationSize - 1);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kAllocationSize - 1, kPid, 2), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kAllocationSize, kPid), nullptr);
  EXPECT_EQ(memory.find_host_range(kBaseVa + kAllocationSize - 1, kPid),
            std::make_pair(reinterpret_cast<uint64_t>(allocation.get()),
                           static_cast<uint64_t>(kAllocationSize)));
  EXPECT_EQ(memory.find_host_range(kBaseVa + kAllocationSize, kPid),
            (std::pair<uint64_t, uint64_t>{0, 0}));

  constexpr size_t kAtomicOffset = 8;
  uint32_t atomic_value = 7;
  std::memcpy(allocation.get() + kAtomicOffset, &atomic_value, sizeof(atomic_value));
  memory.atomic_rmw(
      kBaseVa + kAtomicOffset, sizeof(atomic_value),
      [](uint8_t *storage) {
        uint32_t value = 0;
        std::memcpy(&value, storage, sizeof(value));
        ++value;
        std::memcpy(storage, &value, sizeof(value));
      },
      kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kAtomicOffset, kPid), 8u);

  uint32_t invalid_atomic_read = std::numeric_limits<uint32_t>::max();
  memory.atomic_rmw(
      kBaseVa + kAllocationSize, sizeof(invalid_atomic_read),
      [&](uint8_t *storage) {
        std::memcpy(&invalid_atomic_read, storage, sizeof(invalid_atomic_read));
        const uint32_t replacement = 0xa5a5a5a5;
        std::memcpy(storage, &replacement, sizeof(replacement));
      },
      kPid);
  EXPECT_EQ(invalid_atomic_read, 0u);
  EXPECT_EQ(memory.read32(kBaseVa + kAllocationSize, kPid), 0u);

  constexpr size_t kStraddlingAtomicOffset = kAllocationSize - 2;
  allocation[kStraddlingAtomicOffset] = 0x11;
  allocation[kStraddlingAtomicOffset + 1] = 0x22;
  std::array<uint8_t, sizeof(uint32_t)> straddling_atomic_read{};
  memory.atomic_rmw(
      kBaseVa + kStraddlingAtomicOffset, sizeof(uint32_t),
      [&](uint8_t *storage) {
        std::memcpy(straddling_atomic_read.data(), storage, straddling_atomic_read.size());
        const std::array<uint8_t, sizeof(uint32_t)> replacement = {0x31, 0x32, 0x33, 0x34};
        std::memcpy(storage, replacement.data(), replacement.size());
      },
      kPid);
  // Refused outright rather than applied to the two bytes that do exist. An
  // atomic is a promise about its whole operand, so half of one is not a
  // smaller atomic -- it is a fence, signal or read pointer published torn,
  // which the owner reads as whole. The callback still runs, against scratch
  // that is then discarded, so a caller reading its operand back sees zeros
  // rather than a value it might act on.
  EXPECT_EQ(straddling_atomic_read, (std::array<uint8_t, sizeof(uint32_t)>{0, 0, 0, 0}));
  EXPECT_EQ(allocation[kStraddlingAtomicOffset], 0x11) << "a refused atomic stored anyway";
  EXPECT_EQ(allocation[kStraddlingAtomicOffset + 1], 0x22) << "a refused atomic stored anyway";

  std::ranges::fill_n(allocation.get(), kAllocationSize, 0x5a);
  std::array<uint8_t, kCacheLineSize> cache_line{};
  memory.read_block(kBaseVa, std::span<uint8_t>(cache_line), kPid);
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin(), cache_line.begin() + kAllocationSize,
                                  [](uint8_t value) { return value == 0x5a; }));
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin() + kAllocationSize, cache_line.end(),
                                  [](uint8_t value) { return value == 0; }));

  cache_line.fill(0xa5);
  memory.write_block(kBaseVa, std::span<const uint8_t>(cache_line), kPid);
  EXPECT_TRUE(std::ranges::all_of(allocation.get(), allocation.get() + kAllocationSize,
                                  [](uint8_t value) { return value == 0xa5; }));

  constexpr size_t kRemappedAllocationSize = 8;
  auto remapped_allocation = std::make_unique<uint8_t[]>(kRemappedAllocationSize);
  std::ranges::fill_n(remapped_allocation.get(), kRemappedAllocationSize, 0x3c);
  process.remap_page_host_ptrs(kBaseVa, allocation.get(), remapped_allocation.get(),
                               KfdProcess::kPageSize);

  cache_line.fill(0xff);
  memory.read_block(kBaseVa, std::span<uint8_t>(cache_line), kPid);
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin(), cache_line.begin() + kRemappedAllocationSize,
                                  [](uint8_t value) { return value == 0x3c; }));
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin() + kRemappedAllocationSize, cache_line.end(),
                                  [](uint8_t value) { return value == 0; }));
}

TEST(GpuMemoryTest, SanitizedHeapBoundsAreRevalidatedWithoutPteMutation) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(24);
  allocation[0] = 0x5a;
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex(),
                          process.page_table_mutation_epoch(), process.page_table_cache_state());

  size_t queries = 0;
  std::function<void()> query_hook = [&] { ++queries; };
  memory.set_page_table_unlocked_hook(&query_hook);
  const uint64_t generation = *process.page_table_generation();
  EXPECT_EQ(memory.read8(kBaseVa, kPid), 0x5a);
  const size_t initial_queries = queries;
  EXPECT_GT(initial_queries, 0u);
  EXPECT_EQ(memory.read8(kBaseVa, kPid), 0x5a);
  // HIP can reuse an allocation inside the same mapped pool without changing
  // the PTE. Bounds shortened by allocator metadata need a fresh query.
  EXPECT_GT(queries, initial_queries);
  EXPECT_EQ(*process.page_table_generation(), generation);
  memory.set_page_table_unlocked_hook(nullptr);
}

TEST(GpuMemoryTest, SanitizedMappedExtentTracksCurrentShadowState) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kInitialExtentBytes = 256;
  constexpr size_t kReducedExtentBytes = 1024;
  constexpr size_t kAllocationSize = KfdProcess::kPageSize;
  constexpr size_t kInitialInsideOffset = kInitialExtentBytes / 2;
  constexpr size_t kGrowthProbeOffset = kInitialExtentBytes * 2;
  constexpr size_t kReducedInsideOffset = kReducedExtentBytes - sizeof(uint32_t);
  constexpr size_t kReducedOutsideOffset = kReducedExtentBytes + 512;
  constexpr size_t kInteriorPoisonOffset = kInitialExtentBytes * 2;
  constexpr size_t kInteriorPoisonBytes = 256;
  constexpr size_t kLaterLiveOffset = kInteriorPoisonOffset + kInteriorPoisonBytes + 256;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(kAllocationSize);
  std::ranges::fill_n(allocation.get(), kAllocationSize, 0);
  process.map_pages(kBaseVa, allocation.get(), kAllocationSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  __asan_poison_memory_region(allocation.get() + kInitialExtentBytes,
                              kAllocationSize - kInitialExtentBytes);
  memory.write32(kBaseVa + kInitialInsideOffset, 0x11111111, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kInitialInsideOffset, kPid), 0x11111111u);
  memory.write32(kBaseVa + kGrowthProbeOffset, 0xeeeeeeee, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kGrowthProbeOffset, kPid), 0u);

  __asan_unpoison_memory_region(allocation.get() + kInitialExtentBytes,
                                kAllocationSize - kInitialExtentBytes);
  memory.write32(kBaseVa + kGrowthProbeOffset, 0x22222222, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kGrowthProbeOffset, kPid), 0x22222222u);

  __asan_poison_memory_region(allocation.get() + kReducedExtentBytes,
                              kAllocationSize - kReducedExtentBytes);
  memory.write32(kBaseVa + kReducedInsideOffset, 0x33333333, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kReducedInsideOffset, kPid), 0x33333333u);
  memory.write32(kBaseVa + kReducedOutsideOffset, 0xeeeeeeee, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kReducedOutsideOffset, kPid), 0u);

  __asan_poison_memory_region(allocation.get(), kAllocationSize);
  memory.write32(kBaseVa + kInitialInsideOffset, 0xeeeeeeee, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kInitialInsideOffset, kPid), 0u);

  __asan_unpoison_memory_region(allocation.get(), kAllocationSize);
  memory.write32(kBaseVa + kInitialInsideOffset, 0x44444444, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kInitialInsideOffset, kPid), 0x44444444u);

  __asan_poison_memory_region(allocation.get() + kInteriorPoisonOffset, kInteriorPoisonBytes);
  memory.write32(kBaseVa + kInteriorPoisonOffset, 0xeeeeeeee, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kInteriorPoisonOffset, kPid), 0u);
  memory.write32(kBaseVa + kLaterLiveOffset, 0x55555555, kPid);
  EXPECT_EQ(memory.read32(kBaseVa + kLaterLiveOffset, kPid), 0x55555555u);
  __asan_unpoison_memory_region(allocation.get() + kInteriorPoisonOffset, kInteriorPoisonBytes);
}

TEST(GpuMemoryTest, SanitizedMtypeLookupAvoidsAllocatorMetadataReentry) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  allocation[0] = 0x5a;
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize, amdgpu::Mtype::UC);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex());

  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    memory.set_page_table_unlocked_hook(nullptr);
    ++hook_calls;
    process.set_page_mtype(kBaseVa, KfdProcess::kPageSize, amdgpu::Mtype::RW);
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  {
    amdgpu::VmMtypeCache policy_cache;
    amdgpu::RequestMtypeResolver request(&memory.gpu_vm(), kPid, policy_cache);
    EXPECT_EQ(request.at(kBaseVa), amdgpu::Mtype::UC);
    EXPECT_EQ(hook_calls, 0u);
  }

  EXPECT_EQ(memory.read8(kBaseVa, kPid), 0x5a);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(memory.pte_mtype(kBaseVa, kPid), amdgpu::Mtype::RW);
}

TEST(GpuMemoryTest, SanitizedL1BackingLookupAllowsAllocatorMetadataReentry) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  amdgpu::L2Cache l2("l2");
  amdgpu::L1ScalarCache l1(&l2);
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint32_t kInitial = 0x11112222;
  constexpr uint32_t kReplacement = 0x33334444;
  constexpr uint32_t kLatest = 0x55556666;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  std::memcpy(allocation.get(), &kInitial, sizeof(kInitial));
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize, amdgpu::Mtype::RW);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex());
  l2.set_backing_memory(&memory);
  l2.set_gpu_vm(&memory.gpu_vm());
  l1.set_gpu_vm(&memory.gpu_vm());

  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    memory.set_page_table_unlocked_hook(nullptr);
    ++hook_calls;
    process.set_page_mtype(kBaseVa, KfdProcess::kPageSize, amdgpu::Mtype::UC);
    std::memcpy(allocation.get(), &kReplacement, sizeof(kReplacement));
  };
  memory.set_page_table_unlocked_hook(&query_hook);

  uint32_t result = 0;
  l1.load(kBaseVa, 1, &result, kPid);
  EXPECT_EQ(result, kReplacement);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(memory.pte_mtype(kBaseVa, kPid), amdgpu::Mtype::UC);

  std::memcpy(allocation.get(), &kLatest, sizeof(kLatest));
  l1.load(kBaseVa, 1, &result, kPid);
  EXPECT_EQ(result, kLatest);
}

TEST(GpuMemoryTest, SanitizedUnlockedQueryPreservesOuterWalkAcrossReentry) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kOuterVa = 0x40000000;
  constexpr uint64_t kNestedVa = 0x50000000;

  KfdProcess process(kPid);
  auto outer_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  auto nested_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  outer_page[0] = 0x11;
  nested_page[0] = 0x22;
  process.map_pages(kOuterVa, outer_page.get(), KfdProcess::kPageSize);
  process.map_pages(kNestedVa, nested_page.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex());

  std::function<void()> query_hook = [&] {
    memory.set_page_table_unlocked_hook(nullptr);
    memory.unregister_process(kPid);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation(), process.page_table_request_mutex());
    EXPECT_EQ(memory.read8(kNestedVa, kPid), 0x22);
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  EXPECT_EQ(memory.read8(kOuterVa, kPid), 0x11);
}

TEST(GpuMemoryTest, SanitizedUnlockedQueryRetriesAfterRemap) {
  for (const bool use_generation : {false, true}) {
    SCOPED_TRACE(use_generation ? "generation" : "legacy-exact-pte");
    rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
    constexpr uint32_t kPid = 7;
    constexpr uint64_t kBaseVa = 0x40000000;

    KfdProcess process(kPid);
    auto old_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
    auto new_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
    old_page[0] = 0x11;
    new_page[0] = 0x22;
    process.map_pages(kBaseVa, old_page.get(), KfdProcess::kPageSize);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            use_generation ? process.page_table_generation() : nullptr,
                            process.page_table_request_mutex());

    uint8_t *current_page = old_page.get();
    size_t hook_calls = 0;
    std::function<void()> query_hook = [&] {
      ++hook_calls;
      if (hook_calls == 4) {
        memory.set_page_table_unlocked_hook(nullptr);
        return;
      }
      auto *next_page = current_page == old_page.get() ? new_page.get() : old_page.get();
      process.remap_page_host_ptrs(kBaseVa, current_page, next_page, KfdProcess::kPageSize);
      current_page = next_page;
    };
    memory.set_page_table_unlocked_hook(&query_hook);
    EXPECT_EQ(memory.read8(kBaseVa, kPid), 0x22);
    EXPECT_EQ(hook_calls, 4u);
  }
}

TEST(GpuMemoryTest, SanitizedRetryLimitKeepsMappedAccessOutOfFallback) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kLiveOffset = 128;

  KfdProcess process(kPid);
  auto first_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  auto second_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  std::ranges::fill_n(first_page.get(), KfdProcess::kPageSize, 0x5a);
  std::ranges::fill_n(second_page.get(), KfdProcess::kPageSize, 0x5a);
  process.map_pages(kBaseVa, first_page.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  uint8_t *current_page = first_page.get();
  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    ++hook_calls;
    auto *next_page = current_page == first_page.get() ? second_page.get() : first_page.get();
    process.remap_page_host_ptrs(kBaseVa, current_page, next_page, KfdProcess::kPageSize);
    current_page = next_page;
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  memory.write8(kBaseVa + kLiveOffset, 0xa5, kPid);
  EXPECT_EQ(hook_calls, memory.metadata_retry_limit());
  EXPECT_EQ(first_page[kLiveOffset], 0x5a);
  EXPECT_EQ(second_page[kLiveOffset], 0x5a);

  memory.set_page_table_unlocked_hook(nullptr);
  memory.write8(kBaseVa + kLiveOffset, 0xa5, kPid);
  EXPECT_EQ(current_page[kLiveOffset], 0xa5);
  memory.write8(kBaseVa + kLiveOffset, 0x3c, kPid);
  EXPECT_EQ(current_page[kLiveOffset], 0x3c);
  EXPECT_EQ(memory.read8(kBaseVa + kLiveOffset, kPid), 0x3c);
  EXPECT_EQ(memory.read8(kBaseVa + kLiveOffset, kPid), 0x3c);
  process.unmap_pages(kBaseVa, KfdProcess::kPageSize);
  EXPECT_EQ(memory.read8(kBaseVa + kLiveOffset, kPid), 0u);
}

TEST(GpuMemoryTest, SanitizedUnrelatedVmidReplacementDoesNotRetryMappedAccess) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint32_t kChurnPid = 8;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kLiveOffset = 128;

  KfdProcess process(kPid);
  KfdProcess churn_process(kChurnPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  std::ranges::fill_n(allocation.get(), KfdProcess::kPageSize, 0x5a);
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  bool churn_registered = false;
  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    ++hook_calls;
    if (churn_registered) {
      memory.unregister_process(kChurnPid);
    } else {
      memory.register_process(kChurnPid, &churn_process.page_table_,
                              &churn_process.page_table_mutex_,
                              churn_process.page_table_generation());
    }
    churn_registered = !churn_registered;
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  memory.write8(kBaseVa + kLiveOffset, 0xa5, kPid);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(allocation[kLiveOffset], 0xa5);

  memory.set_page_table_unlocked_hook(nullptr);
  if (churn_registered) {
    memory.unregister_process(kChurnPid);
  }
  memory.write8(kBaseVa + kLiveOffset, 0xa5, kPid);
  EXPECT_EQ(allocation[kLiveOffset], 0xa5);
  EXPECT_EQ(memory.read8(kBaseVa + kLiveOffset, kPid), 0xa5);
}

TEST(GpuMemoryTest, SanitizedFindHostRangeQueriesWithoutPageTableLocks) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint64_t kOtherVa = 0x50000000;
  constexpr size_t kOffset = 128;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  auto other_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    ++hook_calls;
    process.map_pages(kOtherVa, other_page.get(), KfdProcess::kPageSize);
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  const auto [range, size] = memory.find_host_range(kBaseVa + kOffset, kPid);
  memory.set_page_table_unlocked_hook(nullptr);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(range, reinterpret_cast<uint64_t>(allocation.get()));
  EXPECT_EQ(size, KfdProcess::kPageSize);
}

TEST(GpuMemoryTest, SanitizedFindHostRangeRetriesTargetRemap) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kOffset = 128;

  KfdProcess process(kPid);
  auto old_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  auto new_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  process.map_pages(kBaseVa, old_page.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    ++hook_calls;
    memory.set_page_table_unlocked_hook(nullptr);
    process.remap_page_host_ptrs(kBaseVa, old_page.get(), new_page.get(), KfdProcess::kPageSize);
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  const auto [range, size] = memory.find_host_range(kBaseVa + kOffset, kPid);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(range, reinterpret_cast<uint64_t>(new_page.get()));
  EXPECT_EQ(size, KfdProcess::kPageSize);
}

TEST(GpuMemoryTest, SanitizedFindHostRangeRejectsTargetUnmap) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kOffset = 128;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    ++hook_calls;
    memory.set_page_table_unlocked_hook(nullptr);
    process.unmap_pages(kBaseVa, KfdProcess::kPageSize);
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  const auto [range, size] = memory.find_host_range(kBaseVa + kOffset, kPid);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(range, 0u);
  EXPECT_EQ(size, 0u);
}

TEST(GpuMemoryTest, SanitizedFindHostRangePreservesOuterVmidBinding) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kOffset = 128;

  KfdProcess old_process(kPid);
  KfdProcess new_process(kPid);
  auto old_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  auto new_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  old_process.map_pages(kBaseVa, old_page.get(), KfdProcess::kPageSize);
  new_process.map_pages(kBaseVa, new_page.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &old_process.page_table_, &old_process.page_table_mutex_,
                          old_process.page_table_generation());

  size_t hook_calls = 0;
  std::function<void()> query_hook = [&] {
    ++hook_calls;
    memory.set_page_table_unlocked_hook(nullptr);
    memory.unregister_process(kPid);
    memory.register_process(kPid, &new_process.page_table_, &new_process.page_table_mutex_,
                            new_process.page_table_generation());
  };
  memory.set_page_table_unlocked_hook(&query_hook);
  const auto [range, size] = memory.find_host_range(kBaseVa + kOffset, kPid);
  EXPECT_EQ(hook_calls, 1u);
  EXPECT_EQ(range, reinterpret_cast<uint64_t>(old_page.get()));
  EXPECT_EQ(size, KfdProcess::kPageSize);
  EXPECT_EQ(memory.find_host_range(kBaseVa + kOffset, kPid).first,
            reinterpret_cast<uint64_t>(new_page.get()));
}

TEST(GpuMemoryTest, SanitizedUnrelatedMappingChurnDoesNotLoseStableWrites) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint64_t kChurnVa = 0x50000000;
  constexpr size_t kOffset = 128;
  constexpr size_t kIterations = 64;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  auto churn_page = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  std::atomic<size_t> requested{0};
  std::atomic<size_t> completed{0};
  std::atomic<bool> stop{false};
  std::jthread writer([&] {
    size_t handled = 0;
    bool mapped = false;
    while (true) {
      requested.wait(handled, std::memory_order_acquire);
      if (stop.load(std::memory_order_acquire)) {
        return;
      }
      const size_t target = requested.load(std::memory_order_acquire);
      while (handled < target) {
        if (mapped) {
          process.unmap_pages(kChurnVa, KfdProcess::kPageSize);
        } else {
          process.map_pages(kChurnVa, churn_page.get(), KfdProcess::kPageSize);
        }
        mapped = !mapped;
        completed.store(++handled, std::memory_order_release);
        completed.notify_all();
      }
    }
  });
  auto churn_once = [&] {
    const size_t token = requested.fetch_add(1, std::memory_order_acq_rel) + 1;
    requested.notify_one();
    size_t observed = completed.load(std::memory_order_acquire);
    while (observed < token) {
      completed.wait(observed, std::memory_order_acquire);
      observed = completed.load(std::memory_order_acquire);
    }
  };
  std::function<void()> query_hook = churn_once;
  memory.set_page_table_unlocked_hook(&query_hook);

  for (size_t i = 0; i < kIterations; ++i) {
    churn_once();
    const auto value = static_cast<uint8_t>(i + 1);
    memory.write8(kBaseVa + kOffset, value, kPid);
    EXPECT_EQ(allocation[kOffset], value);
    EXPECT_EQ(memory.read8(kBaseVa + kOffset, kPid), value);
  }

  memory.set_page_table_unlocked_hook(nullptr);
  stop.store(true, std::memory_order_release);
  requested.fetch_add(1, std::memory_order_release);
  requested.notify_one();
}

TEST(GpuMemoryTest, SanitizedCacheLinePreservesLiveBytesAfterInteriorGap) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kCacheLineSize = 64;
  constexpr size_t kGapOffset = 16;
  constexpr size_t kGapSize = 16;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(KfdProcess::kPageSize);
  std::ranges::fill_n(allocation.get(), KfdProcess::kPageSize, 0x5a);
  process.map_pages(kBaseVa, allocation.get(), KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  __asan_poison_memory_region(allocation.get() + kGapOffset, kGapSize);
  std::array<uint8_t, kCacheLineSize> cache_line{};
  memory.read_block(kBaseVa, cache_line, kPid);
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin(), cache_line.begin() + kGapOffset,
                                  [](uint8_t value) { return value == 0x5a; }));
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin() + kGapOffset,
                                  cache_line.begin() + kGapOffset + kGapSize,
                                  [](uint8_t value) { return value == 0; }));
  EXPECT_TRUE(std::ranges::all_of(cache_line.begin() + kGapOffset + kGapSize, cache_line.end(),
                                  [](uint8_t value) { return value == 0x5a; }));

  cache_line.fill(0xa5);
  memory.write_block(kBaseVa, cache_line, kPid);
  EXPECT_TRUE(std::ranges::all_of(allocation.get(), allocation.get() + kGapOffset,
                                  [](uint8_t value) { return value == 0xa5; }));
  EXPECT_TRUE(std::ranges::all_of(allocation.get() + kGapOffset + kGapSize,
                                  allocation.get() + kCacheLineSize,
                                  [](uint8_t value) { return value == 0xa5; }));
  __asan_unpoison_memory_region(allocation.get() + kGapOffset, kGapSize);
}

TEST(GpuMemoryTest, SanitizedCrossPageResolveIgnoresEarlierGap) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr size_t kMappingSize = 2 * KfdProcess::kPageSize;

  KfdProcess process(kPid);
  auto allocation = std::make_unique<uint8_t[]>(kMappingSize);
  process.map_pages(kBaseVa, allocation.get(), kMappingSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  __asan_poison_memory_region(allocation.get() + 256, 64);
  constexpr size_t kResolveOffset = KfdProcess::kPageSize - 8;
  EXPECT_EQ(memory.resolve_host_ptr(kBaseVa + kResolveOffset, kPid, 16),
            allocation.get() + kResolveOffset);
  __asan_unpoison_memory_region(allocation.get() + 256, 64);
}

TEST(GpuMemoryTest, SanitizedPassthroughCrossPageResolveChecksEveryPage) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr size_t kMappingSize = 2 * KfdProcess::kPageSize;

  void *raw_mapping =
      mmap(nullptr, kMappingSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw_mapping, MAP_FAILED);
  auto *mapping = static_cast<uint8_t *>(raw_mapping);
  __asan_poison_memory_region(mapping + KfdProcess::kPageSize, 8);
  const uint64_t gpu_va = reinterpret_cast<uint64_t>(mapping + KfdProcess::kPageSize - 8);
  EXPECT_EQ(memory.resolve_host_ptr(gpu_va, 0, 16), nullptr);
  __asan_unpoison_memory_region(mapping + KfdProcess::kPageSize, 8);
  EXPECT_EQ(munmap(mapping, kMappingSize), 0);
}

TEST(GpuMemoryTest, SanitizedPassthroughAtomicLoadIgnoresPoisonedPagePrefix) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);

  void *raw_mapping = mmap(nullptr, KfdProcess::kPageSize, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw_mapping, MAP_FAILED);
  auto *mapping = static_cast<uint8_t *>(raw_mapping);
  constexpr size_t kValueOffset = 64;
  constexpr uint64_t kExpected = 0x123456789abcdef0ULL;
  std::memcpy(mapping + kValueOffset, &kExpected, sizeof(kExpected));

  constexpr size_t kPoisonSize = 8;
  __asan_poison_memory_region(mapping, kPoisonSize);
  EXPECT_NE(__asan_region_is_poisoned(mapping, kPoisonSize), nullptr);
  uint64_t value = 0;
  EXPECT_EQ(memory.atomic_load(reinterpret_cast<uint64_t>(mapping + kValueOffset), sizeof(value),
                               value, 0),
            amdgpu::CopyOutcome::Complete);
  EXPECT_EQ(value, kExpected);
  __asan_unpoison_memory_region(mapping, kPoisonSize);
  EXPECT_EQ(munmap(mapping, KfdProcess::kPageSize), 0);
}
#endif

TEST(GpuMemoryTest, ReusedMemoryInstanceInvalidatesThreadLocalTranslationCaches) {
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kBaseVa = 0x40000000;
  constexpr uint64_t kOffset = 0x123;
  constexpr uint64_t kAddr = kBaseVa + kOffset;
  alignas(rocjitsu::test::LegacyGpuMemoryFixture) unsigned char
      storage[sizeof(rocjitsu::test::LegacyGpuMemoryFixture)];

  KfdProcess first_process(kPid);
  std::array<uint8_t, KfdProcess::kPageSize> first_page{};
  first_page[kOffset] = 0x11;
  first_process.map_pages(kBaseVa, first_page.data(), first_page.size(), amdgpu::Mtype::UC);

  auto *first_memory = new (storage) rocjitsu::test::LegacyGpuMemoryFixture("memory");
  first_memory->register_process(kPid, &first_process.page_table_, &first_process.page_table_mutex_,
                                 first_process.page_table_generation());
  EXPECT_EQ(first_memory->read8(kAddr, kPid), first_page[kOffset]);
  EXPECT_EQ(first_memory->pte_mtype(kAddr, kPid), amdgpu::Mtype::UC);
  first_memory->~LegacyGpuMemoryFixture();

  KfdProcess second_process(kPid);
  std::array<uint8_t, KfdProcess::kPageSize> second_page{};
  second_page[kOffset] = 0x22;
  second_process.map_pages(kBaseVa, second_page.data(), second_page.size(), amdgpu::Mtype::CC);

  auto *second_memory = new (storage) rocjitsu::test::LegacyGpuMemoryFixture("memory");
  second_memory->register_process(kPid, &second_process.page_table_,
                                  &second_process.page_table_mutex_,
                                  second_process.page_table_generation());
  EXPECT_EQ(second_memory->read8(kAddr, kPid), second_page[kOffset]);
  EXPECT_EQ(second_memory->pte_mtype(kAddr, kPid), amdgpu::Mtype::CC);
  second_memory->~LegacyGpuMemoryFixture();
}

TEST(GpuMemoryThreadingTest, AtomicRmwKeepsStorageIdentityAcrossConcurrentMap) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kVmid = 17;

  void *raw_mapping = mmap(nullptr, KfdProcess::kPageSize, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw_mapping, MAP_FAILED);
  struct Mapping {
    uint8_t *data;
    ~Mapping() { munmap(data, KfdProcess::kPageSize); }
  } mapping{static_cast<uint8_t *>(raw_mapping)};

  KfdProcess process(kVmid);
  memory.register_process(kVmid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  memory.set_process_client_pid(kVmid, getpid());

  auto *target = reinterpret_cast<uint32_t *>(mapping.data + 64);
  *target = 0;

  std::barrier first_atomic_has_read(2);
  std::barrier allow_first_atomic_to_write(2);
  std::thread first_atomic([&] {
    memory.atomic_rmw(
        reinterpret_cast<uint64_t>(target), sizeof(*target),
        [&](uint8_t *storage) {
          uint32_t value = 0;
          std::memcpy(&value, storage, sizeof(value));
          ++value;
          std::memcpy(storage, &value, sizeof(value));
          first_atomic_has_read.arrive_and_wait();
          allow_first_atomic_to_write.arrive_and_wait();
        },
        kVmid);
  });

  first_atomic_has_read.arrive_and_wait();

  const bool acquired_page_table_exclusively = process.page_table_mutex_.try_lock();
  if (acquired_page_table_exclusively) {
    process.page_table_mutex_.unlock();
  }
  EXPECT_FALSE(acquired_page_table_exclusively)
      << "fallback atomic must retain the page-table shared lock during its callback";

  allow_first_atomic_to_write.arrive_and_wait();
  first_atomic.join();

  // The client fallback refuses a read-modify-write it cannot carry out
  // atomically across the process boundary, so the first increment is reported
  // rather than applied. The lock property above is what this test exists for;
  // the end-to-end increment it used to assert is the behaviour that refusal
  // replaced.
  EXPECT_EQ(*target, 0u) << "a refused client atomic still wrote";

  process.map_pages(reinterpret_cast<uint64_t>(mapping.data), mapping.data, KfdProcess::kPageSize);
  memory.atomic_rmw(
      reinterpret_cast<uint64_t>(target), sizeof(*target),
      [](uint8_t *storage) {
        uint32_t value = 0;
        std::memcpy(&value, storage, sizeof(value));
        ++value;
        std::memcpy(storage, &value, sizeof(value));
      },
      kVmid);

  // Now page-table backed, so it is a genuine in-place atomic and lands.
  EXPECT_EQ(*target, 1u);
}

TEST(GpuMemoryThreadingTest, ReadersRemainSafeWhilePagesAreRemapped) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddr = 0x40000000;
  constexpr uint32_t kValuePrefix = 0xa5a50000;
  constexpr uint32_t kReaders = 4;
  constexpr uint32_t kRemaps = 2000;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex(),
                          process.page_table_mutation_epoch(), process.page_table_cache_state());

  auto initial_page = std::make_unique<uint32_t>(kValuePrefix);
  process.map_pages(kAddr, initial_page.get(), sizeof(*initial_page));
  std::barrier start(kReaders + 1);
  std::barrier initial_read(kReaders + 1);
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> mapped_reads{0};
  std::atomic<uint64_t> invalid_reads{0};
  std::vector<std::thread> readers;
  readers.reserve(kReaders);
  for (uint32_t i = 0; i < kReaders; ++i) {
    readers.emplace_back([&] {
      const amdgpu::GpuVmAccessBatchGuard batch;
      start.arrive_and_wait();
      const uint32_t initial_value = memory.read32(kAddr, kPid);
      if ((initial_value & 0xffff0000) == kValuePrefix) {
        mapped_reads.fetch_add(1, std::memory_order_relaxed);
      } else {
        invalid_reads.fetch_add(1, std::memory_order_relaxed);
      }
      initial_read.arrive_and_wait();
      while (!stop.load(std::memory_order_acquire)) {
        const uint32_t value = memory.read32(kAddr, kPid);
        if (value == 0) {
          continue;
        }
        if ((value & 0xffff0000) == kValuePrefix) {
          mapped_reads.fetch_add(1, std::memory_order_relaxed);
        } else {
          invalid_reads.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  start.arrive_and_wait();
  initial_read.arrive_and_wait();
  process.unmap_pages(kAddr, sizeof(*initial_page));
  initial_page.reset();
  for (uint32_t i = 0; i < kRemaps; ++i) {
    auto page = std::make_unique<uint32_t>(kValuePrefix | (i & 0xffff));
    process.map_pages(kAddr, page.get(), sizeof(*page));
    std::this_thread::yield();
    process.unmap_pages(kAddr, sizeof(*page));
    page.reset();
  }
  stop.store(true, std::memory_order_release);

  for (auto &reader : readers) {
    reader.join();
  }

  EXPECT_GT(mapped_reads.load(std::memory_order_relaxed), 0u);
  EXPECT_EQ(invalid_reads.load(std::memory_order_relaxed), 0u);
}

TEST(GpuMemoryTest, RegisteredVmidPassthroughMissRespectsUserSpaceLimit) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kUserSpaceLimit = 0x800000000000ULL;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.resolve_host_ptr(kUserSpaceLimit + 0x123, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kUserSpaceLimit + KfdProcess::kPageSize + 0x123, kPid),
            nullptr);
  // Below the limit still resolves by identity, but only where a host page
  // really exists -- so this also shows the rejections above are the limit
  // talking and not a blanket refusal.
  IdentityHostPage page;
  EXPECT_EQ(memory.resolve_host_ptr(page.addr() + 0x40, kPid), page.data + 0x40);
}

TEST(GpuMemoryTest, UnregisteredVmidPassthroughRespectsUserSpaceLimit) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint64_t kUserSpaceLimit = 0x800000000000ULL;

  EXPECT_EQ(memory.resolve_host_ptr(kUserSpaceLimit), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(kUserSpaceLimit + 0x123), nullptr);
  IdentityHostPage page;
  EXPECT_EQ(memory.resolve_host_ptr(page.addr() + 0x40), page.data + 0x40);
}

TEST(GpuMemoryTest, PassthroughStrictAccessesFaultOnNullAndAboveUserSpaceLimit) {
  amdgpu::GpuMemory backing("passthrough_fault_mem");
  amdgpu::LegacyAddressSpace as(backing);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  ASSERT_TRUE(as.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                                  process.page_table_generation())
                  .succeeded());
  as.set_process_passthrough(kPid, true);

  struct RecordingReporter final : amdgpu::MemoryFaultReporter {
    std::vector<uint64_t> addresses;
    void report_memory_fault(uint32_t, uint64_t addr, amdgpu::MemoryFaultCause) override {
      addresses.push_back(addr);
    }
  } reporter;
  as.set_process_fault_reporter(kPid, &reporter);

  // 0x8 is where a translated atomic lands when its base is null and the field
  // offset is eight bytes, so it must fault like the null address itself.
  for (uint64_t bad_addr : {uint64_t{0}, uint64_t{0x8}, uint64_t{0x0000800000000000ULL},
                            uint64_t{0x0000fffffffffffcULL}, uint64_t{0x0001fffffffffffcULL}}) {
    SCOPED_TRACE(testing::Message() << std::hex << "addr=0x" << bad_addr);
    std::array<uint8_t, 4> buf{0x11, 0x22, 0x33, 0x44};
    reporter.addresses.clear();
    EXPECT_EQ(as.read_step(bad_addr, buf, kPid).outcome, amdgpu::CopyOutcome::Faulted);
    EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{bad_addr}));

    reporter.addresses.clear();
    EXPECT_EQ(as.write_step(bad_addr, buf, kPid).outcome, amdgpu::CopyOutcome::Faulted);
    EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{bad_addr}));

    reporter.addresses.clear();
    uint64_t loaded = 0xdeadbeefULL;
    EXPECT_EQ(as.atomic_load(bad_addr, 4, loaded, kPid), amdgpu::CopyOutcome::Faulted);
    EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{bad_addr}));

    reporter.addresses.clear();
    EXPECT_EQ(
        as.atomic_modify_strict(bad_addr, 4, [](uint8_t *) {}, kPid), amdgpu::CopyOutcome::Faulted);
    EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{bad_addr}));
  }
}

TEST(GpuMemoryTest, MisalignedDualAddressDsAtomicAndVmidZeroL2AtomicReject) {
  amdgpu::VectorMemState ds(amdgpu::LOCAL_MEM);
  ds.atomic_op = amdgpu::AtomicOp::SWAP;
  ds.elem_size = 4;
  ds.ds2_active = true;
  ds.per_lane_addr[0] = 0x10;
  ds.ds2_per_lane_addr[0] = 0x12; // Misaligned secondary address.
  EXPECT_TRUE(amdgpu::native_ds_atomic_misaligned(ds, rocjitsu::IsaFamily::Rdna4, 1u));
  EXPECT_TRUE(amdgpu::native_ds_atomic_misaligned(ds, rocjitsu::IsaFamily::Cdna5, 1u));
  ds.ds2_per_lane_addr[0] = 0x14;
  EXPECT_FALSE(amdgpu::native_ds_atomic_misaligned(ds, rocjitsu::IsaFamily::Rdna4, 1u));

  amdgpu::GpuMemory backing("atomic_align_mem");
  amdgpu::L2Cache l2("atomic_align_l2");
  l2.set_backing_memory(&backing);
  backing.write64(0x100, 0x1122334455667788ULL);
  bool mutated = false;
  EXPECT_EQ(l2.atomic_rmw(
                0x102, 4, [&](uint8_t *, uint32_t) { mutated = true; }, /*vmid=*/0),
            amdgpu::VmAccessOutcome::Malformed);
  EXPECT_EQ(l2.atomic_rmw(
                0x104, 8, [&](uint8_t *, uint32_t) { mutated = true; }, /*vmid=*/0),
            amdgpu::VmAccessOutcome::Malformed);
  EXPECT_FALSE(mutated);
  EXPECT_EQ(backing.read64(0x100), 0x1122334455667788ULL);
}

/// @brief An identity translation must resolve only to a live host page.
/// @details Passthrough reinterprets an unresolved GPU address as a host
/// address. These cases cover the two ways that address can be uninhabited: a
/// hole, and a PROT_NONE reservation -- the shape the runtime leaves behind
/// when it reserves a VA aperture, and where an unresolved GPU VA most often
/// lands. Both used to be handed back as raw pointers for callers to
/// dereference, which is a host SIGSEGV or a write into whatever else lives
/// there.
TEST(GpuMemoryTest, PassthroughRejectsUninhabitedIdentityAddresses) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  // A reservation rather than a freed range: releasing an address does not keep
  // it uninhabited, because any later allocation may be handed the same VA --
  // under a sanitizer that happens readily enough to flip this test mid-run.
  // PROT_NONE is stable, and is what a reserved runtime VA aperture looks like.
  IdentityHostPage reserved;
  ASSERT_EQ(mprotect(reserved.data, KfdProcess::kPageSize, PROT_NONE), 0);
  const uint64_t reserved_addr = reserved.addr();

  EXPECT_EQ(memory.resolve_host_ptr(reserved_addr, kPid), nullptr);
  EXPECT_EQ(memory.resolve_host_ptr(reserved_addr), nullptr);
  // find_host_range()'s VMID-zero range is exactly the page translate()
  // validated, so it has to refuse the same address.
  EXPECT_EQ(memory.find_host_range(reserved_addr, 0), std::make_pair(uint64_t{0}, uint64_t{0}));

  EXPECT_GE(amdgpu::GpuMemoryTestAccess::rejected_identity_accesses(memory), 3u);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A rejected identity write must fault without reaching host memory.
/// @details The page is inhabited but inaccessible, so a raw dereference would
/// have written through it. The access must not invent a successful sparse
/// write that no owner can observe; restoring access afterwards proves the host
/// bytes stayed untouched.
TEST(GpuMemoryTest, PassthroughRejectedAccessFaultsAndLeavesHostMemoryUntouched) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr uint32_t kSentinel = 0xA5A5A5A5u;
  constexpr uint32_t kWritten = 0x5A5A5A5Au;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  IdentityHostPage page;
  std::memcpy(page.data, &kSentinel, sizeof(kSentinel));
  ASSERT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_NONE), 0);

  EXPECT_EQ(memory.write_block(page.addr(),
                               std::span<const uint8_t>(
                                   reinterpret_cast<const uint8_t *>(&kWritten), sizeof(kWritten)),
                               kPid),
            amdgpu::AccessOutcome::Faulted);
  uint32_t rejected_read = kWritten;
  EXPECT_EQ(memory.read_block(page.addr(),
                              std::span<uint8_t>(reinterpret_cast<uint8_t *>(&rejected_read),
                                                 sizeof(rejected_read)),
                              kPid),
            amdgpu::AccessOutcome::Faulted);
  EXPECT_EQ(rejected_read, 0u);

  ASSERT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);
  uint32_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, kSentinel);
}
#endif

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A copy a registered client refuses must fault, not retry forever.
/// @details An endpoint that is simply not mapped yet is worth waiting for, and
/// the SDMA queue scheduler retries the packet for exactly that reason. An endpoint the
/// client owns and the kernel refuses will never become readable, so the same
/// answer wedges the queue: the packet re-runs on every doorbell and nothing
/// ever reports why.
TEST(GpuMemoryTest, ClientCopyFailureFaultsInsteadOfStayingRetryable) {
  constexpr uint32_t kPid = 7;
  constexpr size_t kBytes = 64;

  // Owned by this process as the client, but inaccessible, so the client access
  // is refused rather than merely absent. PROT_NONE rather than an unmapped
  // hole on purpose: a released address is handed straight back out by the next
  // mmap, and the test would then be reading a live page.
  IdentityHostPage refused;
  ASSERT_NE(refused.data, nullptr);
  ASSERT_EQ(mprotect(refused.data, KfdProcess::kPageSize, PROT_NONE), 0);
  const uint64_t refused_va = refused.addr();

  {
    rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
    KfdProcess process(kPid);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation());
    memory.set_process_client_pid(kPid, getpid());

    IdentityHostPage destination;
    ASSERT_NE(destination.data, nullptr);
    process.map_pages(0x400000, destination.data, KfdProcess::kPageSize);

    EXPECT_EQ(memory.copy_block(0x400000, refused_va, kBytes, kPid), amdgpu::CopyOutcome::Faulted)
        << "a refused client source stayed retryable";
    memory.unregister_process(kPid);
  }

  {
    rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
    KfdProcess process(kPid);
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation());
    memory.set_process_client_pid(kPid, getpid());

    IdentityHostPage source;
    ASSERT_NE(source.data, nullptr);
    process.map_pages(0x400000, source.data, KfdProcess::kPageSize);

    EXPECT_EQ(memory.copy_block(refused_va, 0x400000, kBytes, kPid), amdgpu::CopyOutcome::Faulted)
        << "a refused client destination stayed retryable";
    memory.unregister_process(kPid);
  }
}

/// @brief A copy fault must reach the process before copy_block() returns.
/// @details copy_block() is the one access entry point that arms a fault at its
/// own level rather than inside a helper that dispatches for itself, so without
/// its own dispatcher the refusal is merely left armed. The caller still sees
/// Faulted, which is why an outcome-only test misses this: the exception is
/// delivered by whatever unrelated access next happens to unwind a dispatcher,
/// against the wrong address, or is overwritten before it ever is.
TEST(GpuMemoryTest, RefusedClientCopyDeliversItsFaultBeforeReturning) {
  class RecordingReporter : public amdgpu::MemoryFaultReporter {
  public:
    void report_memory_fault(uint32_t, uint64_t addr, amdgpu::MemoryFaultCause) override {
      addresses.push_back(addr);
    }
    std::vector<uint64_t> addresses;
  };

  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr size_t kBytes = 64;

  IdentityHostPage refused;
  ASSERT_NE(refused.data, nullptr);
  ASSERT_EQ(mprotect(refused.data, KfdProcess::kPageSize, PROT_NONE), 0);

  RecordingReporter reporter;
  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  memory.set_process_client_pid(kPid, getpid());
  memory.set_memory_fault_reporter(&reporter);

  IdentityHostPage destination;
  ASSERT_NE(destination.data, nullptr);
  process.map_pages(0x400000, destination.data, KfdProcess::kPageSize);

  EXPECT_EQ(memory.copy_block(0x400000, refused.addr(), kBytes, kPid),
            amdgpu::CopyOutcome::Faulted);
  EXPECT_EQ(reporter.addresses.size(), 1u)
      << "the violation was still armed when copy_block() returned";

  // A later, unrelated access must not inherit the fault.
  const size_t delivered = reporter.addresses.size();
  IdentityHostPage healthy;
  ASSERT_NE(healthy.data, nullptr);
  process.map_pages(0x500000, healthy.data, KfdProcess::kPageSize);
  EXPECT_EQ(memory.copy_block(0x500000, 0x400000, kBytes, kPid), amdgpu::CopyOutcome::Complete);
  EXPECT_EQ(reporter.addresses.size(), delivered) << "a stale fault was delivered later";

  memory.set_memory_fault_reporter(nullptr);
  memory.unregister_process(kPid);
}

#endif

/// @brief A range that wraps the address space is refused, not walked.
/// @details The page walks add an offset to the base without rechecking, so a
/// range running past the end of the address space resumes at zero: the access
/// would modify unrelated low memory and report that it completed. It is a
/// malformed request rather than one waiting on a mapping, so no retry can make
/// it valid.
TEST(GpuMemoryTest, RangesThatWrapTheAddressSpaceAreRefused) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kNearTop = std::numeric_limits<uint64_t>::max() - 15;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  // Inside the 48 bytes a wrapped 64-byte walk from kNearTop would resume over,
  // so this is actually in the blast radius rather than merely nearby.
  constexpr uint64_t kWrapTarget = 0x10;
  constexpr uint32_t kSentinel = 0xFEEDFACEu;
  memory.write32(kWrapTarget, kSentinel, kPid);

  // Every rejection must reach the process before the call returns, and must
  // name the endpoint that is actually malformed. Arming a fault without
  // delivering it leaves it for some later, unrelated access to hand to the
  // wrong reporter against the wrong address.
  RecordingFaultReporter reporter;
  memory.set_memory_fault_reporter(&reporter);

  std::array<uint8_t, 64> bytes{};
  bytes.fill(0xA5);
  EXPECT_EQ(memory.write_block(kNearTop, std::span<const uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Faulted);
  EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{kNearTop}));

  reporter.addresses.clear();
  EXPECT_EQ(memory.read_block(kNearTop, std::span<uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Faulted);
  EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{kNearTop}));
  EXPECT_TRUE(std::ranges::all_of(bytes, [](uint8_t b) { return b == 0; }))
      << "a refused read handed back bytes it never read";

  reporter.addresses.clear();
  EXPECT_EQ(memory.copy_block(0x400000, kNearTop, bytes.size(), kPid),
            amdgpu::CopyOutcome::Faulted);
  EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{kNearTop}))
      << "a source-wrapping copy named the wrong endpoint";

  reporter.addresses.clear();
  EXPECT_EQ(memory.copy_block(kNearTop, 0x400000, bytes.size(), kPid),
            amdgpu::CopyOutcome::Faulted);
  EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{kNearTop}))
      << "a destination-wrapping copy named the valid source instead";

  // A healthy access afterwards must inherit nothing.
  reporter.addresses.clear();
  IdentityHostPage live;
  ASSERT_NE(live.data, nullptr);
  EXPECT_EQ(memory.write_block(live.addr(), std::span<const uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Complete);
  EXPECT_TRUE(reporter.addresses.empty()) << "a stale fault was delivered later";

  EXPECT_EQ(memory.read32(kWrapTarget, kPid), kSentinel) << "a wrapped range reached low memory";

  memory.set_memory_fault_reporter(nullptr);
  memory.unregister_process(kPid);
}

/// @brief A partially backed atomic must be refused, not partly applied.
/// @details A page-table entry may carry disjoint host extents, so an atomic
/// can straddle backed and unbacked bytes. Applying it to the bytes that exist
/// publishes a torn fence, signal or queue pointer that the owner reads as
/// whole, and reporting completion lets the engine carry on past it.
TEST(GpuMemoryTest, PartiallyBackedAtomicIsRefusedRatherThanTorn) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kGpuVa = 0x400000;
  constexpr uint64_t kSeed = 0x0123456789ABCDEFull;

  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  std::memcpy(page.data, &kSeed, sizeof(kSeed));

  // Back only the first four bytes of the eight the atomic will touch.
  KfdProcess process(kPid);
  process.map_pages(kGpuVa, page.data, sizeof(uint32_t));
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.atomic_fetch_add64(kGpuVa, 1, kPid), amdgpu::AccessOutcome::Faulted);

  uint64_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, kSeed) << "a refused atomic modified the bytes that were backed";

  memory.unregister_process(kPid);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A block write must stop at a fault, not step over it.
/// @details Hardware halts the engine on a memory violation, so a payload that
/// spans a writable page, an inaccessible one, and another writable one must
/// leave the last page alone. Continuing the page walk is worse than the fault
/// it followed: the write lands, so the transfer looks partially successful in
/// a way no real engine produces, and the bytes for the faulted page get
/// invented into sparse storage that nothing else can see.
TEST(GpuMemoryTest, FaultedBlockWriteStopsInsteadOfSkippingThePage) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr size_t kPageSize = KfdProcess::kPageSize;
  constexpr uint8_t kSentinel = 0xA5;
  constexpr uint8_t kPayload = 0x5A;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  // Three contiguous pages so one write spans all of them, with the middle one
  // taken away.
  auto *raw = static_cast<uint8_t *>(
      mmap(nullptr, 3 * kPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(raw, MAP_FAILED);
  std::memset(raw, kSentinel, 3 * kPageSize);
  ASSERT_EQ(mprotect(raw + kPageSize, kPageSize, PROT_NONE), 0);

  std::vector<uint8_t> payload(3 * kPageSize, kPayload);
  EXPECT_EQ(
      memory.write_block(reinterpret_cast<uint64_t>(raw), std::span<const uint8_t>(payload), kPid),
      amdgpu::AccessOutcome::Faulted);

  ASSERT_EQ(mprotect(raw + kPageSize, kPageSize, PROT_READ | PROT_WRITE), 0);
  for (size_t i = 0; i < kPageSize; ++i) {
    ASSERT_EQ(raw[i], kPayload) << "the page before the fault must have been written, byte " << i;
  }
  for (size_t i = 0; i < kPageSize; ++i) {
    ASSERT_EQ(raw[kPageSize + i], kSentinel) << "the faulted page was written, byte " << i;
  }
  for (size_t i = 0; i < kPageSize; ++i) {
    ASSERT_EQ(raw[2 * kPageSize + i], kSentinel)
        << "the page after the fault was written, byte " << i;
  }

  munmap(raw, 3 * kPageSize);
}
#endif

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief An identity atomic must fail closed on a page it may not store to.
/// @details A hole or PROT_NONE reservation used to be handed to the callback as
/// a raw pointer; a PROT_READ page passes any read probe and then faults on the
/// store. Both have to become reported violations rather than a dead simulator.
TEST(GpuMemoryTest, IdentityAtomicFailsClosedOnUnwritablePages) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  const auto bump = [](uint8_t *bytes) {
    uint32_t value = 0;
    std::memcpy(&value, bytes, sizeof(value));
    value += 1;
    std::memcpy(bytes, &value, sizeof(value));
  };

  IdentityHostPage reserved;
  ASSERT_EQ(mprotect(reserved.data, KfdProcess::kPageSize, PROT_NONE), 0);
  memory.atomic_rmw(reserved.addr(), sizeof(uint32_t), bump, kPid);

  IdentityHostPage read_only;
  constexpr uint32_t kSeed = 0x0BADF00Du;
  std::memcpy(read_only.data, &kSeed, sizeof(kSeed));
  ASSERT_EQ(mprotect(read_only.data, KfdProcess::kPageSize, PROT_READ), 0);
  memory.atomic_rmw(read_only.addr(), sizeof(uint32_t), bump, kPid);

  EXPECT_GE(amdgpu::GpuMemoryTestAccess::rejected_identity_accesses(memory), 2u);

  ASSERT_EQ(mprotect(read_only.data, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);
  uint32_t observed = 0;
  std::memcpy(&observed, read_only.data, sizeof(observed));
  EXPECT_EQ(observed, kSeed) << "the refused store must not have reached the page";
}
#endif

/// @brief An identity atomic must be atomic against the host, not just the GPU.
/// @details The HSA contract makes device atomics on fine-grained system memory
/// act at system scope, so an application thread incrementing the same address
/// takes part in the same sequence. A read-modify-write split across two
/// syscalls cannot offer that: both sides read the same value and one increment
/// is lost. Hammering from both ends is what tells the two implementations
/// apart -- a split RMW loses updates here, an in-place atomic does not.
TEST(GpuMemoryTest, IdentityAtomicIsAtomicAgainstConcurrentHostUpdates) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr uint32_t kIterations = 20000;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  IdentityHostPage page;
  std::memset(page.data, 0, sizeof(uint32_t));
  auto *counter = reinterpret_cast<uint32_t *>(page.data);

  std::thread host([&] {
    for (uint32_t i = 0; i < kIterations; ++i) {
      std::atomic_ref<uint32_t>(*counter).fetch_add(1, std::memory_order_relaxed);
    }
  });
  for (uint32_t i = 0; i < kIterations; ++i) {
    memory.atomic_rmw(
        page.addr(), sizeof(uint32_t),
        [](uint8_t *bytes) {
          std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(bytes))
              .fetch_add(1, std::memory_order_relaxed);
        },
        kPid);
  }
  host.join();

  EXPECT_EQ(std::atomic_ref<uint32_t>(*counter).load(std::memory_order_relaxed), 2 * kIterations)
      << "an update was lost, so the emulated atomic is not system scoped";
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A faulted address must be told apart from unwritten GPU memory.
/// @details Sparse backing is legitimate -- memory never written reads as zero
/// and has to keep doing so -- and the block accessors used to answer the same
/// way for an address that does not exist. That is what let an invalid SDMA
/// transfer report success, and what left the range gates unable to tell the two
/// apart. The outcome now distinguishes them so the command processor can retire
/// a faulted packet instead of retrying it forever or completing it silently.
TEST(GpuMemoryTest, FaultedAccessIsDistinguishedFromSparseBacking) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  IdentityHostPage reserved;
  ASSERT_EQ(mprotect(reserved.data, KfdProcess::kPageSize, PROT_NONE), 0);

  std::vector<uint8_t> bytes(64, 0xff);
  EXPECT_EQ(memory.read_block(reserved.addr(), std::span<uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Faulted);
  EXPECT_EQ(memory.write_block(reserved.addr(), std::span<const uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Faulted);

  IdentityHostPage live;
  EXPECT_EQ(memory.read_block(live.addr(), std::span<uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Complete);

  // An address with no page table entry and no passthrough page is unwritten GPU
  // memory, not a violation: it must still read as zero and report completion.
  rocjitsu::test::LegacyGpuMemoryFixture sparse_only("sparse");
  KfdProcess sparse_process(kPid);
  sparse_only.register_process(kPid, &sparse_process.page_table_, &sparse_process.page_table_mutex_,
                               sparse_process.page_table_generation());
  EXPECT_EQ(sparse_only.read_block(0x800000000000ULL + 0x1000, std::span<uint8_t>(bytes), kPid),
            amdgpu::AccessOutcome::Complete);

  // A copy naming a faulted endpoint can never succeed, so it must say so rather
  // than ask to be retried.
  EXPECT_EQ(memory.copy_block(live.addr(), reserved.addr(), 64, kPid),
            amdgpu::CopyOutcome::Faulted);
  EXPECT_EQ(memory.copy_block(live.addr(), live.addr() + 128, 64, kPid),
            amdgpu::CopyOutcome::Complete);
}
#endif

TEST(GpuMemoryTest, AtomicLanesPreserveMappedAliasesAndInactiveLanes) {
  for (uint32_t width : {4u, 8u}) {
    SCOPED_TRACE(width);
    rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
    constexpr uint32_t kPid = 7;
    constexpr uint64_t kFirstVa = 0x40000000, kAliasVa = 0x50000000;
    KfdProcess process(kPid);
    alignas(uint64_t) std::array<uint8_t, KfdProcess::kPageSize> page{};
    process.map_pages(kFirstVa, page.data(), page.size());
    process.map_pages(kAliasVa, page.data(), page.size());
    memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                            process.page_table_generation());
    auto access = memory.gpu_vm().snapshot_vmid(kPid);
    ASSERT_TRUE(access);
    std::array<uint64_t, 64> addresses{};
    addresses[0] = kFirstVa;
    addresses[2] = kAliasVa;
    addresses[63] = kFirstVa;
    std::vector<uint32_t> lanes;
    std::vector<uint64_t> observed;
    uint32_t next = 0;
    EXPECT_EQ(access->atomic_modify_lanes(
                  addresses, (uint64_t{1} << 63) | 0x5, width,
                  [&](uint32_t lane, std::span<std::byte> bytes) {
                    uint64_t value = 0;
                    std::memcpy(&value, bytes.data(), width);
                    lanes.push_back(lane);
                    observed.push_back(value);
                    ++value;
                    std::memcpy(bytes.data(), &value, width);
                  },
                  next),
              amdgpu::VmAccessOutcome::Complete);
    EXPECT_EQ(next, addresses.size());
    EXPECT_EQ(lanes, (std::vector<uint32_t>{0, 2, 63}));
    EXPECT_EQ(observed, (std::vector<uint64_t>{0, 1, 2}));
    uint64_t stored = 0;
    std::memcpy(&stored, page.data(), width);
    EXPECT_EQ(stored, 3u);
  }
}

TEST(GpuMemoryTest, AtomicLanesResumeAfterMissingMappingWithoutReplayingPrefix) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kFirstVa = 0x40000000, kSecondVa = 0x50000000;
  KfdProcess process(kPid);
  alignas(uint64_t) std::array<uint8_t, KfdProcess::kPageSize> first{}, second{};
  process.map_pages(kFirstVa, first.data(), first.size());
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  auto access = memory.gpu_vm().snapshot_vmid(kPid);
  ASSERT_TRUE(access);
  constexpr std::array<uint64_t, 4> addresses = {kFirstVa, 0, kSecondVa, kFirstVa};
  std::vector<uint32_t> lanes;
  const auto increment = [&](uint32_t lane, std::span<std::byte> bytes) {
    uint32_t value;
    std::memcpy(&value, bytes.data(), sizeof(value));
    ++value;
    std::memcpy(bytes.data(), &value, sizeof(value));
    lanes.push_back(lane);
  };
  uint32_t next = 0;
  EXPECT_EQ(access->atomic_modify_lanes(addresses, 0xd, 4, increment, next),
            amdgpu::VmAccessOutcome::Unavailable);
  EXPECT_EQ(next, 2u);
  EXPECT_EQ(lanes, (std::vector<uint32_t>{0}));
  process.map_pages(kSecondVa, second.data(), second.size());
  EXPECT_EQ(access->atomic_modify_lanes(addresses, 0xd, 4, increment, next),
            amdgpu::VmAccessOutcome::Complete);
  EXPECT_EQ(next, addresses.size());
  EXPECT_EQ(lanes, (std::vector<uint32_t>{0, 2, 3}));
  EXPECT_EQ(memory.read32(kFirstVa, kPid), 2u);
  EXPECT_EQ(memory.read32(kSecondVa, kPid), 1u);
}

TEST(GpuMemoryTest, AtomicLanesStopAtClippedMappedOperand) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kFirstVa = 0x40000000, kClippedVa = 0x50000000;
  KfdProcess process(kPid);
  alignas(uint64_t) std::array<uint8_t, KfdProcess::kPageSize> first{};
  std::array<uint8_t, 2> clipped = {0x12, 0x34};
  process.map_pages(kFirstVa, first.data(), first.size());
  process.map_pages(kClippedVa, clipped.data(), clipped.size());
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  RecordingFaultReporter reporter;
  memory.set_memory_fault_reporter(&reporter);
  constexpr std::array<uint64_t, 3> addresses = {kFirstVa, kClippedVa, kFirstVa + 4};
  std::vector<uint32_t> lanes;
  uint32_t next = 0;
  EXPECT_EQ(memory.legacy_address_space(kPid).atomic_modify_strict_lanes(
                addresses, 0x7, 4,
                [&](uint32_t lane, uint8_t *bytes) {
                  std::fill_n(bytes, 4, uint8_t{0x55});
                  lanes.push_back(lane);
                },
                kPid, next),
            amdgpu::CopyOutcome::Faulted);
  EXPECT_EQ(next, 1u);
  EXPECT_EQ(lanes, (std::vector<uint32_t>{0}));
  EXPECT_EQ(memory.read32(kFirstVa, kPid), 0x55555555u);
  EXPECT_EQ(memory.read32(kFirstVa + 4, kPid), 0u);
  EXPECT_EQ(clipped, (std::array<uint8_t, 2>{0x12, 0x34}));
  EXPECT_EQ(reporter.addresses, (std::vector<uint64_t>{kClippedVa}));
  memory.set_memory_fault_reporter(nullptr);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A fault must not be reported while translation locks are held.
/// @details The driver takes its process-table lock to deliver a fault, and
/// takes that same lock before registering a process, which needs this class's
/// VMID lock. Reporting from inside a translation would close the cycle, so a
/// reopen racing a faulting access could deadlock. This pins the ordering by
/// having the reporter re-enter the memory model: under the old arrangement it
/// runs with the VMID lock already held and wedges, which is exactly the shape
/// of the real deadlock.
TEST(GpuMemoryTest, FaultsAreReportedOutsideTranslationLocks) {
  class ReenteringReporter : public amdgpu::MemoryFaultReporter {
  public:
    ReenteringReporter(rocjitsu::test::LegacyGpuMemoryFixture &memory, KfdProcess &process)
        : memory_(memory), process_(process) {}

    void report_memory_fault(uint32_t vmid, uint64_t, amdgpu::MemoryFaultCause) override {
      // Stands in for the driver's own lock order: this needs the VMID lock,
      // which the faulting access must therefore no longer be holding.
      memory_.register_process(vmid, &process_.page_table_, &process_.page_table_mutex_,
                               process_.page_table_generation());
      ++calls;
    }

    std::atomic<uint32_t> calls{0};

  private:
    rocjitsu::test::LegacyGpuMemoryFixture &memory_;
    KfdProcess &process_;
  };

  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  ReenteringReporter reporter(memory, process);
  memory.set_memory_fault_reporter(&reporter);

  IdentityHostPage reserved;
  ASSERT_EQ(mprotect(reserved.data, KfdProcess::kPageSize, PROT_NONE), 0);

  const amdgpu::GpuVmAccessBatchGuard batch;
  // Each of these discovers the miss under the VMID lock. The enclosing
  // quantum must not retain leases across delivery to the reentering reporter.
  memory.atomic_rmw(reserved.addr(), sizeof(uint32_t), [](uint8_t *) {}, kPid);
  EXPECT_EQ(memory.resolve_host_ptr(reserved.addr(), kPid), nullptr);
  std::vector<uint8_t> bytes(8, 0);
  memory.read_block(reserved.addr(), std::span<uint8_t>(bytes), kPid);
  memory.write_block(reserved.addr(), std::span<const uint8_t>(bytes), kPid);

  EXPECT_GE(reporter.calls.load(), 1u) << "the fault never reached the reporter";
  memory.set_memory_fault_reporter(nullptr);
}
#endif

/// @brief The mapping cannot change between an atomic's check and its modify.
/// @details An atomic establishes that a page is writable and then modifies it
/// in place, so the two steps have to be one indivisible region with respect to
/// the application's mapping calls -- otherwise an mprotect or munmap landing
/// between them faults the host or redirects the write to whatever replaced the
/// page. This blocks inside the callback, which is the middle of that region,
/// and requires a mapping change to be unable to proceed until it finishes.
TEST(GpuMemoryTest, IdentityAtomicHoldsTheMappingStillWhileItRuns) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  IdentityHostPage page;
  std::memset(page.data, 0, sizeof(uint32_t));

  std::atomic<bool> inside_atomic{false};
  std::atomic<bool> release_atomic{false};
  std::atomic<bool> mapping_change_completed{false};

  std::thread gpu([&] {
    memory.atomic_rmw(
        page.addr(), sizeof(uint32_t),
        [&](uint8_t *bytes) {
          inside_atomic.store(true, std::memory_order_release);
          while (!release_atomic.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
          std::atomic_ref<uint32_t>(*reinterpret_cast<uint32_t *>(bytes))
              .fetch_add(1, std::memory_order_relaxed);
        },
        kPid);
  });

  while (!inside_atomic.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }

  // Stands in for the interposer's mapping hooks, which take this exclusively
  // around the application's mmap, mprotect and munmap.
  std::thread mapper([&] {
    auto lock = rocjitsu::host_mapping_lock().lock_exclusive();
    mapping_change_completed.store(true, std::memory_order_release);
  });

  // Wait until the mapping change is provably blocked rather than sleeping and
  // inferring it from elapsed time: a machine busy enough to leave the thread
  // unscheduled would satisfy a sleep even with no lock at all.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  bool blocked = false;
  while (!(blocked = rocjitsu::host_mapping_lock().blocked_writers() != 0)) {
    if (std::chrono::steady_clock::now() > deadline) {
      break;
    }
    std::this_thread::yield();
  }
  EXPECT_TRUE(blocked) << "the mapping change never took the lock";

  // The atomic is mid-flight, so the mapping change must not have gone through.
  EXPECT_FALSE(!blocked || mapping_change_completed.load(std::memory_order_acquire))
      << "a mapping change ran while an atomic held a pointer into the page";

  release_atomic.store(true, std::memory_order_release);
  gpu.join();
  mapper.join();
  EXPECT_TRUE(mapping_change_completed.load(std::memory_order_acquire));

  uint32_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, 1u);
}

/// @brief An atomic the client refused must fault, not land in sparse storage.
/// @details When a client process owns the address, its answer is the only
/// answer. Standing the simulator's sparse store in for an access the kernel
/// refused reports a successful atomic on memory nobody else can see: a read
/// pointer or completion signal appears to advance while the value the client
/// reads never changes, which presents as a hang attributed to nothing.
TEST(GpuMemoryTest, ClientAtomicFailureDoesNotFallBackToSparseStorage) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  // Never mapped in this process, and owned by a client that cannot be read,
  // so neither endpoint can service it.
  constexpr uint64_t kAddr = 0x4000;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  memory.set_process_client_pid(kPid, std::numeric_limits<pid_t>::max());

  EXPECT_EQ(memory.atomic_fetch_add64(kAddr, 1, kPid), amdgpu::AccessOutcome::Faulted);
  EXPECT_GE(amdgpu::GpuMemoryTestAccess::rejected_identity_accesses(memory), 1u);
  EXPECT_EQ(memory.read64(kAddr, kPid), 0u) << "a refused atomic invented sparse storage";

  memory.unregister_process(kPid);
}

/// @brief Not being able to look must not be reported as a protection fault.
/// @details The probe answers by reading procfs, so it can fail for reasons
/// that have nothing to do with the address: no descriptor available, or a
/// read cut short. Collapsing that into "not writable" blames the workload for
/// the simulator running out of descriptors and raises a read-only memory
/// exception against a page that is perfectly writable. It stays a distinct,
/// indeterminate answer -- still fail-closed, but not a lie about the mapping.
TEST(GpuMemoryTest, UnreadableProcMapsIsNotReportedAsAProtectionViolation) {
  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  ASSERT_EQ(amdgpu::GpuMemoryTestAccess::page_writability(page.data),
            amdgpu::PageWritability::Writable);

  amdgpu::GpuMemoryTestAccess::set_proc_maps_open_failure(true);
  const auto answer = amdgpu::GpuMemoryTestAccess::page_writability(page.data);
  amdgpu::GpuMemoryTestAccess::set_proc_maps_open_failure(false);

  EXPECT_EQ(answer, amdgpu::PageWritability::Indeterminate)
      << "a writable page was called unwritable because procfs could not be opened";
}

// A displaced file may still be flushing after the source has
// closed. A simultaneous native receive also excludes table copies.
TEST(GpuMemoryTest, PendingRedirectAndReceivePreserveWriteChecks) {
  using amdgpu::GpuMemoryTestAccess;
  using amdgpu::PageWritability;
  using rocjitsu::PrivateKfdFd;
  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  const int source = open("/dev/null", O_RDONLY);
  // The two files have the same identity. A pending redirect
  // supplies no evidence about whether Linux sampled its source.
  const int target = open("/dev/null", O_RDONLY);
  ASSERT_GE(source, 3);
  ASSERT_GE(target, 3);
  PrivateKfdFd::Replacement swap;
  ASSERT_TRUE(swap.reserve(source, target));
  EXPECT_EQ(dup2(source, target), target);
  EXPECT_EQ(close(source), 0);
  PrivateKfdFd::install([&] {
    EXPECT_EQ(GpuMemoryTestAccess::page_writability(page.data), PageWritability::Writable);
    EXPECT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_READ), 0);
    EXPECT_NE(GpuMemoryTestAccess::page_writability(page.data), PageWritability::Writable);
    EXPECT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_NONE), 0);
    EXPECT_NE(GpuMemoryTestAccess::page_writability(page.data), PageWritability::Writable);
    return 0;
  });
  swap.returned();
  swap.finish(true);
  EXPECT_EQ(close(target), 0);
}

/// @brief Absent memory and protected memory are different faults.
/// @details The runtime reads the not-present and read-only bits separately,
/// so a stale page-table entry whose backing was unmapped, or one aimed into a
/// PROT_NONE aperture reservation, must not be reported as a protection
/// violation on memory that is simply not there.
TEST(GpuMemoryTest, WritabilityDistinguishesProtectedFromAbsentMemory) {
  IdentityHostPage writable;
  ASSERT_NE(writable.data, nullptr);
  EXPECT_EQ(amdgpu::GpuMemoryTestAccess::page_writability(writable.data),
            amdgpu::PageWritability::Writable);

  IdentityHostPage read_only;
  ASSERT_NE(read_only.data, nullptr);
  ASSERT_EQ(mprotect(read_only.data, KfdProcess::kPageSize, PROT_READ), 0);
  EXPECT_EQ(amdgpu::GpuMemoryTestAccess::page_writability(read_only.data),
            amdgpu::PageWritability::ReadOnly);
  ASSERT_EQ(mprotect(read_only.data, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);

  IdentityHostPage reserved;
  ASSERT_NE(reserved.data, nullptr);
  ASSERT_EQ(mprotect(reserved.data, KfdProcess::kPageSize, PROT_NONE), 0);
  EXPECT_EQ(amdgpu::GpuMemoryTestAccess::page_writability(reserved.data),
            amdgpu::PageWritability::Inaccessible)
      << "a PROT_NONE reservation is absent to the GPU, not merely protected";
  ASSERT_EQ(mprotect(reserved.data, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);

  IdentityHostPage released;
  ASSERT_NE(released.data, nullptr);
  auto *hole = released.data;
  released.release();
  EXPECT_EQ(amdgpu::GpuMemoryTestAccess::page_writability(hole),
            amdgpu::PageWritability::Inaccessible);
}

/// @brief An atomic on another process's memory cannot be approximated.
/// @details A read-modify-write split across two syscalls loses a concurrent
/// client update and can land its write-back on whatever replaced the page in
/// between. A blind store is no better: the release store lands on a local
/// buffer rather than on the client's object, and process_vm_writev() is not
/// documented to be atomic, so the client can observe a torn value with none of
/// the ordering publication depends on. The HSA contract puts device atomics on
/// fine-grained system memory at system scope, so both are refused rather than
/// reported complete.
TEST(GpuMemoryTest, ClientOwnedAtomicsAreRefusedRatherThanApproximated) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kSeed = 0x0123456789ABCDEFull;

  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  std::memcpy(page.data, &kSeed, sizeof(kSeed));

  RecordingFaultReporter reporter;
  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  memory.set_process_client_pid(kPid, getpid());
  memory.set_memory_fault_reporter(&reporter);

  // Passthrough off and no page-table entry, so both reach the client path.
  EXPECT_EQ(memory.atomic_fetch_add64(page.addr(), 1, kPid), amdgpu::AccessOutcome::Faulted);
  uint64_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, kSeed) << "a refused read-modify-write still wrote";
  ASSERT_EQ(reporter.causes.size(), 1u);
  EXPECT_EQ(reporter.causes.front(), amdgpu::MemoryFaultCause::Indeterminate);

  constexpr uint64_t kStored = 0xFEEDFACECAFEBEEFull;
  EXPECT_EQ(memory.atomic_store(page.addr(), sizeof(uint64_t), kStored, kPid),
            amdgpu::AccessOutcome::Faulted);
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, kSeed) << "a refused client store still wrote";
  EXPECT_EQ(reporter.causes.size(), 2u);

  memory.set_memory_fault_reporter(nullptr);
  memory.unregister_process(kPid);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A refused client write must not be blamed on the protection.
/// @details process_vm_writev() reports EFAULT for a range the client unmapped
/// and for one it merely protected, and ESRCH for a client that exited, so a
/// failed write establishes that the access did not land and nothing else.
/// Naming a read-only violation would put a cause in the KFD event that was
/// never determined. Here the read succeeds and only the write is refused,
/// which is the case a blanket ReadOnly gets wrong.
TEST(GpuMemoryTest, RefusedClientWriteReportsAnUndeterminedCause) {
  class RecordingReporter : public amdgpu::MemoryFaultReporter {
  public:
    void report_memory_fault(uint32_t, uint64_t, amdgpu::MemoryFaultCause cause) override {
      causes.push_back(cause);
    }
    std::vector<amdgpu::MemoryFaultCause> causes;
  };

  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kSeed = 0x0123456789ABCDEFull;

  // Readable but not writable, and owned by this process as the client: the
  // client read succeeds and only the client write is refused.
  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  std::memcpy(page.data, &kSeed, sizeof(kSeed));
  ASSERT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_READ), 0);

  RecordingReporter reporter;
  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  memory.set_process_client_pid(kPid, getpid());
  memory.set_memory_fault_reporter(&reporter);

  // A block write rather than an atomic: atomics on client-owned memory are
  // refused before any syscall is attempted, so they would never reach the
  // failing client write whose classification is the subject here.
  std::array<uint8_t, sizeof(uint64_t)> payload{};
  payload.fill(0xA5);
  EXPECT_EQ(memory.write_block(page.addr(), std::span<const uint8_t>(payload), kPid),
            amdgpu::AccessOutcome::Faulted);

  memory.set_memory_fault_reporter(nullptr);
  memory.unregister_process(kPid);

  ASSERT_EQ(reporter.causes.size(), 1u);
  EXPECT_EQ(reporter.causes.front(), amdgpu::MemoryFaultCause::Indeterminate);

  ASSERT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_READ | PROT_WRITE), 0);
  uint64_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, kSeed) << "the refused write still reached the page";
}

#endif

/// @brief A mapped atomic must not stall against page-table mutation.
/// @details The writability probe runs while the atomic holds the VMID and
/// page-table locks, so whatever it reaches becomes part of this path's lock
/// order. It reads procfs, and rocjitsu interposes open() and close() with
/// hooks that take the interposer's descriptor lock -- which a DRM GEM_VA
/// ioctl holds while it calls into the page table. Reaching those hooks here
/// would close an ABBA cycle, so the probe issues raw syscalls instead.
///
/// This covers the page-table half of that order under contention and bounds
/// it in time. It does not drive a real GEM_VA ioctl: that side needs the
/// preloaded interposer and this binary has the memory model, and no test
/// binary currently has both.
TEST(GpuMemoryTest, MappedAtomicMakesProgressAgainstPageTableMutation) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kGpuVa = 0x400000;
  constexpr uint64_t kSpareVa = 0x500000;
  constexpr int kIterations = 2000;

  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  IdentityHostPage spare;
  ASSERT_NE(spare.data, nullptr);

  KfdProcess process(kPid);
  process.map_pages(kGpuVa, page.data, KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation(), process.page_table_request_mutex(),
                          process.page_table_mutation_epoch(), process.page_table_cache_state());

  std::atomic<bool> stop{false};
  std::atomic<int> completed{0};
  std::thread mutator([&] {
    while (!stop.load(std::memory_order_acquire)) {
      process.map_pages(kSpareVa, spare.data, KfdProcess::kPageSize);
      process.unmap_pages(kSpareVa, KfdProcess::kPageSize);
    }
  });

  std::thread atomics([&] {
    const amdgpu::GpuVmAccessBatchGuard batch;
    for (int i = 0; i < kIterations; ++i) {
      if (memory.atomic_fetch_add64(kGpuVa, 1, kPid) == amdgpu::AccessOutcome::Complete) {
        completed.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  atomics.join();
  stop.store(true, std::memory_order_release);
  mutator.join();

  EXPECT_EQ(completed.load(), kIterations);
  uint64_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, static_cast<uint64_t>(kIterations));

  memory.unregister_process(kPid);
}

#if !defined(RJ_DISABLE_HOST_FAULT_RECOVERY)
/// @brief A page-table-backed atomic must refuse a read-only host page.
/// @details A PTE says where bytes live, not what may be done to them, and in
/// local mode the host page it names is the application's own mapping -- a
/// queue read pointer mapped PROT_READ is the ordinary shape. An atomic stores
/// in place, so taking the PTE as permission is a host SIGSEGV inside the
/// emulated command processor. Passthrough is deliberately off: this must hold
/// on the mapped path, not only the identity one.
TEST(GpuMemoryTest, MappedAtomicFailsClosedOnUnwritableHostPages) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kGpuVa = 0x400000;
  constexpr uint64_t kSeed = 0x0123456789ABCDEFull;

  IdentityHostPage page;
  ASSERT_NE(page.data, nullptr);
  std::memcpy(page.data, &kSeed, sizeof(kSeed));
  ASSERT_EQ(mprotect(page.data, KfdProcess::kPageSize, PROT_READ), 0);

  KfdProcess process(kPid);
  process.map_pages(kGpuVa, page.data, KfdProcess::kPageSize);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  EXPECT_EQ(memory.atomic_fetch_add64(kGpuVa, 1, kPid), amdgpu::AccessOutcome::Faulted);
  EXPECT_GE(amdgpu::GpuMemoryTestAccess::rejected_identity_accesses(memory), 1u);

  uint64_t observed = 0;
  std::memcpy(&observed, page.data, sizeof(observed));
  EXPECT_EQ(observed, kSeed) << "a refused atomic still modified the page";

  memory.unregister_process(kPid);
}
#endif

/// @brief A 64-bit atomic add must accept any operand bit pattern.
/// @details The packet field is raw 64 bits. Reaching an addition by negating a
/// signed operand cannot express INT64_MIN -- negating it is undefined -- so the
/// operation is unsigned and wraps, which is what the hardware does.
TEST(GpuMemoryTest, Atomic64AddAcceptsExtremeOperands) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  IdentityHostPage page;
  const uint64_t extremes[] = {static_cast<uint64_t>(std::numeric_limits<int64_t>::min()),
                               std::numeric_limits<uint64_t>::max(), 1u};
  for (uint64_t operand : extremes) {
    constexpr uint64_t kSeed = 0x0123456789ABCDEFull;
    std::memcpy(page.data, &kSeed, sizeof(kSeed));
    EXPECT_EQ(memory.atomic_fetch_add64(page.addr(), operand, kPid),
              amdgpu::AccessOutcome::Complete);
    uint64_t observed = 0;
    std::memcpy(&observed, page.data, sizeof(observed));
    EXPECT_EQ(observed, static_cast<uint64_t>(kSeed + operand)) << "operand " << operand;
  }
}

/// @brief A live host buffer must keep resolving by identity.
/// @details The failure mode that matters most here is over-rejection: local
/// mode leans on identity translation for every pageable host pointer, so a
/// probe that wrongly refuses one breaks every local-mode workload rather than
/// just the invalid accesses this is meant to catch.
TEST(GpuMemoryTest, PassthroughStillResolvesLiveHostMemory) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr uint32_t kValue = 0xdecafbadu;

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  IdentityHostPage page;
  const uint64_t addr = page.addr() + 0x80;

  memory.write32(addr, kValue, kPid);
  uint32_t observed = 0;
  std::memcpy(&observed, page.data + 0x80, sizeof(observed));
  EXPECT_EQ(observed, kValue);
  EXPECT_EQ(memory.read32(addr, kPid), kValue);
  EXPECT_EQ(memory.resolve_host_ptr(addr, kPid), page.data + 0x80);
  EXPECT_EQ(amdgpu::GpuMemoryTestAccess::rejected_identity_accesses(memory), 0u);
}

TEST(GpuMemoryTest, ZeroPassthroughAddressUsesFallbackStorage) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);

  constexpr uint32_t kValue = 0xc001d00d;
  memory.write32(0, kValue);

  EXPECT_EQ(memory.read32(0), kValue);
}

TEST(GpuMemoryTest, NullBackedPteDoesNotInvokeMappedCallback) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  memory.set_passthrough(true);
  constexpr uint32_t kPid = 7;
  constexpr uint64_t kAddr = 0x4000;
  constexpr uint32_t kValue = 0x12345678;

  KfdProcess process(kPid);
  process.page_table_[kAddr >> KfdProcess::kPageShift] = {};
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());

  ASSERT_EQ(memory.resolve_host_ptr(kAddr, kPid), nullptr);
  memory.write32(kAddr, kValue, kPid);
  EXPECT_EQ(memory.read32(kAddr, kPid), kValue);
}

TEST(GpuMemoryTest, RegisteredVmidBlockMissUsesClientMemory) {
  rocjitsu::test::LegacyGpuMemoryFixture memory("memory");
  constexpr uint32_t kPid = 7;
  constexpr size_t kMappingSize = KfdProcess::kPageSize * 2;

  void *raw_mapping =
      mmap(nullptr, kMappingSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(raw_mapping, MAP_FAILED);
  struct Mapping {
    uint8_t *data = nullptr;
    size_t size = 0;
    ~Mapping() {
      if (data) {
        munmap(data, size);
      }
    }
  } mapping{static_cast<uint8_t *>(raw_mapping), kMappingSize};

  for (size_t i = 0; i < kMappingSize; ++i) {
    mapping.data[i] = static_cast<uint8_t>((i * 17 + 3) & 0xff);
  }

  KfdProcess process(kPid);
  memory.register_process(kPid, &process.page_table_, &process.page_table_mutex_,
                          process.page_table_generation());
  memory.set_process_client_pid(kPid, getpid());

  constexpr size_t kAccessOffset = KfdProcess::kPageSize - 8;
  constexpr size_t kAccessSize = 32;
  const uint64_t addr = reinterpret_cast<uint64_t>(mapping.data + kAccessOffset);

  std::array<uint8_t, kAccessSize> actual{};
  memory.read_block(addr, std::span<uint8_t>(actual), kPid);
  EXPECT_TRUE(std::ranges::equal(actual, std::span(mapping.data + kAccessOffset, actual.size())));

  std::array<uint8_t, kAccessSize> replacement{};
  for (size_t i = 0; i < replacement.size(); ++i) {
    replacement[i] = static_cast<uint8_t>(0xa0 + i);
  }

  memory.write_block(addr, std::span<const uint8_t>(replacement), kPid);
  EXPECT_TRUE(
      std::ranges::equal(replacement, std::span(mapping.data + kAccessOffset, replacement.size())));
}

// Write-through scalar stores must use the store's VMID. Two page tables map
// the same GPU VA to different host pages; a store under VMID 7 followed by the
// no-op writeback_all(8) must land only in VMID 7's backing.
TEST(L1ScalarCacheVmidTest, WriteThroughStoreUsesStoreVmid) {
  constexpr uint32_t kVmidA = 7;
  constexpr uint32_t kVmidB = 8;
  constexpr uint64_t kSharedVa = 0x40000; // page-aligned, aliased across procs.
  constexpr uint32_t kStoreWord = 0xA5A5A5A5u;

  rocjitsu::test::LegacyGpuMemoryFixture mem("test.vram");

  // Two processes whose page tables map the same VA to different host buffers.
  KfdProcess proc_a(kVmidA);
  KfdProcess proc_b(kVmidB);
  alignas(4096) std::array<uint8_t, 4096> backing_a{};
  alignas(4096) std::array<uint8_t, 4096> backing_b{};
  proc_a.map_pages(kSharedVa, backing_a.data(), backing_a.size());
  proc_b.map_pages(kSharedVa, backing_b.data(), backing_b.size());
  mem.register_process(kVmidA, &proc_a.page_table_, &proc_a.page_table_mutex_,
                       proc_a.page_table_generation());
  mem.register_process(kVmidB, &proc_b.page_table_, &proc_b.page_table_mutex_,
                       proc_b.page_table_generation());

  amdgpu::L2Cache l2("test.l2");
  l2.set_backing_memory(&mem);
  l2.set_gpu_vm(&mem.gpu_vm());

  amdgpu::L1ScalarCache k_cache(&l2);
  k_cache.set_gpu_vm(&mem.gpu_vm());

  // Store a dword under VMID A. Write-through must publish it immediately
  // through VMID A's page table.
  k_cache.store(kSharedVa, /*num_dwords=*/1, &kStoreWord, kVmidA);
  EXPECT_EQ(mem.read32(kSharedVa, kVmidA), kStoreWord);
  EXPECT_NE(mem.read32(kSharedVa, kVmidB), kStoreWord);

  // A writeback request from another process is harmless because K$ has no
  // dirty data to publish.
  k_cache.writeback_all(kVmidB);
  l2.flush_all();

  EXPECT_EQ(mem.read32(kSharedVa, kVmidA), kStoreWord)
      << "write-through store must remain in VMID A";
  EXPECT_NE(mem.read32(kSharedVa, kVmidB), kStoreWord)
      << "store must NOT leak into VMID B's address space";

  mem.unregister_process(kVmidA);
  mem.unregister_process(kVmidB);
}

} // namespace
