// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file xcd_fanout_kfd_test.cpp
/// @brief XCD fan-out driven through the KFD ioctl surface rather than a
/// directly registered test queue.
///
/// Every other fan-out regression registers an AqlQueue straight against a
/// command processor: vmid 0, no process page table, and a kernel that touches
/// no private memory. This brings the driver up instead, creates a compute queue
/// through CREATE_QUEUE -- the path that sets ComputeQueueConfig::xcd_fanout -- and
/// dispatches a kernel that really does spill, behind a real process page table.
///
/// The queue supplies the scratch metadata that ROCr would publish, and the
/// kernel spills through the target's physical XCC/SE/scoreboard addressing.
/// Runtime queues must not allocate through the simulator's synthetic fallback.

#include "config_test_util.h"
#include "test_paths.h"

#include "rocjitsu/code/executable.h"
#include "rocjitsu/code/kernel_descriptor_abi.h"
#include "rocjitsu/config/config_loader.h"
#include "rocjitsu/isa/arch/amdgpu/generated/shared/isa_properties.h"
#include "rocjitsu/kmd/linux/kfd_ioctl_utils.h"
#include "rocjitsu/kmd/linux/linux_kfd.h"
#include "rocjitsu/kmd/linux/simulated_kfd.h"
#include "rocjitsu/vm/amdgpu/command_processor.h"
#include "rocjitsu/vm/amdgpu/gpu_memory.h"
#include "rocjitsu/vm/soc.h"
#include "rocjitsu/vm/virtual_machine.h"

#include "simdojo/sim/simulation.h"
#include "simdojo/sim/topology.h"

#include "rocjitsu/base/rj_compiler.h"
RJ_DIAGNOSTIC_PUSH
RJ_DIAGNOSTIC_IGNORE_PEDANTIC
#include "hsa/amd_hsa_queue.h"
#include "hsa/hsa.h"
RJ_DIAGNOSTIC_POP

#include <gtest/gtest.h>

#include <sys/mman.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <thread>
#include <vector>

#ifdef HAS_DEVICE_KERNELS

namespace {

using namespace rocjitsu;

using test::kernel_path;

constexpr uint32_t kWavefrontSize = 64;

/// Driver, VM and engine brought up together, with the engine driven on its own
/// thread so the doorbell poll thread has something to hand packets to.
struct KfdFanoutFixture {
  config::LoadedConfig loaded;
  std::unique_ptr<simdojo::SimulationEngine> engine;
  SoC *soc = nullptr;
  amdgpu::GpuMemory *memory = nullptr;
  SimulatedKfd *driver = nullptr;
  std::thread sim_thread;

  void initialize(const std::string &config_path) {
    util::StringDiagnostic admission_diagnostic;
    ASSERT_TRUE(test::load_valid_config(config_path, loaded));
    // Both taken before take_root(): the loader owns the tree until then, and
    // its accessors stop resolving once ownership has moved out.
    soc = loaded.soc();
    memory = loaded.memory();
    auto root = loaded.take_root();
    // No tick budget, and hold the engine open until a primary says otherwise:
    // work arrives from the doorbell poll thread, not from a pre-seeded queue.
    loaded.engine_config.max_ticks = 0;
    loaded.engine_config.await_primaries = true;
    // This fixture installs no partition policy, so pin one worker rather than
    // taking the config's default of one partition per XCD.
    loaded.engine_config.num_threads = 1;
    engine = std::make_unique<simdojo::SimulationEngine>(loaded.engine_config);

    auto soc_root = std::unique_ptr<SoC>(static_cast<SoC *>(root.release()));
    auto vm = std::make_unique<VirtualMachine>(std::move(soc_root));
    driver = vm->driver();
    engine->topology().set_root(std::move(vm));
    ASSERT_TRUE(loaded.wire_links(engine->topology(), admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    soc->wire_backing(engine->topology());
    ASSERT_TRUE(engine->create(admission_diagnostic.emitter()).succeeded())
        << admission_diagnostic.message();
    engine->register_as_primary();
  }

  void start() {
    sim_thread = std::thread([this] { engine->run(); });
  }

  ~KfdFanoutFixture() {
    if (sim_thread.joinable()) {
      engine->request_exit("test finished");
      sim_thread.join();
    }
    if (driver) {
      driver->close();
    }
  }
};

// One registration covers everything the dispatch touches. Page-aligned and
// page-granular because the process page table maps pages, not objects: a buffer
// sharing a page with something unmapped would be a mapping hazard rather than a
// property of the code under test.
constexpr size_t kPage = 4096;
constexpr size_t kImageOffset = 0;
constexpr size_t kImageSize = 1u << 20;
constexpr size_t kOutOffset = kImageOffset + kImageSize;
constexpr size_t kOutSize = 128u << 10;
constexpr size_t kKernargOffset = kOutOffset + kOutSize;
constexpr size_t kRingOffset = kKernargOffset + kPage;
constexpr size_t kRingSize = 8192;
// The queue descriptor is a real amd_queue_t rather than a bare pair of
// pointers. The driver derives the descriptor base by subtracting
// offsetof(amd_queue_t, write_dispatch_id) from the write pointer it is given,
// so a write pointer that is not actually inside one aims the command
// processor's descriptor accesses at whatever happens to precede it.
constexpr size_t kQueueDescOffset = kRingOffset + kRingSize;
constexpr size_t kSignalOffset = kQueueDescOffset + kPage;
constexpr size_t kArenaSize = kSignalOffset + kPage;
static_assert(sizeof(amd_queue_t) <= kPage);

struct alignas(kPage) Arena {
  std::array<uint8_t, kArenaSize> bytes;
};

// A queue-owned scratch allocation, partitioned into physical XCC/SE slots.
// SET_SCRATCH_BACKING_VA reserves a process address; amd_queue_t publishes the
// allocation actually owned by this queue. The base is 64 KiB aligned.
constexpr size_t kScratchAlign = 1u << 16;
constexpr size_t kScratchSize = 8u << 20;
struct alignas(kScratchAlign) ScratchArena {
  std::array<uint8_t, kScratchSize> bytes;
};

/// Satisfies load_to_memory()'s Memory concept by copying into the arena.
///
/// The arena is mapped 1:1, so a segment's load address is also its host
/// address and the loaded image is reachable at the dispatch's vmid rather than
/// only at vmid 0, where GpuMemory::load_image() would have put it.
struct HostImageLoader {
  uint8_t *base;
  size_t size;
  bool ok = true;

  void load_image(const uint8_t *src, size_t n, uint64_t addr) {
    const uint64_t offset = addr - reinterpret_cast<uint64_t>(base);
    if (offset > size || n > size - offset) {
      ok = false;
      return;
    }
    std::memcpy(base + offset, src, n);
  }
};

/// Register a host buffer with the driver so the GPU can reach it.
///
/// This fixture chooses the host pointer as its GPU VA so the test can seed
/// and read back memory directly. USERPTR does not require equal addresses.
bool map_userptr(SimulatedKfd *driver, uint32_t pid, uint32_t gpu_id, void *host, size_t size) {
  kfd_ioctl_alloc_memory_of_gpu_args alloc{};
  alloc.va_addr = reinterpret_cast<uint64_t>(host);
  alloc.mmap_offset = reinterpret_cast<uint64_t>(host);
  alloc.size = size;
  alloc.gpu_id = gpu_id;
  alloc.flags = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
  if (driver->ioctl(pid, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &alloc) != 0) {
    return false;
  }

  kfd_ioctl_map_memory_to_gpu_args map{};
  map.handle = alloc.handle;
  map.n_devices = 1;
  map.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id);
  return driver->ioctl(pid, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &map) == 0 && map.n_success == 1;
}

/// One target's run of scratch_spill_probe through the KFD queue path.
struct PrivateMemoryCase {
  const char *config;
  const char *kernel_file;
  rj_code_target_id_t target;
  uint32_t gpu_id;
  uint32_t xcds;
  uint32_t workgroups;
  uint32_t workgroup_size;
  // COMPUTE_TMPRING_SIZE.WAVES: scratch slots published by the queue.
  uint32_t scratch_waves;
  // Targets without architected flat scratch address private memory through
  // the queue's scratch buffer resource descriptor.
  bool buffer_scratch = false;
};

void run_private_memory_kernel(const PrivateMemoryCase &c) {
  const uint32_t grid_items = c.workgroups * c.workgroup_size;
  ASSERT_LE(grid_items * sizeof(uint32_t), kOutSize);

  Executable exec(kernel_path(c.kernel_file));
  ASSERT_TRUE(exec.is_valid()) << "Failed to load " << c.kernel_file << ".o";
  auto *co = exec.code_object(c.target, 0);
  ASSERT_NE(co, nullptr);

  KfdFanoutFixture fx;
  ASSERT_NO_FATAL_FAILURE(fx.initialize(test::config_path(c.config)));
  ASSERT_NE(fx.soc, nullptr);
  ASSERT_EQ(fx.soc->num_xcds(), c.xcds);
  fx.driver->setup_topology(fx.loaded.device, c.xcds);
  ASSERT_GE(fx.driver->open(), 0);
  const uint32_t pid = fx.driver->open_process();
  ASSERT_NE(pid, 0u);

  // Reserve the process scratch aperture. The queue publishes ownership and
  // its physical slot geometry separately below, as ROCr does.
  static ScratchArena scratch_arena{};
  std::memset(scratch_arena.bytes.data(), 0, scratch_arena.bytes.size());
  ASSERT_TRUE(map_userptr(fx.driver, pid, c.gpu_id, scratch_arena.bytes.data(),
                          scratch_arena.bytes.size()));
  const auto scratch_pool_va = reinterpret_cast<uint64_t>(scratch_arena.bytes.data());
  ASSERT_EQ(scratch_pool_va % kScratchAlign, 0u);
  kfd_ioctl_set_scratch_backing_va_args scratch{};
  scratch.gpu_id = c.gpu_id;
  scratch.va_addr = scratch_pool_va >> 16;
  ASSERT_EQ(fx.driver->ioctl(pid, AMDKFD_IOC_SET_SCRATCH_BACKING_VA, &scratch), 0);

  // One page-aligned arena, mapped into the process in a single registration.
  // Everything the dispatch touches lives in it, so every GPU VA below resolves
  // through the process page table -- which is the whole point of running this
  // through KFD rather than against a directly registered queue.
  static Arena arena{};
  std::memset(arena.bytes.data(), 0, arena.bytes.size());
  ASSERT_TRUE(map_userptr(fx.driver, pid, c.gpu_id, arena.bytes.data(), arena.bytes.size()));

  auto *image = arena.bytes.data() + kImageOffset;
  auto *out = reinterpret_cast<uint32_t *>(arena.bytes.data() + kOutOffset);
  auto *ring = arena.bytes.data() + kRingOffset;
  auto *queue_desc = reinterpret_cast<amd_queue_t *>(arena.bytes.data() + kQueueDescOffset);
  auto *signal = reinterpret_cast<uint64_t *>(arena.bytes.data() + kSignalOffset);
  constexpr uint32_t kSignalValueIndex = 1; // amd_signal_t::value, 8 bytes in.
  constexpr uint64_t kInitialSignal = 1;

  // Load the code object into the arena rather than into GpuMemory at vmid 0:
  // the command processor fetches kernel code at the dispatch's own vmid.
  HostImageLoader loader{image, kImageSize};
  co->load_to_memory(&loader, reinterpret_cast<uint64_t>(image));
  ASSERT_TRUE(loader.ok) << "the code object does not fit the arena's image window";
  const uint64_t kernel_object =
      reinterpret_cast<uint64_t>(image) + co->kernel_descriptor_offset("scratch_spill_probe");
  ASSERT_NE(kernel_object, reinterpret_cast<uint64_t>(image));

  // The premise of the whole test: without a private segment the dispatch never
  // reaches the scratch path at all.
  using namespace rocjitsu::amdhsa;
  kernel_descriptor_t kd{};
  std::memcpy(&kd, reinterpret_cast<const void *>(kernel_object), sizeof(kd));
  ASSERT_GT(kd.private_segment_fixed_size, 0u)
      << "scratch_spill_probe was compiled without private memory";

  struct Kernarg {
    uint64_t out;
    uint32_t n;
    uint32_t workgroup_size;
  };
  auto *kernarg = reinterpret_cast<Kernarg *>(arena.bytes.data() + kKernargOffset);
  *kernarg = Kernarg{reinterpret_cast<uint64_t>(out), grid_items, c.workgroup_size};
  std::atomic_ref<uint64_t>(signal[kSignalValueIndex]).store(kInitialSignal);

  // The doorbell page has to come from the driver: CREATE_QUEUE hands back an
  // offset into it, and the command processor only polls a queue whose doorbell
  // base has been published.
  const long page = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(page, 0);
  const auto doorbell_page_size = static_cast<size_t>(page);
  void *doorbell_page =
      fx.driver->mmap(pid, nullptr, doorbell_page_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                      static_cast<off_t>(KFD_MMAP_TYPE_DOORBELL | kfd_mmap_gpu_id(c.gpu_id)));
  ASSERT_NE(doorbell_page, MAP_FAILED);

  kfd_ioctl_create_queue_args create{};
  create.gpu_id = c.gpu_id;
  create.queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
  create.ring_base_address = reinterpret_cast<uint64_t>(ring);
  create.ring_size = static_cast<uint32_t>(kRingSize);
  create.read_pointer_address = reinterpret_cast<uint64_t>(&queue_desc->read_dispatch_id);
  queue_desc->scratch_backing_memory_location = scratch_pool_va;
  const uint64_t wave_stride =
      ((uint64_t{kd.private_segment_fixed_size} * kWavefrontSize + 1023) / 1024) * 1024;
  ASSERT_LE(wave_stride * c.scratch_waves * c.xcds, kScratchSize);
  // CDNA WAVES counts all SE slots in one XCC; WAVESIZE uses 1 KiB units.
  const uint32_t scratch_granule = isa_properties(fx.soc->arch()).compute_tmpring_wavesize_granule;
  queue_desc->compute_tmpring_size =
      c.scratch_waves | (static_cast<uint32_t>(wave_stride / scratch_granule) << 12);
  if (c.buffer_scratch) {
    // The GFX9 V# ROCr publishes (AqlQueue::InitScratchSRD): swizzled, 4-byte
    // elements, index stride 64, ADD_TID_ENABLE, UINT/32 format, XYZW select.
    queue_desc->scratch_resource_descriptor[0] = static_cast<uint32_t>(scratch_pool_va);
    queue_desc->scratch_resource_descriptor[1] =
        static_cast<uint32_t>(scratch_pool_va >> 32) | (1u << 31);
    queue_desc->scratch_resource_descriptor[2] =
        static_cast<uint32_t>(wave_stride * c.scratch_waves * c.xcds);
    queue_desc->scratch_resource_descriptor[3] = 0x00ea4facu;
  }
  create.write_pointer_address = reinterpret_cast<uint64_t>(&queue_desc->write_dispatch_id);
  create.queue_percentage = 100;
  ASSERT_EQ(fx.driver->ioctl(pid, AMDKFD_IOC_CREATE_QUEUE, &create), 0);

  // A compute queue created this way is replicated onto every XCD; without that
  // the dispatch would never fan out and there would be no race for the pool.
  size_t registered = 0;
  for (uint32_t xi = 0; xi < c.xcds; ++xi) {
    registered += fx.soc->xcd(xi)->command_processor()->registered_queue_count_for_test();
  }
  ASSERT_EQ(registered, c.xcds) << "the compute queue did not fan out across the XCDs";

  fx.start();

  hsa_kernel_dispatch_packet_t pkt{};
  pkt.header = HSA_PACKET_TYPE_KERNEL_DISPATCH |
               (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
               (HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  pkt.setup = 1;
  pkt.workgroup_size_x = static_cast<uint16_t>(c.workgroup_size);
  pkt.workgroup_size_y = 1;
  pkt.workgroup_size_z = 1;
  pkt.grid_size_x = grid_items;
  pkt.grid_size_y = 1;
  pkt.grid_size_z = 1;
  pkt.private_segment_size = kd.private_segment_fixed_size;
  pkt.kernel_object = kernel_object;
  pkt.kernarg_address = kernarg;
  pkt.completion_signal.handle = reinterpret_cast<uint64_t>(signal);
  std::memcpy(ring, &pkt, sizeof(pkt));

  // Publish the packet, then ring the doorbell the driver gave us.
  std::atomic_ref<uint64_t>(const_cast<uint64_t &>(queue_desc->write_dispatch_id))
      .store(1, std::memory_order_release);
  auto *doorbell = reinterpret_cast<uint64_t *>(static_cast<char *>(doorbell_page) +
                                                (create.doorbell_offset % doorbell_page_size));
  std::atomic_ref<uint64_t>(*doorbell).store(1, std::memory_order_release);

  // Wait on the signal rather than on the engine: the dispatch retires when the
  // last XCD's share does, and only then is every result guaranteed visible.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (std::atomic_ref<uint64_t>(signal[kSignalValueIndex]).load(std::memory_order_acquire) !=
             kInitialSignal - 1 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  ASSERT_EQ(std::atomic_ref<uint64_t>(signal[kSignalValueIndex]).load(std::memory_order_acquire),
            kInitialSignal - 1)
      << "the fanned-out dispatch never completed";

  // The grid really was spread, or nothing above is about fan-out.
  auto counts = fx.soc->dispatched_workgroups_per_xcd();
  ASSERT_EQ(counts.size(), c.xcds);
  EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), uint64_t{0}), c.workgroups);
  for (uint32_t xi = 0; xi < c.xcds; ++xi) {
    EXPECT_EQ(counts[xi], c.workgroups / c.xcds) << "xcd" << xi;
  }

  // Each work item sums its own 64 private slots, so the expected value depends
  // only on its global id -- and is wrong for any item whose slots were not
  // backed, or were repointed mid-flight by a second mapping of the pool.
  unsigned mismatches = 0;
  uint32_t first_bad = 0;
  for (uint32_t gid = 0; gid < grid_items; ++gid) {
    constexpr uint32_t kSlots = 64;
    uint32_t expected = 0;
    for (uint32_t i = 0; i < kSlots; ++i) {
      expected += gid * kSlots + ((gid + i) % kSlots);
    }
    if (out[gid] != expected) {
      if (mismatches == 0) {
        first_bad = gid;
      }
      ++mismatches;
    }
  }
  EXPECT_EQ(mismatches, 0u) << mismatches << " work items read back the wrong private data, first "
                            << "at gid " << first_bad << " (workgroup "
                            << first_bad / c.workgroup_size << ", xcd "
                            << (first_bad / c.workgroup_size) % c.xcds << ")";
}

// A fanned-out dispatch of a kernel that spills to private memory, submitted
// through the KFD queue-creation path so it runs behind a real process page
// table.
//
// The claim FanoutSizesScratchForTheWholeGridNotOneShare cannot make. That one
// records what the allocator is *asked* for, with a kernel that never touches
// scratch, so it pins the arithmetic and nothing else. Here the shares actually
// spill and read back, and the value each work item produces depends only on its
// own global id -- so a wave landing on someone else's slot, or off the end of
// the pool, changes the answer. The high-index workgroups are the interesting
// ones: their slots are at the far end of a pool sized for the whole grid, which
// is precisely the region a share-sized pool would not cover.
TEST(XcdFanoutKfdTest, FanoutRunsAPrivateMemoryKernelAcrossEveryXcd) {
  // One workgroup per XCD gives every peer an equal share while retaining the
  // high-rank grid-wide scratch slots that expose a mistakenly share-sized pool.
  run_private_memory_kernel({.config = "gfx950_mi350x.json",
                             .kernel_file = "scratch_spill_probe",
                             .target = ROCJITSU_CODE_TARGET_GFX950,
                             .gpu_id = 38144,
                             .xcds = 8,
                             .workgroups = 8,
                             .workgroup_size = kWavefrontSize,
                             .scratch_waves = 4});
}

// The same probe on CDNA2, which has no architected flat scratch. The compiler
// spills through the private buffer V# and the prologue adds a per-wave byte
// offset SGPR to its base, so this is the path where every wave landing on wave
// 0's slot corrupts the others' private data (#14760). The register-ABI test in
// xcd_distribution_test.cpp checks the offsets with an s_endpgm kernel; this
// one checks that several waves sharing a compute unit really read back their
// own spills.
TEST(XcdFanoutKfdTest, Cdna2BufferScratchKeepsEveryWavesPrivateData) {
  run_private_memory_kernel({.config = "gfx90a_mi210_kmd.json",
                             .kernel_file = "scratch_spill_probe_gfx90a",
                             .target = ROCJITSU_CODE_TARGET_GFX90A,
                             .gpu_id = 50149,
                             .xcds = 1,
                             .workgroups = 4,
                             .workgroup_size = 4 * kWavefrontSize,
                             .scratch_waves = 256,
                             .buffer_scratch = true});
}

} // namespace

#endif // HAS_DEVICE_KERNELS
