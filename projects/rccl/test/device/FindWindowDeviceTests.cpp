/*************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Device tests for ncclFindWindow from coops in different parts of a wave, over a host-built window table (no comm).

#include <chrono>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "DeviceTestBase.hpp"
#include "../common/ProcessIsolatedTestRunner.hpp"

#include "nccl_device.h"

namespace RcclUnitTesting {
namespace {

constexpr int kEntriesPerTable = 32;
static_assert(sizeof(ncclDevCommWindowTable::entries) == kEntriesPerTable * sizeof(ncclDevCommWindowTable::Entry),
              "ncclDevCommWindowTable entry count changed");
constexpr int kTables = 2;
// The last table leaves its trailing entries empty, so the search must skip entries with base 0.
constexpr int kFilledInLastTable = 24;
// ncclFindWindow only compares addresses with the table, so the windows need not be mapped.
constexpr uintptr_t kFirstWindowBase = uintptr_t(1) << 40;
constexpr uintptr_t kWindowBytes = uintptr_t(1) << 20;
// Slot = table * kEntriesPerTable + entry. Entry 31 is found by the last lane of a 16- or 32-lane coop: lane 63 on top.
constexpr int kLookupSlots[] = {0, 15, 16, 31, kEntriesPerTable, kEntriesPerTable + kFilledInLastTable - 1};
// In the overlap layout this entry also covers slot 0, so two lanes of one coop find slot 0's address.
constexpr int kOverlapEntry = 2;

__host__ __device__ uintptr_t windowBase(int slot) {
  return kFirstWindowBase + uintptr_t(slot) * kWindowBytes;
}

// The last word of the window, so a lookup does not depend on hitting the base address.
__host__ __device__ const void* lookupAddress(int slot) {
  return reinterpret_cast<const void*>(windowBase(slot) + kWindowBytes - sizeof(uint64_t));
}

// ncclFindWindow returns the handle without dereferencing it, so any distinct non-null value works.
ncclWindow_t fakeWindow(int slot) {
  return reinterpret_cast<ncclWindow_t>(uintptr_t(0x1000) * uintptr_t(slot + 1));
}

ncclWindow_t unsetWindow() {
  return reinterpret_cast<ncclWindow_t>(~uintptr_t(0));
}

// Each case is a coop within one wave. Lanes outside it do not call ncclFindWindow.

// The whole wave. ncclCoopCoalesced maps any coop wider than a wave to this.
struct WaveCase {
  __host__ __device__ static bool participates(int, int) { return true; }
  __device__ static ncclWindow_t find(ncclDevComm_t const& comm, void const* ptr) {
    return ncclFindWindow(ncclCoopWarp(), comm, ptr);
  }
};

// The last 16 lanes of the wave: 48-63 on wave64.
struct LastTile16Case {
  __host__ __device__ static bool participates(int lane, int waveSize) { return lane >= waveSize - 16; }
  __device__ static ncclWindow_t find(ncclDevComm_t const& comm, void const* ptr) {
    return ncclFindWindow(ncclCoopTile<16>(), comm, ptr);
  }
};

// The upper half of the wave as a tile: 32-63 on wave64.
struct UpperHalfTileCase {
  __host__ __device__ static bool participates(int lane, int waveSize) { return lane >= waveSize / 2; }
  __device__ static ncclWindow_t find(ncclDevComm_t const& comm, void const* ptr) {
    return ncclFindWindow(ncclCoopTile<WARP_SIZE / 2>(), comm, ptr);
  }
};

// Every 16-lane tile of the wave searches at the same time, each on its own.
struct EveryTile16Case {
  __host__ __device__ static bool participates(int, int) { return true; }
  __device__ static ncclWindow_t find(ncclDevComm_t const& comm, void const* ptr) {
    return ncclFindWindow(ncclCoopTile<16>(), comm, ptr);
  }
};

// The upper half of the wave as ncclCoopLanes: 32-63 on wave64.
struct UpperHalfLanesCase {
  __host__ __device__ static bool participates(int lane, int waveSize) { return lane >= waveSize / 2; }
  __device__ static ncclWindow_t find(ncclDevComm_t const& comm, void const* ptr) {
    return ncclFindWindow(ncclCoopLanes(ncclCoopFullMask << (WARP_SIZE / 2)), comm, ptr);
  }
};

// Launched as one wave per block.
template <typename Case>
__global__ void kernelFindWindow(ncclDevComm_t comm, void const* ptr, ncclWindow_t* out) {
  const int lane = threadIdx.x;
  if (Case::participates(lane, WARP_SIZE)) out[lane] = Case::find(comm, ptr);
}

// Slots looked up by 16-lane tiles 0-3 at once. Tiles 1 and 3 find theirs in table 1 while tiles 0 and 2 hit in table
// 0, so a ballot that is not limited to the tile's own lanes hands tiles 1 and 3 a table 0 window.
struct TileSlots {
  int slot[4];
};
constexpr TileSlots kTileSlots = {{5, kEntriesPerTable + 3, 31, kEntriesPerTable + kFilledInLastTable - 1}};

__global__ void kernelFindWindowPerTile(ncclDevComm_t comm, TileSlots slots, ncclWindow_t* out) {
  const int lane = threadIdx.x;
  out[lane] = ncclFindWindow(ncclCoopTile<16>(), comm, lookupAddress(slots.slot[lane / 16]));
}

int deviceWaveSize() {
  int device = 0;
  int waveSize = 0;
  if (hipGetDevice(&device) != hipSuccess) return 0;
  if (hipDeviceGetAttribute(&waveSize, hipDeviceAttributeWarpSize, device) != hipSuccess) return 0;
  return waveSize;
}

// Two chained tables, the second partly filled. With overlap, entry kOverlapEntry also covers slot 0.
void uploadTables(DeviceBuffer<ncclDevCommWindowTable>& tables, bool overlap) {
  std::vector<ncclDevCommWindowTable> hostTables(kTables);
  for (int t = 0; t < kTables; ++t) {
    const bool last = t == kTables - 1;
    for (int e = 0; e < (last ? kFilledInLastTable : kEntriesPerTable); ++e) {
      const int slot = t * kEntriesPerTable + e;
      hostTables[t].entries[e] = {windowBase(slot), kWindowBytes, fakeWindow(slot)};
    }
    hostTables[t].next = last ? nullptr : tables.ptr + t + 1;
  }
  if (overlap) hostTables[0].entries[kOverlapEntry].base = windowBase(0);
  ASSERT_NO_FATAL_FAILURE(tables.copyFrom(hostTables));
}

// A miss walks off the end of the table list and faults, so each case runs in its own process.
template <typename Case>
void runFindWindowCase(const std::string& name, bool overlap = false) {
  RUN_ISOLATED_TESTS(
      ProcessIsolatedTestRunner::TestConfig(
          name,
          [overlap]() {
            const int waveSize = deviceWaveSize();
            ASSERT_TRUE(waveSize == 32 || waveSize == 64) << waveSize;

            DeviceBuffer<ncclDevCommWindowTable> tables(kTables);
            ASSERT_NO_FATAL_FAILURE(uploadTables(tables, overlap));
            ncclDevComm_t comm{};
            comm.windowTable = tables.ptr;

            // With two matches, ncclFindWindow returns the one its lowest matching lane found: entry 0.
            std::vector<int> slots(std::begin(kLookupSlots), std::end(kLookupSlots));
            if (overlap) slots = {0};

            DeviceBuffer<ncclWindow_t> out(waveSize);
            for (const int slot : slots) {
              ASSERT_NO_FATAL_FAILURE(out.copyFrom(std::vector<ncclWindow_t>(waveSize, unsetWindow())));
              kernelFindWindow<Case><<<1, waveSize>>>(comm, lookupAddress(slot), out.ptr);
              ASSERT_EQ(hipGetLastError(), hipSuccess) << "slot " << slot;
              ASSERT_EQ(hipDeviceSynchronize(), hipSuccess) << "slot " << slot;

              const std::vector<ncclWindow_t> found = out.copyTo();
              for (int lane = 0; lane < waveSize; ++lane) {
                const ncclWindow_t expected = Case::participates(lane, waveSize) ? fakeWindow(slot) : unsetWindow();
                EXPECT_EQ(found[lane], expected) << "slot " << slot << ", lane " << lane;
              }
            }
          })
          .withTimeout(std::chrono::seconds(60))
          .withNumGpus(1));
}

class FindWindowDeviceTest : public DeviceTestBase {};

TEST_F(FindWindowDeviceTest, WholeWave) {
  runFindWindowCase<WaveCase>("FindWindowDeviceTest.WholeWave");
}

TEST_F(FindWindowDeviceTest, LastTile16) {
  runFindWindowCase<LastTile16Case>("FindWindowDeviceTest.LastTile16");
}

TEST_F(FindWindowDeviceTest, UpperHalfTile) {
  runFindWindowCase<UpperHalfTileCase>("FindWindowDeviceTest.UpperHalfTile");
}

TEST_F(FindWindowDeviceTest, EveryTile16) {
  runFindWindowCase<EveryTile16Case>("FindWindowDeviceTest.EveryTile16");
}

TEST_F(FindWindowDeviceTest, Tile16sLookUpDifferentWindows) {
  RUN_ISOLATED_TESTS(ProcessIsolatedTestRunner::TestConfig("FindWindowDeviceTest.Tile16sLookUpDifferentWindows", []() {
                       const int waveSize = deviceWaveSize();
                       ASSERT_TRUE(waveSize == 32 || waveSize == 64) << waveSize;

                       DeviceBuffer<ncclDevCommWindowTable> tables(kTables);
                       ASSERT_NO_FATAL_FAILURE(uploadTables(tables, false));
                       ncclDevComm_t comm{};
                       comm.windowTable = tables.ptr;

                       DeviceBuffer<ncclWindow_t> out(waveSize);
                       ASSERT_NO_FATAL_FAILURE(out.copyFrom(std::vector<ncclWindow_t>(waveSize, unsetWindow())));
                       kernelFindWindowPerTile<<<1, waveSize>>>(comm, kTileSlots, out.ptr);
                       ASSERT_EQ(hipGetLastError(), hipSuccess);
                       ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

                       const std::vector<ncclWindow_t> found = out.copyTo();
                       for (int lane = 0; lane < waveSize; ++lane) {
                         EXPECT_EQ(found[lane], fakeWindow(kTileSlots.slot[lane / 16])) << "lane " << lane;
                       }
                     })
                       .withTimeout(std::chrono::seconds(60))
                       .withNumGpus(1));
}

TEST_F(FindWindowDeviceTest, OverlapWholeWave) {
  runFindWindowCase<WaveCase>("FindWindowDeviceTest.OverlapWholeWave", true);
}

TEST_F(FindWindowDeviceTest, OverlapUpperHalfTile) {
  runFindWindowCase<UpperHalfTileCase>("FindWindowDeviceTest.OverlapUpperHalfTile", true);
}

TEST_F(FindWindowDeviceTest, UpperHalfLanes) {
  // Gated in the parent: a GTEST_SKIP() in the isolated child is reported as a pass.
  if (deviceWaveSize() == 64) {
    GTEST_SKIP() << "TODO(AICOMRCCL-4284): ncclCoopLanes::thread_rank() is wrong in wave64 lanes 32-63.";
  }
  runFindWindowCase<UpperHalfLanesCase>("FindWindowDeviceTest.UpperHalfLanes");
}

}  // namespace
}  // namespace RcclUnitTesting
