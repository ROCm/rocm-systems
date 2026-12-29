// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

// Section "memory_pool": VA-API memory pool: lookup, idle/busy state, eviction,
// release.
#include "coverage_extended.h"
#include "internals.h"

void Section_memory_pool() {
  RocJpegVaapiMemoryPool pool;
  pool.SetPoolSize(1);
  pool.SetVaapiDisplay(nullptr);
  CHECK(!pool.FindSurfaceId(42));
  HipInteropDeviceMem hm{};
  CHECK(pool.GetHipInteropMem(42, hm) != ROCJPEG_STATUS_SUCCESS);
  CHECK(!pool.SetSurfaceAsIdle(42));
  RocJpegVaapiMemPoolEntry e{};
  e.image_width = 64;
  e.image_height = 64;
  e.entry_status = kIdle;
  for (uint32_t i = 0; i < 4; i++) { // the pool is over its target from the
                                     // second entry: idle entries are evicted
    e.image_width = 64 + i * 8;
    CHECK(pool.AddPoolEntry(VA_FOURCC_NV12, e) == ROCJPEG_STATUS_SUCCESS);
    ANY(pool.AddPoolEntry(VA_FOURCC_444P, e));
  }
  CHECK(pool.GetTotalMemPoolSize() > 0);
  ANY(pool.GetEntry(VA_FOURCC_NV12, 64, 64, 1));
  ANY(pool.GetEntry(VA_FOURCC_NV12, 9999, 9999, 1));
  ANY(pool.GetEntry(VA_FOURCC_YUY2, 64, 64, 1));
  ANY(pool.GetEntry(0xDEADBEEF, 64, 64, 1));
  RocJpegVaapiMemPoolEntry busy = e;
  busy.entry_status = kBusy;
  busy.va_surface_ids = {7};
  busy.surface_status = {kBusy};
  busy.hip_interops.resize(1);
  // a non-null mapped pointer: GetHipInteropMem then returns it instead of
  // importing a real VA surface, and the eviction / release paths take their
  // hipFree error branches on this bogus pointer
  busy.hip_interops[0].hip_mapped_device_mem = reinterpret_cast<uint8_t *>(0x1);
  CHECK(pool.AddPoolEntry(VA_FOURCC_Y800, busy) == ROCJPEG_STATUS_SUCCESS);
  CHECK(pool.FindSurfaceId(7));
  CHECK(pool.GetHipInteropMem(7, hm) == ROCJPEG_STATUS_SUCCESS);
  CHECK(pool.SetSurfaceAsIdle(7));
  CHECK(
      pool.SetSurfaceAsIdle(7)); // already idle: still found, status unchanged
  // no real VA surfaces exist in a unit test: drop the fake id so the eviction
  // does not call into libva
  for (auto &kv : pool.mem_pool_)
    for (auto &en : kv.second)
      en.va_surface_ids.clear();
  CHECK(pool.AddPoolEntry(VA_FOURCC_Y800, busy) ==
        ROCJPEG_STATUS_SUCCESS); // evicts the entry that just went idle
  for (auto &kv : pool.mem_pool_)
    for (auto &en : kv.second)
      en.va_surface_ids.clear(); // as above, before the release
  pool.ReleaseResources();
}
