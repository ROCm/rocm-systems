/* Test stub: no-op anvil device ops for template coverage tests. */
#pragma once

#include <cstddef>
#include <cstdint>

#include "sdma_opcodes.h"

namespace sdma_anvil {

// Declared here; the single definition lives in anvil_stub_quiet_count.cpp
// because every TU that includes gin_anvil_sdma.h would otherwise emit one.
// test/CMakeLists.txt compiles IPC, Suite H and that TU -fgpu-rdc and
// device-links rccl-UnitTestsFixtures whenever ENABLE_ROCSHMEM_GIN is on.
extern __device__ unsigned long long g_sdmaStubQuietCount;
// When non-null, quiet() ORs g_sdmaStubMarkBitOnQuiet into it, simulating a put
// that rings its doorbell and marks dirty while Flush is draining.
extern __device__ uint64_t* g_sdmaStubMarkDirtyOnQuiet;
extern __device__ uint64_t g_sdmaStubMarkBitOnQuiet;
// When non-null, quiet() accumulates the dirty word as it is on entry into
// g_sdmaStubDirtyAtQuiet. Lets a test see whether Flush cleared a bit before or
// after draining it, which is what a concurrently flushing CTA would observe.
extern __device__ uint64_t* g_sdmaStubObserveDirtyOnQuiet;
extern __device__ unsigned long long g_sdmaStubDirtyAtQuiet;
// Entry count for quiet(). A racing Flush test waits on this so the second CTA
// starts only after the first is already inside quiet().
extern __device__ unsigned long long g_sdmaStubInQuiet;
// When non-zero, the first quieter spins until g_sdmaStubReleaseQuiet becomes
// non-zero, holding Flush mid-drain while another CTA races the same context.
extern __device__ int g_sdmaStubHoldQuiet;
extern __device__ int g_sdmaStubReleaseQuiet;

// Opt-in call log: with recordOnly set, put/putSignal/quiet append here and put/putSignal skip the copy.
enum SdmaStubOp : int { kSdmaStubPut = 1, kSdmaStubPutSignal = 2, kSdmaStubQuiet = 3, kSdmaStubPutSubWindow = 4 };

struct SdmaStubCall {
  SdmaStubOp op;
  void* dst;
  void* src;
  size_t size;  // bytes, or rectX for kSdmaStubPutSubWindow
  uint64_t* signal;
  int tag;  // SdmaQueueDeviceHandle::tag of the queue the call went to
  // kSdmaStubPutSubWindow geometry only.
  uint32_t rectY, rectZ;
  uint32_t dstPitch, srcPitch;
  uint64_t dstSlicePitch, srcSlicePitch;
};

constexpr int kSdmaStubLogCap = 8;

struct SdmaStubLog {
  bool recordOnly;
  unsigned int count;
  SdmaStubCall calls[kSdmaStubLogCap];
};

// Defined in anvil_stub_quiet_count.cpp next to g_sdmaStubQuietCount.
extern __device__ SdmaStubLog g_sdmaStubLog;

// Returns true in record-only mode (caller skips the copy); calls past kSdmaStubLogCap only bump count.
__device__ __forceinline__ bool sdmaStubRecord(SdmaStubOp op, void* dst, void* src, size_t size, uint64_t* signal,
                                               int tag) {
  if (!g_sdmaStubLog.recordOnly) {
    return false;
  }
  const unsigned int idx = atomicAdd(&g_sdmaStubLog.count, 1U);
  if (idx < static_cast<unsigned int>(kSdmaStubLogCap)) {
    g_sdmaStubLog.calls[idx] = SdmaStubCall{op, dst, src, size, signal, tag};
  }
  return true;
}

// quietTarget() returns writeIndex. isFlushed() reports busy for busyPolls polls, then checks whether the
// read index, readLag behind writeIndex, has reached the target. A zeroed handle has nothing in flight.
struct SdmaQueueDeviceHandle {
  int tag;
  unsigned long long writeIndex;
  unsigned long long readLag;
  unsigned long long busyPolls;
  unsigned long long polls;
};

struct SdmaQueueSingleProducerDeviceHandle {
  int tag;
};

__device__ __forceinline__ void memcpyDevice(void* dst, const void* src, size_t size) {
  if (dst == nullptr || src == nullptr || size == 0) return;
  auto* d = static_cast<char*>(dst);
  const auto* s = static_cast<const char*>(src);
  for (size_t i = 0; i < size; ++i) d[i] = s[i];
}

__device__ __forceinline__ void put(SdmaQueueDeviceHandle& handle, void* dst, void* src, size_t size) {
  if (sdmaStubRecord(kSdmaStubPut, dst, src, size, nullptr, handle.tag)) {
    return;
  }
  memcpyDevice(dst, src, size);
}

__device__ __forceinline__ void putSignal(SdmaQueueDeviceHandle& handle, void* dst, void* src, size_t size,
                                          uint64_t* signal) {
  if (sdmaStubRecord(kSdmaStubPutSignal, dst, src, size, signal, handle.tag)) {
    return;
  }
  memcpyDevice(dst, src, size);
}

// Mirrors the real anvil_device.hpp sub-window API (LINEAR_LARGE_SUB_WINDOW packet).
struct SubWindow {
  uint32_t rectX, rectY, rectZ;
  uint32_t srcPitch, dstPitch;
  uint64_t srcSlicePitch, dstSlicePitch;
};

__device__ __forceinline__ void putSubWindow(SdmaQueueDeviceHandle& handle, void* dst, const void* src,
                                             const SubWindow& w) {
  if (g_sdmaStubLog.recordOnly) {
    const unsigned int idx = atomicAdd(&g_sdmaStubLog.count, 1U);
    if (idx < static_cast<unsigned int>(kSdmaStubLogCap)) {
      SdmaStubCall c{kSdmaStubPutSubWindow, dst, const_cast<void*>(src), w.rectX, nullptr, handle.tag};
      c.rectY = w.rectY;
      c.rectZ = w.rectZ;
      c.dstPitch = w.dstPitch;
      c.srcPitch = w.srcPitch;
      c.dstSlicePitch = w.dstSlicePitch;
      c.srcSlicePitch = w.srcSlicePitch;
      g_sdmaStubLog.calls[idx] = c;
    }
    return;
  }
  for (uint32_t z = 0; z < w.rectZ; ++z) {
    for (uint32_t y = 0; y < w.rectY; ++y) {
      memcpyDevice(static_cast<char*>(dst) + z * w.dstSlicePitch + (size_t)y * w.dstPitch,
                   static_cast<const char*>(src) + z * w.srcSlicePitch + (size_t)y * w.srcPitch, w.rectX);
    }
  }
}

__device__ __forceinline__ void quiet(SdmaQueueDeviceHandle& handle) {
  sdmaStubRecord(kSdmaStubQuiet, nullptr, nullptr, 0, nullptr, handle.tag);
  atomicAdd(&g_sdmaStubQuietCount, 1ULL);
  const unsigned long long entry = atomicAdd(&g_sdmaStubInQuiet, 1ULL);
  uint64_t* observed = g_sdmaStubObserveDirtyOnQuiet;
  if (observed != nullptr) {
    atomicOr(&g_sdmaStubDirtyAtQuiet,
             static_cast<unsigned long long>(
               __scoped_atomic_load_n(observed, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)));
  }
  uint64_t* dirty = g_sdmaStubMarkDirtyOnQuiet;
  if (dirty != nullptr) {
    atomicOr(reinterpret_cast<unsigned long long*>(dirty),
             static_cast<unsigned long long>(g_sdmaStubMarkBitOnQuiet));
  }
  // Hold only the first quieter so a second CTA can race Flush without also
  // parking inside quiet() and deadlocking on the same release flag.
  if (g_sdmaStubHoldQuiet != 0 && entry == 0) {
    while (__scoped_atomic_load_n(&g_sdmaStubReleaseQuiet, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 0) {
    }
  }
}

__device__ __forceinline__ uint64_t quietTarget(SdmaQueueDeviceHandle& handle) {
  return handle.writeIndex;
}

__device__ __forceinline__ bool isFlushed(SdmaQueueDeviceHandle& handle, uint64_t upToIndex) {
  atomicAdd(&g_sdmaStubQuietCount, 1ULL);
  ++handle.polls;
  if (handle.busyPolls != 0) {
    --handle.busyPolls;
    return false;
  }
  return handle.writeIndex - handle.readLag >= upToIndex;
}

}  // namespace sdma_anvil
