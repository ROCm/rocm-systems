/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// Host-driven SDMA atomic increments. See gin_anvil_sdma_host_inc.h.
//
// Anvil's own submit path (anvil_device.hpp) is device code: a kernel reserves ring space with a
// device-scope CAS, stores the packet dwords, then writes wptr and the doorbell. This file does
// the same job from the host, single producer per context:
//
//   1. write the packets into the ring (queueBuf, host-accessible, uncached),
//   2. flush those writes to the GPU,
//   3. publish the new write pointer (wptr),
//   4. ring the doorbell with the same value.
//
// All indices are byte offsets that only grow; the ring offset is index % SDMA_QUEUE_SIZE. Every
// packet is sizeof(SDMA_PKT_ATOMIC) = 32 bytes and SDMA_QUEUE_SIZE is a multiple of 32, so a
// packet never straddles the end of the ring and no NOP padding is needed.
//
// The queue is created with AnvilLib::connectRemotePeer under a private key. That is the one
// public entry that gives a queue no local peer shares; this context is its only writer, which
// is required because the host protocol below does not coordinate with the device-side
// cachedWptr/committedWptr.

#ifdef ENABLE_ROCSHMEM_GIN

#include "gin/gin_anvil_sdma_host_inc.h"
#include "gin/gin_anvil_sdma_factory.h"

#include "sdma/anvil.hpp"
#include "nccl_device/gin/anvil_sdma/sdma/sdma_opcodes.h"
#include "nccl_device/gin/anvil_sdma/sdma/sdma_pkt_struct.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <mutex>
#include <set>
#include <thread>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include "debug.h"

namespace {

constexpr size_t kPacketBytes = sizeof(SDMA_PKT_ATOMIC);
constexpr size_t kPacketDwords = kPacketBytes / sizeof(uint32_t);
constexpr uint64_t kRingBytes = sdma_anvil::SDMA_QUEUE_SIZE;
// One doorbell per chunk. 4096 packets = 128 KiB = 1/8 of the ring, so a chunk always fits once
// the engine has drained at most 7/8 of what is in flight.
constexpr size_t kMaxPacketsPerChunk = 4096;
// Bound on any single wait for ring space, so a wedged engine fails the call instead of hanging.
constexpr auto kRingSpaceTimeout = std::chrono::seconds(10);

static_assert(kPacketBytes == 32, "SDMA_PKT_ATOMIC is 8 dwords");
static_assert(kRingBytes % kPacketBytes == 0, "a packet must never straddle the ring end");
static_assert(kMaxPacketsPerChunk * kPacketBytes <= kRingBytes, "a chunk must fit in the ring");

// Key of this context's private queue in AnvilLib's remote-peer map, one per device. The tag keeps
// it apart from the hash-mixed keys ginAnvilRemotePeerKey makes; create() also refuses a key that
// already holds a queue, so a collision fails instead of sharing a ring.
constexpr uint64_t kPeerKeyTag = 0x484F53545F494E43ull;  // "HOST_INC"

uint64_t peerKeyFor(int deviceId) { return kPeerKeyTag ^ (static_cast<uint64_t>(deviceId) << 56); }

// Contexts and gin_anvil_sdma_create's queues live in the same Anvil singleton, whose maps are not thread-safe, so
// both take gin_anvil_sdma_anvil_mutex() around their Anvil calls.
std::set<int> g_devicesInUse;  // one context per device; guarded by gin_anvil_sdma_anvil_mutex()

inline void cpuRelax() {
#if defined(__x86_64__)
  _mm_pause();
#else
  std::this_thread::yield();
#endif
}

// Orders everything written to the ring before whatever is stored next (wptr, doorbell). The ring
// is uncached device memory behind the BAR, so compiler ordering is not enough: drain the CPU's
// write-combining buffers too.
inline void fenceWrites() {
#if defined(__x86_64__)
  _mm_sfence();
#endif
  __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

SDMA_PKT_ATOMIC makeAtomicAdd64(uint64_t* addr, uint64_t value) {
  SDMA_PKT_ATOMIC p = {};
  p.HEADER_UNION.op = SDMA_OP_ATOMIC;
  p.HEADER_UNION.operation = SDMA_ATOMIC_ADD64;
  p.ADDR_LO_UNION.addr_31_0 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(addr));
  p.ADDR_HI_UNION.addr_63_32 = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(addr) >> 32);
  p.SRC_DATA_LO_UNION.src_data_31_0 = static_cast<uint32_t>(value);
  p.SRC_DATA_HI_UNION.src_data_63_32 = static_cast<uint32_t>(value >> 32);
  return p;
}

}  // namespace

struct gin_anvil_sdma_host_inc_opaque {
  int deviceId = -1;
  uint64_t peerKey = 0;
  // Mapped by KFD for this process. Copied out of the queue's device handle, whose fields are
  // plain pointers valid on the host as well as on the GPU.
  volatile uint32_t* ring = nullptr;
  volatile uint64_t* rptr = nullptr;      // read index, written by the engine (bytes)
  volatile uint64_t* wptr = nullptr;      // write index, written by us (bytes)
  volatile uint64_t* doorbell = nullptr;  // MMIO, written by us after wptr
  uint64_t nextWptr = 0;                  // our copy of the write index; only ever grows
  std::mutex mu;                          // serialises submit/wait on this context
};

namespace {

// Restores the caller's current device. Queue allocations (hipMalloc in SdmaQueue's ctor) land on
// the current device, and the factory relies on the caller having set it, so do that explicitly.
class DeviceGuard {
 public:
  explicit DeviceGuard(int dev) {
    ok_ = hipGetDevice(&prev_) == hipSuccess && hipSetDevice(dev) == hipSuccess;
  }
  ~DeviceGuard() {
    if (ok_) (void)hipSetDevice(prev_);
  }
  bool ok() const { return ok_; }

 private:
  int prev_ = 0;
  bool ok_ = false;
};

// True once the engine has consumed every packet before `ticket`.
inline bool consumed(const gin_anvil_sdma_host_inc_opaque* h, uint64_t ticket) {
  return __atomic_load_n(h->rptr, __ATOMIC_ACQUIRE) >= ticket;
}

// Blocks until at least `bytes` of ring space is free. Caller holds h->mu.
bool waitForSpace(gin_anvil_sdma_host_inc_opaque* h, uint64_t bytes) {
  const auto deadline = std::chrono::steady_clock::now() + kRingSpaceTimeout;
  uint32_t spins = 0;
  while (h->nextWptr + bytes - __atomic_load_n(h->rptr, __ATOMIC_ACQUIRE) > kRingBytes) {
    if ((++spins & 0xFFF) == 0 && std::chrono::steady_clock::now() >= deadline) return false;
    cpuRelax();
  }
  return true;
}

}  // namespace

extern "C" int gin_anvil_sdma_host_inc_create(int device_id, gin_anvil_sdma_host_inc_t* out_handle) {
  if (out_handle == nullptr || device_id < 0) return -1;
  *out_handle = nullptr;

  std::lock_guard<std::mutex> lk(gin_anvil_sdma_anvil_mutex());
  if (g_devicesInUse.count(device_id)) {
    WARN("GIN anvil-sdma host-inc: a context for device %d already exists", device_id);
    return -1;
  }
  if (!sdma_anvil::initEndpoint()) {
    WARN("GIN anvil-sdma host-inc: Anvil SDMA init failed");
    return -1;
  }

  const uint64_t key = peerKeyFor(device_id);
  if (sdma_anvil::anvil.getRemotePeerQueue(key, 0) != nullptr) {
    WARN("GIN anvil-sdma host-inc: private queue key %#llx for device %d is already in use",
         static_cast<unsigned long long>(key), device_id);
    return -1;
  }

  DeviceGuard guard(device_id);
  if (!guard.ok()) {
    WARN("GIN anvil-sdma host-inc: cannot select HIP device %d", device_id);
    return -1;
  }
  // Anvil can throw (e.g. from the queue constructor). Report it as a failed create so the caller can fall back.
  bool connected = false;
  try {
    connected = sdma_anvil::anvil.connectRemotePeer(device_id, key, /*numChannels=*/1);
  } catch (const std::exception& e) {
    WARN("GIN anvil-sdma host-inc: SDMA queue creation on device %d failed: %s", device_id, e.what());
    return -1;
  }
  if (!connected) {
    WARN("GIN anvil-sdma host-inc: cannot create an SDMA queue on device %d", device_id);
    return -1;
  }
  sdma_anvil::SdmaQueue* q = sdma_anvil::anvil.getRemotePeerQueue(key, 0);
  if (q == nullptr || q->deviceHandle() == nullptr) {
    sdma_anvil::anvil.disconnectRemotePeer(key);
    return -1;
  }

  // The device handle holds the KFD-mapped queue resources. Fetch a host copy rather than adding
  // accessors to SdmaQueue (which is shared with rocSHMEM).
  sdma_anvil::SdmaQueueDeviceHandle dh{};
  if (hipMemcpy(&dh, q->deviceHandle(), sizeof(dh), hipMemcpyDeviceToHost) != hipSuccess ||
      dh.queueBuf == nullptr || dh.rptr == nullptr || dh.wptr == nullptr || dh.doorbell == nullptr) {
    WARN("GIN anvil-sdma host-inc: cannot read queue handle for device %d", device_id);
    sdma_anvil::anvil.disconnectRemotePeer(key);
    return -1;
  }

  auto* h = new gin_anvil_sdma_host_inc_opaque();
  h->deviceId = device_id;
  h->peerKey = key;
  h->ring = dh.queueBuf;
  h->rptr = reinterpret_cast<volatile uint64_t*>(dh.rptr);
  h->wptr = reinterpret_cast<volatile uint64_t*>(dh.wptr);
  h->doorbell = reinterpret_cast<volatile uint64_t*>(dh.doorbell);
  h->nextWptr = __atomic_load_n(h->wptr, __ATOMIC_ACQUIRE);
  if (h->nextWptr % kPacketBytes != 0) {
    // A fresh queue starts at 0. Anything else breaks the "never straddles the ring end" rule.
    WARN("GIN anvil-sdma host-inc: queue write index %llu is not %zu-byte aligned",
         static_cast<unsigned long long>(h->nextWptr), kPacketBytes);
    delete h;
    sdma_anvil::anvil.disconnectRemotePeer(key);
    return -1;
  }

  g_devicesInUse.insert(device_id);
  INFO(NCCL_INIT, "GIN anvil-sdma host-inc: device %d, queue on engine %u", device_id, q->engineId());
  *out_handle = h;
  return 0;
}

extern "C" void gin_anvil_sdma_host_inc_destroy(gin_anvil_sdma_host_inc_t handle) {
  if (handle == nullptr) return;
  {
    std::lock_guard<std::mutex> hl(handle->mu);
    const auto timeoutUs = std::chrono::duration_cast<std::chrono::microseconds>(kRingSpaceTimeout).count();
    if (gin_anvil_sdma_host_inc_wait(handle, handle->nextWptr, static_cast<uint64_t>(timeoutUs)) != 0) {
      WARN("GIN anvil-sdma host-inc: device %d queue did not drain before destroy", handle->deviceId);
    }
  }
  std::lock_guard<std::mutex> lk(gin_anvil_sdma_anvil_mutex());
  DeviceGuard guard(handle->deviceId);  // queue teardown frees device allocations
  sdma_anvil::anvil.disconnectRemotePeer(handle->peerKey);
  g_devicesInUse.erase(handle->deviceId);
  delete handle;
}

extern "C" int gin_anvil_sdma_host_inc_submit(gin_anvil_sdma_host_inc_t h, const gin_anvil_sdma_inc_t* incs,
                                              size_t n, uint64_t* out_ticket) {
  if (h == nullptr || (n > 0 && incs == nullptr)) return -1;

  // Validate everything first so a bad entry does not leave half a batch on the ring.
  for (size_t i = 0; i < n; ++i) {
    if (incs[i].gpu_addr == nullptr || (reinterpret_cast<uintptr_t>(incs[i].gpu_addr) & 7) != 0) {
      WARN("GIN anvil-sdma host-inc: entry %zu has a null or non-8-byte-aligned address", i);
      return -1;
    }
  }

  std::lock_guard<std::mutex> lk(h->mu);
  int ret = 0;
  size_t done = 0;
  while (done < n) {
    const size_t chunk = n - done < kMaxPacketsPerChunk ? n - done : kMaxPacketsPerChunk;
    const uint64_t bytes = chunk * kPacketBytes;
    if (!waitForSpace(h, bytes)) {
      WARN("GIN anvil-sdma host-inc: device %d ring did not drain", h->deviceId);
      ret = -1;
      break;
    }

    // 1. Packets into the ring.
    uint64_t pos = h->nextWptr;
    for (size_t i = 0; i < chunk; ++i, pos += kPacketBytes) {
      const SDMA_PKT_ATOMIC pkt = makeAtomicAdd64(incs[done + i].gpu_addr, incs[done + i].value);
      uint32_t dw[kPacketDwords];
      std::memcpy(dw, &pkt, kPacketBytes);
      volatile uint32_t* dst = h->ring + (pos % kRingBytes) / sizeof(uint32_t);
      for (size_t d = 0; d < kPacketDwords; ++d) dst[d] = dw[d];
    }
    const uint64_t newWptr = pos;

    // 2. Flush. The sfence/mfence drains write-combining; the read-back is a non-posted PCIe
    //    read, which cannot complete before the writes ahead of it, so the ring contents are
    //    visible to the engine before it can see a new write index.
    fenceWrites();
    (void)*(h->ring + ((newWptr - kPacketBytes) % kRingBytes) / sizeof(uint32_t));
    fenceWrites();

    // 3. Publish the write index, then 4. ring the doorbell with the same value.
    __atomic_store_n(h->wptr, newWptr, __ATOMIC_RELEASE);
    fenceWrites();
    *h->doorbell = newWptr;
    fenceWrites();

    h->nextWptr = newWptr;
    done += chunk;
  }

  if (out_ticket != nullptr) *out_ticket = h->nextWptr;
  return ret;
}

extern "C" int gin_anvil_sdma_host_inc_poll(gin_anvil_sdma_host_inc_t h, uint64_t ticket) {
  if (h == nullptr) return -1;
  return consumed(h, ticket) ? 1 : 0;
}

extern "C" int gin_anvil_sdma_host_inc_wait(gin_anvil_sdma_host_inc_t h, uint64_t ticket, uint64_t timeout_us) {
  if (h == nullptr) return -1;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(timeout_us);
  uint32_t spins = 0;
  while (!consumed(h, ticket)) {
    if (timeout_us != 0 && (++spins & 0xFF) == 0 && std::chrono::steady_clock::now() >= deadline) return -1;
    cpuRelax();
  }
  return 0;
}

#endif  // ENABLE_ROCSHMEM_GIN
