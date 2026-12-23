/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

// AICOMRCCL-4399 step 2 prototype (not for merge): arm/trigger SDMA transfers on gfx9.
//
// An armed queue holds, per slot k,
//   POLL_REGMEM(*trigger >= k) -> COPY_LINEAR(src -> peer dst) -> signal to the peer
// posted ahead of time, and the engine parks on the first POLL_REGMEM. A kernel sends slot k by
// storing k to the trigger word; nothing else is on its critical path. The same harness also times
// today's gfx9 put paths, so the numbers compare directly. Send modes:
//   quiet         put (COPY_LINEAR), wait for the engine (quiet), then the kernel adds 1 to the peer signal;
//   engine        COPY_LINEAR + ATOMIC (add 1) from the engine, as NCCL_GIN_ANVIL_SDMA_FUSED_SIGNAL=1;
//   engine-fence  COPY_LINEAR + FENCE that writes the sequence number k (one sender per signal cell);
//   armed         pre-armed POLL_REGMEM + COPY_LINEAR + ATOMIC, sent by one trigger store;
//   armed-fence   pre-armed POLL_REGMEM + COPY_LINEAR + FENCE(k), sent by one trigger store.
// Every send stamps the payload's first and last 8 bytes with k first, and the receiver checks both
// as soon as the signal says k arrived, so a signal that overtakes its data is counted.
// On gfx1250 (OSS7) the armed slot is one COPY_LINEAR_WAIT_SIGNAL packet (its wait field on the trigger,
// then the copy, then the add), the engine-side add is the same packet without the wait, and FENCE is
// FENCE_MI4; --interval and --retry apply to gfx9 POLL_REGMEM only.
// Every device spin is bounded (kSpinLimitCycles); a timeout is reported and armed slots are released.
//
// Modes:
//   pingpong   GPU 0 and GPU 1 bounce one transfer back and forth; one-way latency is the round trips
//              over 2 * iters, timed on GPU 0 with its constant-rate clock.
//   interfere  queue A parks on an untriggered POLL_REGMEM. Queue B, on the same engine, times put +
//              quiet with A idle and with A parked; then A is released and its signal checked.
//   engines    as interfere, with B pinned to each usable (even) SDMA engine in turn, so the engines an
//              armed queue does and does not slow down are listed.
//
// usage: sdma_arm_trigger pingpong  [--iters N] [--bytes B] [--interval I] [--retry R] [--park-neighbor 1]
//        sdma_arm_trigger interfere [--iters N] [--bytes B] [--interval I]
//        sdma_arm_trigger engines   [--iters N] [--bytes B] [--interval I]
// Uses HIP devices 0 and 1 (pick them with HIP_VISIBLE_DEVICES).

#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unistd.h>
#include <string>
#include <vector>

#include "anvil.hpp"

using sdma_anvil::SdmaQueueDeviceHandle;

#define HIP_CHECK(cmd)                                                                          \
  do {                                                                                          \
    hipError_t e_ = (cmd);                                                                      \
    if (e_ != hipSuccess) {                                                                     \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #cmd, hipGetErrorString(e_)); \
      std::exit(2);                                                                             \
    }                                                                                           \
  } while (0)

// Every spin gives up after kSpinLimitCycles of the 100 MHz constant clock (2 s), counts a hang and
// stops the loop, so a transfer that never lands cannot leave a kernel spinning on the node.
constexpr uint64_t kSpinLimitCycles = 200000000ull;

// POLL_REGMEM compare functions (SDMA packet spec).
constexpr uint32_t kPollFuncGeq = 5;

// gfx9 engine-side wait: memory poll of the trigger's low 32 bits until they compare >= value. interval
// is the engine's delay between polls; retry 0xfff retries forever.
__device__ __forceinline__ SDMA_PKT_POLL_REGMEM pollGeqPacket(const uint64_t* addr, uint32_t value,
                                                             uint32_t interval, uint32_t retry) {
  SDMA_PKT_POLL_REGMEM p = {};
  p.HEADER_UNION.op = SDMA_OP_POLL_REGMEM;
  p.HEADER_UNION.sub_op = 0;
  p.HEADER_UNION.mem_poll = 1;
  p.HEADER_UNION.func = kPollFuncGeq;
  p.ADDR_LO_UNION.addr_31_0 = (uint32_t)(uintptr_t)addr;
  p.ADDR_HI_UNION.addr_63_32 = (uint32_t)((uintptr_t)addr >> 32);
  p.VALUE_UNION.value = value;
  p.MASK_UNION.mask = 0xffffffffu;
  p.DW5_UNION.interval = interval;
  p.DW5_UNION.retry_count = retry;
  return p;
}

enum SendMode : int { kQuiet, kEngine, kEngineFence, kArmed, kArmedFence, kNumModes };
static const char* kModeNames[kNumModes] = {"quiet", "engine", "engine-fence", "armed", "armed-fence"};

__host__ __device__ constexpr bool isArmed(int mode) { return mode == kArmed || mode == kArmedFence; }
__host__ __device__ constexpr bool isFence(int mode) { return mode == kEngineFence || mode == kArmedFence; }

struct Slot {
  void* dst;      // peer buffer
  void* src;      // local buffer
  uint64_t* sig;  // peer signal cell
};

// Bytes of one engine-signalled transfer, with (armed) or without its wait.
__device__ __forceinline__ size_t transferBytes(bool armed, bool fence) {
#if SDMA_IS_OSS7
  // One COPY_LINEAR_WAIT_SIGNAL carries the wait and the add; a fence signal follows it instead. The
  // packet holds only the blocks it enables, so its size depends on both.
  using sdma_anvil::SdmaCopyWaitSignalPacketMI4;
  const size_t copy = armed ? (fence ? sizeof(SdmaCopyWaitSignalPacketMI4<true, false>)
                                     : sizeof(SdmaCopyWaitSignalPacketMI4<true, true>))
                            : (fence ? sizeof(SDMA_PKT_COPY_LINEAR) : sizeof(SdmaCopyWaitSignalPacketMI4<false, true>));
  return copy + (fence ? sizeof(SDMA_PKT_FENCE_MI4) : 0);
#else
  return (armed ? sizeof(SDMA_PKT_POLL_REGMEM) : 0) + sizeof(SDMA_PKT_COPY_LINEAR) +
         (fence ? sizeof(SDMA_PKT_FENCE) : sizeof(SDMA_PKT_ATOMIC));
#endif
}

// Places transfer k: [wait for *trigger >= k], copy, then signal (add 1, or write k: the low 32 bits;
// the high half of the cell stays 0). trigger == nullptr: no wait.
__device__ __forceinline__ void placeTransfer(SdmaQueueDeviceHandle* h, const uint64_t* trigger, Slot s, size_t bytes,
                                              bool fence, uint32_t k, uint64_t& wptr, uint64_t offset,
                                              uint32_t interval, uint32_t retry) {
#if SDMA_IS_OSS7
  (void)interval;
  (void)retry;
  using sdma_anvil::CreateCopyWaitSignalPacketMI4;
  uint64_t* trig = const_cast<uint64_t*>(trigger);
  if (trigger != nullptr && !fence) {
    auto ws = CreateCopyWaitSignalPacketMI4<true, true>(s.src, s.dst, (long long)bytes, s.sig, 1, trig, k, ~0ull);
    h->placePacket(ws, wptr, offset);
  } else if (trigger != nullptr) {
    auto ws = CreateCopyWaitSignalPacketMI4<true, false>(s.src, s.dst, (long long)bytes, nullptr, 0, trig, k, ~0ull);
    h->placePacket(ws, wptr, offset);
  } else if (!fence) {
    auto ws = CreateCopyWaitSignalPacketMI4<false, true>(s.src, s.dst, (long long)bytes, s.sig, 1, nullptr, 0, 0);
    h->placePacket(ws, wptr, offset);
  } else {
    auto copy = sdma_anvil::CreateCopyPacket(s.src, s.dst, (long long)bytes);
    h->placePacket(copy, wptr, offset);
  }
  if (fence) {
    auto f = sdma_anvil::CreateFencePacketMI4(s.sig, k);
    h->placePacket(f, wptr, 0);
  }
#else
  if (trigger != nullptr) {
    auto poll = pollGeqPacket(trigger, k, interval, retry);
    h->placePacket(poll, wptr, offset);
    offset = 0;
  }
  auto copy = sdma_anvil::CreateCopyPacket(s.src, s.dst, (long long)bytes);
  h->placePacket(copy, wptr, offset);
  if (fence) {
    auto f = sdma_anvil::CreateFencePacket(s.sig, k);
    h->placePacket(f, wptr, 0);
  } else {
    auto a = sdma_anvil::CreateAtomicIncPacket(s.sig);
    h->placePacket(a, wptr, 0);
  }
#endif
}

// Posts slots first..last, each waiting for *trigger >= k, behind one doorbell each. slotStart (optional,
// indexed by k) records where each slot's first packet starts in the ring, for --patch.
__global__ void armKernel(SdmaQueueDeviceHandle* h, const uint64_t* trigger, Slot s, size_t bytes, bool fence,
                          uint32_t first, uint32_t last, uint32_t interval, uint32_t retry,
                          uint64_t* slotStart = nullptr) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const size_t need = transferBytes(true, fence);
  for (uint32_t k = first; k <= last; ++k) {
    uint64_t offset = 0;
    const uint64_t base = h->ReserveQueueSpace(need, offset);
    uint64_t wptr = base;
    if (slotStart != nullptr) slotStart[k] = base + offset;
    placeTransfer(h, trigger, s, bytes, fence, k, wptr, offset, interval, retry);
    h->submitPacket(base, wptr);
  }
}

// Kernel-side options of a ping-pong mode.
struct SendOpts {
  int triggerOp = 0;                  // see Args::triggerOp
  bool plainStamp = false;            // stamp with plain stores + __threadfence_system (cached src)
  const uint64_t* slotStart = nullptr; // --patch: ring start of each armed slot
};

// Dword index, from the start of an armed slot, of its copy's byte count.
__device__ __forceinline__ uint32_t copyCountDword() {
#if SDMA_IS_OSS7
  return 8;  // COPY_LINEAR_WAIT_SIGNAL: header, wait ctrl, wait addr (2), reference (2), mask (2), count
#else
  return sizeof(SDMA_PKT_POLL_REGMEM) / 4 + 1;  // after POLL_REGMEM: COPY_LINEAR header, then count
#endif
}

__device__ __forceinline__ uint64_t loadSys(const uint64_t* p) {
  return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

// False on timeout.
__device__ __forceinline__ bool waitGe(const uint64_t* p, uint64_t v) {
  const uint64_t t0 = wall_clock64();
  while (loadSys(p) < v) {
    if (wall_clock64() - t0 > kSpinLimitCycles) return false;
  }
  return true;
}

// quiet() with the same limit. False on timeout.
__device__ __forceinline__ bool quietBounded(SdmaQueueDeviceHandle* h) {
  const uint64_t target = h->quietTarget();
  const uint64_t t0 = wall_clock64();
  while (!h->isFlushed(target)) {
    if (wall_clock64() - t0 > kSpinLimitCycles) return false;
  }
  return true;
}

// Stamps the payload's first and last 8 bytes with k, so the receiver can tell transfer k landed. plain:
// ordinary stores and a system fence, as an application kernel filling a cached buffer would.
__device__ __forceinline__ void stamp(void* src, size_t bytes, uint64_t k, bool plain = false) {
  auto* w = static_cast<uint64_t*>(src);
  if (plain) {
    w[0] = k;
    w[bytes / 8 - 1] = k;
    __threadfence_system();
    return;
  }
  __scoped_atomic_store_n(&w[0], k, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
  __scoped_atomic_store_n(&w[bytes / 8 - 1], k, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void checkStamp(const void* dst, size_t bytes, uint64_t k, uint32_t* errors) {
  auto* w = static_cast<const uint64_t*>(dst);
  if (loadSys(&w[0]) != k || loadSys(&w[bytes / 8 - 1]) != k) atomicAdd(errors, 1u);
}

// One side's transfer k to the peer. False if it timed out.
__device__ __forceinline__ bool send(int mode, SdmaQueueDeviceHandle* h, uint64_t* trigger, Slot s, size_t bytes,
                                     uint32_t k, const SendOpts& o) {
  const int triggerOp = o.triggerOp;
  stamp(s.src, bytes, k, o.plainStamp);
  if (isArmed(mode)) {
    if (o.slotStart != nullptr) {
      // --patch: the slot was armed as an 8-byte copy; write the real byte count into its packet now.
      uint32_t* ring = h->queueBuf;
      const uint64_t idx = h->WrapIntoRing(o.slotStart[k]) / sizeof(uint32_t) + copyCountDword();
      __scoped_atomic_store_n(ring + idx, (uint32_t)(bytes - 1), __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
      __threadfence_system();
    }
    if (triggerOp == 1) {
      (void)__scoped_atomic_exchange_n(trigger, (uint64_t)k, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    } else {
      __scoped_atomic_store_n(trigger, (uint64_t)k, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    }
    return true;
  }
  if (mode == kQuiet) {
    sdma_anvil::put(*h, s.dst, s.src, bytes);
    if (!quietBounded(h)) return false;
    __scoped_atomic_fetch_add(s.sig, 1ull, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    return true;
  }
  // engine / engine-fence: the copy and the signal behind one doorbell, no wait. triggerOp 2 (gfx1250):
  // give the packet a wait that always holds (trigger >= 0) instead of no wait. That was the workaround
  // for the signal-only packet faulting at address 0 before rocSHMEM emitted it compacted (PR 19115);
  // it now only measures what the extra wait costs.
  uint64_t offset = 0;
  const bool dummyWait = SDMA_IS_OSS7 && triggerOp == 2 && !isFence(mode);
  const uint64_t base = h->ReserveQueueSpace(transferBytes(dummyWait, isFence(mode)), offset);
  uint64_t wptr = base;
  placeTransfer(h, dummyWait ? trigger : nullptr, s, bytes, isFence(mode), dummyWait ? 0 : k, wptr, offset, 0, 0);
  h->submitPacket(base, wptr);
  return true;
}

// Rank 0 sends first and times the round trips; rank 1 echoes. mySig is raised by the peer's transfer
// into myDst. A timeout counts in *hangs and ends the loop.
__global__ void pingpongKernel(int mode, int rank, SdmaQueueDeviceHandle* h, uint64_t* trigger, Slot s,
                               size_t bytes, const uint64_t* mySig, const void* myDst, uint32_t iters,
                               uint64_t* cycles, uint32_t* errors, uint32_t* hangs, SendOpts opts) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint64_t t0 = wall_clock64();
  for (uint32_t i = 1; i <= iters; ++i) {
    bool ok;
    if (rank == 0) {
      ok = send(mode, h, trigger, s, bytes, i, opts) && waitGe(mySig, i);
      if (ok) checkStamp(myDst, bytes, i, errors);
    } else {
      ok = waitGe(mySig, i);
      if (ok) {
        checkStamp(myDst, bytes, i, errors);
        ok = send(mode, h, trigger, s, bytes, i, opts);
      }
    }
    if (!ok) {
      atomicAdd(hangs, 1u);
      break;
    }
  }
  if (rank == 0) *cycles = wall_clock64() - t0;
}

// Times put + quiet on queue B, iters times; the mean per put goes to *cycles. A timeout counts in
// *hangs and ends the loop.
__global__ void putQuietKernel(SdmaQueueDeviceHandle* h, void* dst, void* src, size_t bytes, uint32_t iters,
                               uint64_t* cycles, uint32_t* hangs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  uint64_t t0 = wall_clock64();
  uint32_t i = 0;
  for (; i < iters; ++i) {
    sdma_anvil::put(*h, dst, src, bytes);
    if (!quietBounded(h)) {
      atomicAdd(hangs, 1u);
      break;
    }
  }
  *cycles = (wall_clock64() - t0) / (i ? i : 1);
}

// Waits (bounded) until the queue has consumed everything posted; counts a hang otherwise.
__global__ void drainKernel(SdmaQueueDeviceHandle* h, uint32_t* hangs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  if (!quietBounded(h)) atomicAdd(hangs, 1u);
}

__global__ void storeKernel(uint64_t* p, uint64_t v) {
  __scoped_atomic_store_n(p, v, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

// Keeps one wave busy for `cycles`: kind 1 spins on system-scope loads of *p (as a kernel waiting for a
// signal does), kind 2 only sleeps.
__global__ void spinKernel(const uint64_t* p, uint64_t cycles, int kind, uint64_t* sink) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint64_t t0 = wall_clock64();
  uint64_t acc = 0;
  while (wall_clock64() - t0 < cycles) {
    if (kind == 1) acc += loadSys(p);
    else __builtin_amdgcn_s_sleep(10);
  }
  *sink = acc;
}

struct Args {
  std::string mode = "pingpong";
  uint32_t iters = 1000;
  size_t bytes = 8;
  uint32_t interval = 1;
  uint32_t retry = 0xfff;
  // pingpong: GPU 0 sends on a second queue to the peer while the first, on the same engine, sits
  // parked on an untriggered POLL_REGMEM (as another peer's armed queue would).
  bool parkNeighbor = false;
  // pingpong: send modes to run, by name (comma-separated); empty runs them all.
  std::string modes;
  // pingpong: pin GPU r's queue to SDMA engine engine[r] instead of the one Anvil picks (-1).
  int engine[2] = {-1, -1};
  // gate: while the trigger is stored, a 1 s kernel runs on the triggering GPU: 0 none, 1 spinning on
  // loads, 2 sleeping.
  int spin = 0;
  // How the kernel publishes a trigger: 0 a system-scope release store, 1 a system-scope atomic exchange.
  // 2 (gfx1250 engine mode): give the engine packet a wait that always holds, for comparison.
  int triggerOp = 0;
  // Where the trigger word lives: 0 uncached device memory, 1 coherent host memory.
  int triggerMem = 0;
  // Payload buffers: 0 uncached device memory, 1 ordinary (cached) hipMalloc memory. With a cached
  // source the sender stamps with plain stores and __threadfence_system().
  int srcMem = 0;
  int dstMem = 0;
  // pingpong: this many extra queues from GPU 0, spread over the usable engines, stay parked on
  // untriggered host-memory triggers for the whole run.
  int parked = 0;
  int parkedEngine = -1;  // put every parked queue on this engine instead of round-robin
  // pingpong, armed modes: arm each slot as an 8-byte copy and have the kernel write the real byte
  // count into the packet just before its trigger.
  bool patch = false;
};

static bool modeSelected(const Args& a, int mode) {
  if (a.modes.empty()) return true;
  const std::string list = "," + a.modes + ",";
  return list.find("," + std::string(kModeNames[mode]) + ",") != std::string::npos;
}

static Args parse(int argc, char** argv) {
  Args a;
  if (argc > 1) a.mode = argv[1];
  for (int i = 2; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    unsigned long long v = std::strtoull(argv[i + 1], nullptr, 0);
    if (k == "--modes") a.modes = argv[i + 1];
    else if (k == "--engine0") a.engine[0] = (int)v;
    else if (k == "--engine1") a.engine[1] = (int)v;
    else if (k == "--spin") a.spin = (int)v;
    else if (k == "--trigger-op") a.triggerOp = (int)v;
    else if (k == "--trigger-mem") a.triggerMem = (int)v;
    else if (k == "--src-mem") a.srcMem = (int)v;
    else if (k == "--dst-mem") a.dstMem = (int)v;
    else if (k == "--parked") a.parked = (int)v;
    else if (k == "--parked-engine") a.parkedEngine = (int)v;
    else if (k == "--patch") a.patch = v != 0;
    else if (k == "--iters") a.iters = (uint32_t)v;
    else if (k == "--bytes") a.bytes = (size_t)v;
    else if (k == "--interval") a.interval = (uint32_t)v;
    else if (k == "--retry") a.retry = (uint32_t)v;
    else if (k == "--park-neighbor") a.parkNeighbor = v != 0;
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      std::exit(2);
    }
  }
  if (a.bytes < 8 || a.bytes % 8 != 0) {
    std::fprintf(stderr, "--bytes must be a multiple of 8\n");
    std::exit(2);
  }
  return a;
}

// Per GPU: a source, a destination the peer's engine writes, a signal cell the peer's engine raises,
// and a trigger word this GPU's engine polls. All are uncached, so the engines and the kernels see each
// other's writes without cache maintenance.
struct Side {
  int dev;
  void* src;
  void* dst;
  uint64_t* sig;
  uint64_t* trigger;
  uint64_t* cycles;
  uint32_t* errors;
  uint32_t* hangs;           // spins that hit kSpinLimitCycles
  SdmaQueueDeviceHandle* q;  // to the peer
  hipStream_t stream;
};

static void* allocUncached(size_t bytes) {
  void* p = nullptr;
  HIP_CHECK(hipExtMallocWithFlags(&p, bytes, hipDeviceMallocUncached));
  return p;
}

static void* allocPayload(size_t bytes, int mem) {
  if (mem == 0) return allocUncached(bytes);
  void* p = nullptr;
  HIP_CHECK(hipMalloc(&p, bytes));
  return p;
}

static void allocSide(Side& s, int dev, size_t bytes, const Args& a) {
  const int triggerMem = a.triggerMem;
  s.dev = dev;
  HIP_CHECK(hipSetDevice(dev));
  s.src = allocPayload(bytes, a.srcMem);
  HIP_CHECK(hipMemset(s.src, 0x5a, bytes));
  s.dst = allocPayload(bytes, a.dstMem);
  s.sig = static_cast<uint64_t*>(allocUncached(sizeof(uint64_t)));
  if (triggerMem == 1) {
    void* p = nullptr;
    HIP_CHECK(hipHostMalloc(&p, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped));
    s.trigger = static_cast<uint64_t*>(p);
  } else {
    s.trigger = static_cast<uint64_t*>(allocUncached(sizeof(uint64_t)));
  }
  HIP_CHECK(hipMalloc(&s.cycles, sizeof(uint64_t)));
  HIP_CHECK(hipMalloc(&s.errors, sizeof(uint32_t)));
  HIP_CHECK(hipMalloc(&s.hangs, sizeof(uint32_t)));
  HIP_CHECK(hipStreamCreateWithFlags(&s.stream, hipStreamNonBlocking));
}

static void reset(Side& s, size_t bytes) {
  HIP_CHECK(hipSetDevice(s.dev));
  HIP_CHECK(hipMemset(s.sig, 0, sizeof(uint64_t)));
  HIP_CHECK(hipMemset(s.trigger, 0, sizeof(uint64_t)));
  HIP_CHECK(hipMemset(s.errors, 0, sizeof(uint32_t)));
  HIP_CHECK(hipMemset(s.hangs, 0, sizeof(uint32_t)));
  HIP_CHECK(hipMemset(s.dst, 0, bytes));
  HIP_CHECK(hipDeviceSynchronize());
}

template <typename T>
static T readDev(int dev, const T* p) {
  T v{};
  HIP_CHECK(hipSetDevice(dev));
  HIP_CHECK(hipMemcpy(&v, p, sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

static double clockMHz(int dev) {
  int khz = 0;
  HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev));
  return khz / 1000.0;
}

// A queue on GPU 0 that stays parked on one untriggered slot during a ping-pong mode, with its own
// trigger, source, destination and signal so it cannot disturb the measured transfers.
struct Neighbor {
  SdmaQueueDeviceHandle* q = nullptr;
  uint64_t* trigger = nullptr;
  void* src = nullptr;
  void* dst = nullptr;     // on GPU 1
  uint64_t* sig = nullptr; // on GPU 1
};

static int runPingpong(const Args& a, Side (&side)[2], const Neighbor* nb) {
  const double mhz = clockMHz(0);
  std::printf("pingpong: %u iters, %zu B, poll interval %u, retry %#x, clock %.2f MHz%s\n", a.iters, a.bytes,
              a.interval, a.retry, mhz, nb ? ", neighbor queue parked on the sending engine" : "");
  std::printf("  src %s, dst %s, trigger in %s memory%s\n", a.srcMem ? "cached" : "uncached",
              a.dstMem ? "cached" : "uncached", a.triggerMem ? "host" : "device",
              a.patch ? ", armed slots patched to the real size before each trigger" : "");
  uint64_t* slotStart[2] = {nullptr, nullptr};
  if (a.patch) {
    for (int r = 0; r < 2; ++r) {
      HIP_CHECK(hipSetDevice(side[r].dev));
      HIP_CHECK(hipMalloc(&slotStart[r], (a.iters + 1) * sizeof(uint64_t)));
    }
  }
  int rc = 0;
  for (int mode = 0; mode < kNumModes; ++mode) {
    if (!modeSelected(a, mode)) continue;
    for (Side& s : side) reset(s, a.bytes);
    if (nb) {
      HIP_CHECK(hipSetDevice(1));
      HIP_CHECK(hipMemset(nb->sig, 0, sizeof(uint64_t)));
      HIP_CHECK(hipSetDevice(0));
      HIP_CHECK(hipMemset(nb->trigger, 0, sizeof(uint64_t)));
      HIP_CHECK(hipDeviceSynchronize());
      armKernel<<<1, 1, 0, side[0].stream>>>(nb->q, nb->trigger, Slot{nb->dst, nb->src, nb->sig}, 8, false, 1, 1,
                                             a.interval, a.retry);
      HIP_CHECK(hipStreamSynchronize(side[0].stream));
    }
    Slot slot[2];
    for (int r = 0; r < 2; ++r) slot[r] = Slot{side[1 - r].dst, side[r].src, side[1 - r].sig};
    if (isArmed(mode)) {
      for (int r = 0; r < 2; ++r) {
        HIP_CHECK(hipSetDevice(side[r].dev));
        armKernel<<<1, 1, 0, side[r].stream>>>(side[r].q, side[r].trigger, slot[r], a.patch ? 8 : a.bytes,
                                               isFence(mode), 1, a.iters, a.interval, a.retry, slotStart[r]);
        HIP_CHECK(hipStreamSynchronize(side[r].stream));
      }
    }
    for (int r = 1; r >= 0; --r) {  // the echo side first, so it is already waiting
      HIP_CHECK(hipSetDevice(side[r].dev));
      SendOpts opts;
      opts.triggerOp = a.triggerOp;
      opts.plainStamp = a.srcMem != 0;
      opts.slotStart = isArmed(mode) ? slotStart[r] : nullptr;
      pingpongKernel<<<1, 1, 0, side[r].stream>>>(mode, r, side[r].q, side[r].trigger, slot[r], a.bytes,
                                                  side[r].sig, side[r].dst, a.iters, side[r].cycles,
                                                  side[r].errors, side[r].hangs, opts);
    }
    for (Side& s : side) {
      HIP_CHECK(hipSetDevice(s.dev));
      HIP_CHECK(hipStreamSynchronize(s.stream));
    }
    const uint64_t cycles = readDev(0, side[0].cycles);
    const uint64_t sig0 = readDev(0, side[0].sig), sig1 = readDev(1, side[1].sig);
    const uint32_t errors = readDev(0, side[0].errors) + readDev(1, side[1].errors);
    uint32_t hangs = readDev(0, side[0].hangs) + readDev(1, side[1].hangs);
    // Release whatever is still armed (all of it after a hang, none after a clean run) and let both
    // queues drain, so no slot fires into the next mode.
    for (Side& s : side) {
      HIP_CHECK(hipSetDevice(s.dev));
      if (isArmed(mode)) storeKernel<<<1, 1, 0, s.stream>>>(s.trigger, a.iters);
      drainKernel<<<1, 1, 0, s.stream>>>(s.q, s.hangs);
      HIP_CHECK(hipStreamSynchronize(s.stream));
    }
    const uint32_t drainHangs = readDev(0, side[0].hangs) + readDev(1, side[1].hangs) - hangs;
    bool ok = sig0 == a.iters && sig1 == a.iters && errors == 0 && hangs == 0 && drainHangs == 0;
    std::string nbNote;
    if (nb) {
      // Still parked, then released.
      const uint64_t early = readDev(1, nb->sig);
      HIP_CHECK(hipSetDevice(0));
      storeKernel<<<1, 1, 0, side[0].stream>>>(nb->trigger, 1);
      drainKernel<<<1, 1, 0, side[0].stream>>>(nb->q, side[0].hangs);
      HIP_CHECK(hipStreamSynchronize(side[0].stream));
      uint64_t late = 0;
      for (int spin = 0; spin < 1000 && late == 0; ++spin) late = readDev(1, nb->sig);
      ok = ok && early == 0 && late == 1;
      nbNote = "   neighbor " + std::to_string(early) + "->" + std::to_string(late);
    }
    std::printf("  %-12s one-way %8.2f us   signals %llu/%llu   stale payloads %u   timeouts %u+%u%s%s\n",
                kModeNames[mode], cycles / mhz / (2.0 * a.iters), (unsigned long long)sig0,
                (unsigned long long)sig1, errors, hangs, drainHangs, nbNote.c_str(), ok ? "" : "  FAIL");
    std::fflush(stdout);
    if (!ok) rc = 1;
  }
  return rc;
}

// put + quiet on qb, A idle then A parked on an untriggered POLL_REGMEM; then A is triggered. Returns
// false if A fired before its trigger or not after it.
static bool parkedVsIdle(const Args& a, Side (&side)[2], SdmaQueueDeviceHandle* qb, double* idleUs,
                         double* parkedUs) {
  const double mhz = clockMHz(0);
  Side& s = side[0];
  auto putQuietUs = [&]() {
    HIP_CHECK(hipSetDevice(s.dev));
    putQuietKernel<<<1, 1, 0, s.stream>>>(qb, side[1].dst, s.src, a.bytes, a.iters, s.cycles, s.hangs);
    HIP_CHECK(hipStreamSynchronize(s.stream));
    return readDev(s.dev, s.cycles) / mhz;
  };
  reset(side[0], a.bytes);
  reset(side[1], a.bytes);
  *idleUs = putQuietUs();
  HIP_CHECK(hipSetDevice(s.dev));
  Slot slot{side[1].dst, s.src, side[1].sig};
  armKernel<<<1, 1, 0, s.stream>>>(s.q, s.trigger, slot, a.bytes, false, 1, 1, a.interval, a.retry);
  HIP_CHECK(hipStreamSynchronize(s.stream));
  *parkedUs = putQuietUs();
  // A poll that gave up would have let A's copy and signal through already.
  const uint64_t early = readDev(side[1].dev, side[1].sig);
  HIP_CHECK(hipSetDevice(s.dev));
  storeKernel<<<1, 1, 0, s.stream>>>(s.trigger, 1);
  drainKernel<<<1, 1, 0, s.stream>>>(s.q, s.hangs);
  drainKernel<<<1, 1, 0, s.stream>>>(qb, s.hangs);
  HIP_CHECK(hipStreamSynchronize(s.stream));
  uint64_t sig = 0;
  for (int spin = 0; spin < 1000 && sig == 0; ++spin) sig = readDev(side[1].dev, side[1].sig);
  const uint32_t hangs = readDev(s.dev, s.hangs);
  if (early != 0 || sig != 1 || hangs != 0) {
    std::printf("  A before its trigger: signal %llu, after: %llu, timeouts %u  FAIL\n", (unsigned long long)early,
                (unsigned long long)sig, hangs);
    return false;
  }
  return true;
}

static int runInterfere(const Args& a, Side (&side)[2], sdma_anvil::SdmaQueue* qa, sdma_anvil::SdmaQueue* qb) {
  std::printf("interfere: %u puts of %zu B on queue B (engine %u), queue A on engine %u, poll interval %u\n",
              a.iters, a.bytes, qb->engineId(), qa->engineId(), a.interval);
  double idle = 0, parked = 0;
  const bool ok = parkedVsIdle(a, side, qb->deviceHandle(), &idle, &parked);
  std::printf("  put+quiet on B: %.2f us with A idle, %.2f us with A parked on POLL_REGMEM (%+.1f%%)\n", idle,
              parked, 100.0 * (parked - idle) / idle);
  return ok ? 0 : 1;
}

// One direction at a time: arm slots 1..3 untriggered, then trigger 1, then 3, reading the peer signal
// after each step. Expected 0, 1, 3 (ATOMIC add) or 0, 1, 3 (FENCE writes k).
static int runGate(const Args& a, Side (&side)[2]) {
  int rc = 0;
  for (int r = 0; r < 2; ++r) {
    Side& s = side[r];
    Side& peer = side[1 - r];
    for (const bool fence : {false, true}) {
      reset(side[0], a.bytes);
      reset(side[1], a.bytes);
      HIP_CHECK(hipSetDevice(s.dev));
      Slot slot{peer.dst, s.src, peer.sig};
      armKernel<<<1, 1, 0, s.stream>>>(s.q, s.trigger, slot, a.bytes, fence, 1, 3, a.interval, a.retry);
      HIP_CHECK(hipStreamSynchronize(s.stream));
      if (a.parkNeighbor) {
        // The peer's own queue parked too, as in a ping-pong: one slot back to this GPU, on the
        // peer's trigger, released at the end.
        HIP_CHECK(hipSetDevice(peer.dev));
        armKernel<<<1, 1, 0, peer.stream>>>(peer.q, peer.trigger, Slot{s.dst, peer.src, s.sig}, a.bytes, fence, 1, 1,
                                            a.interval, a.retry);
        HIP_CHECK(hipStreamSynchronize(peer.stream));
      }
      uint64_t seen[3];
      usleep(100000);
      seen[0] = readDev(peer.dev, peer.sig);
      // Trigger 1, with the --spin kernel running beside the store on the triggering GPU, and time how
      // long the signal takes to reach the peer (host-polled, so ~0.1 ms resolution).
      hipStream_t other;
      HIP_CHECK(hipSetDevice(s.dev));
      HIP_CHECK(hipStreamCreateWithFlags(&other, hipStreamNonBlocking));
      // --spin > 0: the spinner runs on the triggering GPU; < 0: on the peer, reading the cell the
      // signal lands in (as the receiving rank of a ping-pong does).
      Side& spinSide = a.spin > 0 ? s : peer;
      if (a.spin) {
        HIP_CHECK(hipSetDevice(spinSide.dev));
        spinKernel<<<1, 1, 0, spinSide.stream>>>(spinSide.sig, 100000000ull, a.spin > 0 ? a.spin : -a.spin,
                                                 spinSide.cycles);
        HIP_CHECK(hipSetDevice(s.dev));
      }
      usleep(10000);  // let the spinner start
      const auto t0 = std::chrono::steady_clock::now();
      storeKernel<<<1, 1, 0, other>>>(s.trigger, 1);
      double latencyMs = -1;
      for (;;) {
        seen[1] = readDev(peer.dev, peer.sig);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (seen[1] >= 1) {
          latencyMs = ms;
          break;
        }
        if (ms > 3000) break;
        usleep(100);
      }
      HIP_CHECK(hipSetDevice(spinSide.dev));
      HIP_CHECK(hipStreamSynchronize(spinSide.stream));
      HIP_CHECK(hipSetDevice(s.dev));
      HIP_CHECK(hipStreamSynchronize(other));
      HIP_CHECK(hipStreamSynchronize(s.stream));
      HIP_CHECK(hipStreamDestroy(other));
      storeKernel<<<1, 1, 0, s.stream>>>(s.trigger, 3);
      HIP_CHECK(hipStreamSynchronize(s.stream));
      usleep(100000);
      seen[2] = readDev(peer.dev, peer.sig);
      HIP_CHECK(hipSetDevice(s.dev));
      drainKernel<<<1, 1, 0, s.stream>>>(s.q, s.hangs);
      HIP_CHECK(hipStreamSynchronize(s.stream));
      if (a.parkNeighbor) {
        HIP_CHECK(hipSetDevice(peer.dev));
        storeKernel<<<1, 1, 0, peer.stream>>>(peer.trigger, 1);
        drainKernel<<<1, 1, 0, peer.stream>>>(peer.q, s.hangs);
        HIP_CHECK(hipStreamSynchronize(peer.stream));
      }
      const uint32_t hangs = readDev(s.dev, s.hangs);
      const bool ok = seen[0] == 0 && seen[1] == 1 && seen[2] == 3 && hangs == 0;
      std::printf("gate %d->%d %-6s spin %d: untriggered %llu, trigger 1 -> %llu after %.1f ms, trigger 3 -> %llu, "
                  "drain timeouts %u%s\n",
                  r, 1 - r, fence ? "fence" : "atomic", a.spin, (unsigned long long)seen[0],
                  (unsigned long long)seen[1], latencyMs, (unsigned long long)seen[2], hangs, ok ? "" : "  FAIL");
      std::fflush(stdout);
      if (!ok) rc = 1;
    }
  }
  return rc;
}

// The HSA agent of HIP device dev, matched on its PCI location.
static hsa_agent_t hsaAgentOf(int dev) {
  hipDeviceProp_t prop{};
  HIP_CHECK(hipGetDeviceProperties(&prop, dev));
  struct Find {
    uint32_t bdf;
    uint32_t domain;
    hsa_agent_t agent;
    bool found;
  } f{(uint32_t)((prop.pciBusID << 8) | (prop.pciDeviceID << 3)), (uint32_t)prop.pciDomainID, {}, false};
  hsa_iterate_agents(
      [](hsa_agent_t agent, void* data) {
        auto* f = static_cast<Find*>(data);
        hsa_device_type_t type;
        if (hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_GPU)
          return HSA_STATUS_SUCCESS;
        uint32_t bdf = 0, domain = 0;
        hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_BDFID, &bdf);
        hsa_agent_get_info(agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_DOMAIN, &domain);
        if (!f->found && (bdf & ~7u) == f->bdf && domain == f->domain) {
          f->agent = agent;
          f->found = true;
        }
        return HSA_STATUS_SUCCESS;
      },
      &f);
  if (!f.found) {
    std::fprintf(stderr, "no HSA agent for HIP device %d\n", dev);
    std::exit(2);
  }
  return f.agent;
}

static int runEngines(const Args& a, Side (&side)[2], sdma_anvil::SdmaQueue* qa) {
  const sdma_anvil::EngineSelection& sel = qa->selection();
  std::printf("engines: queue A on engine %u (%u engines: %u PCIe, %u xGMI), %u puts of %zu B, poll interval %u\n",
              qa->engineId(), sel.numSdmaEnginesTotal, sel.numSdmaEngines, sel.numSdmaXgmiEngines, a.iters, a.bytes,
              a.interval);
  const hsa_agent_t agent = hsaAgentOf(side[0].dev);
  int rc = 0;
  for (uint32_t e = 0; e < sel.numSdmaEnginesTotal; e += 2) {  // even engines only (ROCM-32598)
    HIP_CHECK(hipSetDevice(side[0].dev));
    sdma_anvil::EngineSelection pinned = sel;
    pinned.engineId = (int)e;
    pinned.usedPreferred = false;
    auto qb = std::make_unique<sdma_anvil::SdmaQueue>(side[0].dev, side[1].dev, agent, e, pinned);
    if (!qb->valid()) {
      std::printf("  B on engine %2u: queue creation failed\n", e);
      continue;
    }
    double idle = 0, parked = 0;
    const bool ok = parkedVsIdle(a, side, qb->deviceHandle(), &idle, &parked);
    std::printf("  B on engine %2u%s: %6.2f us idle, %6.2f us with A parked (%+.1f%%)\n", e,
                e == qa->engineId() ? " (A's)" : "      ", idle, parked, 100.0 * (parked - idle) / idle);
    if (!ok) rc = 1;
  }
  return rc;
}

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  int n = 0;
  HIP_CHECK(hipGetDeviceCount(&n));
  if (n < 2) {
    std::fprintf(stderr, "needs 2 GPUs\n");
    return 2;
  }
  Side side[2];
  for (int r = 0; r < 2; ++r) allocSide(side[r], r, a.bytes, a);
  for (int r = 0; r < 2; ++r) {
    HIP_CHECK(hipSetDevice(r));
    HIP_CHECK(hipDeviceEnablePeerAccess(1 - r, 0));
  }

  auto& anvil = sdma_anvil::AnvilLib::getInstance();
  anvil.init();
  // AnvilLib keys queues by destination, so 0 -> 1 and 1 -> 0 can live in one process.
  const bool neighbor = a.mode == "pingpong" && a.parkNeighbor;
  const int channels = a.mode == "interfere" || neighbor ? 2 : 1;
  for (int r = 0; r < 2; ++r) {
    HIP_CHECK(hipSetDevice(r));
    if (!anvil.connect(r, 1 - r, r == 0 ? channels : 1)) {
      std::fprintf(stderr, "anvil connect %d -> %d failed\n", r, 1 - r);
      return 2;
    }
    side[r].q = anvil.getSdmaQueue(r, 1 - r, 0)->deviceHandle();
  }

  if (a.mode == "pingpong") {
    std::unique_ptr<sdma_anvil::SdmaQueue> pinned[2];
    uint32_t eng[2];
    for (int r = 0; r < 2; ++r) {
      const sdma_anvil::SdmaQueue* q = anvil.getSdmaQueue(r, 1 - r, 0);
      eng[r] = q->engineId();
      if (a.engine[r] < 0) continue;
      HIP_CHECK(hipSetDevice(r));
      sdma_anvil::EngineSelection sel = q->selection();
      sel.engineId = a.engine[r];
      sel.usedPreferred = false;
      pinned[r] = std::make_unique<sdma_anvil::SdmaQueue>(r, 1 - r, hsaAgentOf(r), (uint32_t)a.engine[r], sel);
      if (!pinned[r]->valid()) {
        std::fprintf(stderr, "queue %d -> %d on engine %d: creation failed\n", r, 1 - r, a.engine[r]);
        return 2;
      }
      side[r].q = pinned[r]->deviceHandle();
      eng[r] = (uint32_t)a.engine[r];
    }
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::printf("%s: queue 0->1 on engine %u, queue 1->0 on engine %u%s (%u engines)\n", prop.gcnArchName, eng[0],
                eng[1], a.engine[0] >= 0 || a.engine[1] >= 0 ? " (pinned)" : "",
                anvil.getSdmaQueue(0, 1, 0)->selection().numSdmaEnginesTotal);
    // --parked N: N more queues from GPU 0, round-robin over the usable engines, each parked on one
    // untriggered slot (8 B to GPU 1) with its own host-memory trigger, for the whole run.
    struct Parked {
      std::unique_ptr<sdma_anvil::SdmaQueue> q;
      uint64_t* trigger;
      void* src;
      void* dst;
      uint64_t* sig;
    };
    std::vector<Parked> parked;
    if (a.parked > 0) {
      const sdma_anvil::EngineSelection base = anvil.getSdmaQueue(0, 1, 0)->selection();
      const uint32_t usable = (base.numSdmaEnginesTotal + 1) / 2;
      const hsa_agent_t agent0 = hsaAgentOf(0);
      for (int i = 0; i < a.parked; ++i) {
        Parked p{};
        const uint32_t e = a.parkedEngine >= 0 ? (uint32_t)a.parkedEngine : 2 * (i % usable);
        sdma_anvil::EngineSelection sel = base;
        sel.engineId = (int)e;
        sel.usedPreferred = false;
        HIP_CHECK(hipSetDevice(0));
        p.q = std::make_unique<sdma_anvil::SdmaQueue>(0, 1, agent0, e, sel);
        if (!p.q->valid()) {
          std::printf("parked queue %d on engine %u: creation failed (queue budget?); %d parked\n", i, e, i);
          break;
        }
        void* t = nullptr;
        HIP_CHECK(hipHostMalloc(&t, sizeof(uint64_t), hipHostMallocCoherent | hipHostMallocPortable | hipHostMallocMapped));
        p.trigger = static_cast<uint64_t*>(t);
        *p.trigger = 0;
        p.src = allocUncached(8);
        HIP_CHECK(hipSetDevice(1));
        p.dst = allocUncached(8);
        p.sig = static_cast<uint64_t*>(allocUncached(sizeof(uint64_t)));
        HIP_CHECK(hipMemset(p.sig, 0, sizeof(uint64_t)));
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipSetDevice(0));
        armKernel<<<1, 1, 0, side[0].stream>>>(p.q->deviceHandle(), p.trigger, Slot{p.dst, p.src, p.sig}, 8, false, 1,
                                               1, a.interval, a.retry);
        HIP_CHECK(hipStreamSynchronize(side[0].stream));
        parked.push_back(std::move(p));
      }
      std::printf("%zu extra queues parked on host-memory triggers%s\n", parked.size(),
                  a.parkedEngine >= 0 ? (" (all on engine " + std::to_string(a.parkedEngine) + ")").c_str() : "");
    }
    if (!neighbor) {
      int rc = runPingpong(a, side, nullptr);
      if (!parked.empty()) {
        // Every parked slot must still be untriggered, then fire exactly once when released.
        int early = 0, fired = 0;
        for (Parked& p : parked) early += readDev(1, p.sig) != 0;
        for (Parked& p : parked) *p.trigger = 1;
        HIP_CHECK(hipSetDevice(0));
        for (Parked& p : parked) drainKernel<<<1, 1, 0, side[0].stream>>>(p.q->deviceHandle(), side[0].hangs);
        HIP_CHECK(hipStreamSynchronize(side[0].stream));
        for (Parked& p : parked) fired += readDev(1, p.sig) == 1;
        std::printf("parked queues: %d fired early, %d of %zu fired once released\n", early, fired, parked.size());
        if (early != 0 || fired != (int)parked.size()) rc = 1;
      }
      return rc;
    }
    sdma_anvil::SdmaQueue* park = anvil.getSdmaQueue(0, 1, 0);
    sdma_anvil::SdmaQueue* send = anvil.getSdmaQueue(0, 1, 1);
    std::printf("neighbor queue on engine %u, sending queue on engine %u%s\n", park->engineId(), send->engineId(),
                park->engineId() == send->engineId() ? "" : " (different engines: the shared case is not tested)");
    Neighbor nb;
    nb.q = park->deviceHandle();
    side[0].q = send->deviceHandle();
    HIP_CHECK(hipSetDevice(0));
    nb.trigger = static_cast<uint64_t*>(allocUncached(sizeof(uint64_t)));
    nb.src = allocUncached(8);
    HIP_CHECK(hipSetDevice(1));
    nb.dst = allocUncached(8);
    nb.sig = static_cast<uint64_t*>(allocUncached(sizeof(uint64_t)));
    return runPingpong(a, side, &nb);
  }
  if (a.mode == "interfere") return runInterfere(a, side, anvil.getSdmaQueue(0, 1, 0), anvil.getSdmaQueue(0, 1, 1));
  if (a.mode == "engines") return runEngines(a, side, anvil.getSdmaQueue(0, 1, 0));
  if (a.mode == "gate") return runGate(a, side);
  std::fprintf(stderr, "unknown mode %s\n", a.mode.c_str());
  return 2;
}
