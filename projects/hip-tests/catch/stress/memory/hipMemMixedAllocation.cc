/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * Mixed VMM / hipMalloc / host-memory allocation tests: error classification, rollback, recovery.
 *
 * Checked:
 *  - hipErrorOutOfMemory is an expected result only from hipMemCreate, hipMalloc and hipHostMalloc.
 *    From hipMemMap it is a mapping failure, and any execution error (hipErrorLaunchFailure, ...)
 *    from any call fails the test: on the Windows PAL backend one failed residency request makes
 *    every later HIP call return hipErrorLaunchFailure, so it can never mean "clean OOM".
 *  - Data written before a rejected request reads back unchanged.
 *  - Every handle, mapping, pointer and the VA window is released exactly once, and hipMemGetInfo
 *    returns to its pre-test value.
 *  - A fresh allocate / kernel write / read / synchronize works afterwards.
 *  - GPU waits are bounded (a stuck GPU fails the test instead of hanging it; lab runs still need
 * an external watchdog).
 *
 * Not checked: real exhaustion or residency failure (default sizes are 1 GiB GPU, 256 MiB + 64 MiB
 * host). Stress_hipMemMixedAllocation_InjectedFailure forces each failure class at the HIP API
 * boundary to prove this test's own rollback and classification, not the runtime's.
 *
 * Environment:
 *  HIP_TEST_PRESSURE_DEVICE       device index (default 0; on an APU + dGPU system either may be 0)
 *  HIP_TEST_PRESSURE_REQUIRE_APU  "1": fail (not skip) unless the device is integrated
 *  HIP_TEST_PRESSURE_SKIP_FREE_CHECK  "1": do not compare hipMemGetInfo before/after (shared nodes)
 */

#include <hip_test_common.hh>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iterator>
#include <limits>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {
constexpr size_t kChunkSize = size_t{32} << 20;
constexpr size_t kMaxPairs = 16;
constexpr size_t kWindowBytes = kMaxPairs * kChunkSize;
constexpr size_t kPinnedBytes = size_t{64} << 20;
constexpr size_t kHostBallastBytes = size_t{256} << 20;
constexpr size_t kStagingBytes = size_t{4} << 20;
// A leaked chunk is kChunkSize. Anything below half a chunk is treated as accounting noise.
constexpr size_t kLeakTolerance = kChunkSize / 2;
constexpr auto kOpDeadline = std::chrono::seconds(60);
constexpr unsigned char kPinnedPattern = 0x5c;
constexpr unsigned char kBallastPattern = 0x6d;

// ---------------------------------------------------------------------------------------------
// Error classification
// ---------------------------------------------------------------------------------------------
enum class Op { Reserve, Create, Map, SetAccess, Malloc, HostMalloc, Launch, Sync, Copy, Release };
enum class Failure { None, AllocationOom, Mapping, Access, Execution, Timeout, Other };

const char* toString(Op op) {
  switch (op) {
    case Op::Reserve:
      return "hipMemAddressReserve";
    case Op::Create:
      return "hipMemCreate";
    case Op::Map:
      return "hipMemMap";
    case Op::SetAccess:
      return "hipMemSetAccess";
    case Op::Malloc:
      return "hipMalloc";
    case Op::HostMalloc:
      return "hipHostMalloc";
    case Op::Launch:
      return "kernel launch";
    case Op::Sync:
      return "synchronize";
    case Op::Copy:
      return "hipMemcpyAsync";
    case Op::Release:
      return "release";
  }
  return "?";
}

const char* toString(Failure f) {
  static const char* const names[] = {"None",      "AllocationOom", "Mapping", "Access",
                                      "Execution", "Timeout",       "Other"};
  return names[static_cast<int>(f)];
}

// Errors that mean the GPU or its context failed while executing or being used, not that an
// allocation ran out of resources. They win over the per-call rules below, whatever call returned
// them: the PAL backend reports a sticky device error from every later API.
bool isExecutionError(hipError_t rc) {
  switch (rc) {
    case hipErrorLaunchFailure:
    case hipErrorIllegalAddress:
    case hipErrorLaunchOutOfResources:
    case hipErrorLaunchTimeOut:
    case hipErrorUnknown:
      return true;
    default:
      return false;
  }
}

Failure classify(Op op, hipError_t rc) {
  if (rc == hipSuccess) return Failure::None;
  if (isExecutionError(rc)) return Failure::Execution;
  switch (op) {
    case Op::Create:
    case Op::Malloc:
    case Op::HostMalloc:
      return rc == hipErrorOutOfMemory ? Failure::AllocationOom : Failure::Other;
    case Op::Map:
      // The PAL backend reports any failed page remap as out-of-memory. That is a mapping
      // failure, not an allocation result.
      return Failure::Mapping;
    case Op::SetAccess:
      return Failure::Access;
    default:
      return Failure::Other;
  }
}

struct Result {
  Failure failure = Failure::None;
  Op op = Op::Reserve;
  hipError_t rc = hipSuccess;
  std::string detail;

  bool ok() const { return failure == Failure::None; }
  std::string describe() const {
    return std::string(toString(op)) + " -> " + hipGetErrorName(rc) + " (" + std::to_string(rc) +
           "), class " + toString(failure) + (detail.empty() ? "" : ", " + detail);
  }
};

Result makeResult(Op op, hipError_t rc) {
  Result r;
  r.op = op;
  r.rc = rc;
  r.failure = classify(op, rc);
  return r;
}

// True if the device still executes API calls. hipGetDevice is a host-side query that a sticky
// device error does not affect, so probe with a tiny allocation. Only an execution error counts
// as unusable: a small allocation may legitimately fail with OOM under pressure.
bool deviceUsable() {
  void* probe = nullptr;
  hipError_t rc = hipMalloc(&probe, 4096);
  if (rc == hipSuccess) rc = hipFree(probe);
  (void)hipGetLastError();
  return !isExecutionError(rc);
}

// ---------------------------------------------------------------------------------------------
// Device pattern fill and bounded verification
// ---------------------------------------------------------------------------------------------
__host__ __device__ inline uint32_t patternWord(uint32_t seed, size_t index) {
  return seed * 2654435761u + static_cast<uint32_t>(index) * 2246822519u + 0x9e3779b9u;
}

static __global__ void fillPattern(uint32_t* data, size_t words, uint32_t seed) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
       i += stride) {
    data[i] = patternWord(seed, i);
  }
}

uint32_t vmmSeed(size_t i) { return 0x100 + 2 * static_cast<uint32_t>(i); }
uint32_t ordinarySeed(size_t i) { return 0x101 + 2 * static_cast<uint32_t>(i); }

struct Env {
  int device = 0;
  hipDeviceProp_t props{};
  hipMemAllocationProp prop{};
  hipMemAccessDesc access{};
  hipStream_t stream = nullptr;
  void* staging = nullptr;
  // Set after a timeout or execution error. The runtime or device cannot be trusted to release
  // anything, and a release call could block forever, so destructors skip cleanup. The process
  // exit reclaims the resources.
  bool abandoned = false;

  Env() = default;
  Env(const Env&) = delete;
  Env& operator=(const Env&) = delete;
  ~Env() {
    if (abandoned) return;
    if (staging != nullptr) (void)hipHostFree(staging);
    if (stream != nullptr) (void)hipStreamDestroy(stream);
  }
};

// Wait for the work queued on env.stream, polling so the wait has a deadline.
Result waitIdle(Env& env) {
  hipEvent_t event = nullptr;
  hipError_t rc = hipEventCreateWithFlags(&event, hipEventDisableTiming);
  if (rc != hipSuccess) return makeResult(Op::Sync, rc);
  rc = hipEventRecord(event, env.stream);
  if (rc == hipSuccess) {
    const auto deadline = std::chrono::steady_clock::now() + kOpDeadline;
    while ((rc = hipEventQuery(event)) == hipErrorNotReady) {
      if (std::chrono::steady_clock::now() > deadline) {
        // The event is intentionally not destroyed: destroying it could block on the stuck GPU.
        Result timeout;
        timeout.failure = Failure::Timeout;
        timeout.op = Op::Sync;
        timeout.rc = hipErrorNotReady;
        timeout.detail = "GPU work did not complete within " +
                         std::to_string(std::chrono::seconds(kOpDeadline).count()) + " s";
        return timeout;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }
  (void)hipEventDestroy(event);
  return makeResult(Op::Sync, rc);
}

hipError_t launchFill(Env& env, void* ptr, size_t bytes, uint32_t seed) {
  hipLaunchKernelGGL(fillPattern, dim3(2048), dim3(256), 0, env.stream, static_cast<uint32_t*>(ptr),
                     bytes / sizeof(uint32_t), seed);
  return hipGetLastError();
}

// Read `bytes` back through the pinned staging buffer and compare with the pattern for `seed`.
Result verifyRegion(Env& env, const void* src, size_t bytes, uint32_t seed, size_t* verified) {
  const auto* staging = static_cast<const uint32_t*>(env.staging);
  for (size_t offset = 0; offset < bytes; offset += kStagingBytes) {
    const size_t n = std::min(kStagingBytes, bytes - offset);
    const hipError_t rc =
        hipMemcpyAsync(env.staging, static_cast<const unsigned char*>(src) + offset, n,
                       hipMemcpyDeviceToHost, env.stream);
    if (rc != hipSuccess) return makeResult(Op::Copy, rc);
    Result waited = waitIdle(env);
    if (!waited.ok()) return waited;
    const size_t first_word = offset / sizeof(uint32_t);
    for (size_t j = 0; j < n / sizeof(uint32_t); ++j) {
      if (staging[j] != patternWord(seed, first_word + j)) {
        Result mismatch;
        mismatch.failure = Failure::Other;
        mismatch.op = Op::Copy;
        mismatch.detail = "device readback mismatch at byte offset " +
                          std::to_string(offset + j * sizeof(uint32_t));
        return mismatch;
      }
    }
    if (verified != nullptr) *verified += n;
  }
  return Result{};
}

size_t freeMemory() {
  size_t free_bytes = 0, total_bytes = 0;
  HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
  return free_bytes;
}

// ---------------------------------------------------------------------------------------------
// Fault injection at the HIP API boundary
// ---------------------------------------------------------------------------------------------
// Fails the nth (1-based) call of `op` with `rc` without calling HIP. Everything else, including
// the allocations made before and after, is real, so a rollback bug leaks real memory.
struct Fault {
  Op op = Op::Create;
  int nth = 0;
  hipError_t rc = hipSuccess;
  int seen = 0;
  bool fired = false;

  hipError_t intercept(Op called) {
    if (nth == 0 || called != op || ++seen != nth) return hipSuccess;
    fired = true;
    return rc;
  }
};

// ---------------------------------------------------------------------------------------------
// The allocation pool under test
// ---------------------------------------------------------------------------------------------
// One VA window holding up to kMaxPairs 32 MiB VMM chunks (the aimdo-style commit pattern), a
// hipMalloc buffer per chunk, and one pinned host buffer. Resources are tracked individually so a
// partial build can be rolled back exactly.
class Pool {
 public:
  // Each acquired resource (window, handle, mapping, hipMalloc, pinned buffer) is counted once when
  // acquired and once when its release succeeds, so a leak or a double release is visible.
  struct Stats {
    size_t acquired = 0, released = 0, release_calls = 0, verified_bytes = 0;
  };

  Pool(Env& env, Fault* fault) : env_(env), fault_(fault) {}
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;
  ~Pool() {
    if (!env_.abandoned) (void)release();
  }

  Result allocPinned(size_t bytes) {
    Result r =
        step(Op::HostMalloc, [&] { return hipHostMalloc(&pinned_, bytes, hipHostMallocDefault); });
    if (!r.ok()) {
      pinned_ = nullptr;
      return r;
    }
    pinned_bytes_ = bytes;
    ++stats_.acquired;
    std::memset(pinned_, kPinnedPattern, bytes);
    return r;
  }

  // Builds up to max_pairs (VMM chunk, hipMalloc buffer) pairs. Returns at the first failure and
  // leaves everything created so far in place for the caller to verify and release.
  Result build(size_t max_pairs) {
    Result r = step(Op::Reserve,
                    [&] { return hipMemAddressReserve(&window_, kWindowBytes, 0, nullptr, 0); });
    if (!r.ok()) {
      window_ = nullptr;
      return r;
    }
    ++stats_.acquired;
    for (size_t i = 0; i < std::min(max_pairs, kMaxPairs); ++i) {
      Chunk& c = chunks_[i];
      r = step(Op::Create, [&] { return hipMemCreate(&c.handle, kChunkSize, &env_.prop, 0); });
      if (!r.ok()) return r;
      c.created = true;
      ++stats_.acquired;
      r = step(Op::Map, [&] { return hipMemMap(address(i), kChunkSize, 0, c.handle, 0); });
      if (!r.ok()) return r;
      c.mapped = true;
      ++stats_.acquired;
      r = step(Op::SetAccess,
               [&] { return hipMemSetAccess(address(i), kChunkSize, &env_.access, 1); });
      if (!r.ok()) return r;
      r = step(Op::Launch, [&] { return launchFill(env_, address(i), kChunkSize, vmmSeed(i)); });
      if (!r.ok()) return r;
      c.filled = true;
      r = step(Op::Malloc, [&] { return hipMalloc(&ordinary_[i], kChunkSize); });
      if (!r.ok()) {
        ordinary_[i] = nullptr;
        return r;
      }
      ++stats_.acquired;
      r = step(Op::Launch,
               [&] { return launchFill(env_, ordinary_[i], kChunkSize, ordinarySeed(i)); });
      if (!r.ok()) return r;
      ordinary_filled_[i] = true;
      ++pairs_;
    }
    return Result{};
  }

  // Wait for the GPU, then check every byte that was successfully written.
  Result verify() {
    Result r = waitIdle(env_);
    if (!r.ok()) return r;
    for (size_t i = 0; i < kMaxPairs; ++i) {
      if (chunks_[i].mapped && chunks_[i].filled) {
        r = verifyRegion(env_, address(i), kChunkSize, vmmSeed(i), &stats_.verified_bytes);
        if (!r.ok()) return r;
      }
      if (ordinary_[i] != nullptr && ordinary_filled_[i]) {
        r = verifyRegion(env_, ordinary_[i], kChunkSize, ordinarySeed(i), &stats_.verified_bytes);
        if (!r.ok()) return r;
      }
    }
    if (pinned_ != nullptr) {
      const auto* bytes = static_cast<const unsigned char*>(pinned_);
      if (!std::all_of(bytes, bytes + pinned_bytes_,
                       [](unsigned char v) { return v == kPinnedPattern; })) {
        Result bad;
        bad.failure = Failure::Other;
        bad.op = Op::HostMalloc;
        bad.detail = "pinned host buffer corrupted";
        return bad;
      }
      stats_.verified_bytes += pinned_bytes_;
    }
    return Result{};
  }

  // Releases everything exactly once, in dependency order. Keeps going after an ordinary failure
  // so one bad call does not leak the rest, but stops at the first execution error (the device
  // cannot be trusted and a further call could block). Returns the first failure, an execution
  // error taking precedence. Never releases a still-mapped range.
  Result release() {
    Result first;
    // Runs one release call if `live` and cleanup was not abandoned; `done` runs on success.
    auto rel = [&](bool live, auto&& call, auto&& done) {
      if (!live || env_.abandoned) return;
      ++stats_.release_calls;
      Result r = real(Op::Release, call());
      if (r.ok()) {
        done();
        ++stats_.released;
      } else if (first.ok() || r.failure == Failure::Execution) {
        first = r;
      }
    };
    for (size_t i = 0; i < kMaxPairs; ++i) {
      rel(
          ordinary_[i] != nullptr, [&] { return hipFree(ordinary_[i]); },
          [&] { ordinary_[i] = nullptr; });
    }
    for (size_t i = 0; i < kMaxPairs; ++i) {
      rel(
          chunks_[i].mapped, [&] { return hipMemUnmap(address(i), kChunkSize); },
          [&] { chunks_[i].mapped = false; });
    }
    for (size_t i = 0; i < kMaxPairs; ++i) {
      rel(
          chunks_[i].created && !chunks_[i].mapped,
          [&] { return hipMemRelease(chunks_[i].handle); }, [&] { chunks_[i].created = false; });
    }
    rel(
        window_ != nullptr && !anyMapped(),
        [&] { return hipMemAddressFree(window_, kWindowBytes); }, [&] { window_ = nullptr; });
    rel(pinned_ != nullptr, [&] { return hipHostFree(pinned_); }, [&] { pinned_ = nullptr; });
    return first;
  }

  size_t pairs() const { return pairs_; }
  size_t liveVmm() const {
    return static_cast<size_t>(std::count_if(std::begin(chunks_), std::end(chunks_),
                                             [](const Chunk& c) { return c.mapped; }));
  }
  size_t liveOrdinary() const {
    return static_cast<size_t>(std::count_if(std::begin(ordinary_), std::end(ordinary_),
                                             [](void* p) { return p != nullptr; }));
  }
  size_t liveBytes() const { return (liveVmm() + liveOrdinary()) * kChunkSize; }
  void* pinned() const { return pinned_; }
  // No handle, mapping, pointer or window is left, so nothing can be used or released twice.
  bool empty() const {
    return window_ == nullptr && pinned_ == nullptr && liveOrdinary() == 0 && !anyCreated() &&
           !anyMapped();
  }
  const Stats& stats() const { return stats_; }

 private:
  struct Chunk {
    hipMemGenericAllocationHandle_t handle{};
    bool created = false, mapped = false, filled = false;
  };

  template <typename F> Result step(Op op, F&& call) {
    const hipError_t injected = fault_ != nullptr ? fault_->intercept(op) : hipSuccess;
    return injected != hipSuccess ? makeResult(op, injected) : real(op, call());
  }
  // Result of a real HIP call. An execution error means the device cannot be trusted, so all later
  // cleanup is skipped (it could block). Injected errors do not go through here.
  Result real(Op op, hipError_t rc) {
    Result r = makeResult(op, rc);
    if (r.failure == Failure::Execution) env_.abandoned = true;
    return r;
  }
  void* address(size_t i) const { return static_cast<unsigned char*>(window_) + i * kChunkSize; }
  bool anyMapped() const {
    return std::any_of(std::begin(chunks_), std::end(chunks_),
                       [](const Chunk& c) { return c.mapped; });
  }
  bool anyCreated() const {
    return std::any_of(std::begin(chunks_), std::end(chunks_),
                       [](const Chunk& c) { return c.created; });
  }

  Env& env_;
  Fault* fault_;
  void* window_ = nullptr;
  Chunk chunks_[kMaxPairs]{};
  void* ordinary_[kMaxPairs]{};
  bool ordinary_filled_[kMaxPairs]{};
  void* pinned_ = nullptr;
  size_t pinned_bytes_ = 0;
  size_t pairs_ = 0;
  Stats stats_;
};

// ---------------------------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------------------------
void initEnv(Env& env) {
  int count = 0;
  HIP_CHECK(hipGetDeviceCount(&count));
  if (const char* value = std::getenv("HIP_TEST_PRESSURE_DEVICE")) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    INFO("HIP_TEST_PRESSURE_DEVICE='" << value << "'");
    REQUIRE((end != value && *end == '\0'));
    REQUIRE((parsed >= 0 && parsed < count));
    env.device = static_cast<int>(parsed);
  }
  HIP_CHECK(hipSetDevice(env.device));
  HIP_CHECK(hipGetDeviceProperties(&env.props, env.device));
  std::cout << "[pressure] device " << env.device << " of " << count << ": " << env.props.name
            << ", " << env.props.gcnArchName << ", integrated=" << env.props.integrated
            << ", totalGlobalMem=" << env.props.totalGlobalMem << std::endl;
  const char* require_apu = std::getenv("HIP_TEST_PRESSURE_REQUIRE_APU");
  if (require_apu != nullptr && std::string(require_apu) == "1") {
    INFO("HIP_TEST_PRESSURE_REQUIRE_APU=1 but device " << env.device << " is not integrated");
    REQUIRE(env.props.integrated == 1);
  }

  int vmm_supported = 0;
  HIP_CHECK(hipDeviceGetAttribute(&vmm_supported,
                                  hipDeviceAttributeVirtualMemoryManagementSupported, env.device));
  if (vmm_supported == 0) {
    HIP_SKIP_TEST(HipTest::SkipReason::kVmmUnsupported);
  }
  env.prop.type = hipMemAllocationTypePinned;
  env.prop.location.type = hipMemLocationTypeDevice;
  env.prop.location.id = env.device;
  size_t granularity = 0;
  HIP_CHECK(
      hipMemGetAllocationGranularity(&granularity, &env.prop, hipMemAllocationGranularityMinimum));
  REQUIRE(granularity != 0);
  if (kChunkSize % granularity != 0) {
    HIP_SKIP_TEST("The 32 MiB regression fixture requires compatible VMM granularity.");
  }
  env.access.location = env.prop.location;
  env.access.flags = hipMemAccessFlagsProtReadWrite;
  HIP_CHECK(hipStreamCreate(&env.stream));
  HIP_CHECK(hipHostMalloc(&env.staging, kStagingBytes, hipHostMallocDefault));
}

// Fails the test with the classified error. After a timeout or execution error, or if the runtime
// stops accepting calls, cleanup is skipped because it cannot be trusted and might block.
void requireOk(Env& env, const Result& r, const char* phase) {
  if (r.ok()) return;
  const bool poisoned =
      r.failure == Failure::Execution || r.failure == Failure::Timeout || !deviceUsable();
  if (poisoned) env.abandoned = true;
  const bool no_binary =
      r.op == Op::Launch && (r.rc == hipErrorNoBinaryForGpu || r.rc == hipErrorInvalidKernelFile);
  FAIL(phase << ": " << r.describe()
             << (poisoned ? " (device/runtime unusable; cleanup skipped, not an OOM)" : "")
             << (no_binary ? " (this binary has no code object for the selected GPU; build for "
                             "its architecture or pick another device)"
                           : ""));
}

void requireBalanced(const Pool::Stats& s) {
  INFO("acquired " << s.acquired << ", released " << s.released << ", release calls "
                   << s.release_calls);
  REQUIRE(s.released == s.acquired);
  REQUIRE(s.release_calls == s.acquired);  // a forgotten or repeated release shows up here
}

// Accepts an allocation OOM (consumes the error, returns true). Anything else must be success.
bool acceptOom(Env& env, const Result& r, const char* phase) {
  if (r.failure != Failure::AllocationOom) {
    requireOk(env, r, phase);
    return false;
  }
  (void)hipGetLastError();
  REQUIRE(hipGetLastError() == hipSuccess);
  return true;
}

// Primes HIP's internal buffers and caches so the free-memory baseline is stable. Runs the same
// shape as the test. An allocation OOM here is fine on a small device. Anything else is not.
void warmUp(Env& env) {
  Pool pool(env, nullptr);
  acceptOom(env, pool.allocPinned(kPinnedBytes), "warm-up hipHostMalloc");
  acceptOom(env, pool.build(kMaxPairs), "warm-up build");
  requireOk(env, pool.verify(), "warm-up verify");
  requireOk(env, pool.release(), "warm-up release");
  REQUIRE(pool.empty());
}

// After the pressure is gone: allocate, write with a kernel, synchronize, read back, free.
void recover(Env& env, size_t bytes) {
  bytes = std::max(bytes, 2 * kChunkSize);
  void* probe = nullptr;
  requireOk(env, makeResult(Op::Malloc, hipMalloc(&probe, bytes)), "recovery hipMalloc");
  requireOk(env, makeResult(Op::Launch, launchFill(env, probe, bytes, 0xa7)), "recovery fill");
  requireOk(env, waitIdle(env), "recovery synchronize");
  size_t verified = 0;
  requireOk(env, verifyRegion(env, probe, bytes, 0xa7, &verified), "recovery readback");
  REQUIRE(verified == bytes);
  requireOk(env, makeResult(Op::Release, hipFree(probe)), "recovery hipFree");
  REQUIRE(hipGetLastError() == hipSuccess);
  REQUIRE(deviceUsable());
}

// Checks that releasing everything returned hipMemGetInfo free memory to its pre-test value.
void requireNoLeak(size_t free_before, size_t free_after, const char* when) {
  INFO(when << ": hipMemGetInfo free before " << free_before << " B, after " << free_after
            << " B (tolerance " << kLeakTolerance << " B)");
  // hipMemGetInfo is device-wide, so other processes on a shared node can move it. Set
  // HIP_TEST_PRESSURE_SKIP_FREE_CHECK=1 there and rely on the per-resource accounting instead.
  const char* skip = std::getenv("HIP_TEST_PRESSURE_SKIP_FREE_CHECK");
  if (skip != nullptr && std::string(skip) == "1") return;
  REQUIRE(free_after + kLeakTolerance >= free_before);
}
}  // namespace

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

/**
 * Test Description
 * ------------------------
 *  - Keeps up to 1 GiB of VMM (one VA window, 32 MiB chunks) and hipMalloc buffers alive with
 *    256 MiB of touched pageable and 64 MiB of pinned host memory, all written with a kernel.
 *  - Oversized requests are rejected and the data must read back unchanged.
 *  - Releases everything, requires free memory to return to baseline, then a fresh allocation,
 *    write, synchronize and readback must succeed.
 */
HIP_TEST_CASE(Stress_hipMemMixedAllocation_Recovery) {
  Env env;
  initEnv(env);
  warmUp(env);
  const size_t base_free = freeMemory();

  size_t oom_events = 0, live_bytes = 0, verified_bytes = 0;
  {
    std::vector<unsigned char> host_ballast;
    try {
      host_ballast.assign(kHostBallastBytes, kBallastPattern);
    } catch (const std::bad_alloc&) {
      HIP_SKIP_TEST("Host ballast cannot be allocated; the GPU path was not tested.");
    }

    Pool pool(env, nullptr);
    oom_events += acceptOom(env, pool.allocPinned(kPinnedBytes), "hipHostMalloc");
    oom_events += acceptOom(env, pool.build(kMaxPairs), "build");
    INFO("completed mixed allocation pairs: " << pool.pairs());
    REQUIRE(pool.pairs() > 0);

    // Reject impossible requests while valid allocations are live. These test argument
    // rejection, not exhaustion.
    void* rejected = nullptr;
    const hipError_t malloc_rc = hipMalloc(&rejected, std::numeric_limits<size_t>::max());
    if (isExecutionError(malloc_rc)) requireOk(env, makeResult(Op::Malloc, malloc_rc), "oversized");
    if (malloc_rc == hipSuccess) HIP_CHECK(hipFree(rejected));
    HIP_CHECK_ERROR(malloc_rc, hipErrorOutOfMemory);
    REQUIRE(rejected == nullptr);
    (void)hipGetLastError();
    REQUIRE(hipGetLastError() == hipSuccess);

    size_t total_bytes = 0, unused_free = 0;
    HIP_CHECK(hipMemGetInfo(&unused_free, &total_bytes));
    size_t granularity = 0;
    HIP_CHECK(hipMemGetAllocationGranularity(&granularity, &env.prop,
                                             hipMemAllocationGranularityMinimum));
    const size_t huge = ((total_bytes * 64) / granularity + 1) * granularity;
    hipMemGenericAllocationHandle_t huge_handle{};
    const hipError_t create_rc = hipMemCreate(&huge_handle, huge, &env.prop, 0);
    if (isExecutionError(create_rc)) requireOk(env, makeResult(Op::Create, create_rc), "oversized");
    if (create_rc == hipSuccess) HIP_CHECK(hipMemRelease(huge_handle));
    INFO("hipMemCreate of " << huge << " B returned " << hipGetErrorName(create_rc));
    REQUIRE((create_rc == hipErrorOutOfMemory || create_rc == hipErrorInvalidValue));
    (void)hipGetLastError();
    REQUIRE(hipGetLastError() == hipSuccess);
    REQUIRE(deviceUsable());

    requireOk(env, pool.verify(), "verify after rejected requests");
    REQUIRE(std::all_of(host_ballast.begin(), host_ballast.end(),
                        [](unsigned char v) { return v == kBallastPattern; }));
    live_bytes = pool.liveBytes();

    requireOk(env, pool.release(), "release");
    REQUIRE(pool.empty());
    requireBalanced(pool.stats());
    verified_bytes = pool.stats().verified_bytes;
  }
  std::cout << "[pressure] live GPU bytes " << live_bytes << ", verified " << verified_bytes
            << " B, allocation OOM events " << oom_events << std::endl;

  const size_t free_released = freeMemory();
  requireNoLeak(base_free, free_released, "after release");
  recover(env, live_bytes);
  // Informational: HIP can keep a freed buffer cached and not report it as free again (seen for a
  // 1 GiB hipMalloc on an APU). That is cache retention, not a leak, so it is logged, not checked.
  std::cout << "[pressure] hipMemGetInfo free: baseline " << base_free << ", after release "
            << free_released << ", after recovery " << freeMemory() << std::endl;
}

/**
 * Test Description
 * ------------------------
 *  - Fails one HIP call (not made; the chosen error is returned) at several points of a real
 *    build. Everything else is real, so a rollback bug leaks real memory.
 *  - Checks classification (execution errors are never OOM), the exact partial state, survivor
 *    data, exactly-once release, free memory at baseline, and recovery.
 */
HIP_TEST_CASE(Stress_hipMemMixedAllocation_InjectedFailure) {
  struct Row {
    const char* name;
    Op op;
    int nth;
    hipError_t rc;
    Failure expect;
    size_t pairs, vmm_live, ordinary_live;
  };
  // Calls per pair, in order: hipMemCreate, hipMemMap, hipMemSetAccess, launch, hipMalloc, launch.
  static const Row rows[] = {
      {"create #1 oom", Op::Create, 1, hipErrorOutOfMemory, Failure::AllocationOom, 0, 0, 0},
      {"malloc #3 oom (partial pair)", Op::Malloc, 3, hipErrorOutOfMemory, Failure::AllocationOom,
       2, 3, 2},
      {"map #3 oom is a mapping failure", Op::Map, 3, hipErrorOutOfMemory, Failure::Mapping, 2, 2,
       2},
      {"set access #3 invalid", Op::SetAccess, 3, hipErrorInvalidValue, Failure::Access, 2, 3, 2},
      {"malloc #2 launch failure is not oom", Op::Malloc, 2, hipErrorLaunchFailure,
       Failure::Execution, 1, 2, 1},
      {"launch #3 launch failure", Op::Launch, 3, hipErrorLaunchFailure, Failure::Execution, 1, 2,
       1},
      {"pinned host malloc oom", Op::HostMalloc, 1, hipErrorOutOfMemory, Failure::AllocationOom,
       kMaxPairs, kMaxPairs, kMaxPairs},
      {"reserve #1 oom is a setup failure", Op::Reserve, 1, hipErrorOutOfMemory, Failure::Other, 0,
       0, 0},
  };
  const Row& row = rows[GENERATE(range(0, static_cast<int>(std::size(rows))))];
  INFO("row: " << row.name);

  Env env;
  initEnv(env);
  warmUp(env);
  const size_t base_free = freeMemory();
  // The rows assume no real pressure, so skip on a device too small to run them undisturbed.
  if (base_free < 4 * kWindowBytes) {
    HIP_SKIP_TEST("Not enough free device memory for an unpressured injection run.");
  }

  Fault fault;
  fault.op = row.op;
  fault.nth = row.nth;
  fault.rc = row.rc;
  size_t oom_events = 0;
  {
    Pool pool(env, &fault);
    const Result pinned = pool.allocPinned(kPinnedBytes);
    if (!fault.fired) requireOk(env, pinned, "non-injected hipHostMalloc");
    const bool fault_fired_before_build = fault.fired;
    const Result built = pool.build(kMaxPairs);
    if (fault_fired_before_build || !fault.fired) {
      requireOk(env, built, "non-injected build");
    }
    const Result& got = pinned.ok() ? built : pinned;
    INFO("injected failure surfaced as: " << got.describe());

    REQUIRE(fault.fired);     // the injection point was reached
    REQUIRE_FALSE(got.ok());  // no false success
    REQUIRE(got.failure == row.expect);
    REQUIRE(got.op == row.op);
    REQUIRE(got.rc == row.rc);
    if (got.failure == Failure::AllocationOom) ++oom_events;
    if (row.rc == hipErrorLaunchFailure) REQUIRE(oom_events == 0);  // execution error is never OOM
    if (row.op == Op::HostMalloc) {
      REQUIRE(pool.pinned() == nullptr);  // failed allocation returns no stale pointer
    }
    REQUIRE(pool.pairs() == row.pairs);
    REQUIRE(pool.liveVmm() == row.vmm_live);
    REQUIRE(pool.liveOrdinary() == row.ordinary_live);

    // The injected error did not poison the device, so the surviving data must still be intact.
    requireOk(env, pool.verify(), "verify survivors");
    requireOk(env, pool.release(), "release after injected failure");
    REQUIRE(pool.empty());
    requireBalanced(pool.stats());
  }
  REQUIRE(deviceUsable());
  requireNoLeak(base_free, freeMemory(), "after injected failure and release");
  recover(env, 2 * kChunkSize);
}
