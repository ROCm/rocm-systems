// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Standalone HIP payload for the stock-driver guest in docs/gfx950-vfio.md.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

struct PeerWords {
  unsigned counter;
  unsigned guard;
  unsigned long long value;
  uint4 results;
};

__global__ void update(PeerWords *peer) {
  const unsigned hit = atomicCAS_system(&peer->counter, 5, 8);
  const unsigned miss = atomicCAS_system(&peer->counter, 5, 10);
  const auto old = atomicAdd_system(&peer->value, 0x100000001ULL);
  peer->results =
      make_uint4(hit, miss, static_cast<unsigned>(old), static_cast<unsigned>(old >> 32));
}

void check(hipError_t status, const char *operation) {
  if (status != hipSuccess) {
    std::fprintf(stderr, "%s failed with %s\n", operation, hipGetErrorString(status));
    std::exit(EXIT_FAILURE);
  }
}

} // namespace

int main() {
  int count = 0;
  check(hipGetDeviceCount(&count), "enumerate GPUs");
  if (count < 2) {
    std::fprintf(stderr, "expected peers, found %d GPUs\n", count);
    return EXIT_FAILURE;
  }

  for (int owner = 0; owner < count; ++owner) {
    hipDeviceProp_t properties{};
    check(hipGetDeviceProperties(&properties, owner), "query GPU topology");
    std::printf("GPU %d L2 cache %d bytes\n", owner, properties.l2CacheSize);
    if (properties.l2CacheSize != 4 * 1024 * 1024) {
      return EXIT_FAILURE;
    }

    const int requester = (owner + 1) % count;
    const PeerWords initial{5, 0xfee1faceU, 0x3100000007ULL, {}};
    PeerWords *peer = nullptr;
    check(hipSetDevice(owner), "select owner");
    check(hipMalloc(&peer, sizeof(initial)), "allocate owner VRAM");
    check(hipMemcpy(peer, &initial, sizeof(initial), hipMemcpyHostToDevice), "initialize owner");

    check(hipSetDevice(requester), "select requester");
    check(hipDeviceEnablePeerAccess(owner, 0), "enable peer access");
    hipEvent_t start{}, stop{};
    check(hipEventCreate(&start), "create start event");
    check(hipEventCreate(&stop), "create stop event");
    check(hipEventRecord(start), "record start event");
    update<<<1, 1>>>(peer);
    check(hipGetLastError(), "launch peer kernel");
    check(hipEventRecord(stop), "record stop event");
    check(hipDeviceSynchronize(), "wait for peer kernel");
    float elapsed_ms = 0;
    check(hipEventElapsedTime(&elapsed_ms, start, stop), "time peer kernel");
    check(hipEventDestroy(stop), "destroy stop event");
    check(hipEventDestroy(start), "destroy start event");
    if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0) {
      std::fprintf(stderr, "GPU %d reported invalid event duration %g ms\n", requester, elapsed_ms);
      return EXIT_FAILURE;
    }
    check(hipDeviceDisablePeerAccess(owner), "disable peer access");

    PeerWords observed{};
    check(hipSetDevice(owner), "reselect owner");
    check(hipMemcpy(&observed, peer, sizeof(observed), hipMemcpyDeviceToHost), "read owner");
    check(hipFree(peer), "free owner VRAM");
    const auto result = observed.results;
    const auto old = (static_cast<unsigned long long>(result.w) << 32) | result.z;
    std::printf("GPU %d -> %d CAS32 returned %u and %u, ADD64 returned %#llx, "
                "owner has %u %#x %#llx\n",
                requester, owner, result.x, result.y, old, observed.counter, observed.guard,
                observed.value);
    if (result.x != 5 || result.y != 8 || old != initial.value || observed.counter != 8 ||
        observed.guard != initial.guard || observed.value != initial.value + 0x100000001ULL) {
      return EXIT_FAILURE;
    }
  }

  std::printf("peer atomics PASS on %d GPUs\n", count);
  return EXIT_SUCCESS;
}
