/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/batch_copy_broadcast.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

// Below kB2BMinSize (16 KB) in DmaCopyBroadcast, so with SDMA enabled a
// broadcast-capable, non-gfx125 agent selects the SDMA broadcast packet - the
// route whose misaligned-pair rejection must fall back to fan-out.
constexpr size_t kCopyBytes = 4 * 1024;
constexpr size_t kBufBytes = 8 * 1024;
constexpr size_t kCopyWords = kCopyBytes / sizeof(uint32_t);
// 8 bytes differ in the low 5 bits (SDMA_PKT_COPY_LINEAR_BROADCAST::kDstAlignMask_
// == 0x1F), so a page-aligned pair offset by this is unencodable by the packet.
constexpr size_t kMisalign = 8;
constexpr size_t kNumDsts = 4;
constexpr uint32_t kSeed = 0x5Au;

// Bound every device wait. Pre-silicon runs are much slower, so the environment
// can widen the bound for those runs only (same override as
// broadcast_capability_query.cc).
uint64_t WaitTimeoutSeconds() {
  constexpr uint64_t kDefaultSeconds = 60;
  const char* env = std::getenv("ROCRTST_WAIT_TIMEOUT_SEC");
  if (env == nullptr) return kDefaultSeconds;
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env, &end, 10);
  // A malformed override must not silently disable the bound.
  if (errno != 0 || end == env || *end != '\0' || parsed == 0) return kDefaultSeconds;
  return static_cast<uint64_t>(parsed);
}

// Waits for the signal to reach 0 before an absolute deadline. hsa.h allows
// hsa_signal_wait_* to return before the timeout with the condition unmet, so
// retry until the condition holds or the clock has passed the deadline.
// Returns false on a real deadline miss.
bool WaitForZero(hsa_signal_t signal) {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return false;
  const uint64_t timeout_ticks = ticks_per_second * WaitTimeoutSeconds();
  uint64_t start = 0;
  const bool have_clock =
      hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &start) == HSA_STATUS_SUCCESS;
  while (true) {
    if (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, timeout_ticks,
                                  HSA_WAIT_STATE_BLOCKED) == 0)
      return true;
    uint64_t now = 0;
    if (!have_clock || hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now) != HSA_STATUS_SUCCESS)
      return false;
    if (now - start >= timeout_ticks) return false;
  }
}

void FillPattern(uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) buf[i] = static_cast<uint32_t>(i) * 7u + seed;
}

bool CheckPattern(const uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i)
    if (buf[i] != static_cast<uint32_t>(i) * 7u + seed) return false;
  return true;
}

// A buffer every listed agent can access.
class SharedBuffer {
 public:
  SharedBuffer() = default;
  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;
  ~SharedBuffer() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }
  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes,
                        const std::vector<hsa_agent_t>& agents) {
    hsa_status_t err = hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr_);
    if (err != HSA_STATUS_SUCCESS) {
      ptr_ = nullptr;
      return err;
    }
    return hsa_amd_agents_allow_access(static_cast<uint32_t>(agents.size()), agents.data(),
                                       nullptr, ptr_);
  }
  void* get() const { return ptr_; }
  uint32_t* words() const { return static_cast<uint32_t*>(ptr_); }
  // Give up ownership without freeing. Used only when a copy is still in flight
  // past its deadline: freeing pages an engine may still write faults the GPU
  // and aborts the whole rocrtst process, so leak instead.
  void Disown() { ptr_ = nullptr; }

 private:
  void* ptr_ = nullptr;
};

class Signal {
 public:
  Signal() { created_ = hsa_signal_create(1, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS; }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }
  void Arm() { hsa_signal_store_screlease(signal_, 1); }
  // See SharedBuffer::Disown(). An outstanding copy still holds this signal.
  void Disown() { created_ = false; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

// Copies and waits. On a timeout the copy's own signal is leaked, and the
// caller must disown the buffers, since the copy may still be running.
bool CopyAndWait(void* dst, hsa_agent_t dst_agent, const void* src, hsa_agent_t src_agent,
                 size_t bytes, const char* label) {
  Signal done;
  if (!done.ok()) {
    ADD_FAILURE() << label << ": cannot create signal";
    return false;
  }
  hsa_status_t err =
      hsa_amd_memory_async_copy(dst, dst_agent, src, src_agent, bytes, 0, nullptr, done.get());
  if (err != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << label << ": async copy returned " << err;
    return false;
  }
  if (!WaitForZero(done.get())) {
    done.Disown();
    ADD_FAILURE() << label << ": async copy timed out";
    return false;
  }
  return true;
}

// Coarse-grained global memory on this agent, reachable by its own engines.
// Returns a zero handle if the agent has none.
hsa_amd_memory_pool_t FindAllocatableGlobalPool(hsa_agent_t agent) {
  hsa_amd_memory_pool_t pool = {0};
  hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        hsa_amd_segment_t segment;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) !=
                HSA_STATUS_SUCCESS ||
            segment != HSA_AMD_SEGMENT_GLOBAL)
          return HSA_STATUS_SUCCESS;
        bool alloc_allowed = false;
        if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                         &alloc_allowed) != HSA_STATUS_SUCCESS ||
            !alloc_allowed)
          return HSA_STATUS_SUCCESS;
        *static_cast<hsa_amd_memory_pool_t*>(data) = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &pool);
  return pool;
}

int HexDigit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  return -1;
}

// Whether this GPU's SDMA engine has the broadcast packet, mirroring
// BlitSdmaBase's broadcast_supported_ rule (gfx90a, gfx94x/gfx95x, gfx10+).
bool HasBroadcastPacket(const char* name) {
  if (std::strncmp(name, "gfx", 3) != 0) return false;
  const char* v = name + 3;
  const size_t n = std::strspn(v, "0123456789abcdef");
  if (n < 3) return false;
  const int major = n == 3 ? HexDigit(v[0]) : HexDigit(v[0]) * 10 + HexDigit(v[1]);
  if (major >= 10) return true;
  if (major != 9) return false;
  const int minor = HexDigit(v[1]);
  const int stepping = HexDigit(v[2]);
  return minor >= 4 || (minor == 0 && stepping >= 10);
}

// Why a broadcast of kCopyBytes on this GPU is expected NOT to take the SDMA
// broadcast packet, or an empty string if it is. Mirrors DmaCopyBroadcast's
// routing; the public API cannot report the route, so this is informational,
// so that a log reader can tell a pass that checked the fall-back from one that
// only checked completion and data.
std::string NonPacketRouteReason(const char* name) {
  const char* sdma = std::getenv("HSA_ENABLE_SDMA");
  if (sdma != nullptr && std::strcmp(sdma, "0") == 0) return "HSA_ENABLE_SDMA=0 (shader blit)";
  const char* b2b = std::getenv("HSA_SDMA_LINEAR_B2B");
  if (b2b != nullptr && std::strcmp(b2b, "1") == 0)
    return "HSA_SDMA_LINEAR_B2B=1 (linear B2B fan-out)";
  if (std::strncmp(name, "gfx125", 6) == 0) return "gfx125+ uses the multicast packet";
  if (!HasBroadcastPacket(name)) return "no SDMA broadcast packet on this GPU (fan-out)";
  return "";
}

// Runs the three broadcast cases on one GPU and checks every destination.
void RunOnGpu(hsa_agent_t gpu, hsa_agent_t cpu, hsa_amd_memory_pool_t cpu_pool,
              hsa_amd_memory_pool_t dev_pool) {
  char name[64] = {0};
  ASSERT_SUCCESS(hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name));

  const std::string reason = NonPacketRouteReason(name);
  if (reason.empty()) {
    std::cout << "[ INFO     ] " << name
              << ": expected route is the SDMA broadcast packet; this run checks the "
                 "fall-back to fan-out"
              << std::endl;
  } else {
    std::cout << "[ INFO     ] " << name << ": " << reason
              << "; this run checks completion and data only, not the fall-back" << std::endl;
  }

  // The GPU needs access to every buffer it copies; the CPU reaches the host
  // pools natively. Granting only the GPU avoids a device-pool CPU grant that
  // fails on non-large-BAR parts.
  const std::vector<hsa_agent_t> grant = {gpu};
  SharedBuffer host_src, host_dst, dev_src;
  SharedBuffer dev_dst[kNumDsts];
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool, kBufBytes, grant));
  ASSERT_SUCCESS(host_dst.Allocate(cpu_pool, kBufBytes, grant));
  ASSERT_SUCCESS(dev_src.Allocate(dev_pool, kBufBytes, grant));
  for (auto& dst : dev_dst) ASSERT_SUCCESS(dst.Allocate(dev_pool, kBufBytes, grant));

  Signal sig;
  ASSERT_TRUE(sig.ok());

  // A copy outlived its deadline: leak everything it may still touch.
  auto abandon = [&]() {
    host_src.Disown();
    host_dst.Disown();
    dev_src.Disown();
    for (auto& dst : dev_dst) dst.Disown();
    sig.Disown();
  };

  FillPattern(host_src.words(), kCopyWords, kSeed);
  if (!CopyAndWait(dev_src.get(), gpu, host_src.get(), cpu, kCopyBytes, "host to device")) {
    abandon();
    return;
  }

  // Broadcasts kCopyBytes from dev_src to `dsts`, then reads every destination
  // back. Returns false after recording a failure.
  auto run_case = [&](const char* what, std::vector<void*> dsts) -> bool {
    for (auto& dst : dev_dst) {
      if (hsa_amd_memory_fill(dst.get(), 0, kBufBytes / sizeof(uint32_t)) != HSA_STATUS_SUCCESS) {
        ADD_FAILURE() << name << ": " << what << ": cannot clear destinations";
        return false;
      }
    }
    std::vector<hsa_agent_t> dst_agents(dsts.size(), gpu);
    hsa_amd_memory_copy_op_t op;
    memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
    op.num_entries = static_cast<uint16_t>(dsts.size());
    op.completion_signal = sig.get();
    op.src = dev_src.get();
    op.src_agent = gpu;
    op.dst_agent_list = dst_agents.data();
    op.dst_list = dsts.data();
    op.size = kCopyBytes;
    sig.Arm();
    // A legal broadcast must succeed whatever the destinations' alignment: a
    // pair the broadcast packet cannot encode must fall back to fan-out.
    const hsa_status_t err = hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
    if (err != HSA_STATUS_SUCCESS) {
      ADD_FAILURE() << name << ": " << what << ": broadcast returned 0x" << std::hex << err
                    << std::dec;
      return false;
    }
    if (!WaitForZero(sig.get())) {
      abandon();
      ADD_FAILURE() << name << ": " << what << ": broadcast did not complete in time";
      return false;
    }
    for (size_t i = 0; i < dsts.size(); ++i) {
      memset(host_dst.get(), 0, kBufBytes);
      if (!CopyAndWait(host_dst.get(), cpu, dsts[i], gpu, kCopyBytes, "device to host")) {
        abandon();
        return false;
      }
      if (!CheckPattern(host_dst.words(), kCopyWords, kSeed)) {
        ADD_FAILURE() << name << ": " << what << ": destination " << i << " data mismatch";
        return false;
      }
    }
    return true;
  };

  auto offset = [](const SharedBuffer& b) {
    return static_cast<void*>(static_cast<uint8_t*>(b.get()) + kMisalign);
  };
  if (!run_case("aligned pair", {dev_dst[0].get(), dev_dst[1].get()})) return;
  if (!run_case("misaligned pair", {dev_dst[0].get(), offset(dev_dst[1])})) return;
  // Only the second pair is misaligned, so the packet's per-pair check must
  // look past the first pair.
  run_case("second pair misaligned",
           {dev_dst[0].get(), dev_dst[1].get(), dev_dst[2].get(), offset(dev_dst[3])});
}

}  // namespace

BatchCopyBroadcastTest::BatchCopyBroadcastTest() : TestBase() {
  set_title("RocR Batch Copy Broadcast Fallback Test");
  set_description(
      "LINEAR_BROADCAST through hsa_amd_memory_async_batch_copy to a destination "
      "pair the SDMA broadcast packet cannot encode (misaligned) must fall back "
      "to fan-out and copy correctly, not fail with INVALID_ARGUMENT.");
}

BatchCopyBroadcastTest::~BatchCopyBroadcastTest() {}

void BatchCopyBroadcastTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void BatchCopyBroadcastTest::Run() {
  if (!rocrtst::CheckProfile(this)) return;
  TestBase::Run();
}

void BatchCopyBroadcastTest::Close() { TestBase::Close(); }

void BatchCopyBroadcastTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) return;
  TestBase::DisplayResults();
}

void BatchCopyBroadcastTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void BatchCopyBroadcastTest::MisalignedDstFallsBackTest() {
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  const hsa_agent_t cpu = *cpu_device();

  size_t tested = 0;
  for (hsa_agent_t gpu : gpus) {
    char name[64] = {0};
    ASSERT_SUCCESS(hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name));
    // 0 means no engine on this agent can serve a broadcast (SDMA unavailable
    // and no BroadcastCopy shader), so there is nothing to exercise.
    uint32_t max_bcast_dsts = 0;
    ASSERT_SUCCESS(hsa_agent_get_info(
        gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS),
        &max_bcast_dsts));
    if (max_bcast_dsts < kNumDsts) {
      std::cout << "[ INFO     ] " << name << ": skipped, cannot serve a " << kNumDsts
                << "-destination broadcast (ceiling " << max_bcast_dsts << ")" << std::endl;
      continue;
    }
    const hsa_amd_memory_pool_t dev_pool = FindAllocatableGlobalPool(gpu);
    if (dev_pool.handle == 0) {
      std::cout << "[ INFO     ] " << name << ": skipped, no allocatable device pool"
                << std::endl;
      continue;
    }
    ++tested;
    RunOnGpu(gpu, cpu, cpu_pool(), dev_pool);
  }
  if (tested == 0) rocrtst::SkipCurrentTest("no GPU can serve a broadcast");
}
