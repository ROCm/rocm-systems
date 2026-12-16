/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/batch_copy_b2b_direction_test.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

// Inside the default HSA_SDMA_LINEAR_B2B window [16 KiB, 64 KiB], so every
// entry of the multi-entry ops below takes the linearB2B branch.
constexpr size_t kEntryBytes = 32 * 1024;
constexpr size_t kEntryWords = kEntryBytes / sizeof(uint32_t);
constexpr uint32_t kNumEntries = 4;
constexpr uint64_t kWaitSeconds = 30;
// Engines of the xGMI band are reported from HSA_AMD_SDMA_ENGINE_2 upward.
constexpr uint32_t kXgmiEngineBits = ~static_cast<uint32_t>(HSA_AMD_SDMA_ENGINE_0 |
                                                            HSA_AMD_SDMA_ENGINE_1);

bool WaitForZero(hsa_signal_t signal) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  const hsa_signal_value_t value = hsa_signal_wait_scacquire(
      signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * kWaitSeconds, HSA_WAIT_STATE_BLOCKED);
  return value == 0;
}

void FillPattern(uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) buf[i] = static_cast<uint32_t>(i) * 7u + seed;
}

bool CheckPattern(const uint32_t* buf, size_t words, uint32_t seed) {
  for (size_t i = 0; i < words; ++i) {
    if (buf[i] != static_cast<uint32_t>(i) * 7u + seed) return false;
  }
  return true;
}

class SharedBuffer {
 public:
  SharedBuffer() = default;
  ~SharedBuffer() {
    if (ptr_ != nullptr) hsa_amd_memory_pool_free(ptr_);
  }
  SharedBuffer(const SharedBuffer&) = delete;
  SharedBuffer& operator=(const SharedBuffer&) = delete;
  SharedBuffer(SharedBuffer&&) = delete;
  SharedBuffer& operator=(SharedBuffer&&) = delete;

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

  // See batch_copy_dep_signal_limit_test.cc for why this exists: skip the
  // free on a timed-out wait, since a copy may still be in flight.
  void Leak() { ptr_ = nullptr; }

 private:
  void* ptr_ = nullptr;
};

class Signal {
 public:
  explicit Signal(hsa_signal_value_t initial) {
    created_ = hsa_signal_create(initial, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS;
  }
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  Signal(const Signal&) = delete;
  Signal& operator=(const Signal&) = delete;
  Signal(Signal&&) = delete;
  Signal& operator=(Signal&&) = delete;
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }
  void Leak() { created_ = false; }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

uint32_t EngineFreeMask(hsa_agent_t dst_agent, hsa_agent_t src_agent) {
  uint32_t mask = 0;
  if (hsa_amd_memory_copy_engine_status(dst_agent, src_agent, &mask) != HSA_STATUS_SUCCESS)
    return 0;
  return mask;
}

// A completed copy's engine may report busy until its read pointer catches up.
uint32_t WaitForFreeEngines(hsa_agent_t dst_agent, hsa_agent_t src_agent, uint32_t want) {
  uint32_t mask = 0;
  for (int i = 0; i < 1000; ++i) {
    mask = EngineFreeMask(dst_agent, src_agent);
    if ((mask & want) == want) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return mask;
}

uint32_t AgentInfoU32(hsa_agent_t agent, hsa_amd_agent_info_t attribute) {
  uint32_t value = 0;
  if (hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(attribute), &value) !=
      HSA_STATUS_SUCCESS)
    return 0;
  return value;
}

bool LinkIsXgmi(hsa_agent_t src_gpu, hsa_amd_memory_pool_t dst_pool) {
  uint32_t hops = 0;
  if (hsa_amd_agent_memory_pool_get_info(src_gpu, dst_pool,
                                         HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
                                         &hops) != HSA_STATUS_SUCCESS ||
      hops == 0)
    return false;
  std::vector<hsa_amd_memory_pool_link_info_t> links(hops);
  if (hsa_amd_agent_memory_pool_get_info(src_gpu, dst_pool,
                                         HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
                                         links.data()) != HSA_STATUS_SUCCESS)
    return false;
  return links[0].link_type == HSA_AMD_LINK_INFO_TYPE_XGMI;
}

// Seeds a device buffer through a staging host copy, so its content is known without
// assuming the device pool is host-visible.
bool SeedDevice(void* dev, hsa_agent_t gpu, hsa_agent_t cpu, hsa_amd_memory_pool_t cpu_pool,
                const std::vector<hsa_agent_t>& agents, uint32_t seed) {
  SharedBuffer host_seed;
  if (host_seed.Allocate(cpu_pool, kEntryBytes, agents) != HSA_STATUS_SUCCESS) return false;
  FillPattern(host_seed.words(), kEntryWords, seed);
  Signal done(1);
  if (!done.ok()) return false;
  if (hsa_amd_memory_async_copy(dev, gpu, host_seed.get(), cpu, kEntryBytes, 0, nullptr,
                                done.get()) != HSA_STATUS_SUCCESS)
    return false;
  return WaitForZero(done.get());
}

// Submits one multi-entry LINEAR op held behind an unsignaled dependency, reads the free
// engine mask for (query_dst, query_src) while the op sits on its engine, then releases
// it. Returns false when the op cannot be submitted or does not complete.
struct GatedResult {
  uint32_t idle_mask = 0;
  uint32_t held_mask = 0;
  // Set when the submission itself waited for the gate.
  bool submit_blocked = false;
};

// @p op carries everything but its completion signal.
bool RunGatedOp(hsa_amd_memory_copy_op_t op, hsa_agent_t query_dst, hsa_agent_t query_src,
                uint32_t want_idle, GatedResult* result) {
  result->idle_mask = WaitForFreeEngines(query_dst, query_src, want_idle);

  Signal gate(1);
  Signal done(1);
  if (!gate.ok() || !done.ok()) return false;
  op.completion_signal = done.get();

  // Releases the gate if the submission does not return, so a blit that waits on the host
  // cannot hang the test.
  std::atomic<bool> submitted{false};
  std::atomic<bool> released{false};
  std::thread watchdog([&]() {
    for (int i = 0; i < 5000 && !submitted.load(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (!submitted.load()) {
      released.store(true);
      hsa_signal_store_screlease(gate.get(), 0);
    }
  });
  const hsa_signal_t deps[1] = {gate.get()};
  const hsa_status_t status = hsa_amd_memory_async_batch_copy(&op, 1, 1, deps);
  result->held_mask = EngineFreeMask(query_dst, query_src);
  submitted.store(true);
  watchdog.join();
  result->submit_blocked = released.load();
  hsa_signal_store_screlease(gate.get(), 0);
  if (status != HSA_STATUS_SUCCESS) {
    // Ops of a failed call may already be queued; leave their signals alive.
    gate.Leak();
    done.Leak();
    return false;
  }

  if (!WaitForZero(done.get())) {
    // The engine may still write these signals; do not free them.
    gate.Leak();
    done.Leak();
    return false;
  }
  return true;
}

// A multi-entry LINEAR op of kNumEntries entries of kEntryBytes each.
bool RunGatedB2B(hsa_agent_t src_agent, const void* const* src_list, void* const* dst_list,
                 const hsa_agent_t* dst_agent_list, hsa_agent_t query_dst,
                 hsa_agent_t query_src, uint32_t want_idle, GatedResult* result) {
  size_t size_list[kNumEntries];
  for (uint32_t e = 0; e < kNumEntries; ++e) size_list[e] = kEntryBytes;

  hsa_amd_memory_copy_op_t op;
  memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.num_entries = kNumEntries;
  op.src_list = const_cast<void**>(src_list);
  op.src_agent = src_agent;
  op.dst_list = const_cast<void**>(dst_list);
  op.dst_agent_list = const_cast<hsa_agent_t*>(dst_agent_list);
  op.size_list = size_list;
  return RunGatedOp(op, query_dst, query_src, want_idle, result);
}

}  // namespace

BatchCopyB2BDirectionTest::BatchCopyB2BDirectionTest() : TestBase() {
  set_title("RocR Batch Copy B2B Direction Test");
  set_description(
      "Holds a multi-entry hsa_amd_memory_async_batch_copy whose entries all fall in "
      "the default SDMA linearB2B size window behind a dependency signal, and reads "
      "hsa_amd_memory_copy_engine_status to check the op sits on the engine that "
      "matches its direction, then checks every destination's data.");
}

BatchCopyB2BDirectionTest::~BatchCopyB2BDirectionTest() {}

void BatchCopyB2BDirectionTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));
}

void BatchCopyB2BDirectionTest::Run() { TestBase::Run(); }

void BatchCopyB2BDirectionTest::Close() { TestBase::Close(); }

void BatchCopyB2BDirectionTest::DisplayResults() const { TestBase::DisplayResults(); }

void BatchCopyB2BDirectionTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

// The copy runs on SDMA only when SDMA is enabled and the agent has SDMA engines.
bool BatchCopyB2BDirectionTest::SdmaCopies(hsa_agent_t gpu) {
  const char* env = getenv("HSA_ENABLE_SDMA");
  if ((env != nullptr && strcmp(env, "0") == 0) ||
      AgentInfoU32(gpu, HSA_AMD_AGENT_INFO_NUM_SDMA_ENG) == 0) {
    printf("  SKIPPED: copies do not run on SDMA on this agent\n");
    return false;
  }
  return true;
}

// gfx900-gfx909 SDMA waits for dependencies on the host, so the op never sits on its engine.
bool BatchCopyB2BDirectionTest::DepWaitsOnEngine(hsa_agent_t gpu) {
  char name[64] = {};
  if (hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) return false;
  const std::string isa(name);
  if (isa.rfind("gfx90", 0) == 0 && isa != "gfx90a") {
    printf("  engine check SKIPPED: %s SDMA waits for dependencies on the host\n", name);
    return false;
  }
  return true;
}

// Host-direction engines are told apart only when the agent has two of them.
bool BatchCopyB2BDirectionTest::HostEnginesDistinct(hsa_agent_t gpu) {
  const uint32_t engines = AgentInfoU32(gpu, HSA_AMD_AGENT_INFO_NUM_SDMA_ENG);
  if (engines >= 2) return true;
  printf("  engine check SKIPPED: %u host-direction SDMA engine(s), need 2\n", engines);
  return false;
}

// HSA_SDMA_LINEAR_B2B=0 sends entries in the linearB2B window to the multi-engine fan-out.
bool BatchCopyB2BDirectionTest::LinearB2BEnabled() {
  const char* env = getenv("HSA_SDMA_LINEAR_B2B");
  if (env != nullptr && strcmp(env, "0") == 0) {
    printf("  engine check SKIPPED: HSA_SDMA_LINEAR_B2B=0 fans the op out\n");
    return false;
  }
  return true;
}

// gfx12.5 serves every LINEAR_BROADCAST of this size with its multicast packet, which does
// not take the direction-chosen engine.
bool BatchCopyB2BDirectionTest::BroadcastUsesDirectionEngine(hsa_agent_t gpu) {
  char name[64] = {};
  if (hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) return false;
  if (std::string(name).rfind("gfx125", 0) == 0) {
    printf("  engine check SKIPPED: %s broadcasts with the multicast packet\n", name);
    return false;
  }
  return true;
}

void BatchCopyB2BDirectionTest::D2HAllB2BWindowTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  if (!SdmaCopies(gpu)) return;
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer dev_src;
  ASSERT_SUCCESS(dev_src.Allocate(device_pool(), kEntryBytes, agents));
  ASSERT_TRUE(SeedDevice(dev_src.get(), gpu, cpu, cpu_pool(), agents, 0x42u));

  SharedBuffer host_dst[kNumEntries];
  void* dst_list[kNumEntries];
  hsa_agent_t dst_agent_list[kNumEntries];
  const void* src_list[kNumEntries];
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    ASSERT_SUCCESS(host_dst[e].Allocate(cpu_pool(), kEntryBytes, agents));
    memset(host_dst[e].get(), 0, kEntryBytes);
    dst_list[e] = host_dst[e].get();
    dst_agent_list[e] = cpu;
    src_list[e] = dev_src.get();
  }

  // Queried in the host-to-device direction, where both host engines are reported.
  const uint32_t both = HSA_AMD_SDMA_ENGINE_0 | HSA_AMD_SDMA_ENGINE_1;
  GatedResult r;
  if (!RunGatedB2B(gpu, src_list, dst_list, dst_agent_list, gpu, cpu, both, &r)) {
    dev_src.Leak();
    for (uint32_t e = 0; e < kNumEntries; ++e) host_dst[e].Leak();
    FAIL() << "gated device-to-host linearB2B batch copy failed or timed out";
  }
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    ASSERT_TRUE(CheckPattern(host_dst[e].words(), kEntryWords, 0x42u))
        << "data mismatch in device-to-host destination entry " << e;
  }

  if (!DepWaitsOnEngine(gpu) || !HostEnginesDistinct(gpu) || !LinearB2BEnabled()) return;
  ASSERT_FALSE(r.submit_blocked) << "the batch copy call waited for its dependency";
  ASSERT_EQ(r.idle_mask & both, both) << "host engines not idle before the copy, mask 0x"
                                      << std::hex << r.idle_mask;
  EXPECT_FALSE(r.held_mask & HSA_AMD_SDMA_ENGINE_1)
      << "device-to-host op is not on the device-to-host engine, free mask 0x" << std::hex
      << r.held_mask;
  EXPECT_TRUE(r.held_mask & HSA_AMD_SDMA_ENGINE_0)
      << "device-to-host op occupies the host-to-device engine, free mask 0x" << std::hex
      << r.held_mask;
}

void BatchCopyB2BDirectionTest::H2DAllB2BWindowTest() {
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  if (!SdmaCopies(gpu)) return;
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer host_src;
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool(), kEntryBytes, agents));
  FillPattern(host_src.words(), kEntryWords, 0x24u);

  SharedBuffer dev_dst[kNumEntries];
  SharedBuffer readback[kNumEntries];
  void* dst_list[kNumEntries];
  hsa_agent_t dst_agent_list[kNumEntries];
  const void* src_list[kNumEntries];
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    ASSERT_SUCCESS(dev_dst[e].Allocate(device_pool(), kEntryBytes, agents));
    ASSERT_SUCCESS(hsa_amd_memory_fill(dev_dst[e].get(), 0, kEntryWords));
    ASSERT_SUCCESS(readback[e].Allocate(cpu_pool(), kEntryBytes, agents));
    memset(readback[e].get(), 0, kEntryBytes);
    dst_list[e] = dev_dst[e].get();
    dst_agent_list[e] = gpu;
    src_list[e] = host_src.get();
  }

  const uint32_t both = HSA_AMD_SDMA_ENGINE_0 | HSA_AMD_SDMA_ENGINE_1;
  GatedResult r;
  if (!RunGatedB2B(cpu, src_list, dst_list, dst_agent_list, gpu, cpu, both, &r)) {
    host_src.Leak();
    for (uint32_t e = 0; e < kNumEntries; ++e) dev_dst[e].Leak();
    FAIL() << "gated host-to-device linearB2B batch copy failed or timed out";
  }
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    Signal done(1);
    ASSERT_TRUE(done.ok());
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(readback[e].get(), cpu, dev_dst[e].get(), gpu,
                                             kEntryBytes, 0, nullptr, done.get()));
    ASSERT_TRUE(WaitForZero(done.get())) << "readback timed out";
    ASSERT_TRUE(CheckPattern(readback[e].words(), kEntryWords, 0x24u))
        << "data mismatch in host-to-device destination entry " << e;
  }

  if (!DepWaitsOnEngine(gpu) || !HostEnginesDistinct(gpu) || !LinearB2BEnabled()) return;
  ASSERT_FALSE(r.submit_blocked) << "the batch copy call waited for its dependency";
  ASSERT_EQ(r.idle_mask & both, both) << "host engines not idle before the copy, mask 0x"
                                      << std::hex << r.idle_mask;
  EXPECT_FALSE(r.held_mask & HSA_AMD_SDMA_ENGINE_0)
      << "host-to-device op is not on the host-to-device engine, free mask 0x" << std::hex
      << r.held_mask;
  EXPECT_TRUE(r.held_mask & HSA_AMD_SDMA_ENGINE_1)
      << "host-to-device op occupies the device-to-host engine, free mask 0x" << std::hex
      << r.held_mask;
}

void BatchCopyB2BDirectionTest::PeerAndHostAllB2BWindowTest() {
  std::vector<hsa_agent_t> gpus;
  ASSERT_SUCCESS(hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (gpus.size() < 2) {
    printf("  PeerAndHostAllB2BWindow: SKIPPED (needs two GPUs, found %zu)\n", gpus.size());
    return;
  }
  const hsa_agent_t cpu = *cpu_device();
  const hsa_agent_t gpu_a = gpus[0];
  const hsa_agent_t gpu_b = gpus[1];
  if (!SdmaCopies(gpu_a)) return;
  const std::vector<hsa_agent_t> agents = {gpu_a, cpu};
  const std::vector<hsa_agent_t> peer_agents = {gpu_a, gpu_b, cpu};

  hsa_amd_memory_pool_t pool_a = {0};
  hsa_amd_memory_pool_t pool_b = {0};
  ASSERT_EQ(hsa_amd_agent_iterate_memory_pools(gpu_a, rocrtst::FindStandardPool, &pool_a),
            HSA_STATUS_INFO_BREAK);
  ASSERT_EQ(hsa_amd_agent_iterate_memory_pools(gpu_b, rocrtst::FindStandardPool, &pool_b),
            HSA_STATUS_INFO_BREAK);
  hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  ASSERT_SUCCESS(hsa_amd_agent_memory_pool_get_info(
      gpu_a, pool_b, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));
  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    printf("  PeerAndHostAllB2BWindow: SKIPPED (GPU 0 cannot access GPU 1 memory)\n");
    return;
  }

  SharedBuffer dev_src;
  ASSERT_SUCCESS(dev_src.Allocate(pool_a, kEntryBytes, agents));
  ASSERT_TRUE(SeedDevice(dev_src.get(), gpu_a, cpu, cpu_pool(), agents, 0x5Au));

  // Even entries go to the peer, odd entries to the host.
  SharedBuffer dst[kNumEntries];
  SharedBuffer readback[kNumEntries];
  void* dst_list[kNumEntries];
  hsa_agent_t dst_agent_list[kNumEntries];
  const void* src_list[kNumEntries];
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    const bool peer = (e % 2) == 0;
    ASSERT_SUCCESS(dst[e].Allocate(peer ? pool_b : cpu_pool(), kEntryBytes,
                                   peer ? peer_agents : agents));
    // GPU 1 copies its entries back, so it must reach the readback buffers too.
    ASSERT_SUCCESS(readback[e].Allocate(cpu_pool(), kEntryBytes, peer_agents));
    memset(readback[e].get(), 0, kEntryBytes);
    if (peer)
      ASSERT_SUCCESS(hsa_amd_memory_fill(dst[e].get(), 0, kEntryWords));
    else
      memset(dst[e].get(), 0, kEntryBytes);
    dst_list[e] = dst[e].get();
    dst_agent_list[e] = peer ? gpu_b : cpu;
    src_list[e] = dev_src.get();
  }

  // Queried in the peer direction. A hive whose peer copies must use xGMI engines reports
  // only those; one that reports a host engine as well lets any engine serve the peer.
  const bool xgmi_engines = AgentInfoU32(gpu_a, HSA_AMD_AGENT_INFO_NUM_SDMA_XGMI_ENG) > 0 &&
                            LinkIsXgmi(gpu_a, pool_b);
  // Which engines serve the peer direction is a topology fact; a failed or empty query is an
  // error, not a reason to skip the engine check.
  uint32_t idle_want = 0;
  if (xgmi_engines) {
    for (int i = 0; i < 1000 && idle_want == 0; ++i) {
      ASSERT_SUCCESS(hsa_amd_memory_copy_engine_status(gpu_b, gpu_a, &idle_want));
      if (idle_want == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_NE(idle_want, 0u) << "no SDMA engine reported free for the peer direction";
  }
  const bool xgmi_required = (idle_want & kXgmiEngineBits) != 0 &&
                             (idle_want & ~kXgmiEngineBits) == 0;
  GatedResult r;
  if (!RunGatedB2B(gpu_a, src_list, dst_list, dst_agent_list, gpu_b, gpu_a, idle_want, &r)) {
    dev_src.Leak();
    for (uint32_t e = 0; e < kNumEntries; ++e) dst[e].Leak();
    FAIL() << "gated peer and host linearB2B batch copy failed or timed out";
  }
  for (uint32_t e = 0; e < kNumEntries; ++e) {
    Signal done(1);
    ASSERT_TRUE(done.ok());
    ASSERT_SUCCESS(hsa_amd_memory_async_copy(readback[e].get(), cpu, dst[e].get(),
                                             dst_agent_list[e], kEntryBytes, 0, nullptr,
                                             done.get()));
    ASSERT_TRUE(WaitForZero(done.get())) << "readback timed out";
    ASSERT_TRUE(CheckPattern(readback[e].words(), kEntryWords, 0x5Au))
        << "data mismatch in peer and host destination entry " << e;
  }

  const char* peer_sdma = getenv("HSA_ENABLE_PEER_SDMA");
  if (peer_sdma != nullptr && strcmp(peer_sdma, "0") == 0) {
    printf("  PeerAndHostAllB2BWindow: engine check SKIPPED (HSA_ENABLE_PEER_SDMA=0)\n");
    return;
  }
  if (!LinearB2BEnabled()) return;
  if (!xgmi_required) {
    printf("  PeerAndHostAllB2BWindow: engine check SKIPPED (peer copies need no xGMI engine)\n");
    return;
  }
  if (!DepWaitsOnEngine(gpu_a)) return;
  ASSERT_FALSE(r.submit_blocked) << "the batch copy call waited for its dependency";
  const uint32_t idle_xgmi = r.idle_mask & kXgmiEngineBits;
  ASSERT_NE(idle_xgmi, 0u) << "no idle xGMI engine before the copy, mask 0x" << std::hex
                           << r.idle_mask;
  EXPECT_NE(idle_xgmi & ~r.held_mask, 0u)
      << "op with an xGMI peer destination is not on an xGMI engine, free mask 0x" << std::hex
      << r.held_mask;
}

// Device-to-host LINEAR_BROADCAST of @p bytes to @p num_dsts host buffers: must occupy the
// device-to-host engine and leave the host-to-device engine free.
void BatchCopyB2BDirectionTest::D2HBroadcast(size_t bytes, uint32_t num_dsts) {
  ASSERT_LE(bytes, kEntryBytes);
  ASSERT_LE(num_dsts, kNumEntries);
  const size_t words = bytes / sizeof(uint32_t);
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  if (!SdmaCopies(gpu)) return;
  const std::vector<hsa_agent_t> agents = {gpu, cpu};

  SharedBuffer dev_src;
  ASSERT_SUCCESS(dev_src.Allocate(device_pool(), kEntryBytes, agents));
  ASSERT_TRUE(SeedDevice(dev_src.get(), gpu, cpu, cpu_pool(), agents, 0x3Cu));

  // Separate pool allocations share their low address bits, as the broadcast packet needs.
  SharedBuffer host_dst[kNumEntries];
  void* dst_list[kNumEntries];
  hsa_agent_t dst_agent_list[kNumEntries];
  for (uint32_t e = 0; e < num_dsts; ++e) {
    ASSERT_SUCCESS(host_dst[e].Allocate(cpu_pool(), bytes, agents));
    memset(host_dst[e].get(), 0, bytes);
    dst_list[e] = host_dst[e].get();
    dst_agent_list[e] = cpu;
  }

  hsa_amd_memory_copy_op_t op;
  memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
  op.num_entries = static_cast<uint16_t>(num_dsts);
  op.src = dev_src.get();
  op.src_agent = gpu;
  op.dst_list = dst_list;
  op.dst_agent_list = dst_agent_list;
  op.size = bytes;

  // Queried in the host-to-device direction, where both host engines are reported.
  const uint32_t both = HSA_AMD_SDMA_ENGINE_0 | HSA_AMD_SDMA_ENGINE_1;
  GatedResult r;
  if (!RunGatedOp(op, gpu, cpu, both, &r)) {
    dev_src.Leak();
    for (uint32_t e = 0; e < num_dsts; ++e) host_dst[e].Leak();
    FAIL() << "gated device-to-host broadcast of " << bytes << " bytes failed or timed out";
  }
  for (uint32_t e = 0; e < num_dsts; ++e) {
    ASSERT_TRUE(CheckPattern(host_dst[e].words(), words, 0x3Cu))
        << "data mismatch in device-to-host broadcast destination " << e;
  }

  if (!DepWaitsOnEngine(gpu) || !HostEnginesDistinct(gpu) || !BroadcastUsesDirectionEngine(gpu))
    return;
  // Below the linearB2B window the broadcast packet serves the op whatever the override says.
  if (bytes >= 16 * 1024 && !LinearB2BEnabled()) return;
  ASSERT_FALSE(r.submit_blocked) << "the batch copy call waited for its dependency";
  ASSERT_EQ(r.idle_mask & both, both) << "host engines not idle before the copy, mask 0x"
                                      << std::hex << r.idle_mask;
  EXPECT_FALSE(r.held_mask & HSA_AMD_SDMA_ENGINE_1)
      << "device-to-host broadcast is not on the device-to-host engine, free mask 0x"
      << std::hex << r.held_mask;
  EXPECT_TRUE(r.held_mask & HSA_AMD_SDMA_ENGINE_0)
      << "device-to-host broadcast occupies the host-to-device engine, free mask 0x"
      << std::hex << r.held_mask;
}

void BatchCopyB2BDirectionTest::D2HBroadcastPacketTest() {
  // Below the linearB2B window: the two-destination broadcast packet.
  D2HBroadcast(8 * 1024, 2);
}

void BatchCopyB2BDirectionTest::D2HBroadcastB2BWindowTest() {
  // Inside the linearB2B window.
  D2HBroadcast(kEntryBytes, kNumEntries);
}
