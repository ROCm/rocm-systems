/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/batch_copy_broadcast.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

// Below kB2BMinSize (16 KB) in DmaCopyBroadcast, so a broadcast-capable
// non-gfx125 agent selects the SDMA broadcast packet - the path whose
// misaligned-pair rejection this test exercises.
constexpr size_t kCopyBytes = 4 * 1024;
constexpr size_t kBufBytes = 8 * 1024;
constexpr size_t kCopyWords = kCopyBytes / sizeof(uint32_t);
// 8 bytes differ in the low 5 bits (SDMA_PKT_COPY_LINEAR_BROADCAST::kDstAlignMask_
// == 0x1F), so a page-aligned pair offset by this is unencodable by the packet.
constexpr size_t kMisalign = 8;
constexpr uint64_t kWaitSeconds = 30;

bool WaitForZero(hsa_signal_t signal) {
  uint64_t freq = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq) != HSA_STATUS_SUCCESS)
    return false;
  return hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, freq * kWaitSeconds,
                                   HSA_WAIT_STATE_BLOCKED) == 0;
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

 private:
  void* ptr_ = nullptr;
};

class Signal {
 public:
  Signal() { created_ = hsa_signal_create(1, 0, nullptr, &signal_) == HSA_STATUS_SUCCESS; }
  ~Signal() {
    if (created_) hsa_signal_destroy(signal_);
  }
  bool ok() const { return created_; }
  hsa_signal_t get() const { return signal_; }
  void Arm() { hsa_signal_store_screlease(signal_, 1); }

 private:
  hsa_signal_t signal_ = {0};
  bool created_ = false;
};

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
    ADD_FAILURE() << label << ": async copy timed out";
    return false;
  }
  return true;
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
  const hsa_agent_t gpu = *gpu_device1();
  const hsa_agent_t cpu = *cpu_device();
  // The GPU needs access to every buffer it copies; the CPU reaches the host
  // pools natively. Granting only the GPU avoids a device-pool CPU grant that
  // fails on non-large-BAR parts.
  const std::vector<hsa_agent_t> grant = {gpu};

  char name[64] = {0};
  ASSERT_SUCCESS(hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name));
  // gfx125+ broadcasts with the multicast packet (a different submission path);
  // this test targets the non-gfx125 broadcast packet.
  if (strncmp(name, "gfx125", 6) == 0) {
    rocrtst::SkipCurrentTest("gfx125+ uses the multicast packet, not the broadcast packet");
    return;
  }

  // 0 means no engine can serve a broadcast on this agent (SDMA unavailable and
  // no BroadcastCopy shader), so there is nothing to exercise. A non-zero value
  // means some route serves it: SDMA, or the BroadcastCopy shader when SDMA is
  // disabled. With SDMA enabled, a < 16 KB copy on a broadcast-capable part
  // (gfx90a, gfx94x/gfx95x, gfx10+) selects the broadcast packet, and the
  // misaligned case below discriminates DmaCopyBroadcast's fall-back to fan-out.
  // On any other route (no broadcast packet, HSA_SDMA_LINEAR_B2B=1, or the shader
  // with HSA_ENABLE_SDMA=0) the same op must still complete and copy correctly,
  // so the checks hold, but the public API cannot tell which route served it.
  uint32_t max_bcast_dsts = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(
      gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS),
      &max_bcast_dsts));
  if (max_bcast_dsts == 0) {
    rocrtst::SkipCurrentTest("no engine on this agent can serve a broadcast");
    return;
  }

  SharedBuffer host_src, host_dst, dev_src, dev_dst0, dev_dst1;
  ASSERT_SUCCESS(host_src.Allocate(cpu_pool(), kBufBytes, grant));
  ASSERT_SUCCESS(host_dst.Allocate(cpu_pool(), kBufBytes, grant));
  ASSERT_SUCCESS(dev_src.Allocate(device_pool(), kBufBytes, grant));
  ASSERT_SUCCESS(dev_dst0.Allocate(device_pool(), kBufBytes, grant));
  ASSERT_SUCCESS(dev_dst1.Allocate(device_pool(), kBufBytes, grant));

  FillPattern(host_src.words(), kCopyWords, 0x5Au);
  ASSERT_TRUE(CopyAndWait(dev_src.get(), gpu, host_src.get(), cpu, kCopyBytes, "host to device"));

  Signal sig;
  ASSERT_TRUE(sig.ok());
  auto broadcast = [&](void* d0, void* d1, size_t size) -> hsa_status_t {
    void* dst_list[2] = {d0, d1};
    hsa_agent_t dst_agents[2] = {gpu, gpu};
    hsa_amd_memory_copy_op_t op;
    memset(&op, 0, sizeof(op));
    op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST;
    op.num_entries = 2;
    op.completion_signal = sig.get();
    op.src = dev_src.get();
    op.src_agent = gpu;
    op.dst_agent_list = dst_agents;
    op.dst_list = dst_list;
    op.size = size;
    sig.Arm();
    return hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr);
  };

  // An agent that can serve a broadcast (ceiling > 0) must complete an aligned
  // one; a failure here is a real regression, not a reason to skip.
  ASSERT_EQ(HSA_STATUS_SUCCESS, broadcast(dev_dst0.get(), dev_dst1.get(), kCopyBytes))
      << name << ": aligned broadcast should succeed";
  ASSERT_TRUE(WaitForZero(sig.get()));

  // The discriminator: a destination pair whose low address bits differ. On a
  // broadcast-capable non-gfx125 agent the packet is selected (size < 16 KB) and
  // rejects this pair; before the fix DmaCopyBroadcast surfaced that
  // INVALID_ARGUMENT, now it falls back to fan-out and completes.
  ASSERT_SUCCESS(hsa_amd_memory_fill(dev_dst0.get(), 0, kBufBytes / sizeof(uint32_t)));
  ASSERT_SUCCESS(hsa_amd_memory_fill(dev_dst1.get(), 0, kBufBytes / sizeof(uint32_t)));
  void* misaligned = static_cast<uint8_t*>(dev_dst1.get()) + kMisalign;
  ASSERT_EQ(HSA_STATUS_SUCCESS, broadcast(dev_dst0.get(), misaligned, kCopyBytes))
      << name << ": misaligned-pair broadcast should fall back to fan-out";
  ASSERT_TRUE(WaitForZero(sig.get()));

  // Both destinations received the source data.
  for (void* dst : {dev_dst0.get(), misaligned}) {
    memset(host_dst.get(), 0, kBufBytes);
    ASSERT_TRUE(CopyAndWait(host_dst.get(), cpu, dst, gpu, kCopyBytes, "device to host"));
    ASSERT_TRUE(CheckPattern(host_dst.words(), kCopyWords, 0x5Au))
        << name << ": broadcast destination data mismatch";
  }
}
