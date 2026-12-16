/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <dirent.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "suites/functional/memory_async_batch_copy.h"
#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "common/copy_test_context.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

constexpr uint64_t kCompletionTimeoutSec = 60;
constexpr uint8_t kPoison = 0xA5;
// Seeds the device-to-device destination in the multi-entry linear test. Distinct from
// kPoison so a copy past its size changes a tail byte the check can see.
constexpr uint8_t kD2DSeed = 0x3C;
constexpr size_t kPage = 4096;

// -----------------------------------------------------------------------------
// Target capabilities
// -----------------------------------------------------------------------------

// The runtime polls the full 64 bits only on gfx1250+; everywhere else a wait is
// encodable only when (value, mask) fits entirely in one 32-bit half.
bool IsGfx125Plus(hsa_agent_t gpu) {
  char name[64] = {0};
  if (hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) return false;
  int major = 0;
  int minor = 0;
  if (!ParseGfxVersion(name, &major, &minor)) return false;
  return major == 12 && minor >= 5;
}

// What the runtime is expected to accept on this system. The linear operation
// types fall back to a shader blit when SDMA is off. Everything else needs SDMA.
struct Ctx {
  hsa_agent_t cpu;
  hsa_agent_t gpu;
  hsa_amd_memory_pool_t cpu_pool;
  hsa_amd_memory_pool_t dev_pool;
  bool sdma_ops;  // SDMA-only operation types are expected to work
  bool rect;      // HSA_AMD_MEMORY_COPY_OP_RECT
  bool swap;      // HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP
  bool indirect;  // HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_*
  // HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, served by SDMA or by the shader-blit fallback.
  bool broadcast;
  // Multi-entry LINEAR ops and broadcasts above 256 KiB fan out across SDMA engines, which
  // gfx125+ refuses without 64-bit atomics on the CPU link. Always true without SDMA.
  bool fanout;
};

// False when the fan-out SDMA path is refused: gfx125+ with a link to the CPU that lacks 64-bit
// platform atomics. The runtime applies the same condition when it reports PROPERTY_SWAP and
// PROPERTY_INDIRECT. An unreadable link counts as available, so the test fails instead of
// skipping.
bool SdmaFanOutAvailable(hsa_agent_t gpu, hsa_amd_memory_pool_t cpu_pool) {
  if (!IsGfx125Plus(gpu)) return true;
  uint32_t num_hops = 0;
  if (hsa_amd_agent_memory_pool_get_info(gpu, cpu_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
                                         &num_hops) != HSA_STATUS_SUCCESS || num_hops == 0) {
    return true;
  }
  std::vector<hsa_amd_memory_pool_link_info_t> hops(num_hops);
  if (hsa_amd_agent_memory_pool_get_info(gpu, cpu_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
                                         hops.data()) != HSA_STATUS_SUCCESS) {
    return true;
  }
  for (const hsa_amd_memory_pool_link_info_t& hop : hops) {
    if (!hop.atomic_support_64bit) return false;
  }
  return true;
}

Ctx MakeCtx(rocrtst::BaseRocR* test) {
  Ctx c;
  c.cpu = *test->cpu_device();
  c.gpu = *test->gpu_device1();
  c.cpu_pool = test->cpu_pool();
  c.dev_pool = test->device_pool();

  // The runtime reports the optional operation types this agent supports. A runtime that
  // predates the query is treated as supporting none of them.
  uint8_t props[8] = {0};
  if (hsa_agent_get_info(c.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_COPY_PROPERTIES),
                         props) != HSA_STATUS_SUCCESS) {
    memset(props, 0, sizeof(props));
    std::cout << "[ NOTE ] HSA_AMD_AGENT_INFO_MEMORY_COPY_PROPERTIES is not supported by this "
                 "runtime; SDMA-only operation types are skipped" << std::endl;
  }
  c.rect = hsa_flag_isset64(props, HSA_AMD_MEMORY_COPY_PROPERTY_RECT);
  c.swap = hsa_flag_isset64(props, HSA_AMD_MEMORY_COPY_PROPERTY_SWAP);
  c.indirect = hsa_flag_isset64(props, HSA_AMD_MEMORY_COPY_PROPERTY_INDIRECT);

  // Operation types without a shader fallback need SDMA, and RECT is supported on every agent that
  // copies with SDMA, so its bit tells whether SDMA is in use (HSA_ENABLE_SDMA, full profile).
  c.sdma_ops = c.rect;

  // The broadcast limit is nonzero where SDMA or the shader-blit fallback can serve it.
  uint32_t max_broadcast = 0;
  if (hsa_agent_get_info(c.gpu,
                         static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS),
                         &max_broadcast) != HSA_STATUS_SUCCESS) {
    max_broadcast = 0;
  }
  c.broadcast = max_broadcast > 0;
  c.fanout = !c.sdma_ops || SdmaFanOutAvailable(c.gpu, c.cpu_pool);
  return c;
}

// A shader serves swap where SDMA is off, or the DMA engine has no swap packet, and the shader
// is built.
bool SwapIsShaderBlit(const Ctx& c) {
  if (!SwapShaderBuiltForAgent(c.gpu)) return false;
  return !c.sdma_ops || !AgentHasNativeSwap(c.gpu);
}

// The runtime refuses an SDMA memory wait on GFX9.0 parts other than gfx90a.
bool SdmaMemoryWaitSupported(hsa_agent_t gpu) {
  char name[64] = {0};
  if (hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name) != HSA_STATUS_SUCCESS) return false;
  int major = 0;
  int minor = 0;
  if (!ParseGfxVersion(name, &major, &minor)) return false;
  return !(major == 9 && minor == 0 && strncmp(name, "gfx90a", 6) != 0);
}

// This process's SDMA queues on gpu_id (KFD types SDMA, SDMA_XGMI, SDMA_BY_ENG_ID), or -1
// without KFD queue sysfs.
int CountSdmaQueues(uint32_t gpu_id) {
  const std::string root =
      "/sys/class/kfd/kfd/proc/" + std::to_string(static_cast<int>(getpid())) + "/queues";
  DIR* dir = opendir(root.c_str());
  if (dir == nullptr) return -1;
  int count = 0;
  while (struct dirent* e = readdir(dir)) {
    if (e->d_name[0] == '.') continue;
    const std::string q = root + "/" + e->d_name;
    unsigned int type = 0;
    unsigned int gpuid = 0;
    FILE* f = fopen((q + "/type").c_str(), "r");
    if (f == nullptr) continue;
    const int got_type = fscanf(f, "%u", &type);
    fclose(f);
    f = fopen((q + "/gpuid").c_str(), "r");
    if (f == nullptr) continue;
    const int got_gpuid = fscanf(f, "%u", &gpuid);
    fclose(f);
    if (got_type != 1) continue;
    if (got_gpuid != 1) continue;
    if (gpuid != gpu_id) continue;
    switch (type) {
      case 1:  // SDMA
      case 3:  // SDMA_XGMI
      case 4:  // SDMA_BY_ENG_ID
        ++count;
        break;
      default:
        break;
    }
  }
  closedir(dir);
  return count;
}

// -----------------------------------------------------------------------------
// Resources that must outlive an unfinished copy
// -----------------------------------------------------------------------------

// Frees its buffers and signals on destruction, unless a copy may still be in
// flight. Freeing under a running SDMA copy turns a test failure into a GPU
// fault, so after a timeout or a failed assertion the resources are leaked.
struct Resources {
  std::vector<void*> bufs;
  std::vector<hsa_signal_t> sigs;
  // Completion signals of batches that finished; re-read after the next readback.
  std::vector<hsa_signal_t> settle;
  bool outstanding = false;

  Resources() = default;
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;

  // An extra decrement that lands after the batch waiter woke shows up when the signal is read
  // again later. Each finished batch is checked once, here or after a readback (Stage).
  void CheckSettled() {
    for (hsa_signal_t d : settle) {
      const hsa_signal_value_t v = hsa_signal_load_scacquire(d);
      if (v != 0) ADD_FAILURE() << "completion signal is " << v << " after the batch (expected 0)";
    }
    settle.clear();
  }

  ~Resources() {
    if (outstanding) return;
    // Batches with no readback after them (single-entry, dependency and the last leg of
    // multi-entry tests) get the late over-signal check here, before the signals are destroyed.
    CheckSettled();
    for (void* p : bufs) hsa_amd_memory_pool_free(p);
    for (hsa_signal_t s : sigs) hsa_signal_destroy(s);
  }
};

std::string StatusStr(hsa_status_t st) {
  const char* msg = nullptr;
  if (hsa_status_string(st, &msg) != HSA_STATUS_SUCCESS || msg == nullptr) msg = "unknown";
  return std::string(msg) + " (" + std::to_string(static_cast<int>(st)) + ")";
}

void* AllocHost(Resources& r, const Ctx& c, size_t size) {
  void* p = nullptr;
  if (hsa_amd_memory_pool_allocate(c.cpu_pool, size, 0, &p) != HSA_STATUS_SUCCESS) {
    // Running out of memory says nothing about the copy path: skip. The caller returns.
    const std::string reason = "host allocation of " + std::to_string(size) + " bytes failed";
    rocrtst::SkipCurrentTest(reason.c_str());
    return nullptr;
  }
  r.bufs.push_back(p);
  memset(p, 0, size);
  if (hsa_amd_agents_allow_access(1, &c.gpu, nullptr, p) != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "granting the GPU access to host memory failed";
    return nullptr;
  }
  return p;
}

void* AllocDev(Resources& r, const Ctx& c, size_t size) {
  void* p = nullptr;
  if (hsa_amd_memory_pool_allocate(c.dev_pool, size, 0, &p) != HSA_STATUS_SUCCESS) {
    // Running out of memory says nothing about the copy path: skip. The caller returns.
    const std::string reason = "device allocation of " + std::to_string(size) + " bytes failed";
    rocrtst::SkipCurrentTest(reason.c_str());
    return nullptr;
  }
  r.bufs.push_back(p);
  return p;
}

bool NewSignal(Resources& r, hsa_signal_value_t initial, hsa_signal_t* out) {
  if (hsa_signal_create(initial, 0, nullptr, out) != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "hsa_signal_create failed";
    return false;
  }
  r.sigs.push_back(*out);
  return true;
}

// Waits for the completion signal to reach exactly zero. A value below zero
// means the runtime signalled the batch more often than it has operations.
bool WaitSignal(hsa_signal_t sig, const char* what) {
  uint64_t freq = 0;
  hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
  const hsa_signal_value_t v = hsa_signal_wait_scacquire(
      sig, HSA_SIGNAL_CONDITION_LT, 1, freq * kCompletionTimeoutSec, HSA_WAIT_STATE_BLOCKED);
  if (v != 0) {
    ADD_FAILURE() << what << ": completion signal is " << v << " after " << kCompletionTimeoutSec
                  << " s (expected 0)";
    return false;
  }
  return true;
}

bool WaitDone(Resources& r, hsa_signal_t sig, const char* what) {
  if (!WaitSignal(sig, what)) return false;
  r.outstanding = false;
  r.settle.push_back(sig);
  return true;
}

// Submits the batch. A copy may be in flight until WaitDone(). The runtime queues the ops one
// at a time and returns the first error without undoing the ops it has already queued, so a
// failed call can still leave copies running. Every return therefore counts as possibly
// outstanding: on failure the resources are leaked rather than freed under a running copy.
hsa_status_t Submit(Resources& r, const hsa_amd_memory_copy_op_t* ops, uint32_t n,
                    uint32_t num_deps = 0, const hsa_signal_t* deps = nullptr) {
  const hsa_status_t st = hsa_amd_memory_async_batch_copy(ops, n, num_deps, deps);
  r.outstanding = true;
  return st;
}

bool RunBatch(Resources& r, const std::vector<hsa_amd_memory_copy_op_t>& ops, hsa_signal_t done,
              const char* what) {
  const hsa_status_t st = Submit(r, ops.data(), static_cast<uint32_t>(ops.size()));
  if (st != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << what << ": hsa_amd_memory_async_batch_copy returned " << StatusStr(st);
    return false;
  }
  return WaitDone(r, done, what);
}

// Copies through hsa_amd_memory_async_copy. The batch API under test is only
// used for the direction being checked; staging and readback use the long
// established path so a failure points at the batch copy.
bool Stage(Resources& r, void* dst, hsa_agent_t dst_agent, const void* src, hsa_agent_t src_agent,
           size_t size) {
  hsa_signal_t s;
  if (!NewSignal(r, 1, &s)) return false;
  const hsa_status_t st =
      hsa_amd_memory_async_copy(dst, dst_agent, src, src_agent, size, 0, nullptr, s);
  if (st != HSA_STATUS_SUCCESS) {
    ADD_FAILURE() << "staging copy failed: " << StatusStr(st);
    return false;
  }
  const bool was = r.outstanding;
  r.outstanding = true;
  if (!WaitSignal(s, "staging copy")) return false;
  r.outstanding = was;
  // The readback gives a late extra decrement time to land; check the finished batches now.
  r.CheckSettled();
  return true;
}

// -----------------------------------------------------------------------------
// Data helpers
// -----------------------------------------------------------------------------

void FillPattern(void* p, size_t n, uint32_t seed) {
  uint8_t* b = static_cast<uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) {
    b[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 9)) & 0xff);
  }
}

bool SameBytes(const void* got, const void* want, size_t n, const std::string& what) {
  if (memcmp(got, want, n) == 0) return true;
  const uint8_t* g = static_cast<const uint8_t*>(got);
  const uint8_t* w = static_cast<const uint8_t*>(want);
  size_t i = 0;
  while (g[i] == w[i]) ++i;
  ADD_FAILURE() << what << ": first mismatch at byte " << i << " of " << n << " (got "
                << static_cast<int>(g[i]) << ", expected " << static_cast<int>(w[i]) << ")";
  return false;
}

bool IsPoison(const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  return std::all_of(b, b + n, [](uint8_t v) { return v == kPoison; });
}

// -----------------------------------------------------------------------------
// Operation builders
// -----------------------------------------------------------------------------

hsa_amd_memory_copy_op_t NewOp(hsa_amd_memory_copy_op_type_t type, hsa_signal_t done) {
  hsa_amd_memory_copy_op_t op = {};
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = type;
  op.completion_signal = done;
  return op;
}

hsa_amd_memory_copy_op_t LinearOp(hsa_signal_t done, void* dst, hsa_agent_t dst_agent,
                                  const void* src, hsa_agent_t src_agent, size_t size) {
  hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done);
  op.src = const_cast<void*>(src);
  op.src_agent = src_agent;
  op.dst = dst;
  op.dst_agent = dst_agent;
  op.size = size;
  return op;
}

// Owns the arrays a multi-entry operation points at. Keep it alive until the
// operation completes.
struct MultiEntry {
  std::vector<void*> src;
  std::vector<void*> dst;
  std::vector<hsa_agent_t> dst_agents;
  std::vector<size_t> sizes;

  void Add(void* s, void* d, hsa_agent_t da, size_t size) {
    src.push_back(s);
    dst.push_back(d);
    dst_agents.push_back(da);
    sizes.push_back(size);
  }
};

hsa_amd_memory_copy_op_t MultiOp(hsa_amd_memory_copy_op_type_t type, hsa_signal_t done,
                                 hsa_agent_t src_agent, MultiEntry& m) {
  hsa_amd_memory_copy_op_t op = NewOp(type, done);
  op.src_list = m.src.data();
  op.src_agent = src_agent;
  op.dst_list = m.dst.data();
  op.dst_agent_list = m.dst_agents.data();
  op.size_list = m.sizes.data();
  op.num_entries = static_cast<uint16_t>(m.sizes.size());
  return op;
}

// One RECT operation: one or two boxes in pitched images. Builds the image the
// destination must hold afterwards, so the check is a plain memcmp.
struct RectJob {
  static constexpr size_t kSrcPitch = 256;
  static constexpr size_t kDstPitch = 512;
  static constexpr size_t kRows = 64;
  static constexpr size_t kSrcBytes = kSrcPitch * kRows;
  static constexpr size_t kDstBytes = kDstPitch * kRows;

  std::vector<hsa_amd_memory_copy_rect_ptr_t> src;
  std::vector<hsa_amd_memory_copy_rect_ptr_t> dst;
  std::vector<hsa_dim3_t> range;
  std::vector<hsa_agent_t> dst_agents;
  std::vector<uint8_t> expected;

  void AddBox(void* src_base, void* dst_base, hsa_agent_t dst_agent, hsa_dim3_t src_off,
              hsa_dim3_t dst_off, hsa_dim3_t box, const uint8_t* src_img) {
    src.push_back({{src_base, kSrcPitch, kSrcBytes}, src_off});
    dst.push_back({{dst_base, kDstPitch, kDstBytes}, dst_off});
    range.push_back(box);
    dst_agents.push_back(dst_agent);
    for (uint32_t y = 0; y < box.y; ++y) {
      memcpy(expected.data() + (dst_off.y + y) * kDstPitch + dst_off.x,
             src_img + (src_off.y + y) * kSrcPitch + src_off.x, box.x);
    }
  }

  // Boxes are 4-byte aligned in x and do not overlap each other.
  void Build(void* src_base, void* dst_base, hsa_agent_t dst_agent, const uint8_t* src_img,
             const uint8_t* dst_init_img, bool two_boxes) {
    expected.assign(dst_init_img, dst_init_img + kDstBytes);
    AddBox(src_base, dst_base, dst_agent, {16, 2, 0}, {32, 4, 0}, {128, 16, 1}, src_img);
    if (two_boxes) {
      AddBox(src_base, dst_base, dst_agent, {64, 24, 0}, {200, 30, 0}, {96, 8, 1}, src_img);
    }
  }

  hsa_amd_memory_copy_op_t Op(hsa_signal_t done, hsa_agent_t src_agent) {
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_RECT, done);
    op.rect_src = src.data();
    op.rect_dst = dst.data();
    op.range_list = range.data();
    op.dst_agent_list = dst_agents.data();
    op.src_agent = src_agent;
    op.num_entries = static_cast<uint16_t>(range.size());
    return op;
  }
};

void Banner(const char* text) { std::cout << "  *** Batch copy: " << text << " ***" << std::endl; }

// Notes an operation that is not part of this batch on this target. The rest of
// the batch still ran, so this does not mark the test as skipped.
void Notice(const char* what) { std::cout << "[ NOTE ] " << what << std::endl; }

}  // namespace

// -----------------------------------------------------------------------------
// Test case plumbing
// -----------------------------------------------------------------------------

MemoryAsyncBatchCopy::MemoryAsyncBatchCopy() : TestBase() {
  set_num_iteration(1);
  set_title("RocR Memory Async Batch Copy Test");
  set_description("This test exercises hsa_amd_memory_async_batch_copy with each operation type, "
                  "dependent signals and invalid arguments.");
}

MemoryAsyncBatchCopy::~MemoryAsyncBatchCopy() {}

void MemoryAsyncBatchCopy::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;

  hsa_status_t err = rocrtst::SetDefaultAgents(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  err = rocrtst::SetPoolsTypical(this);
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);
}

void MemoryAsyncBatchCopy::Run() {
  if (!rocrtst::CheckProfile(this)) return;
  TestBase::Run();
}

void MemoryAsyncBatchCopy::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void MemoryAsyncBatchCopy::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) return;
}

void MemoryAsyncBatchCopy::Close() { TestBase::Close(); }

// -----------------------------------------------------------------------------
// LINEAR, one copy per op
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::LinearSingleTest() {
  Banner("linear, one copy per op");
  const Ctx c = MakeCtx(this);

  const size_t sizes[] = {4, 100, 4096, 65537, 1 << 20};
  constexpr uint32_t kOps = 4;

  for (const size_t size : sizes) {
    Resources res;
    std::vector<uint8_t*> h_src(kOps), h_dst(kOps);
    std::vector<void*> dev(kOps), dev2(kOps);
    for (uint32_t i = 0; i < kOps; ++i) {
      h_src[i] = static_cast<uint8_t*>(AllocHost(res, c, size));
      if (!h_src[i]) return;
      // One extra page behind the destination catches a copy that writes past its size.
      h_dst[i] = static_cast<uint8_t*>(AllocHost(res, c, size + kPage));
      if (!h_dst[i]) return;
      dev[i] = AllocDev(res, c, size);
      if (!dev[i]) return;
      dev2[i] = AllocDev(res, c, size);
      if (!dev2[i]) return;
      ASSERT_TRUE(h_src[i] && h_dst[i] && dev[i] && dev2[i]);
      FillPattern(h_src[i], size, i + 1);
    }
    const std::string tag = "size " + std::to_string(size);

    // Host to device, kOps independent copies sharing one completion signal.
    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, kOps, &done));
    std::vector<hsa_amd_memory_copy_op_t> ops;
    for (uint32_t i = 0; i < kOps; ++i) {
      ops.push_back(LinearOp(done, dev[i], c.gpu, h_src[i], c.cpu, size));
    }
    ASSERT_TRUE(RunBatch(res, ops, done, (tag + " H2D").c_str()));

    // Device to device on the same GPU.
    ASSERT_TRUE(NewSignal(res, kOps, &done));
    ops.clear();
    for (uint32_t i = 0; i < kOps; ++i) {
      ops.push_back(LinearOp(done, dev2[i], c.gpu, dev[i], c.gpu, size));
    }
    ASSERT_TRUE(RunBatch(res, ops, done, (tag + " D2D").c_str()));

    // Device to host, from the D2D destination.
    for (uint32_t i = 0; i < kOps; ++i) memset(h_dst[i], kPoison, size + kPage);
    ASSERT_TRUE(NewSignal(res, kOps, &done));
    ops.clear();
    for (uint32_t i = 0; i < kOps; ++i) {
      ops.push_back(LinearOp(done, h_dst[i], c.cpu, dev2[i], c.gpu, size));
    }
    ASSERT_TRUE(RunBatch(res, ops, done, (tag + " D2H").c_str()));

    for (uint32_t i = 0; i < kOps; ++i) {
      const std::string what = tag + " op " + std::to_string(i);
      ASSERT_TRUE(SameBytes(h_dst[i], h_src[i], size, what));
      ASSERT_TRUE(IsPoison(h_dst[i] + size, kPage)) << what << " wrote past its size";
    }
  }
}

// -----------------------------------------------------------------------------
// LINEAR, num_entries > 0
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::LinearMultiTest() {
  Banner("linear, multiple entries per op");
  const Ctx c = MakeCtx(this);
  if (!c.fanout) {
    rocrtst::SkipCurrentTest("multi-entry LINEAR fans out over SDMA, which needs 64-bit atomics "
                             "on the GPU-to-CPU link");
    return;
  }

  // Slots are page aligned and larger than the largest entry, so a copy that
  // runs past its size lands in the poison between entries.
  constexpr size_t kStride = 65 * kPage;
  const size_t entry_sizes[] = {4, 100, 4096, 5000, 65536 + 17, 262144};
  const uint32_t counts[] = {1, 7, 64};

  for (const uint32_t n : counts) {
    Resources res;
    const size_t total = n * kStride;
    uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_src) return;
    uint8_t* h_dst = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_dst) return;
    uint8_t* dev = static_cast<uint8_t*>(AllocDev(res, c, total));
    if (!dev) return;
    uint8_t* dev2 = static_cast<uint8_t*>(AllocDev(res, c, total));
    if (!dev2) return;
    ASSERT_TRUE(h_src && h_dst && dev && dev2);
    for (uint32_t e = 0; e < n; ++e) FillPattern(h_src + e * kStride, kStride, e + 1);

    auto entry_size = [&](uint32_t e) { return entry_sizes[e % ARRAY_SIZE(entry_sizes)]; };
    const std::string tag = std::to_string(n) + " entries";

    // Each leg's destination is poisoned before the leg and read back whole after it,
    // so an overrun on any leg, not only device to host, shows up in the slot tails.
    uint8_t* h_poison = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_poison) return;
    uint8_t* h_check = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_check) return;
    ASSERT_TRUE(h_poison && h_check);
    memset(h_poison, kPoison, total);
    ASSERT_TRUE(Stage(res, dev, c.gpu, h_poison, c.cpu, total));

    // Host to device.
    {
      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      MultiEntry m;
      for (uint32_t e = 0; e < n; ++e) {
        m.Add(h_src + e * kStride, dev + e * kStride, c.gpu, entry_size(e));
      }
      std::vector<hsa_amd_memory_copy_op_t> ops = {
          MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, m)};
      ASSERT_TRUE(RunBatch(res, ops, done, (tag + " H2D").c_str()));
    }
    ASSERT_TRUE(Stage(res, h_check, c.cpu, dev, c.gpu, total));
    for (uint32_t e = 0; e < n; ++e) {
      const size_t size = entry_size(e);
      ASSERT_TRUE(IsPoison(h_check + e * kStride + size, kStride - size))
          << tag << " H2D entry " << e << " wrote past its size";
    }

    // Device to device, then device to host. The destination is seeded with a byte that
    // differs from the source poison, so an over-copy leaves a value the tail check sees.
    memset(h_poison, kD2DSeed, total);
    ASSERT_TRUE(Stage(res, dev2, c.gpu, h_poison, c.cpu, total));
    {
      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      MultiEntry m;
      for (uint32_t e = 0; e < n; ++e) {
        m.Add(dev + e * kStride, dev2 + e * kStride, c.gpu, entry_size(e));
      }
      std::vector<hsa_amd_memory_copy_op_t> ops = {
          MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.gpu, m)};
      ASSERT_TRUE(RunBatch(res, ops, done, (tag + " D2D").c_str()));
    }
    ASSERT_TRUE(Stage(res, h_check, c.cpu, dev2, c.gpu, total));
    for (uint32_t e = 0; e < n; ++e) {
      const size_t size = entry_size(e);
      ASSERT_TRUE(SameBytes(h_check + e * kStride + size, h_poison + e * kStride + size,
                            kStride - size, tag + " D2D entry " + std::to_string(e) + " tail"));
    }
    {
      memset(h_dst, kPoison, total);
      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      MultiEntry m;
      for (uint32_t e = 0; e < n; ++e) {
        m.Add(dev2 + e * kStride, h_dst + e * kStride, c.cpu, entry_size(e));
      }
      std::vector<hsa_amd_memory_copy_op_t> ops = {
          MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.gpu, m)};
      ASSERT_TRUE(RunBatch(res, ops, done, (tag + " D2H").c_str()));
    }

    for (uint32_t e = 0; e < n; ++e) {
      const size_t size = entry_size(e);
      const std::string what = tag + " entry " + std::to_string(e);
      ASSERT_TRUE(SameBytes(h_dst + e * kStride, h_src + e * kStride, size, what));
      ASSERT_TRUE(IsPoison(h_dst + e * kStride + size, kStride - size))
          << what << " wrote past its size";
    }
  }
}

// -----------------------------------------------------------------------------
// LINEAR between two GPUs
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::LinearPeerTest() {
  Banner("linear between two GPUs");
  const Ctx c = MakeCtx(this);

  std::vector<hsa_agent_t> gpus;
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(rocrtst::IterateGPUAgents, &gpus));
  if (gpus.size() < 2) {
    rocrtst::SkipCurrentTest("fewer than two GPUs");
    return;
  }
  if (gpus.size() > 4) gpus.resize(4);

  constexpr size_t kStride = 2 * kPage;
  constexpr uint32_t kEntries = 4;
  constexpr size_t kEntrySize = 5000;
  unsigned pairs_run = 0;

  for (const hsa_agent_t a : gpus) {
    for (const hsa_agent_t b : gpus) {
      if (a.handle == b.handle) continue;

      hsa_amd_memory_pool_t pool_a = {0}, pool_b = {0};
      hsa_amd_agent_iterate_memory_pools(a, rocrtst::FindStandardPool, &pool_a);
      hsa_amd_agent_iterate_memory_pools(b, rocrtst::FindStandardPool, &pool_b);
      if (pool_a.handle == 0 || pool_b.handle == 0) continue;
      // The copy engine of a writes into memory of b.
      hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agent_memory_pool_get_info(
                                        a, pool_b, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));
      if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) continue;

      Resources res;
      const size_t total = kEntries * kStride;
      uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, total));
      if (!h_src) return;
      uint8_t* h_dst = static_cast<uint8_t*>(AllocHost(res, c, total));
      if (!h_dst) return;
      void* src = nullptr;
      void* dst = nullptr;
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(pool_a, total, 0, &src));
      res.bufs.push_back(src);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_allocate(pool_b, total, 0, &dst));
      res.bufs.push_back(dst);
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &a, nullptr, dst));
      ASSERT_TRUE(h_src && h_dst);
      // Host staging buffers are read and written by whichever GPU stages them.
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(static_cast<uint32_t>(gpus.size()),
                                                                gpus.data(), nullptr, h_src));
      ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(static_cast<uint32_t>(gpus.size()),
                                                                gpus.data(), nullptr, h_dst));
      FillPattern(h_src, total, 7);

      const std::string tag = "peer copy";
      ASSERT_TRUE(Stage(res, src, a, h_src, c.cpu, total));

      // Single op.
      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      std::vector<hsa_amd_memory_copy_op_t> ops = {LinearOp(done, dst, b, src, a, total)};
      ASSERT_TRUE(RunBatch(res, ops, done, (tag + " single").c_str()));
      memset(h_dst, kPoison, total);
      ASSERT_TRUE(Stage(res, h_dst, c.cpu, dst, b, total));
      ASSERT_TRUE(SameBytes(h_dst, h_src, total, tag + " single"));

      // Multiple entries fan out over SDMA, which gfx125+ refuses without 64-bit atomics.
      if (!c.fanout) {
        ++pairs_run;
        continue;
      }
      memset(h_dst, kPoison, total);
      ASSERT_TRUE(Stage(res, dst, b, h_dst, c.cpu, total));  // poison the destination
      ASSERT_TRUE(NewSignal(res, 1, &done));
      MultiEntry m;
      for (uint32_t e = 0; e < kEntries; ++e) {
        m.Add(static_cast<uint8_t*>(src) + e * kStride, static_cast<uint8_t*>(dst) + e * kStride,
              b, kEntrySize);
      }
      ops = {MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, a, m)};
      ASSERT_TRUE(RunBatch(res, ops, done, (tag + " multi").c_str()));
      memset(h_dst, 0, total);
      ASSERT_TRUE(Stage(res, h_dst, c.cpu, dst, b, total));
      for (uint32_t e = 0; e < kEntries; ++e) {
        ASSERT_TRUE(SameBytes(h_dst + e * kStride, h_src + e * kStride, kEntrySize,
                              tag + " multi entry " + std::to_string(e)));
        ASSERT_TRUE(IsPoison(h_dst + e * kStride + kEntrySize, kStride - kEntrySize))
            << tag << " multi entry " << e << " wrote past its size";
      }
      ++pairs_run;
    }
  }
  if (pairs_run == 0) rocrtst::SkipCurrentTest("no GPU pair can access each other's memory");
}

// -----------------------------------------------------------------------------
// BROADCAST
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::BroadcastTest() {
  Banner("broadcast");
  const Ctx c = MakeCtx(this);
  // SDMA serves a broadcast, or the shader-blit fallback does when SDMA is off.
  if (!c.broadcast) {
    rocrtst::SkipCurrentTest("the agent reports no broadcast destinations");
    return;
  }

  // Sizes straddle the broadcast, linear-B2B and fan-out thresholds. Odd
  // destination counts take the trailing single-copy path.
  const size_t sizes[] = {4, 4096, 32768, 262144, 1 << 20};
  const uint32_t counts[] = {2, 3, 5};

  for (const size_t size : sizes) {
    // Above 256 KiB an SDMA broadcast fans out per destination, which gfx125+ refuses without
    // 64-bit atomics on the CPU link.
    if (size > 262144 && !c.fanout) {
      Notice("broadcast above 256 KiB skipped: SDMA fan-out needs 64-bit atomics on the CPU link");
      continue;
    }
    for (const uint32_t n : counts) {
      Resources res;
      // One extra page after rounding keeps a poisoned tail of at least a page
      // for whole-page sizes, so the tail check always covers some bytes.
      const size_t stride = ((size + kPage - 1) & ~(kPage - 1)) + kPage;
      const size_t total = n * stride;
      uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, size));
      if (!h_src) return;
      uint8_t* h_dst = static_cast<uint8_t*>(AllocHost(res, c, total));
      if (!h_dst) return;
      void* dev_src = AllocDev(res, c, size);
      if (!dev_src) return;
      uint8_t* dev_dst = static_cast<uint8_t*>(AllocDev(res, c, total));
      if (!dev_dst) return;
      ASSERT_TRUE(h_src && h_dst && dev_src && dev_dst);
      FillPattern(h_src, size, 3);
      ASSERT_TRUE(Stage(res, dev_src, c.gpu, h_src, c.cpu, size));
      memset(h_dst, kPoison, total);
      ASSERT_TRUE(Stage(res, dev_dst, c.gpu, h_dst, c.cpu, total));

      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      std::vector<void*> dsts;
      std::vector<hsa_agent_t> agents(n, c.gpu);
      for (uint32_t d = 0; d < n; ++d) dsts.push_back(dev_dst + d * stride);
      hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done);
      op.src = dev_src;
      op.src_agent = c.gpu;
      op.dst_list = dsts.data();
      op.dst_agent_list = agents.data();
      op.size = size;
      op.num_entries = static_cast<uint16_t>(n);

      const std::string tag = "size " + std::to_string(size) + " x" + std::to_string(n);
      std::vector<hsa_amd_memory_copy_op_t> ops = {op};
      ASSERT_TRUE(RunBatch(res, ops, done, tag.c_str()));

      memset(h_dst, 0, total);
      ASSERT_TRUE(Stage(res, h_dst, c.cpu, dev_dst, c.gpu, total));
      for (uint32_t d = 0; d < n; ++d) {
        const std::string what = tag + " destination " + std::to_string(d);
        ASSERT_TRUE(SameBytes(h_dst + d * stride, h_src, size, what));
        ASSERT_TRUE(IsPoison(h_dst + d * stride + size, stride - size))
            << what << " was written past the copy size";
      }
    }
  }
}

// Regression: on a link without 64-bit atomics a mismatched-offset broadcast must not
// release the shared signal before the call's waited op completes.
void MemoryAsyncBatchCopy::BroadcastEarlyReleaseTest() {
  Banner("a batch signal is not released before every shared op completes");
  const Ctx c = MakeCtx(this);
  if (!c.sdma_ops) {
    rocrtst::SkipCurrentTest("broadcast needs SDMA (HSA_ENABLE_SDMA=0 or a full-profile agent)");
    return;
  }
  if (!SdmaMemoryWaitSupported(c.gpu)) {
    rocrtst::SkipCurrentTest("the waited LINEAR op needs an SDMA memory wait");
    return;
  }

  uint32_t num_hops = 0;
  if (hsa_amd_agent_memory_pool_get_info(c.gpu, c.cpu_pool,
                                         HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
                                         &num_hops) != HSA_STATUS_SUCCESS) {
    rocrtst::SkipCurrentTest("could not query the GPU-to-CPU link hop count");
    return;
  }
  // LINK_INFO returns one entry per hop; a buffer sized for anything else would overflow.
  // Direct GPU-to-CPU attachment is the only shape this check knows how to read.
  if (num_hops != 1) {
    rocrtst::SkipCurrentTest("the GPU-to-CPU path is not a single direct link");
    return;
  }
  hsa_amd_memory_pool_link_info_t link = {};
  if (hsa_amd_agent_memory_pool_get_info(c.gpu, c.cpu_pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
                                         &link) != HSA_STATUS_SUCCESS) {
    rocrtst::SkipCurrentTest("could not query the GPU-to-CPU link's atomic support");
    return;
  }
  if (link.atomic_support_64bit) {
    rocrtst::SkipCurrentTest("this link reports 64-bit platform atomics; the defect needs a "
                            "non-atomic link");
    return;
  }

  constexpr size_t kSize = 4096;
  constexpr size_t kStride = 2 * kPage;
  Resources res;
  void* h_src = AllocHost(res, c, kSize);
  if (!h_src) return;
  void* dev_src = AllocDev(res, c, kSize);
  if (!dev_src) return;
  uint8_t* dev_dst = static_cast<uint8_t*>(AllocDev(res, c, 2 * kStride));
  if (!dev_dst) return;
  uint64_t* wait_word = static_cast<uint64_t*>(AllocHost(res, c, sizeof(uint64_t)));
  if (!wait_word) return;
  *wait_word = 0;  // Not yet the release value: the LINEAR op's wait stays closed.
  void* lin_src = AllocDev(res, c, kSize);
  void* lin_dst = AllocDev(res, c, kSize);
  if (!lin_src || !lin_dst) return;
  ASSERT_TRUE(Stage(res, dev_src, c.gpu, h_src, c.cpu, kSize));

  hsa_signal_t done;
  ASSERT_TRUE(NewSignal(res, 2, &done));

  // Destinations offset by 4 bytes cannot share one SDMA broadcast packet; where multicast is
  // absent the runtime must refuse them or serve them without releasing the batch early.
  void* dsts[2] = {dev_dst, dev_dst + kStride + 4};
  hsa_agent_t dst_agents[2] = {c.gpu, c.gpu};
  hsa_amd_memory_copy_op_t bcast = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done);
  bcast.src = dev_src;
  bcast.src_agent = c.gpu;
  bcast.dst_list = dsts;
  bcast.dst_agent_list = dst_agents;
  bcast.size = kSize;
  bcast.num_entries = 2;

  hsa_amd_memory_copy_op_t lin = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done);
  lin.src = lin_src;
  lin.src_agent = c.gpu;
  lin.dst = lin_dst;
  lin.dst_agent = c.gpu;
  lin.size = kSize;
  lin.wait.function = HSA_AMD_MEMORY_COPY_WAIT_EQ;
  lin.wait.scope = HSA_FENCE_SCOPE_SYSTEM;
  lin.wait.addr = wait_word;
  lin.wait.value = 9;
  // Only GFX12.5 SDMA polls 64 bits; other SDMA polls compare one dword,
  // so keep the mask inside the low half.
  lin.wait.mask = 0xffffffffull;

  std::vector<hsa_amd_memory_copy_op_t> ops = {bcast, lin};
  const hsa_status_t st = Submit(res, ops.data(), static_cast<uint32_t>(ops.size()));
  if (st == HSA_STATUS_ERROR_INVALID_ARGUMENT) {
    // Refused before anything was queued, as a non-atomic link requires.
    EXPECT_EQ(2, hsa_signal_load_scacquire(done));
    return;
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, st) << StatusStr(st);

  // The LINEAR op's wait is still closed, so the shared signal must not have reached zero: the
  // broadcast alone may decrement it once, never release the whole batch.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_GE(hsa_signal_load_scacquire(done), 1)
      << "the batch signal reached zero before the LINEAR op's wait was satisfied - the "
         "broadcast released it early";

  // Release the LINEAR op's wait and let the batch finish normally.
  *wait_word = 9;
  ASSERT_TRUE(WaitDone(res, done, "broadcast + waited linear, shared signal"));
}

// Shader-blit broadcast with each destination split across workgroups; needs
// HSA_ENABLE_SDMA=0, a fact fixed before the runtime starts.
void MemoryAsyncBatchCopy::BroadcastShaderBlitTest() {
  Banner("broadcast through the shader-blit fallback (parts per destination)");
  const Ctx c = MakeCtx(this);

  const char* sdma_env = getenv("HSA_ENABLE_SDMA");
  if (sdma_env == nullptr || std::string(sdma_env) != "0") {
    rocrtst::SkipCurrentTest(
        "needs HSA_ENABLE_SDMA=0 to exercise the shader-blit broadcast path");
    return;
  }
  if (!BroadcastShaderBuiltForAgent(c.gpu)) {
    rocrtst::SkipCurrentTest("no broadcast shader is built for this ISA");
    return;
  }

  // Matches BlitKernel::kMinBroadcastChunkBytes (kBlitWorkgroupSize *
  // kBroadcastBytesPerWorkitem = 64 * 16), the smallest byte range a part may
  // shrink to.
  constexpr size_t kMinChunk = 1024;

  struct Case {
    size_t size;
    uint32_t count;
    size_t misalign;  // bytes src/dst are offset from the (page-aligned) allocation base
    const char* tag;
  };
  const Case cases[] = {
      // Few destinations, large size: expected to split (K > 1).
      {32ull * 1024 * 1024, 1, 0, "32MiB x1"},
      {32ull * 1024 * 1024, 2, 0, "32MiB x2"},
      // Size not a multiple of the chunk: the last part must carry the
      // remainder, not drop it.
      {kMinChunk * 5 + 17, 1, 0, "non-chunk-multiple"},
      // Misaligned src/dst: address math must still land correctly when
      // every base is off a 16-byte boundary.
      {kMinChunk * 5 + 17, 1, 3, "misaligned +3"},
      {kMinChunk * 9, 1, 9, "misaligned +9"},
      // K boundary: just under, at, and just past one chunk, so log2_parts
      // clamps to 0 and then steps to 1.
      {kMinChunk - 1, 1, 0, "below one chunk"},
      {kMinChunk, 1, 0, "exactly one chunk"},
      {kMinChunk * 2, 1, 0, "exactly two chunks"},
      // Many destinations: dst_count alone should already saturate (K == 1).
      {4096, 256, 0, "many destinations"},
  };

  for (const Case& tc : cases) {
    Resources res;
    const size_t stride = ((tc.size + kPage - 1) & ~(kPage - 1)) + kPage;
    const size_t total = uint64_t(tc.count) * stride;
    uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, tc.size + tc.misalign));
    if (!h_src) return;
    uint8_t* h_dst = static_cast<uint8_t*>(AllocHost(res, c, total + tc.misalign));
    if (!h_dst) return;
    uint8_t* dev_src_base = static_cast<uint8_t*>(AllocDev(res, c, tc.size + tc.misalign));
    if (!dev_src_base) return;
    uint8_t* dev_dst_base = static_cast<uint8_t*>(AllocDev(res, c, total + tc.misalign));
    if (!dev_dst_base) return;

    uint8_t* const dev_src = dev_src_base + tc.misalign;
    FillPattern(h_src + tc.misalign, tc.size, 7);
    ASSERT_TRUE(Stage(res, dev_src_base, c.gpu, h_src, c.cpu, tc.size + tc.misalign));
    memset(h_dst, kPoison, total + tc.misalign);
    ASSERT_TRUE(Stage(res, dev_dst_base, c.gpu, h_dst, c.cpu, total + tc.misalign));

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    std::vector<void*> dsts;
    std::vector<hsa_agent_t> agents(tc.count, c.gpu);
    for (uint32_t d = 0; d < tc.count; ++d) dsts.push_back(dev_dst_base + tc.misalign + d * stride);
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done);
    op.src = dev_src;
    op.src_agent = c.gpu;
    op.dst_list = dsts.data();
    op.dst_agent_list = agents.data();
    op.size = tc.size;
    op.num_entries = static_cast<uint16_t>(tc.count);

    const std::string tag = std::string("shader-blit ") + tc.tag;
    std::vector<hsa_amd_memory_copy_op_t> ops = {op};
    ASSERT_TRUE(RunBatch(res, ops, done, tag.c_str()));

    memset(h_dst, 0, total + tc.misalign);
    ASSERT_TRUE(Stage(res, h_dst, c.cpu, dev_dst_base, c.gpu, total + tc.misalign));
    for (uint32_t d = 0; d < tc.count; ++d) {
      const std::string what = tag + " destination " + std::to_string(d);
      uint8_t* got = h_dst + tc.misalign + d * stride;
      ASSERT_TRUE(SameBytes(got, h_src + tc.misalign, tc.size, what));
      ASSERT_TRUE(IsPoison(got + tc.size, stride - tc.size))
          << what << " was written past the copy size";
    }
  }

  // Simple timing report, no pass/fail threshold: a 32 MiB broadcast to one
  // destination through the shader blit, against a linear copy of the same
  // size, so a regression in the split is visible without a device run.
  {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));
    constexpr size_t kSize = 32ull * 1024 * 1024;
    uint64_t freq = 1;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);

    double broadcast_ms = -1.0;
    {
      Resources r;
      void* src = AllocDev(r, c, kSize);
      void* dst = AllocDev(r, c, kSize);
      hsa_signal_t sig;
      if (src && dst && NewSignal(r, 1, &sig)) {
        hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, sig);
        op.src = src;
        op.src_agent = c.gpu;
        void* dsts[1] = {dst};
        hsa_agent_t agents[1] = {c.gpu};
        op.dst_list = dsts;
        op.dst_agent_list = agents;
        op.size = kSize;
        op.num_entries = 1;
        std::vector<hsa_amd_memory_copy_op_t> ops = {op};
        hsa_amd_profiling_async_copy_time_t t = {0, 0};
        if (RunBatch(r, ops, sig, "timing: broadcast x1") &&
            hsa_amd_profiling_get_async_copy_time(sig, &t) == HSA_STATUS_SUCCESS) {
          broadcast_ms = double(t.end - t.start) * 1000.0 / double(freq);
        }
      }
    }

    double linear_ms = -1.0;
    {
      Resources r;
      void* src = AllocDev(r, c, kSize);
      void* dst = AllocDev(r, c, kSize);
      hsa_signal_t sig;
      if (src && dst && NewSignal(r, 1, &sig)) {
        hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, sig);
        op.src = src;
        op.src_agent = c.gpu;
        op.dst = dst;
        op.dst_agent = c.gpu;
        op.size = kSize;
        std::vector<hsa_amd_memory_copy_op_t> ops = {op};
        hsa_amd_profiling_async_copy_time_t t = {0, 0};
        if (RunBatch(r, ops, sig, "timing: linear") &&
            hsa_amd_profiling_get_async_copy_time(sig, &t) == HSA_STATUS_SUCCESS) {
          linear_ms = double(t.end - t.start) * 1000.0 / double(freq);
        }
      }
    }

    if (broadcast_ms >= 0.0 && linear_ms >= 0.0) {
      std::cout << "[ TIMING ] 32 MiB broadcast x1 (shader blit): " << broadcast_ms
                << " ms, linear copy: " << linear_ms << " ms" << std::endl;
    } else {
      Notice("timing report skipped: profiling window unavailable on this run");
    }
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
  }
}

// -----------------------------------------------------------------------------
// SWAP
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::SwapTest() {
  Banner("swap");
  const Ctx c = MakeCtx(this);
  // PROPERTY_SWAP reports only a native SDMA swap. A shader blit serves LINEAR_SWAP wherever SDMA
  // is off or has no swap packet, and it does not set the property.
  if (!c.swap && !SwapIsShaderBlit(c)) {
    rocrtst::SkipCurrentTest("neither a native SDMA swap nor the shader-blit swap serves this agent");
    return;
  }

  // Sizes include non-multiples of the shader's 16-byte chunk and 1, 9 and 15-byte tails; each
  // must round-trip whichever engine serves it.
  const size_t sizes[] = {1,         16,    64,        256,   1000,  4096,  4096 + 1,
                          7,         13,    33,        127,   65536, 65536 + 9,
                          4097,      65537, 1 << 20,   (1 << 20) + 15};
  for (const size_t size : sizes) {
    Resources res;
    uint8_t* h_a = static_cast<uint8_t*>(AllocHost(res, c, size));
    if (!h_a) return;
    uint8_t* h_b = static_cast<uint8_t*>(AllocHost(res, c, size));
    if (!h_b) return;
    uint8_t* h_out = static_cast<uint8_t*>(AllocHost(res, c, size));
    if (!h_out) return;
    void* dev_a = AllocDev(res, c, size);
    if (!dev_a) return;
    void* dev_b = AllocDev(res, c, size);
    if (!dev_b) return;
    ASSERT_TRUE(h_a && h_b && h_out && dev_a && dev_b);
    FillPattern(h_a, size, 1);
    FillPattern(h_b, size, 2);
    ASSERT_TRUE(Stage(res, dev_a, c.gpu, h_a, c.cpu, size));
    ASSERT_TRUE(Stage(res, dev_b, c.gpu, h_b, c.cpu, size));

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.src = dev_a;
    op.src_agent = c.gpu;
    op.dst = dev_b;
    op.dst_agent = c.gpu;
    op.src_size = size;
    op.dst_size = size;

    const std::string tag = "swap size " + std::to_string(size);
    const hsa_status_t st = Submit(res, &op, 1);
    if (st != HSA_STATUS_SUCCESS) {
      // The guard above returned unless a native or shader-blit swap serves this agent, so a
      // submission failure here is a genuine regression, not an unsupported-target skip.
      ADD_FAILURE() << tag << ": batch copy returned " << StatusStr(st)
                    << " on a target with a swap engine";
      return;
    }
    ASSERT_TRUE(WaitDone(res, done, tag.c_str()));

    memset(h_out, 0, size);
    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_a, c.gpu, size));
    ASSERT_TRUE(SameBytes(h_out, h_b, size, tag + " first buffer"));
    memset(h_out, 0, size);
    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_b, c.gpu, size));
    ASSERT_TRUE(SameBytes(h_out, h_a, size, tag + " second buffer"));
  }

  // Several swaps in one op.
  {
    Resources res;
    // One page wider than the largest entry, so every entry keeps a checked tail.
    constexpr size_t kStride = 17 * kPage;
    const size_t entry_sizes[] = {4096, 8192, 65536};
    constexpr uint32_t n = 3;
    const size_t total = n * kStride;
    uint8_t* h_a = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_a) return;
    uint8_t* h_b = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_b) return;
    uint8_t* h_out = static_cast<uint8_t*>(AllocHost(res, c, total));
    if (!h_out) return;
    uint8_t* dev_a = static_cast<uint8_t*>(AllocDev(res, c, total));
    if (!dev_a) return;
    uint8_t* dev_b = static_cast<uint8_t*>(AllocDev(res, c, total));
    if (!dev_b) return;
    ASSERT_TRUE(h_a && h_b && h_out && dev_a && dev_b);
    FillPattern(h_a, total, 11);
    FillPattern(h_b, total, 12);
    ASSERT_TRUE(Stage(res, dev_a, c.gpu, h_a, c.cpu, total));
    ASSERT_TRUE(Stage(res, dev_b, c.gpu, h_b, c.cpu, total));

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    MultiEntry m;
    for (uint32_t e = 0; e < n; ++e) {
      m.Add(dev_a + e * kStride, dev_b + e * kStride, c.gpu, entry_sizes[e]);
    }
    std::vector<hsa_amd_memory_copy_op_t> ops = {
        MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done, c.gpu, m)};
    ASSERT_TRUE(RunBatch(res, ops, done, "multi-entry swap"));

    memset(h_out, 0, total);
    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_a, c.gpu, total));
    for (uint32_t e = 0; e < n; ++e) {
      const size_t off = e * kStride;
      const std::string what = "multi-entry swap entry " + std::to_string(e);
      ASSERT_TRUE(SameBytes(h_out + off, h_b + off, entry_sizes[e], what + " first buffer"));
      // The rest of the slot was not part of the swap.
      ASSERT_TRUE(SameBytes(h_out + off + entry_sizes[e], h_a + off + entry_sizes[e],
                            kStride - entry_sizes[e], what + " tail"));
    }

    // Stage the second buffer back, the same way as the first. Its entries must hold
    // the first buffer's data, and its tails must be untouched.
    memset(h_out, 0, total);
    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_b, c.gpu, total));
    for (uint32_t e = 0; e < n; ++e) {
      const size_t off = e * kStride;
      const std::string what = "multi-entry swap entry " + std::to_string(e);
      ASSERT_TRUE(SameBytes(h_out + off, h_a + off, entry_sizes[e], what + " second buffer"));
      // The rest of the slot was not part of the swap.
      ASSERT_TRUE(SameBytes(h_out + off + entry_sizes[e], h_b + off + entry_sizes[e],
                            kStride - entry_sizes[e], what + " second buffer tail"));
    }
  }

  // A large transfer, spot-checked rather than fully verified byte-for-byte so
  // the size sweep above stays the exact check and this stays a smoke test of
  // the large-size path.
  {
    Resources res;
    constexpr size_t kLarge = 100 * 1024 * 1024;
    void* dev_a = AllocDev(res, c, kLarge);
    if (!dev_a) return;
    void* dev_b = AllocDev(res, c, kLarge);
    if (!dev_b) return;
    uint8_t* h_a = static_cast<uint8_t*>(AllocHost(res, c, kLarge));
    if (!h_a) return;
    uint8_t* h_b = static_cast<uint8_t*>(AllocHost(res, c, kLarge));
    if (!h_b) return;
    memset(h_a, 0xAA, kLarge);
    memset(h_b, 0x55, kLarge);
    ASSERT_TRUE(Stage(res, dev_a, c.gpu, h_a, c.cpu, kLarge));
    ASSERT_TRUE(Stage(res, dev_b, c.gpu, h_b, c.cpu, kLarge));

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.src = dev_a;
    op.src_agent = c.gpu;
    op.dst = dev_b;
    op.dst_agent = c.gpu;
    op.src_size = kLarge;
    op.dst_size = kLarge;
    std::vector<hsa_amd_memory_copy_op_t> large_ops = {op};
    ASSERT_TRUE(RunBatch(res, large_ops, done, "100 MiB swap"));

    memset(h_a, 0, kLarge);
    memset(h_b, 0, kLarge);
    ASSERT_TRUE(Stage(res, h_a, c.cpu, dev_a, c.gpu, kLarge));
    ASSERT_TRUE(Stage(res, h_b, c.cpu, dev_b, c.gpu, kLarge));
    EXPECT_EQ(0x55, h_a[0]) << "100 MiB swap: first buffer start";
    EXPECT_EQ(0x55, h_a[kLarge - 1]) << "100 MiB swap: first buffer end";
    EXPECT_EQ(0xAA, h_b[0]) << "100 MiB swap: second buffer start";
    EXPECT_EQ(0xAA, h_b[kLarge - 1]) << "100 MiB swap: second buffer end";
  }

  // Same buffer named on both sides of the op: accepted, and every byte must
  // round-trip to itself.
  {
    Resources res;
    constexpr size_t kSize = 4096;
    void* dev = AllocDev(res, c, kSize);
    if (!dev) return;
    uint8_t* h = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h) return;
    uint8_t* h_out = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_out) return;
    FillPattern(h, kSize, 9);
    ASSERT_TRUE(Stage(res, dev, c.gpu, h, c.cpu, kSize));

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.src = dev;
    op.src_agent = c.gpu;
    op.dst = dev;
    op.dst_agent = c.gpu;
    op.src_size = kSize;
    op.dst_size = kSize;
    std::vector<hsa_amd_memory_copy_op_t> same_buf_ops = {op};
    ASSERT_TRUE(RunBatch(res, same_buf_ops, done, "same-buffer swap"));

    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev, c.gpu, kSize));
    ASSERT_TRUE(SameBytes(h_out, h, kSize, "same-buffer swap"));
  }

  // Swapping twice restores the original contents of both buffers.
  {
    Resources res;
    constexpr size_t kSize = 8192;
    void* dev_a = AllocDev(res, c, kSize);
    if (!dev_a) return;
    void* dev_b = AllocDev(res, c, kSize);
    if (!dev_b) return;
    uint8_t* h_a = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_a) return;
    uint8_t* h_b = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_b) return;
    uint8_t* h_out = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_out) return;
    FillPattern(h_a, kSize, 3);
    FillPattern(h_b, kSize, 4);
    ASSERT_TRUE(Stage(res, dev_a, c.gpu, h_a, c.cpu, kSize));
    ASSERT_TRUE(Stage(res, dev_b, c.gpu, h_b, c.cpu, kSize));

    for (int i = 0; i < 2; ++i) {
      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
      op.src = dev_a;
      op.src_agent = c.gpu;
      op.dst = dev_b;
      op.dst_agent = c.gpu;
      op.src_size = kSize;
      op.dst_size = kSize;
      std::vector<hsa_amd_memory_copy_op_t> dswap_ops = {op};
      ASSERT_TRUE(RunBatch(res, dswap_ops, done, "double swap"));
    }

    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_a, c.gpu, kSize));
    ASSERT_TRUE(SameBytes(h_out, h_a, kSize, "double swap first buffer"));
    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_b, c.gpu, kSize));
    ASSERT_TRUE(SameBytes(h_out, h_b, kSize, "double swap second buffer"));
  }

  // Chained swaps (A<->B, B<->C, C<->A) land on a cyclic rotation.
  {
    Resources res;
    constexpr size_t kSize = 4096;
    void* dev_a = AllocDev(res, c, kSize);
    if (!dev_a) return;
    void* dev_b = AllocDev(res, c, kSize);
    if (!dev_b) return;
    void* dev_c = AllocDev(res, c, kSize);
    if (!dev_c) return;
    uint8_t* h = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h) return;

    memset(h, 0xAA, kSize);
    ASSERT_TRUE(Stage(res, dev_a, c.gpu, h, c.cpu, kSize));
    memset(h, 0xBB, kSize);
    ASSERT_TRUE(Stage(res, dev_b, c.gpu, h, c.cpu, kSize));
    memset(h, 0xCC, kSize);
    ASSERT_TRUE(Stage(res, dev_c, c.gpu, h, c.cpu, kSize));

    auto swap_pair = [&](void* x, void* y, const char* what) {
      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
      op.src = x;
      op.src_agent = c.gpu;
      op.dst = y;
      op.dst_agent = c.gpu;
      op.src_size = kSize;
      op.dst_size = kSize;
      std::vector<hsa_amd_memory_copy_op_t> pair_ops = {op};
      ASSERT_TRUE(RunBatch(res, pair_ops, done, what));
    };
    swap_pair(dev_a, dev_b, "chained swap: A<->B");
    swap_pair(dev_b, dev_c, "chained swap: B<->C");
    swap_pair(dev_c, dev_a, "chained swap: C<->A");

    // Final state: A=0xAA, B=0xCC, C=0xBB.
    ASSERT_TRUE(Stage(res, h, c.cpu, dev_a, c.gpu, kSize));
    EXPECT_TRUE(std::all_of(h, h + kSize, [](uint8_t v) { return v == 0xAA; }))
        << "chained swap: buffer A";
    ASSERT_TRUE(Stage(res, h, c.cpu, dev_b, c.gpu, kSize));
    EXPECT_TRUE(std::all_of(h, h + kSize, [](uint8_t v) { return v == 0xCC; }))
        << "chained swap: buffer B";
    ASSERT_TRUE(Stage(res, h, c.cpu, dev_c, c.gpu, kSize));
    EXPECT_TRUE(std::all_of(h, h + kSize, [](uint8_t v) { return v == 0xBB; }))
        << "chained swap: buffer C";
  }

  // A swap submitted behind a dependency signal must not touch either buffer
  // until the dependency is released.
  {
    Resources res;
    constexpr size_t kSize = 4096;
    void* dev_a = AllocDev(res, c, kSize);
    if (!dev_a) return;
    void* dev_b = AllocDev(res, c, kSize);
    if (!dev_b) return;
    uint8_t* h_a = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_a) return;
    uint8_t* h_b = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_b) return;
    uint8_t* h_out = static_cast<uint8_t*>(AllocHost(res, c, kSize));
    if (!h_out) return;
    FillPattern(h_a, kSize, 5);
    FillPattern(h_b, kSize, 6);
    ASSERT_TRUE(Stage(res, dev_a, c.gpu, h_a, c.cpu, kSize));
    ASSERT_TRUE(Stage(res, dev_b, c.gpu, h_b, c.cpu, kSize));

    hsa_signal_t gate;
    ASSERT_TRUE(NewSignal(res, 1, &gate));
    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.src = dev_a;
    op.src_agent = c.gpu;
    op.dst = dev_b;
    op.dst_agent = c.gpu;
    op.src_size = kSize;
    op.dst_size = kSize;
    ASSERT_EQ(HSA_STATUS_SUCCESS, Submit(res, &op, 1, 1, &gate));

    // The shader-blit ring also carries every other copy of the agent when SDMA is off, so the
    // readback would queue behind the gated swap and could not finish until the gate opens.
    // The check needs a swap served by an SDMA engine, and a gate that is still closed.
    if (!SwapIsShaderBlit(c) && hsa_signal_load_scacquire(gate) != 0) {
      ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_a, c.gpu, kSize));
      EXPECT_TRUE(SameBytes(h_out, h_a, kSize, "swap behind a dependency: unreleased"));
    }
    hsa_signal_store_screlease(gate, 0);
    ASSERT_TRUE(WaitDone(res, done, "swap behind a dependency"));

    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_a, c.gpu, kSize));
    ASSERT_TRUE(SameBytes(h_out, h_b, kSize, "swap behind a dependency: first buffer"));
    ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_b, c.gpu, kSize));
    ASSERT_TRUE(SameBytes(h_out, h_a, kSize, "swap behind a dependency: second buffer"));
  }

  // Regression: a multi-dispatch swap completes via a trailing barrier, which
  // does not time the copy, so profiling must report HSA_STATUS_ERROR rather
  // than a window timing the barrier itself.
  {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));
    auto timed_swap = [&](uint32_t num_entries, const size_t* entry_sizes,
                          bool single_dispatch) -> bool {
      Resources res;
      std::vector<void*> a(num_entries), b(num_entries);
      std::vector<hsa_agent_t> dst_agents(num_entries, c.gpu);
      for (uint32_t e = 0; e < num_entries; ++e) {
        a[e] = AllocDev(res, c, entry_sizes[e]);
        if (!a[e]) return false;
        b[e] = AllocDev(res, c, entry_sizes[e]);
        if (!b[e]) return false;
      }
      hsa_signal_t done;
      if (!NewSignal(res, 1, &done)) return false;
      hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
      op.num_entries = static_cast<uint16_t>(num_entries);
      op.src_list = a.data();
      op.src_agent = c.gpu;
      op.dst_list = b.data();
      op.dst_agent_list = dst_agents.data();
      std::vector<size_t> sizes_vec(entry_sizes, entry_sizes + num_entries);
      op.size_list = sizes_vec.data();

      const hsa_status_t st = Submit(res, &op, 1);
      EXPECT_EQ(HSA_STATUS_SUCCESS, st);
      if (st != HSA_STATUS_SUCCESS) return false;
      if (!WaitDone(res, done, "profiled swap")) return false;

      hsa_amd_profiling_async_copy_time_t time = {0, 0};
      const hsa_status_t time_status = hsa_amd_profiling_get_async_copy_time(done, &time);
      if (single_dispatch) {
        EXPECT_EQ(HSA_STATUS_SUCCESS, time_status)
            << "single-dispatch swap must report a real profiling window";
        EXPECT_NE(0u, time.start) << "profiling window start was never populated";
        EXPECT_GT(time.end, time.start) << "profiling window did not advance";
      } else if (SwapIsShaderBlit(c)) {
        // Only the shader-blit path completes a multi-dispatch swap via a trailing barrier
        // that does not time the copy; native SDMA swap always reports a real window here,
        // since it records the profiling agent up front for the whole fan-out.
        EXPECT_EQ(HSA_STATUS_ERROR, time_status)
            << "multi-dispatch shader-blit swap must not report a profiling window - its only "
               "signal belongs to the trailing barrier, not the copy";
      } else {
        EXPECT_EQ(HSA_STATUS_SUCCESS, time_status)
            << "multi-dispatch native SDMA swap must report a profiling window";
      }
      return true;
    };

    constexpr size_t kTotalBytes = 64ull * 1024 * 1024;
    size_t single_size[1] = {kTotalBytes};
    size_t multi_size[2] = {kTotalBytes / 2, kTotalBytes / 2};
    timed_swap(1, single_size, /*single_dispatch=*/true);
    timed_swap(2, multi_size, /*single_dispatch=*/false);

    // A batch spanning two queue reservations: many small entries against one
    // big entry of the same total size.
    constexpr uint32_t kManyEntries = 40;
    constexpr size_t kPerEntryBytes = 1ull * 1024 * 1024;
    std::vector<size_t> many_sizes(kManyEntries, kPerEntryBytes);
    size_t one_big_size[1] = {kManyEntries * kPerEntryBytes};
    timed_swap(1, one_big_size, /*single_dispatch=*/true);
    timed_swap(kManyEntries, many_sizes.data(), /*single_dispatch=*/false);

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
  }

  // Regression: a reservation using every queue slot left no room for the trailing barrier.
  // Only the shader-blit path reserves, so this needs HSA_ENABLE_SDMA=0.
  {
    const char* sdma_env = getenv("HSA_ENABLE_SDMA");
    const bool sdma_disabled = sdma_env != nullptr && std::string(sdma_env) == "0";
    if (!sdma_disabled) {
      Notice("entry-count sweep regression needs HSA_ENABLE_SDMA=0; skipped under this run");
    } else {
      constexpr size_t kEntryBytes = 16;
      constexpr uint32_t kEntryCounts[] = {31,  32,   33,   63,   64,   65,   255,  256,  257,
                                           511, 512,  513,  1023, 1024, 1025, 2047, 2048, 2049};
      for (uint32_t num_entries : kEntryCounts) {
        Resources res;
        std::vector<void*> a(num_entries), b(num_entries);
        std::vector<size_t> entry_sizes(num_entries, kEntryBytes);
        std::vector<hsa_agent_t> dst_agents(num_entries, c.gpu);
        bool alloc_ok = true;
        for (uint32_t e = 0; e < num_entries; ++e) {
          a[e] = AllocDev(res, c, kEntryBytes);
          b[e] = AllocDev(res, c, kEntryBytes);
          if (!a[e] || !b[e]) alloc_ok = false;
        }
        if (!alloc_ok) return;

        hsa_signal_t done;
        ASSERT_TRUE(NewSignal(res, 1, &done)) << "num_entries=" << num_entries;
        hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
        op.num_entries = static_cast<uint16_t>(num_entries);
        op.src_list = a.data();
        op.src_agent = c.gpu;
        op.dst_list = b.data();
        op.dst_agent_list = dst_agents.data();
        op.size_list = entry_sizes.data();

        std::vector<hsa_amd_memory_copy_op_t> sweep_ops = {op};
        const std::string tag = "entry-count sweep num_entries=" + std::to_string(num_entries);
        ASSERT_TRUE(RunBatch(res, sweep_ops, done, tag.c_str()))
            << tag << ": completion signal was likely never decremented by the trailing barrier";
      }
    }
  }

  // Regression: a completion signal handle reused across submissions must not
  // still report an earlier profiled copy's window for a later one.
  {
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));
    Resources res;
    constexpr size_t kSingleDispatchBytes = 1ull * 1024 * 1024;
    constexpr size_t kMultiDispatchBytes = 64ull * 1024 * 1024;
    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));

    // First: single-dispatch, must report a real window.
    void* a1 = AllocDev(res, c, kSingleDispatchBytes);
    void* b1 = AllocDev(res, c, kSingleDispatchBytes);
    if (!a1 || !b1) return;
    hsa_amd_memory_copy_op_t op1 = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op1.src = a1;
    op1.src_agent = c.gpu;
    op1.dst = b1;
    op1.dst_agent = c.gpu;
    op1.src_size = kSingleDispatchBytes;
    op1.dst_size = kSingleDispatchBytes;
    std::vector<hsa_amd_memory_copy_op_t> first_ops = {op1};
    ASSERT_TRUE(RunBatch(res, first_ops, done, "signal reuse: first (single-dispatch) swap"));
    hsa_amd_profiling_async_copy_time_t time1 = {0, 0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_get_async_copy_time(done, &time1))
        << "first swap must report a real profiling window";

    // Reuse the same signal for a multi-dispatch swap, which must not report
    // the first swap's window.
    void* a2 = AllocDev(res, c, kMultiDispatchBytes / 2);
    void* b2 = AllocDev(res, c, kMultiDispatchBytes / 2);
    void* a3 = AllocDev(res, c, kMultiDispatchBytes / 2);
    void* b3 = AllocDev(res, c, kMultiDispatchBytes / 2);
    if (!a2 || !b2 || !a3 || !b3) return;
    // One completion signal is shared by the whole batch and decremented once per op (here
    // num_copy_ops=1, regardless of op2.num_entries), per hsa_amd_memory_async_batch_copy's
    // contract.
    hsa_signal_store_relaxed(done, 1);
    void* src_list[2] = {a2, a3};
    void* dst_list[2] = {b2, b3};
    hsa_agent_t dst_agents2[2] = {c.gpu, c.gpu};
    size_t size_list2[2] = {kMultiDispatchBytes / 2, kMultiDispatchBytes / 2};
    hsa_amd_memory_copy_op_t op2 = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op2.num_entries = 2;
    op2.src_list = src_list;
    op2.src_agent = c.gpu;
    op2.dst_list = dst_list;
    op2.dst_agent_list = dst_agents2;
    op2.size_list = size_list2;
    const hsa_status_t st2 = Submit(res, &op2, 1);
    ASSERT_EQ(HSA_STATUS_SUCCESS, st2);
    ASSERT_TRUE(WaitDone(res, done, "signal reuse: second (multi-dispatch) swap"));
    hsa_amd_profiling_async_copy_time_t time2 = {0, 0};
    const hsa_status_t time2_status = hsa_amd_profiling_get_async_copy_time(done, &time2);
    if (SwapIsShaderBlit(c)) {
      // Only the shader-blit path's multi-dispatch swap has no real window to report; native
      // SDMA swap always reports one, since every submission clears and re-writes the signal's
      // raw timestamps (CopyPrep) before the copy engine completes.
      EXPECT_EQ(HSA_STATUS_ERROR, time2_status)
          << "a signal reused for a multi-dispatch shader-blit swap must not report the prior "
             "single-dispatch swap's profiling window";
    } else {
      EXPECT_EQ(HSA_STATUS_SUCCESS, time2_status)
          << "native SDMA swap on a reused signal must report a profiling window";
      EXPECT_NE(time1.start, time2.start)
          << "a signal reused for a native SDMA swap still reports the first swap's profiling "
             "window";
    }

    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
  }

  // An address that is not aligned for the SDMA swap packet is rejected before
  // anything is queued. The shader blit swaps unaligned ranges, so this applies only where an
  // SDMA engine serves the swap.
  if (!SwapIsShaderBlit(c)) {
    Resources res;
    void* dev_a = AllocDev(res, c, 2 * kPage);
    if (!dev_a) return;
    void* dev_b = AllocDev(res, c, 2 * kPage);
    if (!dev_b) return;
    ASSERT_TRUE(dev_a && dev_b);
    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.src = static_cast<uint8_t*>(dev_a) + 4;
    op.src_agent = c.gpu;
    op.dst = dev_b;
    op.dst_agent = c.gpu;
    op.src_size = 64;
    op.dst_size = 64;
    EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr))
        << "misaligned swap source";
    EXPECT_EQ(1, hsa_signal_load_scacquire(done)) << "rejected swap completed its signal";
  }
}

// Regression: a wait-gated multi-dispatch shader swap must not report the trailing
// barrier's window as the copy's profiling time.
void MemoryAsyncBatchCopy::SwapWaitProfilingTest() {
  Banner("swap with a wait reports honest profiling timestamps");
  const Ctx c = MakeCtx(this);
  if (!c.sdma_ops || !SwapIsShaderBlit(c) || !SdmaMemoryWaitSupported(c.gpu)) {
    rocrtst::SkipCurrentTest("needs an SDMA memory wait and a shader-blit swap");
    return;
  }

  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(true));

  // Baseline: a single-dispatch swap with no wait, measured in this same run.
  uint64_t baseline_ns = 0;
  {
    constexpr size_t kBytes = 32ull * 1024 * 1024;
    Resources res;
    void* a = AllocDev(res, c, kBytes);
    if (!a) return;
    void* b = AllocDev(res, c, kBytes);
    if (!b) return;
    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.src = a;
    op.src_agent = c.gpu;
    op.dst = b;
    op.dst_agent = c.gpu;
    op.src_size = kBytes;
    op.dst_size = kBytes;
    ASSERT_TRUE(RunBatch(res, {op}, done, "baseline single-dispatch swap"));
    hsa_amd_profiling_async_copy_time_t t = {0, 0};
    ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_get_async_copy_time(done, &t))
        << "baseline single-dispatch swap must report a real profiling window";
    uint64_t freq = 0;
    hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
    ASSERT_GT(freq, 0u);
    baseline_ns = (t.end - t.start) * 1000000000ull / freq;
  }

  // The op under test: a multi-dispatch swap (two entries) gated by a wait that is
  // already satisfied before submission, so the SDMA poll passes on its first check.
  {
    constexpr size_t kEntryBytes = 32ull * 1024 * 1024;
    Resources res;
    uint64_t* wait_word = static_cast<uint64_t*>(AllocHost(res, c, sizeof(uint64_t)));
    if (!wait_word) return;
    *wait_word = 5;
    void* a0 = AllocDev(res, c, kEntryBytes);
    void* b0 = AllocDev(res, c, kEntryBytes);
    void* a1 = AllocDev(res, c, kEntryBytes);
    void* b1 = AllocDev(res, c, kEntryBytes);
    if (!a0 || !b0 || !a1 || !b1) return;
    void* src_list[2] = {a0, a1};
    void* dst_list[2] = {b0, b1};
    hsa_agent_t dst_agents[2] = {c.gpu, c.gpu};
    size_t size_list[2] = {kEntryBytes, kEntryBytes};

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, 1, &done));
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
    op.num_entries = 2;
    op.src_list = src_list;
    op.src_agent = c.gpu;
    op.dst_list = dst_list;
    op.dst_agent_list = dst_agents;
    op.size_list = size_list;
    op.wait.function = HSA_AMD_MEMORY_COPY_WAIT_EQ;
    op.wait.scope = HSA_FENCE_SCOPE_SYSTEM;
    op.wait.addr = wait_word;
    op.wait.value = 5;
    // Only GFX12.5 SDMA polls 64 bits; other SDMA polls compare one dword,
    // so keep the mask inside the low half.
    op.wait.mask = 0xffffffffull;

    const hsa_status_t st = Submit(res, &op, 1);
    ASSERT_EQ(HSA_STATUS_SUCCESS, st) << StatusStr(st);
    ASSERT_TRUE(WaitDone(res, done, "wait-gated multi-dispatch swap"));

    hsa_amd_profiling_async_copy_time_t t = {0, 0};
    const hsa_status_t time_status = hsa_amd_profiling_get_async_copy_time(done, &t);
    if (time_status == HSA_STATUS_SUCCESS) {
      uint64_t freq = 0;
      hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &freq);
      ASSERT_GT(freq, 0u);
      const uint64_t reported_ns = (t.end - t.start) * 1000000000ull / freq;
      // Two 32 MiB exchanges cannot be timed faster than one: a reported window shorter
      // than the baseline means the trailing barrier's own (much shorter) interval was
      // reported instead of the copy's.
      EXPECT_GE(reported_ns, baseline_ns)
          << "a wait-gated multi-dispatch swap reported a profiling window shorter than a "
             "single-dispatch swap of half the total size";
    }
  }

  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_profiling_async_copy_enable(false));
}

// Regression: a wait-gated call reserves its plain shader swap too, so a swap larger
// than one reservation is refused before anything is queued.
void MemoryAsyncBatchCopy::SwapWaitGatesUngatedSwapTest() {
  Banner("a wait-gated call reserves its other, ungated shader-blit ops");
  const Ctx c = MakeCtx(this);
  if (!c.sdma_ops || !SwapIsShaderBlit(c) || !SdmaMemoryWaitSupported(c.gpu)) {
    rocrtst::SkipCurrentTest("needs an SDMA memory wait and a shader-blit swap");
    return;
  }

  // More swap entries than any internal blit ring holds, so one reservation cannot carry them.
  constexpr uint16_t kEntries = 4096;
  constexpr size_t kEntryBytes = 256;
  constexpr size_t kLinBytes = 4096;
  Resources res;
  uint64_t* wait_word = static_cast<uint64_t*>(AllocHost(res, c, sizeof(uint64_t)));
  if (!wait_word) return;
  *wait_word = 7;
  void* h_src = AllocHost(res, c, kLinBytes);
  if (!h_src) return;
  void* lin_dst = AllocDev(res, c, kLinBytes);
  uint8_t* a = static_cast<uint8_t*>(AllocDev(res, c, kEntries * kEntryBytes));
  uint8_t* b = static_cast<uint8_t*>(AllocDev(res, c, kEntries * kEntryBytes));
  if (!lin_dst || !a || !b) return;
  std::vector<void*> a_list(kEntries), b_list(kEntries);
  std::vector<hsa_agent_t> agents(kEntries, c.gpu);
  std::vector<size_t> sizes(kEntries, kEntryBytes);
  for (uint32_t e = 0; e < kEntries; ++e) {
    a_list[e] = a + e * kEntryBytes;
    b_list[e] = b + e * kEntryBytes;
  }

  hsa_signal_t done;
  ASSERT_TRUE(NewSignal(res, 2, &done));
  hsa_amd_memory_copy_op_t lin = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done);
  lin.src = h_src;
  lin.src_agent = c.cpu;
  lin.dst = lin_dst;
  lin.dst_agent = c.gpu;
  lin.size = kLinBytes;
  lin.wait.function = HSA_AMD_MEMORY_COPY_WAIT_EQ;
  lin.wait.scope = HSA_FENCE_SCOPE_SYSTEM;
  lin.wait.addr = wait_word;
  lin.wait.value = 7;
  // Only GFX12.5 SDMA polls 64 bits; other SDMA polls compare one dword,
  // so keep the mask inside the low half.
  lin.wait.mask = 0xffffffffull;

  hsa_amd_memory_copy_op_t swap = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
  swap.num_entries = kEntries;
  swap.src_list = a_list.data();
  swap.src_agent = c.gpu;
  swap.dst_list = b_list.data();
  swap.dst_agent_list = agents.data();
  swap.size_list = sizes.data();

  const hsa_amd_memory_copy_op_t ops[2] = {lin, swap};
  const hsa_status_t st = Submit(res, ops, 2);
  // The wait gates the whole call, so the plain swap is admission-checked and refused up front.
  ASSERT_EQ(HSA_STATUS_ERROR_OUT_OF_RESOURCES, st) << StatusStr(st);
  EXPECT_EQ(2, hsa_signal_load_scacquire(done));
}

// -----------------------------------------------------------------------------
// RECT
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::RectTest() {
  Banner("rectangular copies");
  const Ctx c = MakeCtx(this);
  if (!c.rect) {
    rocrtst::SkipCurrentTest("rect copy is not supported on this agent");
    return;
  }

  enum Dir { kH2D, kD2H, kD2D };
  const struct {
    Dir dir;
    const char* name;
  } dirs[] = {{kH2D, "H2D"}, {kD2H, "D2H"}, {kD2D, "D2D"}};

  for (const bool two_boxes : {false, true}) {
    for (const auto& d : dirs) {
      Resources res;
      const std::string tag =
          std::string(d.name) + (two_boxes ? " two boxes" : " one box");

      uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, RectJob::kSrcBytes));
      if (!h_src) return;
      uint8_t* h_dst = static_cast<uint8_t*>(AllocHost(res, c, RectJob::kDstBytes));
      if (!h_dst) return;
      void* dev_src = AllocDev(res, c, RectJob::kSrcBytes);
      if (!dev_src) return;
      void* dev_dst = AllocDev(res, c, RectJob::kDstBytes);
      if (!dev_dst) return;
      ASSERT_TRUE(h_src && h_dst && dev_src && dev_dst);
      FillPattern(h_src, RectJob::kSrcBytes, 5);
      std::vector<uint8_t> poison(RectJob::kDstBytes, kPoison);

      void* src_base = (d.dir == kH2D) ? static_cast<void*>(h_src) : dev_src;
      void* dst_base = (d.dir == kD2H) ? static_cast<void*>(h_dst) : dev_dst;
      const hsa_agent_t src_agent = (d.dir == kH2D) ? c.cpu : c.gpu;
      const hsa_agent_t dst_agent = (d.dir == kD2H) ? c.cpu : c.gpu;

      if (d.dir != kH2D) {
        ASSERT_TRUE(Stage(res, dev_src, c.gpu, h_src, c.cpu, RectJob::kSrcBytes));
      }
      memcpy(h_dst, poison.data(), RectJob::kDstBytes);
      if (d.dir != kD2H) {
        ASSERT_TRUE(Stage(res, dev_dst, c.gpu, h_dst, c.cpu, RectJob::kDstBytes));
      }

      RectJob job;
      job.Build(src_base, dst_base, dst_agent, h_src, poison.data(), two_boxes);

      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      hsa_amd_memory_copy_op_t op = job.Op(done, src_agent);
      const hsa_status_t st = Submit(res, &op, 1);
      if (st != HSA_STATUS_SUCCESS) {
        ADD_FAILURE() << tag << ": batch copy returned " << StatusStr(st)
                      << " on a target that supports rect copies";
        return;
      }
      ASSERT_TRUE(WaitDone(res, done, tag.c_str()));

      if (d.dir != kD2H) {
        memset(h_dst, 0, RectJob::kDstBytes);
        ASSERT_TRUE(Stage(res, h_dst, c.cpu, dev_dst, c.gpu, RectJob::kDstBytes));
      }
      ASSERT_TRUE(SameBytes(h_dst, job.expected.data(), RectJob::kDstBytes, tag));
    }
  }
}

// -----------------------------------------------------------------------------
// INDIRECT
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::IndirectTest() {
  Banner("indirect copies");
  const Ctx c = MakeCtx(this);
  if (!c.sdma_ops) {
    rocrtst::SkipCurrentTest(
        "indirect copy needs SDMA (HSA_ENABLE_SDMA=0 or a full-profile agent)");
    return;
  }

  const hsa_amd_memory_copy_op_type_t types[] = {HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC,
                                                 HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST,
                                                 HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST};
  const char* names[] = {"INDIRECT_SRC", "INDIRECT_DST", "INDIRECT_SRCDST"};
  constexpr size_t kSize = 4096;
  // Slots are spaced wider than the copy size, so an over-copy past an entry
  // lands in poisoned slack that is checked below instead of the next entry.
  constexpr size_t kStride = 2 * kSize;
  constexpr uint32_t kEntries = 3;

  for (int multi = 0; multi < 2; ++multi) {
    for (size_t t = 0; t < ARRAY_SIZE(types); ++t) {
      Resources res;
      const bool ind_src = types[t] != HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST;
      const bool ind_dst = types[t] != HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC;
      const uint32_t n = multi ? kEntries : 1;
      const std::string tag = std::string(names[t]) + (multi ? " multi" : " single");

      uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, n * kStride));
      if (!h_src) return;
      uint8_t* h_dst = static_cast<uint8_t*>(AllocHost(res, c, n * kStride));
      if (!h_dst) return;
      uint8_t* dev_src = static_cast<uint8_t*>(AllocDev(res, c, n * kStride));
      if (!dev_src) return;
      uint8_t* dev_dst = static_cast<uint8_t*>(AllocDev(res, c, n * kStride));
      if (!dev_dst) return;
      // The slots hold the addresses the SDMA engine reads at execution time.
      void** src_slots = static_cast<void**>(AllocHost(res, c, n * sizeof(void*)));
      if (!src_slots) return;
      void** dst_slots = static_cast<void**>(AllocHost(res, c, n * sizeof(void*)));
      if (!dst_slots) return;
      ASSERT_TRUE(h_src && h_dst && dev_src && dev_dst && src_slots && dst_slots);
      FillPattern(h_src, n * kStride, 9);
      memset(h_dst, kPoison, n * kStride);
      ASSERT_TRUE(Stage(res, dev_src, c.gpu, h_src, c.cpu, n * kStride));
      ASSERT_TRUE(Stage(res, dev_dst, c.gpu, h_dst, c.cpu, n * kStride));
      for (uint32_t e = 0; e < n; ++e) {
        src_slots[e] = dev_src + e * kStride;
        dst_slots[e] = dev_dst + e * kStride;
      }

      hsa_signal_t done;
      ASSERT_TRUE(NewSignal(res, 1, &done));
      hsa_amd_memory_copy_op_t op = NewOp(types[t], done);
      op.src_agent = c.gpu;
      op.wait.scope = HSA_FENCE_SCOPE_SYSTEM;  // scope of the address reads
      MultiEntry m;
      if (multi) {
        for (uint32_t e = 0; e < n; ++e) {
          m.Add(ind_src ? static_cast<void*>(&src_slots[e])
                        : static_cast<void*>(dev_src + e * kStride),
                ind_dst ? static_cast<void*>(&dst_slots[e])
                        : static_cast<void*>(dev_dst + e * kStride),
                c.gpu, kSize);
        }
        op.src_list = m.src.data();
        op.dst_list = m.dst.data();
        op.dst_agent_list = m.dst_agents.data();
        op.size_list = m.sizes.data();
        op.num_entries = static_cast<uint16_t>(n);
      } else {
        op.src = ind_src ? static_cast<void*>(&src_slots[0]) : static_cast<void*>(dev_src);
        op.dst = ind_dst ? static_cast<void*>(&dst_slots[0]) : static_cast<void*>(dev_dst);
        op.dst_agent = c.gpu;
        op.size = kSize;
      }

      const hsa_status_t st = Submit(res, &op, 1);
      if (st != HSA_STATUS_SUCCESS) {
        EXPECT_FALSE(c.indirect) << tag << ": batch copy returned " << StatusStr(st)
                                 << " on a target that supports indirect copies";
        rocrtst::SkipCurrentTest("indirect copy is not supported on this target");
        return;
      }
      ASSERT_TRUE(WaitDone(res, done, tag.c_str()));

      memset(h_dst, 0, n * kStride);
      ASSERT_TRUE(Stage(res, h_dst, c.cpu, dev_dst, c.gpu, n * kStride));
      for (uint32_t e = 0; e < n; ++e) {
        const std::string what = tag + " entry " + std::to_string(e);
        ASSERT_TRUE(SameBytes(h_dst + e * kStride, h_src + e * kStride, kSize, what));
        ASSERT_TRUE(IsPoison(h_dst + e * kStride + kSize, kStride - kSize))
            << what << " was written past the copy size";
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Dependent signals
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::DependencyTest() {
  Banner("dependent signals");
  const Ctx c = MakeCtx(this);

  constexpr size_t kSize = 1 << 20;
  constexpr uint32_t kOps = 2;
  using std::chrono::milliseconds;
  constexpr int kGateHoldMs = 150;
  constexpr int kFirstCheckMs = 75;

  // Two dependencies are also released in reverse order, so a runtime that waits
  // only on the entry that opens last cannot pass by finishing early.
  struct DepCase {
    uint32_t num_deps;
    bool reverse;
  };
  for (const DepCase dc : {DepCase{1, false}, DepCase{2, false}, DepCase{2, true}}) {
    const uint32_t num_deps = dc.num_deps;
    Resources res;
    const std::string tag = std::to_string(num_deps) + " dependent signal(s)" +
                            (dc.reverse ? ", released in reverse order" : "");

    hsa_signal_t gate[2];
    ASSERT_TRUE(NewSignal(res, 1, &gate[0]));
    ASSERT_TRUE(NewSignal(res, 1, &gate[1]));

    std::vector<uint8_t*> h_src(kOps), h_dst(kOps);
    std::vector<void*> dev(kOps);
    for (uint32_t i = 0; i < kOps; ++i) {
      h_src[i] = static_cast<uint8_t*>(AllocHost(res, c, kSize));
      if (!h_src[i]) return;
      // One extra page behind the destination catches a copy that writes past its size.
      h_dst[i] = static_cast<uint8_t*>(AllocHost(res, c, kSize + kPage));
      if (!h_dst[i]) return;
      dev[i] = AllocDev(res, c, kSize);
      if (!dev[i]) return;
      ASSERT_TRUE(h_src[i] && h_dst[i] && dev[i]);
      FillPattern(h_src[i], kSize, i + 20);
      ASSERT_TRUE(Stage(res, dev[i], c.gpu, h_src[i], c.cpu, kSize));
      memset(h_dst[i], kPoison, kSize + kPage);
    }

    hsa_signal_t done;
    ASSERT_TRUE(NewSignal(res, kOps, &done));
    std::vector<hsa_amd_memory_copy_op_t> ops;
    for (uint32_t i = 0; i < kOps; ++i) {
      ops.push_back(LinearOp(done, h_dst[i], c.cpu, dev[i], c.gpu, kSize));
    }

    // The gates open one after the other. released[k] is set before gate k is
    // opened, so a check that reads "not released" afterwards knows the gate was
    // still closed while it looked.
    std::atomic<bool> released[2];
    released[0] = false;
    released[1] = false;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> order;
    for (uint32_t k = 0; k < num_deps; ++k) {
      order.push_back(dc.reverse ? num_deps - 1 - k : k);
    }
    // The gate released last. Its checks apply while it is still closed.
    const uint32_t last = order[num_deps - 1];
    std::thread opener([&]() {
      for (uint32_t j = 0; j < num_deps; ++j) {
        const uint32_t k = order[j];
        std::this_thread::sleep_until(t0 + milliseconds(kGateHoldMs * (j + 1)));
        released[k] = true;
        hsa_signal_store_screlease(gate[k], 0);
      }
    });
    MAKE_SCOPE_GUARD([&]() {
      if (opener.joinable()) opener.join();
    });

    const hsa_status_t st = Submit(res, ops.data(), kOps, num_deps, gate);
    ASSERT_EQ(HSA_STATUS_SUCCESS, st) << tag << ": " << StatusStr(st);

    // Without SDMA the runtime waits for the dependencies inside the call, so
    // the checks below only apply when the gates were still closed.
    for (uint32_t k = 0; k < num_deps; ++k) {
      std::this_thread::sleep_until(t0 + milliseconds(kFirstCheckMs + kGateHoldMs * k));
      const hsa_signal_value_t v = hsa_signal_load_scacquire(done);
      bool untouched = true;
      for (uint32_t i = 0; i < kOps; ++i) untouched = untouched && IsPoison(h_dst[i], kSize);
      if (!released[last].load()) {
        EXPECT_EQ(static_cast<hsa_signal_value_t>(kOps), v)
            << tag << ": batch completed while a dependency was still set";
        EXPECT_TRUE(untouched) << tag << ": a copy wrote its destination before the dependency "
                               << "was released";
      }
    }

    ASSERT_TRUE(WaitDone(res, done, tag.c_str()));
    for (uint32_t i = 0; i < kOps; ++i) {
      const std::string what = tag + " op " + std::to_string(i);
      ASSERT_TRUE(SameBytes(h_dst[i], h_src[i], kSize, what));
      ASSERT_TRUE(IsPoison(h_dst[i] + kSize, kPage)) << what << " wrote past its size";
    }
  }
}

// -----------------------------------------------------------------------------
// Mixed operation types in one call
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::MixedOpsTest() {
  Banner("mixed operation types in one batch");
  const Ctx c = MakeCtx(this);
  if (!c.fanout) {
    rocrtst::SkipCurrentTest("the multi-entry LINEAR op fans out over SDMA, which needs 64-bit "
                             "atomics on the GPU-to-CPU link");
    return;
  }

  Resources res;

  // 0: single linear H2D.
  constexpr size_t kLinSize = 5000;
  uint8_t* h_lin_src = static_cast<uint8_t*>(AllocHost(res, c, kLinSize));
  if (!h_lin_src) return;
  uint8_t* h_lin_dst = static_cast<uint8_t*>(AllocHost(res, c, kLinSize));
  if (!h_lin_dst) return;
  void* dev_lin = AllocDev(res, c, kLinSize);
  if (!dev_lin) return;
  ASSERT_TRUE(h_lin_src && h_lin_dst && dev_lin);
  FillPattern(h_lin_src, kLinSize, 31);

  // 1: multi-entry linear D2D.
  constexpr size_t kStride = 18 * kPage;
  const size_t multi_sizes[] = {4096, 100, 70000};
  constexpr uint32_t kMulti = 3;
  uint8_t* h_multi_src = static_cast<uint8_t*>(AllocHost(res, c, kMulti * kStride));
  if (!h_multi_src) return;
  uint8_t* h_multi_dst = static_cast<uint8_t*>(AllocHost(res, c, kMulti * kStride));
  if (!h_multi_dst) return;
  uint8_t* dev_multi_a = static_cast<uint8_t*>(AllocDev(res, c, kMulti * kStride));
  if (!dev_multi_a) return;
  uint8_t* dev_multi_b = static_cast<uint8_t*>(AllocDev(res, c, kMulti * kStride));
  if (!dev_multi_b) return;
  ASSERT_TRUE(h_multi_src && h_multi_dst && dev_multi_a && dev_multi_b);
  FillPattern(h_multi_src, kMulti * kStride, 32);
  ASSERT_TRUE(Stage(res, dev_multi_a, c.gpu, h_multi_src, c.cpu, kMulti * kStride));
  memset(h_multi_dst, kPoison, kMulti * kStride);
  ASSERT_TRUE(Stage(res, dev_multi_b, c.gpu, h_multi_dst, c.cpu, kMulti * kStride));

  // 2: broadcast.
  constexpr size_t kBcastSize = 20000;
  constexpr size_t kBcastStride = 5 * kPage;
  constexpr uint32_t kBcast = 3;
  uint8_t* h_bcast_src = static_cast<uint8_t*>(AllocHost(res, c, kBcastSize));
  if (!h_bcast_src) return;
  uint8_t* h_bcast_dst = static_cast<uint8_t*>(AllocHost(res, c, kBcast * kBcastStride));
  if (!h_bcast_dst) return;
  void* dev_bcast_src = AllocDev(res, c, kBcastSize);
  if (!dev_bcast_src) return;
  uint8_t* dev_bcast_dst = static_cast<uint8_t*>(AllocDev(res, c, kBcast * kBcastStride));
  if (!dev_bcast_dst) return;
  ASSERT_TRUE(h_bcast_src && h_bcast_dst && dev_bcast_src && dev_bcast_dst);
  FillPattern(h_bcast_src, kBcastSize, 33);
  ASSERT_TRUE(Stage(res, dev_bcast_src, c.gpu, h_bcast_src, c.cpu, kBcastSize));

  // 3: rect H2D.
  uint8_t* h_rect_src = static_cast<uint8_t*>(AllocHost(res, c, RectJob::kSrcBytes));
  if (!h_rect_src) return;
  uint8_t* h_rect_dst = static_cast<uint8_t*>(AllocHost(res, c, RectJob::kDstBytes));
  if (!h_rect_dst) return;
  void* dev_rect_dst = AllocDev(res, c, RectJob::kDstBytes);
  if (!dev_rect_dst) return;
  ASSERT_TRUE(h_rect_src && h_rect_dst && dev_rect_dst);
  FillPattern(h_rect_src, RectJob::kSrcBytes, 34);
  std::vector<uint8_t> rect_poison(RectJob::kDstBytes, kPoison);
  memcpy(h_rect_dst, rect_poison.data(), RectJob::kDstBytes);
  ASSERT_TRUE(Stage(res, dev_rect_dst, c.gpu, h_rect_dst, c.cpu, RectJob::kDstBytes));

  const bool with_bcast = c.broadcast;
  const bool with_rect = c.rect;
  const uint32_t num_ops = 2 + (with_bcast ? 1 : 0) + (with_rect ? 1 : 0);

  hsa_signal_t done;
  ASSERT_TRUE(NewSignal(res, num_ops, &done));

  std::vector<hsa_amd_memory_copy_op_t> ops;
  ops.push_back(LinearOp(done, dev_lin, c.gpu, h_lin_src, c.cpu, kLinSize));

  MultiEntry multi;
  for (uint32_t e = 0; e < kMulti; ++e) {
    multi.Add(dev_multi_a + e * kStride, dev_multi_b + e * kStride, c.gpu, multi_sizes[e]);
  }
  ops.push_back(MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.gpu, multi));

  std::vector<void*> bcast_dsts;
  std::vector<hsa_agent_t> bcast_agents(kBcast, c.gpu);
  for (uint32_t d = 0; d < kBcast; ++d) bcast_dsts.push_back(dev_bcast_dst + d * kBcastStride);
  if (with_bcast) {
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done);
    op.src = dev_bcast_src;
    op.src_agent = c.gpu;
    op.dst_list = bcast_dsts.data();
    op.dst_agent_list = bcast_agents.data();
    op.size = kBcastSize;
    op.num_entries = kBcast;
    ops.push_back(op);
  }

  RectJob rect;
  if (with_rect) {
    rect.Build(h_rect_src, dev_rect_dst, c.gpu, h_rect_src, rect_poison.data(), true);
    ops.push_back(rect.Op(done, c.cpu));
  }

  ASSERT_TRUE(RunBatch(res, ops, done, "mixed batch"));

  ASSERT_TRUE(Stage(res, h_lin_dst, c.cpu, dev_lin, c.gpu, kLinSize));
  ASSERT_TRUE(SameBytes(h_lin_dst, h_lin_src, kLinSize, "mixed: linear"));

  memset(h_multi_dst, 0, kMulti * kStride);
  ASSERT_TRUE(Stage(res, h_multi_dst, c.cpu, dev_multi_b, c.gpu, kMulti * kStride));
  for (uint32_t e = 0; e < kMulti; ++e) {
    const std::string what = "mixed: multi-entry linear entry " + std::to_string(e);
    ASSERT_TRUE(SameBytes(h_multi_dst + e * kStride, h_multi_src + e * kStride, multi_sizes[e], what));
    ASSERT_TRUE(IsPoison(h_multi_dst + e * kStride + multi_sizes[e], kStride - multi_sizes[e]))
        << what << " wrote past its size";
  }

  if (with_bcast) {
    memset(h_bcast_dst, 0, kBcast * kBcastStride);
    ASSERT_TRUE(Stage(res, h_bcast_dst, c.cpu, dev_bcast_dst, c.gpu, kBcast * kBcastStride));
    for (uint32_t d = 0; d < kBcast; ++d) {
      ASSERT_TRUE(SameBytes(h_bcast_dst + d * kBcastStride, h_bcast_src, kBcastSize,
                            "mixed: broadcast destination " + std::to_string(d)));
    }
  } else {
    Notice("broadcast not part of this batch (the agent reports no broadcast destinations)");
  }

  if (with_rect) {
    memset(h_rect_dst, 0, RectJob::kDstBytes);
    ASSERT_TRUE(Stage(res, h_rect_dst, c.cpu, dev_rect_dst, c.gpu, RectJob::kDstBytes));
    ASSERT_TRUE(SameBytes(h_rect_dst, rect.expected.data(), RectJob::kDstBytes, "mixed: rect"));
  } else {
    Notice("rect not part of this batch (not supported on this agent)");
  }
}

// -----------------------------------------------------------------------------
// Invalid arguments
// -----------------------------------------------------------------------------

void MemoryAsyncBatchCopy::NegativeTest() {
  Banner("invalid arguments");
  const Ctx c = MakeCtx(this);

  Resources res;
  constexpr size_t kSize = kPage;
  uint8_t* host = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!host) return;
  uint8_t* host2 = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!host2) return;
  void* dev = AllocDev(res, c, kSize);
  if (!dev) return;
  void* dev2 = AllocDev(res, c, kSize);
  if (!dev2) return;
  ASSERT_TRUE(host && host2 && dev && dev2);
  FillPattern(host, kSize, 41);
  memset(host2, kPoison, kSize);
  ASSERT_TRUE(Stage(res, dev2, c.gpu, host2, c.cpu, kSize));

  hsa_signal_t done, other_done;
  ASSERT_TRUE(NewSignal(res, 1, &done));
  ASSERT_TRUE(NewSignal(res, 1, &other_done));
  const hsa_signal_t bad_signal = {0};
  const hsa_agent_t bad_agent = {0};

  auto valid = [&]() { return LinearOp(done, dev, c.gpu, host, c.cpu, kSize); };
  auto expect = [&](const hsa_amd_memory_copy_op_t& op, hsa_status_t want, const char* what) {
    EXPECT_EQ(want, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr)) << what;
  };

  // The batch itself.
  hsa_amd_memory_copy_op_t op = valid();
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, hsa_amd_memory_async_batch_copy(nullptr, 1, 0, nullptr))
      << "null copy_ops";
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, hsa_amd_memory_async_batch_copy(&op, 0, 0, nullptr))
      << "zero ops";
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, hsa_amd_memory_async_batch_copy(&op, 1, 1, nullptr))
      << "dependency count without signals";
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, hsa_amd_memory_async_batch_copy(&op, 1, 0, &other_done))
      << "dependency signals without a count";
  const hsa_signal_t invalid_dep[1] = {bad_signal};
  // A null signal handle is rejected by the handle conversion itself.
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, hsa_amd_memory_async_batch_copy(&op, 1, 1, invalid_dep))
      << "invalid dependency signal";

  // Common fields.
  op = valid();
  op.version = 0;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "version 0");
  op = valid();
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION + 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unknown version");
  op = valid();
  op.type = HSA_AMD_MEMORY_COPY_OP_RECT + 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unknown type");
  op = valid();
  op.completion_signal = bad_signal;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "invalid completion signal");
  op = valid();
  op.src = nullptr;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "null source");
  op = valid();
  op.dst = nullptr;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "null destination");
  op = valid();
  op.src_agent = bad_agent;
  expect(op, HSA_STATUS_ERROR_INVALID_AGENT, "invalid source agent");
  op = valid();
  op.dst_agent = bad_agent;
  expect(op, HSA_STATUS_ERROR_INVALID_AGENT, "invalid destination agent");
  op = valid();
  op.reserved1[0] = 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "reserved1 set");
  op = valid();
  op.unused_size = 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unused_size set on a linear copy");
  expect(LinearOp(done, host2, c.cpu, host, c.cpu, kSize), HSA_STATUS_ERROR_INVALID_AGENT,
         "host to host");

  // Wait-before-copy descriptor.
  op = valid();
  op.wait.function = HSA_AMD_MEMORY_COPY_WAIT_GT + 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unknown wait function");
  op = valid();
  op.wait.function = HSA_AMD_MEMORY_COPY_WAIT_EQ;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "wait without an address");
  op = valid();
  op.wait.addr = host;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "wait address with no wait function");
  op = valid();
  op.wait.reserved = 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "wait.reserved set");
  op = valid();
  op.wait.function = HSA_AMD_MEMORY_COPY_WAIT_EQ;
  op.wait.addr = host;
  op.wait.scope = HSA_FENCE_SCOPE_SYSTEM + 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unknown wait scope");
  op = valid();
  op.wait.scope = HSA_FENCE_SCOPE_SYSTEM;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "wait scope set with no wait function");

  // Signal-after-copy descriptor.
  op = valid();
  op.signal.operation = HSA_AMD_MEMORY_COPY_SIGNAL_SUB + 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unknown signal operation");
  op = valid();
  op.signal.operation = HSA_AMD_MEMORY_COPY_SIGNAL_WRITE;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "signal operation without an address");
  op = valid();
  op.signal.addr = host;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "signal address with no operation");
  op = valid();
  op.signal.data = 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "signal data with no operation");
  op = valid();
  op.signal.reserved = 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "signal.reserved set");
  op = valid();
  op.signal.operation = HSA_AMD_MEMORY_COPY_SIGNAL_WRITE;
  op.signal.addr = host;
  op.signal.scope = HSA_FENCE_SCOPE_SYSTEM + 1;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "unknown signal scope");

  // Multi-entry linear.
  {
    MultiEntry m;
    m.Add(host, dev, c.gpu, kSize);
    op = MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, m);
    op.dst_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear without dst_list");
    op = MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, m);
    op.dst_agent_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear without dst_agent_list");
    op = MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, m);
    op.size_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear without size_list");
    op = MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, m);
    op.reserved0 = 1;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear with reserved0 set");

    MultiEntry zero;
    zero.Add(host, dev, c.gpu, 0);
    expect(MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, zero),
           HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear entry of size 0");

    MultiEntry null_src;
    null_src.Add(nullptr, dev, c.gpu, kSize);
    // src_list is a non-null array, but its first element is null.
    expect(MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, null_src),
           HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear null source entry");

    MultiEntry null_dst;
    null_dst.Add(host, nullptr, c.gpu, kSize);
    expect(MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, null_dst),
           HSA_STATUS_ERROR_INVALID_ARGUMENT, "multi linear null destination entry");

    MultiEntry bad_dst_agent;
    bad_dst_agent.Add(host, dev, bad_agent, kSize);
    expect(MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, bad_dst_agent),
           HSA_STATUS_ERROR_INVALID_AGENT, "multi linear invalid destination agent");

    MultiEntry host_to_host;
    host_to_host.Add(host, host2, c.cpu, kSize);
    expect(MultiOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done, c.cpu, host_to_host),
           HSA_STATUS_ERROR_INVALID_AGENT, "multi linear host to host");
  }

  // Broadcast.
  {
    std::vector<void*> dsts = {dev2};
    std::vector<hsa_agent_t> agents = {c.gpu};
    auto bcast = [&]() {
      hsa_amd_memory_copy_op_t b = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done);
      b.src = dev;
      b.src_agent = c.gpu;
      b.dst_list = dsts.data();
      b.dst_agent_list = agents.data();
      b.size = kSize;
      b.num_entries = 1;
      return b;
    };
    op = bcast();
    op.num_entries = 0;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "broadcast with no entries");
    op = bcast();
    op.dst_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "broadcast without dst_list");
    op = bcast();
    op.dst_agent_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "broadcast without dst_agent_list");
    op = bcast();
    op.unused_size = 1;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "broadcast with unused_size set");
    op = bcast();
    op.src_agent = c.cpu;
    expect(op, HSA_STATUS_ERROR_INVALID_AGENT, "broadcast from a host agent");
    std::vector<void*> null_dsts = {nullptr};
    op = bcast();
    op.dst_list = null_dsts.data();
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "broadcast to a null destination");
  }

  // Swap.
  op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
  op.src = dev;
  op.src_agent = c.gpu;
  op.dst = dev2;
  op.dst_agent = c.gpu;
  op.src_size = 0;
  op.dst_size = kSize;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "swap with source size 0");
  op.src_size = kSize;
  op.dst_size = 0;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "swap with destination size 0");

  // Indirect.
  op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC, done);
  op.src = dev;
  op.src_agent = c.gpu;
  op.dst = dev2;
  op.dst_agent = c.gpu;
  op.size = 0;
  expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "indirect with size 0");

  // Rect.
  {
    RectJob job;
    std::vector<uint8_t> src_img(RectJob::kSrcBytes, 1), dst_img(RectJob::kDstBytes, 2);
    job.Build(host, dev, c.gpu, src_img.data(), dst_img.data(), false);
    op = job.Op(done, c.cpu);
    op.num_entries = 0;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "rect with no boxes");
    for (int axis = 0; axis < 3; ++axis) {
      RectJob zero;
      zero.Build(host, dev, c.gpu, src_img.data(), dst_img.data(), false);
      hsa_dim3_t& r = zero.range[0];
      (axis == 0 ? r.x : axis == 1 ? r.y : r.z) = 0;
      expect(zero.Op(done, c.cpu), HSA_STATUS_ERROR_INVALID_ARGUMENT, "rect with an empty axis");
    }
    op = job.Op(done, c.cpu);
    op.range_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "rect without range_list");
    op = job.Op(done, c.cpu);
    op.dst_agent_list = nullptr;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "rect without dst_agent_list");
    op = job.Op(done, c.cpu);
    op.reserved0 = 1;
    expect(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "rect with reserved0 set");

    RectJob host_to_host;
    host_to_host.Build(host, host2, c.cpu, src_img.data(), dst_img.data(), false);
    expect(host_to_host.Op(done, c.cpu), HSA_STATUS_ERROR_INVALID_AGENT, "rect host to host");
  }

  // A batch is validated as a whole: a valid first op is not started when a
  // later one is rejected.
  {
    std::vector<hsa_amd_memory_copy_op_t> ops;
    ops.push_back(LinearOp(done, dev2, c.gpu, host, c.cpu, kSize));
    hsa_amd_memory_copy_op_t bad = valid();
    bad.version = 0;
    ops.push_back(bad);
    EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT,
              hsa_amd_memory_async_batch_copy(ops.data(), 2, 0, nullptr))
        << "second op invalid";
  }

  // None of the rejected calls may have copied or signalled anything.
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(1, hsa_signal_load_scacquire(done)) << "a rejected batch decremented its signal";
  memset(host2, 0, kSize);
  ASSERT_TRUE(Stage(res, host2, c.cpu, dev2, c.gpu, kSize));
  EXPECT_TRUE(IsPoison(host2, kSize)) << "a rejected batch copied data";
}

void MemoryAsyncBatchCopy::WaitMaskUnencodableTest() {
  Banner("an unencodable wait mask refuses the whole call before any op runs");
  const Ctx c = MakeCtx(this);
  if (IsGfx125Plus(c.gpu)) {
    rocrtst::SkipCurrentTest("gfx1250+ polls the full 64-bit wait, nothing is unencodable");
    return;
  }
  if (!c.sdma_ops || !SdmaMemoryWaitSupported(c.gpu)) {
    rocrtst::SkipCurrentTest("needs an SDMA memory wait on this agent");
    return;
  }

  constexpr size_t kSize = kPage;
  Resources res;
  uint8_t* h_src = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!h_src) return;
  FillPattern(h_src, kSize, 11);
  void* dev_dst0 = AllocDev(res, c, kSize);
  void* dev_dst1 = AllocDev(res, c, kSize);
  if (!dev_dst0 || !dev_dst1) return;

  // Poison op 0's destination so a readback shows whether op 0 ran.
  uint8_t* h_poison = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  uint8_t* h_check = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!h_poison || !h_check) return;
  memset(h_poison, kPoison, kSize);
  ASSERT_TRUE(Stage(res, dev_dst0, c.gpu, h_poison, c.cpu, kSize));

  uint64_t* wait_word = static_cast<uint64_t*>(AllocHost(res, c, sizeof(uint64_t)));
  if (!wait_word) return;
  *wait_word = 0;

  hsa_signal_t done;
  ASSERT_TRUE(NewSignal(res, 2, &done));

  // Op 0: plain H2D linear copy, no wait of its own. On the bug this runs to
  // completion before op 1 is ever looked at.
  hsa_amd_memory_copy_op_t op0 = LinearOp(done, dev_dst0, c.gpu, h_src, c.cpu, kSize);

  // Op 1: H2D linear copy gated by a wait whose (value, mask) pair spans both 32-bit
  // halves, so BuildMemoryWaitCommand (amd_blit_sdma.cpp) cannot encode it as one
  // POLL_REGMEM.
  hsa_amd_memory_copy_op_t op1 = LinearOp(done, dev_dst1, c.gpu, h_src, c.cpu, kSize);
  op1.wait.function = HSA_AMD_MEMORY_COPY_WAIT_EQ;
  op1.wait.scope = HSA_FENCE_SCOPE_SYSTEM;
  op1.wait.addr = wait_word;
  op1.wait.value = 1;                     // nonzero low dword
  op1.wait.mask = 0xffffffff00000000ull;  // nonzero high dword, zero low dword

  const hsa_amd_memory_copy_op_t ops[2] = {op0, op1};
  const hsa_status_t st = Submit(res, ops, 2);
  ASSERT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT, st) << StatusStr(st);

  // Give a buggy runtime time to finish op 0 if it was actually submitted.
  std::this_thread::sleep_for(std::chrono::milliseconds(200));

  ASSERT_TRUE(Stage(res, h_check, c.cpu, dev_dst0, c.gpu, kSize));
  EXPECT_TRUE(SameBytes(h_check, h_poison, kSize,
                        "op 0 destination after a refused wait-mask call"));
  EXPECT_EQ(2, hsa_signal_load_scacquire(done))
      << "completion signal moved even though the call was refused before submission";
}

void MemoryAsyncBatchCopy::GatedBatchEngineCountTest() {
  Banner("gated batch creates only the SDMA engines its routes use");
  const Ctx c = MakeCtx(this);
  if (!c.sdma_ops) {
    rocrtst::SkipCurrentTest("SDMA is not in use on this agent");
    return;
  }
  // PROPERTY_SWAP reports only the native SDMA swap, so it is never set where a shader serves
  // the swap; key on the ISA instead, as the other shader-swap tests in this file do.
  if (!SwapIsShaderBlit(c)) {
    rocrtst::SkipCurrentTest("swap is not served by the shader blit on this ISA");
    return;
  }
  uint32_t gpu_id = 0;
  ASSERT_EQ(hsa_agent_get_info(c.gpu, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DRIVER_UID),
                               &gpu_id),
            HSA_STATUS_SUCCESS);
  if (CountSdmaQueues(gpu_id) < 0) {
    rocrtst::SkipCurrentTest("KFD exposes no per-process queue sysfs");
    return;
  }

  constexpr size_t kSize = 64 * 1024;
  Resources res;
  uint8_t* h_a = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!h_a) return;
  uint8_t* h_b = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!h_b) return;
  uint8_t* h_lin = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!h_lin) return;
  uint8_t* h_out = static_cast<uint8_t*>(AllocHost(res, c, kSize));
  if (!h_out) return;
  void* dev_a = AllocDev(res, c, kSize);
  if (!dev_a) return;
  void* dev_b = AllocDev(res, c, kSize);
  if (!dev_b) return;
  void* dev_lin = AllocDev(res, c, kSize);
  if (!dev_lin) return;
  FillPattern(h_a, kSize, 41);
  FillPattern(h_b, kSize, 42);
  FillPattern(h_lin, kSize, 43);
  // Host-to-device staging only: a device-to-host copy here would build the engine under test.
  ASSERT_TRUE(Stage(res, dev_a, c.gpu, h_a, c.cpu, kSize));
  ASSERT_TRUE(Stage(res, dev_b, c.gpu, h_b, c.cpu, kSize));

  const int before = CountSdmaQueues(gpu_id);
  ASSERT_GE(before, 1);

  hsa_signal_t gate;
  ASSERT_TRUE(NewSignal(res, 0, &gate));
  hsa_signal_t done;
  ASSERT_TRUE(NewSignal(res, 2, &done));
  hsa_amd_memory_copy_op_t ops[2];
  ops[0] = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP, done);
  ops[0].src = dev_a;
  ops[0].src_agent = c.gpu;
  ops[0].dst = dev_b;
  ops[0].dst_agent = c.gpu;
  ops[0].src_size = kSize;
  ops[0].dst_size = kSize;
  ops[1] = LinearOp(done, dev_lin, c.gpu, h_lin, c.cpu, kSize);
  const hsa_status_t st = Submit(res, ops, 2, 1, &gate);
  ASSERT_EQ(st, HSA_STATUS_SUCCESS) << "gated swap + linear batch returned " << StatusStr(st);
  ASSERT_TRUE(WaitDone(res, done, "gated swap + linear batch"));

  const int after = CountSdmaQueues(gpu_id);
  EXPECT_EQ(after, before) << "the gated batch created " << (after - before)
                           << " SDMA queue(s) that none of its operations submits to";

  ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_a, c.gpu, kSize));
  EXPECT_TRUE(SameBytes(h_out, h_b, kSize, "swap first buffer"));
  ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_b, c.gpu, kSize));
  EXPECT_TRUE(SameBytes(h_out, h_a, kSize, "swap second buffer"));
  ASSERT_TRUE(Stage(res, h_out, c.cpu, dev_lin, c.gpu, kSize));
  EXPECT_TRUE(SameBytes(h_out, h_lin, kSize, "linear host-to-device"));
}
