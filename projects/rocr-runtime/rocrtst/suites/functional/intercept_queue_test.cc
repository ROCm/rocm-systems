/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/intercept_queue_test.h"

#include <dlfcn.h>
#include <limits.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "common/base_rocr_utils.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

constexpr const char kToolLibraryName[] = "libintercept_queue_test_tool.so";
constexpr uint32_t kElements = 256;
constexpr double kHangSeconds = 60.0;

// Kernel arguments of the "square" kernel in test_case_template_kernels.cl.
struct __attribute__((aligned(16))) SquareArgs {
  uint32_t* dst;
  uint32_t* src;
  uint32_t size;
  uint32_t pad;
  uint64_t global_offset_x;
  uint64_t global_offset_y;
  uint64_t global_offset_z;
  uint64_t printf_buffer;
  uint64_t default_queue;
  uint64_t completion_action;
};

bool FileExists(const std::string& path) {
  struct stat st;
  return stat(path.c_str(), &st) == 0;
}

hsa_signal_t NullSignal() {
  hsa_signal_t s;
  s.handle = 0;
  return s;
}

}  // namespace

#define REQUIRE_TOOL()                                                                   \
  do {                                                                                   \
    if (!tool_ready_) {                                                                  \
      printf("  SKIPPED: %s is not loaded by the runtime (HSA_TOOLS_LIB unusable)\n",   \
             kToolLibraryName);                                                          \
      return;                                                                            \
    }                                                                                    \
  } while (0)

InterceptQueueTest::InterceptQueueTest() : TestBase() {
  set_title("RocR Intercept Queue Test");
  set_description(
      "Drives ROCr's InterceptQueue the way a queue profiler does (rocprofiler-sdk): GPU queues "
      "are created with hsa_amd_queue_intercept_create(), every kernel dispatch is rewritten by "
      "a packet interceptor and tracked with asynchronous signal handlers. Verifies that "
      "applications see the same behavior as on a plain queue and that the interceptor sees "
      "every packet exactly once and in order.");
}

InterceptQueueTest::~InterceptQueueTest() {}

std::string InterceptQueueTest::FindToolLibrary() {
  const char* override_path = getenv("ROCRTST_INTERCEPT_TOOL_LIB");
  if (override_path != nullptr && override_path[0] != '\0') return override_path;

  char exe[PATH_MAX] = {};
  ssize_t len = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
  if (len <= 0) return std::string();
  std::string dir(exe, len);
  dir = dir.substr(0, dir.find_last_of('/'));

  const std::string candidates[] = {dir + "/" + kToolLibraryName,
                                    dir + "/../lib/" + kToolLibraryName};
  for (const std::string& candidate : candidates) {
    if (FileExists(candidate)) return candidate;
  }
  return std::string();
}

void InterceptQueueTest::LoadToolApi() {
  // The runtime already loaded the library (HSA_TOOLS_LIB), this only takes a reference.
  tool_.handle = dlopen(tool_path_.c_str(), RTLD_NOW | RTLD_NOLOAD);
  if (tool_.handle == nullptr) return;

#define LOAD_TOOL_SYMBOL(field, name)                                         \
  tool_.field = reinterpret_cast<decltype(tool_.field)>(dlsym(tool_.handle, name)); \
  if (tool_.field == nullptr) return

  LOAD_TOOL_SYMBOL(is_loaded, "intercept_test_tool_is_loaded");
  LOAD_TOOL_SYMBOL(reset_stats, "intercept_test_tool_reset_stats");
  LOAD_TOOL_SYMBOL(get_stats, "intercept_test_tool_get_stats");
  LOAD_TOOL_SYMBOL(set_inject, "intercept_test_tool_set_inject");
  LOAD_TOOL_SYMBOL(set_passthrough, "intercept_test_tool_set_passthrough");
  LOAD_TOOL_SYMBOL(wait_idle, "intercept_test_tool_wait_idle");
  LOAD_TOOL_SYMBOL(intercept_create, "intercept_test_tool_intercept_create");
  LOAD_TOOL_SYMBOL(intercept_register, "intercept_test_tool_intercept_register");
#undef LOAD_TOOL_SYMBOL

  tool_ready_ = tool_.is_loaded() != 0;
}

void InterceptQueueTest::UnloadToolApi() {
  if (tool_.handle != nullptr) dlclose(tool_.handle);
  tool_ = ToolApi();
  tool_ready_ = false;
}

void InterceptQueueTest::SetUp() {
  // HSA_TOOLS_LIB is read by hsa_init(), so it has to be in place before TestBase::SetUp().
  tool_path_ = FindToolLibrary();
  const char* current = getenv("HSA_TOOLS_LIB");
  tools_lib_was_set_ = (current != nullptr);
  if (tools_lib_was_set_) saved_tools_lib_ = current;
  if (!tool_path_.empty()) setenv("HSA_TOOLS_LIB", tool_path_.c_str(), 1);

  TestBase::SetUp();
  if (test_skipped_) return;

  ASSERT_FALSE(tool_path_.empty()) << kToolLibraryName << " was not found next to the test binary";
  LoadToolApi();

  ASSERT_SUCCESS(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &timestamp_freq_));
}

void InterceptQueueTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

void InterceptQueueTest::Close() {
  ReleaseDispatch();
  if (tool_.set_inject != nullptr) tool_.set_inject(0);
  if (tool_.set_passthrough != nullptr) tool_.set_passthrough(0);

  // hsa_shut_down() unloads the tool library.
  TestBase::Close();

  UnloadToolApi();
  if (tools_lib_was_set_)
    setenv("HSA_TOOLS_LIB", saved_tools_lib_.c_str(), 1);
  else
    unsetenv("HSA_TOOLS_LIB");
}

void InterceptQueueTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::DisplayResults();
}

void InterceptQueueTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void InterceptQueueTest::PrepareDispatch() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  set_kernel_file_name("test_case_template_kernels.hsaco");
  set_kernel_name("square");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, gpu_device1()));

  hsa_agent_t agents[2] = {*gpu_device1(), *cpu_device()};
  void* buffer = nullptr;

  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(cpu_pool(), kElements * sizeof(uint32_t), 0, &buffer));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, agents, nullptr, buffer));
  src_ = static_cast<uint32_t*>(buffer);
  for (uint32_t i = 0; i < kElements; ++i) src_[i] = i;

  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(cpu_pool(), kElements * sizeof(uint32_t), 0, &buffer));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, agents, nullptr, buffer));
  dst_ = static_cast<uint32_t*>(buffer);
  ClearResult();

  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(kern_arg_pool(), sizeof(SquareArgs), 0, &buffer));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, agents, nullptr, buffer));
  kernarg_ = buffer;
  SquareArgs args = {};
  args.dst = dst_;
  args.src = src_;
  args.size = kElements;
  memcpy(kernarg_, &args, sizeof(args));
}

void InterceptQueueTest::ReleaseDispatch() {
  if (src_ != nullptr) hsa_amd_memory_pool_free(src_);
  if (dst_ != nullptr) hsa_amd_memory_pool_free(dst_);
  if (kernarg_ != nullptr) hsa_amd_memory_pool_free(kernarg_);
  src_ = nullptr;
  dst_ = nullptr;
  kernarg_ = nullptr;
}

hsa_queue_t* InterceptQueueTest::CreateInterceptQueue(uint32_t size) {
  const uint64_t created_before = Stats().queues_created;

  hsa_queue_t* queue = nullptr;
  hsa_status_t status = hsa_queue_create(*gpu_device1(), size, HSA_QUEUE_TYPE_MULTI, nullptr,
                                         nullptr, UINT32_MAX, UINT32_MAX, &queue);
  EXPECT_EQ(HSA_STATUS_SUCCESS, status);
  if (status != HSA_STATUS_SUCCESS) return nullptr;

  EXPECT_EQ(created_before + 1, Stats().queues_created)
      << "hsa_queue_create() did not go through the intercept queue";
  return queue;
}

bool InterceptQueueTest::WaitForSpace(hsa_queue_t* queue, uint64_t index) const {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::duration<double>(kHangSeconds);
  while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    sched_yield();
  }
  return true;
}

void InterceptQueueTest::PublishDispatch(hsa_queue_t* queue, uint64_t index,
                                         hsa_signal_t completion, bool barrier) const {
  auto* pkt = &reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
      queue->base_address)[index & (queue->size - 1)];

  // Everything but the header, which is still INVALID while the packet is written.
  memset(reinterpret_cast<uint8_t*>(pkt) + sizeof(pkt->header), 0,
         sizeof(*pkt) - sizeof(pkt->header));
  pkt->setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
  pkt->workgroup_size_x = kElements;
  pkt->workgroup_size_y = 1;
  pkt->workgroup_size_z = 1;
  pkt->grid_size_x = kElements;
  pkt->grid_size_y = 1;
  pkt->grid_size_z = 1;
  pkt->kernel_object = kernel_object();
  pkt->kernarg_address = kernarg_;
  pkt->completion_signal = completion;

  uint16_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
  if (barrier) header |= 1 << HSA_PACKET_HEADER_BARRIER;
  __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);
}

void InterceptQueueTest::PublishBarrier(hsa_queue_t* queue, uint64_t index,
                                        hsa_signal_t dependency, hsa_signal_t completion) const {
  auto* pkt = &reinterpret_cast<hsa_barrier_and_packet_t*>(
      queue->base_address)[index & (queue->size - 1)];

  memset(reinterpret_cast<uint8_t*>(pkt) + sizeof(pkt->header), 0,
         sizeof(*pkt) - sizeof(pkt->header));
  pkt->dep_signal[0] = dependency;
  pkt->completion_signal = completion;

  uint16_t header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE;
  header |= 1 << HSA_PACKET_HEADER_BARRIER;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
  __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);
}

bool InterceptQueueTest::SubmitDispatch(hsa_queue_t* queue, hsa_signal_t completion,
                                        bool barrier) const {
  const uint64_t index = hsa_queue_add_write_index_screlease(queue, 1);
  if (!WaitForSpace(queue, index)) return false;
  PublishDispatch(queue, index, completion, barrier);
  hsa_signal_store_screlease(queue->doorbell_signal, index);
  return true;
}

bool InterceptQueueTest::WaitForZero(hsa_signal_t signal, double seconds) const {
  const uint64_t timeout = static_cast<uint64_t>(seconds * static_cast<double>(timestamp_freq_));
  return hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, 0, timeout,
                                   HSA_WAIT_STATE_BLOCKED) == 0;
}

void InterceptQueueTest::ClearResult() const {
  for (uint32_t i = 0; i < kElements; ++i) dst_[i] = 0xFFFFFFFFu;
}

bool InterceptQueueTest::VerifyResult() const {
  for (uint32_t i = 0; i < kElements; ++i) {
    if (dst_[i] != i * i) return false;
  }
  return true;
}

intercept_test_tool_stats_t InterceptQueueTest::Stats() const {
  intercept_test_tool_stats_t stats;
  tool_.get_stats(&stats);
  return stats;
}

intercept_test_tool_stats_t InterceptQueueTest::DrainedStats() const {
  EXPECT_EQ(0, tool_.wait_idle(static_cast<uint64_t>(kHangSeconds * 1e9)))
      << "dispatch completion handlers did not run";
  return Stats();
}

void InterceptQueueTest::DispatchTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  hsa_queue_t* queue = CreateInterceptQueue(1024);
  ASSERT_NE(queue, nullptr);

  hsa_agent_t agent = {};
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_AGENT, &agent));
  EXPECT_EQ(gpu_device1()->handle, agent.handle);

  hsa_signal_t completion;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &completion));

  const uint32_t kIterations = 20;
  for (uint32_t i = 0; i < kIterations; ++i) {
    ClearResult();
    hsa_signal_store_screlease(completion, 1);
    ASSERT_TRUE(SubmitDispatch(queue, completion, false)) << "iteration " << i;
    ASSERT_TRUE(WaitForZero(completion, kHangSeconds)) << "iteration " << i << " timed out";
    ASSERT_TRUE(VerifyResult()) << "iteration " << i << " produced a wrong result";
  }

  // The application must observe the plain queue progress rules: all packets consumed.
  EXPECT_EQ(hsa_queue_load_write_index_scacquire(queue),
            hsa_queue_load_read_index_scacquire(queue));

  const intercept_test_tool_stats_t s = DrainedStats();
  EXPECT_EQ(kIterations, s.kernel_dispatches);
  EXPECT_EQ(0u, s.other_packets);
  EXPECT_EQ(kIterations, s.interceptor_calls);
  EXPECT_EQ(1u, s.max_batch);
  // dispatch + barrier carrying the application's completion signal.
  EXPECT_EQ(2u * kIterations, s.packets_written);
  EXPECT_EQ(kIterations, s.completions);
  EXPECT_EQ(kIterations, s.timestamps_valid);
  EXPECT_EQ(0u, s.timestamps_invalid);
  EXPECT_EQ(0u, s.index_violations);

  ASSERT_SUCCESS(hsa_signal_destroy(completion));
  ASSERT_SUCCESS(hsa_queue_destroy(queue));
  EXPECT_EQ(1u, Stats().queues_destroyed);
}

void InterceptQueueTest::BatchTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  hsa_queue_t* queue = CreateInterceptQueue(64);
  ASSERT_NE(queue, nullptr);
  const uint32_t size = queue->size;

  const uint32_t kBatch = 12;
  // Every 4th dispatch has no completion signal.
  const uint32_t kSignaled = kBatch - kBatch / 4;

  // Move the write index so that the batch straddles the end of the ring buffer. The
  // interceptor then has to gather the packets before calling the handler.
  const uint32_t prime = size - kBatch / 2;
  hsa_signal_t counter;
  ASSERT_SUCCESS(hsa_signal_create(prime, 0, nullptr, &counter));
  for (uint32_t i = 0; i < prime; ++i) {
    ASSERT_TRUE(SubmitDispatch(queue, counter, false));
  }
  ASSERT_TRUE(WaitForZero(counter, kHangSeconds));
  ASSERT_SUCCESS(hsa_signal_destroy(counter));
  const intercept_test_tool_stats_t primed = DrainedStats();
  ASSERT_EQ(prime, primed.completions);
  // max_batch is a running maximum, so clear it. Otherwise the priming submissions, which are
  // not batched, would be reported as part of the batch under test.
  tool_.reset_stats();
  const intercept_test_tool_stats_t before = {};

  ClearResult();
  hsa_signal_t signaled, done;
  ASSERT_SUCCESS(hsa_signal_create(kSignaled, 0, nullptr, &signaled));
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &done));

  // kBatch dispatches followed by a barrier that completes `done` once they all retired. One
  // doorbell ring for all of them.
  const uint64_t base = hsa_queue_add_write_index_screlease(queue, kBatch + 1);
  ASSERT_TRUE(WaitForSpace(queue, base + kBatch));
  for (uint32_t j = 0; j < kBatch; ++j) {
    PublishDispatch(queue, base + j, (j % 4 == 3) ? NullSignal() : signaled, false);
  }
  PublishBarrier(queue, base + kBatch, NullSignal(), done);
  hsa_signal_store_screlease(queue->doorbell_signal, base + kBatch);

  ASSERT_TRUE(WaitForZero(done, kHangSeconds)) << "batch did not complete";
  ASSERT_TRUE(WaitForZero(signaled, kHangSeconds)) << "completion signals were not signaled";
  EXPECT_TRUE(VerifyResult());

  const intercept_test_tool_stats_t after = DrainedStats();
  EXPECT_EQ(kBatch, after.kernel_dispatches - before.kernel_dispatches);
  EXPECT_EQ(1u, after.other_packets - before.other_packets);
  EXPECT_EQ(1u, after.interceptor_calls - before.interceptor_calls)
      << "one doorbell ring must produce one interceptor call";
  EXPECT_EQ(kBatch + 1u, after.max_batch);
  // The dispatches, a barrier for each application completion signal, the forwarded barrier.
  EXPECT_EQ(kBatch + kSignaled + 1u, after.packets_written - before.packets_written);
  EXPECT_EQ(kBatch, after.completions - before.completions);
  EXPECT_EQ(0u, after.index_violations);

  ASSERT_SUCCESS(hsa_signal_destroy(signaled));
  ASSERT_SUCCESS(hsa_signal_destroy(done));
  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void InterceptQueueTest::OverflowTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  // A small ring: the runtime does not create plain queues smaller than 64 packets on gfx950
  // (hsa_queue_create returns HSA_STATUS_ERROR_INVALID_ARGUMENT for 8, 16 and 32). Each dispatch
  // needs two packets, so 400 dispatches overflow it many times over.
  hsa_queue_t* queue = CreateInterceptQueue(64);
  ASSERT_NE(queue, nullptr);
  const uint32_t size = queue->size;

  const uint32_t kDispatches = 400;
  hsa_signal_t counter;
  ASSERT_SUCCESS(hsa_signal_create(kDispatches, 0, nullptr, &counter));
  ClearResult();

  // Publish without ever waiting for completion, in groups of 1 to 5 packets per doorbell.
  uint32_t submitted = 0;
  uint32_t group = 0;
  while (submitted < kDispatches) {
    const uint32_t count = std::min<uint32_t>(1 + (group++ % 5), kDispatches - submitted);
    ASSERT_LE(count, size);
    const uint64_t base = hsa_queue_add_write_index_screlease(queue, count);
    ASSERT_TRUE(WaitForSpace(queue, base + count - 1)) << "stuck after " << submitted
                                                       << " dispatches";
    for (uint32_t j = 0; j < count; ++j) PublishDispatch(queue, base + j, counter, false);
    hsa_signal_store_screlease(queue->doorbell_signal, base + count - 1);
    submitted += count;
  }

  ASSERT_TRUE(WaitForZero(counter, kHangSeconds))
      << "dispatches were lost or stuck in the overflow buffer, signal value is "
      << hsa_signal_load_scacquire(counter);
  EXPECT_TRUE(VerifyResult());

  const intercept_test_tool_stats_t s = DrainedStats();
  EXPECT_EQ(kDispatches, s.kernel_dispatches);
  EXPECT_EQ(kDispatches, s.completions);
  EXPECT_EQ(2u * kDispatches, s.packets_written);
  EXPECT_LE(s.max_batch, size);
  EXPECT_EQ(0u, s.index_violations);
  EXPECT_EQ(hsa_queue_load_write_index_scacquire(queue),
            hsa_queue_load_read_index_scacquire(queue));

  ASSERT_SUCCESS(hsa_signal_destroy(counter));
  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void InterceptQueueTest::BarrierTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  hsa_queue_t* queue = CreateInterceptQueue(1024);
  ASSERT_NE(queue, nullptr);

  // Phase 1: a barrier-AND that depends on a signal owned by the CPU, then a dispatch that
  // (barrier bit) has to wait for it.
  hsa_signal_t gate, barrier_done, dispatch_done;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &gate));
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &barrier_done));
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &dispatch_done));
  ClearResult();

  uint64_t index = hsa_queue_add_write_index_screlease(queue, 2);
  ASSERT_TRUE(WaitForSpace(queue, index + 1));
  PublishBarrier(queue, index, gate, barrier_done);
  PublishDispatch(queue, index + 1, dispatch_done, true);
  hsa_signal_store_screlease(queue->doorbell_signal, index + 1);

  // Nothing may complete while the dependency is outstanding.
  EXPECT_FALSE(WaitForZero(barrier_done, 0.5)) << "barrier-AND ignored its dependency";
  EXPECT_EQ(1, hsa_signal_load_scacquire(dispatch_done)) << "dispatch ran before the barrier";
  EXPECT_FALSE(VerifyResult());

  hsa_signal_store_screlease(gate, 0);
  ASSERT_TRUE(WaitForZero(barrier_done, kHangSeconds));
  ASSERT_TRUE(WaitForZero(dispatch_done, kHangSeconds));
  EXPECT_TRUE(VerifyResult());

  // Phase 2: a dispatch without completion signal followed by a barrier-AND without
  // dependency. The barrier signals once the dispatch retired.
  hsa_signal_t marker;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &marker));
  ClearResult();
  index = hsa_queue_add_write_index_screlease(queue, 2);
  ASSERT_TRUE(WaitForSpace(queue, index + 1));
  PublishDispatch(queue, index, NullSignal(), false);
  PublishBarrier(queue, index + 1, NullSignal(), marker);
  hsa_signal_store_screlease(queue->doorbell_signal, index + 1);
  ASSERT_TRUE(WaitForZero(marker, kHangSeconds));
  EXPECT_TRUE(VerifyResult());

  const intercept_test_tool_stats_t s = DrainedStats();
  EXPECT_EQ(2u, s.kernel_dispatches);
  EXPECT_EQ(2u, s.other_packets);
  // phase 1: barrier + dispatch + completion barrier, phase 2: dispatch + barrier
  EXPECT_EQ(5u, s.packets_written);
  EXPECT_EQ(2u, s.completions);
  EXPECT_EQ(0u, s.index_violations);

  ASSERT_SUCCESS(hsa_signal_destroy(gate));
  ASSERT_SUCCESS(hsa_signal_destroy(barrier_done));
  ASSERT_SUCCESS(hsa_signal_destroy(dispatch_done));
  ASSERT_SUCCESS(hsa_signal_destroy(marker));
  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void InterceptQueueTest::InjectTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();
  tool_.set_inject(1);

  hsa_queue_t* queue = CreateInterceptQueue(256);
  ASSERT_NE(queue, nullptr);

  hsa_signal_t completion;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &completion));

  const uint32_t kIterations = 10;
  for (uint32_t i = 0; i < kIterations; ++i) {
    ClearResult();
    hsa_signal_store_screlease(completion, 1);
    ASSERT_TRUE(SubmitDispatch(queue, completion, false)) << "iteration " << i;
    ASSERT_TRUE(WaitForZero(completion, kHangSeconds)) << "iteration " << i << " timed out";
    ASSERT_TRUE(VerifyResult()) << "iteration " << i << " produced a wrong result";
  }

  // Dispatches submitted back to back without waiting.
  hsa_signal_t counter;
  ASSERT_SUCCESS(hsa_signal_create(kIterations, 0, nullptr, &counter));
  ClearResult();
  for (uint32_t i = 0; i < kIterations; ++i) {
    ASSERT_TRUE(SubmitDispatch(queue, counter, false));
  }
  ASSERT_TRUE(WaitForZero(counter, kHangSeconds));
  EXPECT_TRUE(VerifyResult());

  const intercept_test_tool_stats_t s = DrainedStats();
  const uint64_t total = 2ull * kIterations;
  EXPECT_EQ(total, s.kernel_dispatches);
  // before-barrier, dispatch, completion barrier, after-barrier, closing barrier.
  EXPECT_EQ(5u * total, s.packets_written);
  EXPECT_EQ(3u * total, s.injected_packets);
  EXPECT_EQ(total, s.completions);
  EXPECT_EQ(0u, s.index_violations);

  tool_.set_inject(0);
  ASSERT_SUCCESS(hsa_signal_destroy(completion));
  ASSERT_SUCCESS(hsa_signal_destroy(counter));
  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void InterceptQueueTest::MultiThreadTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  hsa_queue_t* queue = CreateInterceptQueue(64);
  ASSERT_NE(queue, nullptr);

  const uint32_t kThreads = 4;
  const uint32_t kPerThread = 100;
  hsa_signal_t counter;
  ASSERT_SUCCESS(hsa_signal_create(kThreads * kPerThread, 0, nullptr, &counter));
  ClearResult();

  std::atomic<uint32_t> failures{0};
  std::atomic<bool> go{false};
  std::vector<std::thread> threads;
  for (uint32_t t = 0; t < kThreads; ++t) {
    threads.emplace_back([&]() {
      while (!go.load(std::memory_order_acquire)) sched_yield();
      for (uint32_t i = 0; i < kPerThread; ++i) {
        if (!SubmitDispatch(queue, counter, false)) failures.fetch_add(1);
      }
    });
  }
  go.store(true, std::memory_order_release);
  for (auto& thread : threads) thread.join();
  ASSERT_EQ(0u, failures.load()) << "producers got stuck waiting for queue space";

  ASSERT_TRUE(WaitForZero(counter, kHangSeconds))
      << "signal value is " << hsa_signal_load_scacquire(counter);
  EXPECT_TRUE(VerifyResult());

  const intercept_test_tool_stats_t s = DrainedStats();
  EXPECT_EQ(kThreads * kPerThread, s.kernel_dispatches);
  EXPECT_EQ(kThreads * kPerThread, s.completions);
  EXPECT_EQ(2u * kThreads * kPerThread, s.packets_written);
  EXPECT_EQ(0u, s.index_violations);

  ASSERT_SUCCESS(hsa_signal_destroy(counter));
  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void InterceptQueueTest::CreateDestroyTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  const uint32_t kRounds = 6;
  const uint32_t kPerRound = 3;
  for (uint32_t round = 0; round < kRounds; ++round) {
    hsa_queue_t* queue = CreateInterceptQueue(64);
    ASSERT_NE(queue, nullptr);

    hsa_signal_t counter;
    ASSERT_SUCCESS(hsa_signal_create(kPerRound, 0, nullptr, &counter));
    ClearResult();
    for (uint32_t i = 0; i < kPerRound; ++i) ASSERT_TRUE(SubmitDispatch(queue, counter, false));
    ASSERT_TRUE(WaitForZero(counter, kHangSeconds)) << "round " << round;
    EXPECT_TRUE(VerifyResult());

    ASSERT_SUCCESS(hsa_signal_destroy(counter));
    // The profiler tears the queue down right after the last dispatch, while the completion
    // handlers may still be running.
    ASSERT_SUCCESS(hsa_queue_destroy(queue));
  }

  // Two live queues, dispatches interleaved.
  const uint32_t kInterleaved = 8;
  hsa_queue_t* first = CreateInterceptQueue(64);
  ASSERT_NE(first, nullptr);
  hsa_queue_t* second = CreateInterceptQueue(256);
  ASSERT_NE(second, nullptr);
  EXPECT_NE(first->base_address, second->base_address);

  hsa_signal_t counter;
  ASSERT_SUCCESS(hsa_signal_create(2 * kInterleaved, 0, nullptr, &counter));
  ClearResult();
  for (uint32_t i = 0; i < kInterleaved; ++i) {
    ASSERT_TRUE(SubmitDispatch(first, counter, false));
    ASSERT_TRUE(SubmitDispatch(second, counter, false));
  }
  ASSERT_TRUE(WaitForZero(counter, kHangSeconds));
  EXPECT_TRUE(VerifyResult());
  ASSERT_SUCCESS(hsa_signal_destroy(counter));
  ASSERT_SUCCESS(hsa_queue_destroy(first));
  ASSERT_SUCCESS(hsa_queue_destroy(second));

  const intercept_test_tool_stats_t s = DrainedStats();
  EXPECT_EQ(kRounds + 2u, s.queues_created);
  EXPECT_EQ(kRounds + 2u, s.queues_destroyed);
  EXPECT_EQ(kRounds * kPerRound + 2u * kInterleaved, s.kernel_dispatches);
  EXPECT_EQ(s.kernel_dispatches, s.completions);
  EXPECT_EQ(0u, s.index_violations);
}

void InterceptQueueTest::InvalidArgsTest() {
  REQUIRE_TOOL();
  ASSERT_NO_FATAL_FAILURE(PrepareDispatch());
  tool_.reset_stats();

  const hsa_agent_t gpu = *gpu_device1();

  // The intercept queue needs at least 3 slots on the hardware queue.
  hsa_queue_t* queue = nullptr;
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT,
            tool_.intercept_create(gpu, 2, HSA_QUEUE_TYPE_MULTI, &queue));
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT,
            tool_.intercept_create(gpu, 64, HSA_QUEUE_TYPE_MULTI, nullptr));

  // Queue info of an intercept queue is the info of the queue behind it.
  hsa_queue_t* intercepted = CreateInterceptQueue(64);
  ASSERT_NE(intercepted, nullptr);
  hsa_agent_t agent = {};
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_queue_get_info(intercepted, HSA_AMD_QUEUE_INFO_AGENT,
                                                       &agent));
  EXPECT_EQ(gpu.handle, agent.handle);
  uint32_t doorbell_id = 0;
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_queue_get_info(intercepted, HSA_AMD_QUEUE_INFO_DOORBELL_ID,
                                                       &doorbell_id));
  // Attributes the intercept queue does not forward are rejected.
  uint64_t unsupported = 0;
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT,
            hsa_amd_queue_get_info(intercepted, HSA_AMD_QUEUE_INFO_PROPERTIES, &unsupported));
  ASSERT_SUCCESS(hsa_queue_destroy(intercepted));

  // Interceptors can only be registered on intercept queues.
  tool_.set_passthrough(1);
  hsa_queue_t* plain = nullptr;
  ASSERT_SUCCESS(hsa_queue_create(gpu, 64, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX,
                                  UINT32_MAX, &plain));
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_QUEUE, tool_.intercept_register(plain));
  ASSERT_SUCCESS(hsa_queue_destroy(plain));
  tool_.set_passthrough(0);

  // An intercept queue whose interceptor only forwards packets behaves like a plain queue.
  hsa_queue_t* forwarding = nullptr;
  ASSERT_SUCCESS(tool_.intercept_create(gpu, 64, HSA_QUEUE_TYPE_MULTI, &forwarding));
  ASSERT_NE(forwarding, nullptr);
  ASSERT_SUCCESS(tool_.intercept_register(forwarding));

  hsa_signal_t completion;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &completion));
  ClearResult();
  ASSERT_TRUE(SubmitDispatch(forwarding, completion, false));
  ASSERT_TRUE(WaitForZero(completion, kHangSeconds));
  EXPECT_TRUE(VerifyResult());
  ASSERT_SUCCESS(hsa_signal_destroy(completion));
  ASSERT_SUCCESS(hsa_queue_destroy(forwarding));

  // None of the above ran through the profiling interceptor.
  const intercept_test_tool_stats_t s = DrainedStats();
  EXPECT_EQ(0u, s.kernel_dispatches);
  EXPECT_EQ(1u, s.queues_created);
}
