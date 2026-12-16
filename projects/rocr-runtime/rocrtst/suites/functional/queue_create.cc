/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <vector>

#include "suites/functional/queue_create.h"
#include "hsa/hsa_ext_amd.h"
#include "hsa/hsa.h"
#include "common/base_rocr_utils.h"
#include "common/helper_funcs.h"
#include "gtest/gtest.h"

static constexpr uint32_t kQueueSizePackets = 1024;
static constexpr uint32_t kQueueSizeBytes =
    kQueueSizePackets * sizeof(hsa_kernel_dispatch_packet_t);
static constexpr uint32_t kSdmaQueueSizeBytes = 4096;

static bool VerifySquareResult(uint32_t* ar, size_t sz) {
  for (size_t i = 0; i < sz; ++i) {
    if (i * i != ar[i]) {
      return false;
    }
  }
  return true;
}

QueueCreateTest::QueueCreateTest() : TestBase() {
  set_title("RocR Queue Create API Test");
  set_description(
      "Tests hsa_amd_queue_create with various device-memory placement flags: "
      "system memory (default) and device-resident ring buffer.");
}

QueueCreateTest::~QueueCreateTest() {}

void QueueCreateTest::SetUp() {
  TestBase::SetUp();
  if (test_skipped_) return;
}

void QueueCreateTest::Run() {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::Run();
}

void QueueCreateTest::Close() {
  TestBase::Close();
}

void QueueCreateTest::DisplayResults() const {
  if (!rocrtst::CheckProfile(this)) {
    return;
  }
  TestBase::DisplayResults();
}

void QueueCreateTest::DisplayTestInfo() { TestBase::DisplayTestInfo(); }

void QueueCreateTest::DispatchAndVerify(hsa_queue_t* queue,
                                        const char* test_label) {
  ASSERT_NE(queue, nullptr) << test_label << ": queue is null";

  hsa_agent_t ag_list[2] = {*gpu_device1(), *cpu_device()};

  void* src_buffer = nullptr;
  ASSERT_SUCCESS(
      hsa_amd_memory_pool_allocate(cpu_pool(), 256 * sizeof(uint32_t), 0, &src_buffer));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, ag_list, NULL, src_buffer));

  for (uint32_t i = 0; i < 256; ++i) {
    reinterpret_cast<uint32_t*>(src_buffer)[i] = i;
  }

  void* dst_buffer = nullptr;
  ASSERT_SUCCESS(
      hsa_amd_memory_pool_allocate(cpu_pool(), 256 * sizeof(uint32_t), 0, &dst_buffer));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, ag_list, NULL, dst_buffer));

  hsa_signal_t completion_signal;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &completion_signal));

  struct __attribute__((aligned(16))) local_args_t {
    uint32_t* dstArray;
    uint32_t* srcArray;
    uint32_t size;
    uint32_t pad;
    uint64_t global_offset_x;
    uint64_t global_offset_y;
    uint64_t global_offset_z;
    uint64_t printf_buffer;
    uint64_t default_queue;
    uint64_t completion_action;
  } local_args;

  local_args.dstArray = reinterpret_cast<uint32_t*>(dst_buffer);
  local_args.srcArray = reinterpret_cast<uint32_t*>(src_buffer);
  local_args.size = 256;
  local_args.global_offset_x = 0;
  local_args.global_offset_y = 0;
  local_args.global_offset_z = 0;
  local_args.printf_buffer = 0;
  local_args.default_queue = 0;
  local_args.completion_action = 0;

  void* kernarg_address = nullptr;
  ASSERT_SUCCESS(
      hsa_amd_memory_pool_allocate(kern_arg_pool(), sizeof(local_args), 0, &kernarg_address));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, ag_list, NULL, kernarg_address));
  memcpy(kernarg_address, &local_args, sizeof(local_args));

  const int kIterations = 10;
  const uint32_t queue_mask = queue->size - 1;

  for (int i = 0; i < kIterations; i++) {
    uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);

    hsa_kernel_dispatch_packet_t* pkt =
        &(reinterpret_cast<hsa_kernel_dispatch_packet_t*>(
            queue->base_address))[index & queue_mask];

    pkt->setup = 1;
    pkt->workgroup_size_x = 256;
    pkt->workgroup_size_y = 1;
    pkt->workgroup_size_z = 1;
    pkt->grid_size_x = 256;
    pkt->grid_size_y = 1;
    pkt->grid_size_z = 1;
    pkt->private_segment_size = 0;
    pkt->group_segment_size = 0;
    pkt->kernel_object = kernel_object();
    pkt->kernarg_address = kernarg_address;
    pkt->completion_signal = completion_signal;

    uint32_t header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;
    __atomic_store_n(reinterpret_cast<uint16_t*>(&pkt->header), header,
                     __ATOMIC_RELEASE);

    hsa_signal_store_screlease(queue->doorbell_signal, index);

    hsa_signal_value_t val = hsa_signal_wait_scacquire(
        completion_signal, HSA_SIGNAL_CONDITION_LT, 1,
        5000000000ULL /* 5s timeout */, HSA_WAIT_STATE_ACTIVE);
    ASSERT_EQ(val, 0) << test_label << ": iteration " << i
                       << " timed out waiting for completion signal";
    hsa_signal_store_screlease(completion_signal, 1);

    ASSERT_TRUE(VerifySquareResult(reinterpret_cast<uint32_t*>(dst_buffer), 256))
        << test_label << ": iteration " << i;
  }

  ASSERT_SUCCESS(hsa_amd_memory_pool_free(kernarg_address));
  ASSERT_SUCCESS(hsa_signal_destroy(completion_signal));
  ASSERT_SUCCESS(hsa_amd_memory_pool_free(src_buffer));
  ASSERT_SUCCESS(hsa_amd_memory_pool_free(dst_buffer));
}

void QueueCreateTest::SystemMemQueueTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  set_kernel_file_name("test_case_template_kernels.hsaco");
  set_kernel_name("square");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, gpu_device1()));

  hsa_amd_queue_create_desc_t desc = {};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.queue_size_bytes = kQueueSizeBytes;
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  desc.flags = static_cast<hsa_amd_queue_create_flag_t>(HSA_AMD_QUEUE_CREATE_SYSTEM_MEM);
  desc.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;
  desc.callback = nullptr;
  desc.callback_data = nullptr;

  ASSERT_SUCCESS(hsa_amd_queue_create(*gpu_device1(), &desc, 1));
  ASSERT_NE(desc.queue, nullptr);

  printf("  SystemMemQueueTest: queue=%p base=%p size=%u\n",
         desc.queue, desc.queue->base_address, desc.queue->size);

  DispatchAndVerify(desc.queue, "SystemMemQueue");

  ASSERT_SUCCESS(hsa_queue_destroy(desc.queue));
}

void QueueCreateTest::DeviceMemRingBufQueueTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  set_kernel_file_name("test_case_template_kernels.hsaco");
  set_kernel_name("square");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, gpu_device1()));

  hsa_amd_queue_create_desc_t desc = {};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.queue_size_bytes = kQueueSizeBytes;
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  desc.flags = static_cast<hsa_amd_queue_create_flag_t>(
      HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF);
  desc.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;
  desc.callback = nullptr;
  desc.callback_data = nullptr;

  hsa_status_t status = hsa_amd_queue_create(*gpu_device1(), &desc, 1);
  if (status == HSA_STATUS_ERROR_INVALID_ARGUMENT ||
      status == HSA_STATUS_ERROR_INVALID_QUEUE_CREATION) {
    printf("  DeviceMemRingBufQueueTest: SKIPPED (agent does not support "
           "device-memory ring buffers or Large BAR is unavailable)\n");
    return;
  }
  ASSERT_SUCCESS(status);
  ASSERT_NE(desc.queue, nullptr);

  printf("  DeviceMemRingBufQueueTest: queue=%p base=%p size=%u\n",
         desc.queue, desc.queue->base_address, desc.queue->size);

  DispatchAndVerify(desc.queue, "DeviceMemRingBuf");

  ASSERT_SUCCESS(hsa_queue_destroy(desc.queue));
}

void QueueCreateTest::DeviceMemRingBufDoorbellStressTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  hsa_amd_queue_create_desc_t desc = {};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.queue_size_bytes = kQueueSizeBytes;
  desc.engine.compute.type = HSA_QUEUE_TYPE_SINGLE;
  desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  desc.flags = static_cast<hsa_amd_queue_create_flag_t>(
      HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF);
  desc.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;

  hsa_status_t status = hsa_amd_queue_create(*gpu_device1(), &desc, 1);
  if (status == HSA_STATUS_ERROR_INVALID_ARGUMENT ||
      status == HSA_STATUS_ERROR_INVALID_QUEUE_CREATION) {
    printf("  DeviceMemRingBufDoorbellStressTest: SKIPPED (agent does not support "
           "device-memory ring buffers or Large BAR is unavailable)\n");
    return;
  }
  ASSERT_SUCCESS(status);
  hsa_queue_t* queue = desc.queue;
  ASSERT_NE(queue, nullptr);

  hsa_signal_t completion_signal;
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &completion_signal));

  // Each cycle streams batches of packets, then single packets each waited on. Every wait
  // must see exactly 0: below 0 means a stale packet ran again, 1 means a packet never ran.
  constexpr uint32_t kCycles = 40;
  constexpr uint32_t kBatches = 50;
  constexpr uint32_t kBatchSize = 512;
  constexpr uint32_t kRoundTrips = 3000;
  constexpr uint64_t kTimeoutNs = 5000000000ULL;  // 5s
  const uint32_t queue_mask = queue->size - 1;
  ASSERT_LT(kBatchSize, queue->size);

  auto submit = [&](hsa_signal_t signal) {
    uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
    hsa_barrier_and_packet_t* pkt = &(reinterpret_cast<hsa_barrier_and_packet_t*>(
        queue->base_address))[index & queue_mask];
    memset(pkt->dep_signal, 0, sizeof(pkt->dep_signal));
    pkt->completion_signal = signal;
    uint16_t header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    // Plain release store with no store fence, as the OpenMP offload plugin publishes.
    __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(queue->doorbell_signal, index);
  };
  // Waits out early returns until the signal drops below 1 or the timeout passes.
  auto wait = [&]() {
    const auto start = std::chrono::steady_clock::now();
    hsa_signal_value_t value;
    while ((value = hsa_signal_wait_scacquire(completion_signal, HSA_SIGNAL_CONDITION_LT, 1,
                                              kTimeoutNs, HSA_WAIT_STATE_ACTIVE)) >= 1 &&
           std::chrono::steady_clock::now() - start < std::chrono::nanoseconds(kTimeoutNs)) {
    }
    hsa_signal_store_relaxed(completion_signal, 1);
    return value;
  };

  hsa_signal_value_t bad_value = 0;
  uint32_t bad_cycle = 0;
  for (uint32_t cycle = 0; cycle < kCycles && bad_value == 0; ++cycle) {
    bad_cycle = cycle;
    for (uint32_t b = 0; b < kBatches && bad_value == 0; ++b) {
      for (uint32_t j = 0; j < kBatchSize; ++j)
        submit(j == kBatchSize - 1 ? completion_signal : hsa_signal_t{0});
      bad_value = wait();
    }
    for (uint32_t i = 0; i < kRoundTrips && bad_value == 0; ++i) {
      submit(completion_signal);
      bad_value = wait();
    }
  }

  // A packet that ran twice after its wait returned shows up only once the queue drains: queue a
  // barrier behind everything, then the completion signal must still hold its reset value of 1.
  if (bad_value == 0) {
    hsa_signal_t drain_signal;
    ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &drain_signal));
    uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
    hsa_barrier_and_packet_t* pkt = &(reinterpret_cast<hsa_barrier_and_packet_t*>(
        queue->base_address))[index & queue_mask];
    memset(pkt->dep_signal, 0, sizeof(pkt->dep_signal));
    pkt->completion_signal = drain_signal;
    uint16_t header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE;
    header |= 1 << HSA_PACKET_HEADER_BARRIER;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE;
    header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE;
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&pkt->header, header, __ATOMIC_RELEASE);
    hsa_signal_store_screlease(queue->doorbell_signal, index);
    const auto start = std::chrono::steady_clock::now();
    hsa_signal_value_t drained;
    while ((drained = hsa_signal_wait_scacquire(drain_signal, HSA_SIGNAL_CONDITION_LT, 1,
                                                kTimeoutNs, HSA_WAIT_STATE_ACTIVE)) >= 1 &&
           std::chrono::steady_clock::now() - start < std::chrono::nanoseconds(kTimeoutNs)) {
    }
    // The barrier may still be pending on a timeout, so keep its signal alive in that case.
    ASSERT_EQ(drained, 0) << "DeviceMemRingBufDoorbellStressTest: drain barrier did not complete";
    EXPECT_SUCCESS(hsa_signal_destroy(drain_signal));
    bad_value = hsa_signal_load_scacquire(completion_signal) - 1;
    bad_cycle = kCycles;
  }

  // A packet that never ran may still be pending, so leave the queue in place if one did.
  if (bad_value <= 0) EXPECT_SUCCESS(hsa_queue_destroy(queue));
  if (bad_value <= 0) EXPECT_SUCCESS(hsa_signal_destroy(completion_signal));
  ASSERT_EQ(bad_value, 0) << "DeviceMemRingBufDoorbellStressTest: completion signal reached "
                          << bad_value << " in cycle " << bad_cycle;
}

void QueueCreateTest::BatchQueueCreateTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  set_kernel_file_name("test_case_template_kernels.hsaco");
  set_kernel_name("square");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, gpu_device1()));

  constexpr int kNumQueues = 2;
  hsa_amd_queue_create_desc_t descs[kNumQueues] = {};

  // Queue 0: system memory
  descs[0].version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  descs[0].queue_size_bytes = kQueueSizeBytes;
  descs[0].engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  descs[0].priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  descs[0].flags = static_cast<hsa_amd_queue_create_flag_t>(HSA_AMD_QUEUE_CREATE_SYSTEM_MEM);
  descs[0].engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;

  // Queue 1: device-memory ring buffer
  descs[1].version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  descs[1].queue_size_bytes = kQueueSizeBytes;
  descs[1].engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  descs[1].priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  descs[1].flags = static_cast<hsa_amd_queue_create_flag_t>(
      HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF);
  descs[1].engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;

  hsa_status_t status = hsa_amd_queue_create(*gpu_device1(), descs, kNumQueues);
  if (status == HSA_STATUS_ERROR_INVALID_ARGUMENT ||
      status == HSA_STATUS_ERROR_INVALID_QUEUE_CREATION) {
    for (int i = 0; i < kNumQueues; i++) {
      if (descs[i].queue != nullptr) {
        hsa_queue_destroy(descs[i].queue);
      }
    }
    printf("  BatchQueueCreateTest: SKIPPED (agent does not support "
           "device-memory flags or Large BAR is unavailable)\n");
    return;
  }
  ASSERT_SUCCESS(status);

  const char* labels[] = {"Batch[0] SysMem", "Batch[1] DevMemRB"};
  for (int i = 0; i < kNumQueues; i++) {
    ASSERT_NE(descs[i].queue, nullptr) << labels[i] << ": queue is null";
    printf("  %s: queue=%p base=%p size=%u\n",
           labels[i], descs[i].queue,
           descs[i].queue->base_address, descs[i].queue->size);
    DispatchAndVerify(descs[i].queue, labels[i]);
  }

  for (int i = 0; i < kNumQueues; i++) {
    ASSERT_SUCCESS(hsa_queue_destroy(descs[i].queue));
  }
}

void QueueCreateTest::SdmaQueueCreateDestroyTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  // HSA_AMD_QUEUE_INFO_READ_POINTER / _WRITE_POINTER are HSA enum constants added
  // in hsa_ext_amd.h interface 1.31.
#if HSA_AMD_INTERFACE_VERSION_MINOR >= 31
  auto create_and_destroy = [&](uint16_t flags, const char* label) {
    hsa_amd_queue_create_desc_t desc = {};
    desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.engine_type = HSA_AMD_QUEUE_ENGINE_SDMA;
    desc.queue_size_bytes = kSdmaQueueSizeBytes;
    desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.flags = static_cast<hsa_amd_queue_create_flag_t>(flags);
    desc.engine.sdma.sdma_engine_id = HSA_AMD_SDMA_ENGINE_ID_ANY;

    hsa_status_t status = hsa_amd_queue_create(*gpu_device1(), &desc, 1);
    if (status == HSA_STATUS_ERROR_INVALID_QUEUE_CREATION) {
      printf("  SdmaQueueCreateDestroyTest: SKIPPED %s (agent, driver, or Large BAR "
             "does not support requested SDMA queue placement)\n",
             label);
      return;
    }

    ASSERT_SUCCESS(status) << label;
    ASSERT_NE(desc.queue, nullptr) << label;
    EXPECT_EQ(desc.queue->type, HSA_QUEUE_TYPE_SINGLE) << label;
    EXPECT_EQ(desc.queue->features, 0) << label;
    EXPECT_EQ(desc.queue->size, kSdmaQueueSizeBytes) << label;
    EXPECT_NE(desc.queue->base_address, nullptr) << label;
    EXPECT_NE(desc.queue->doorbell_signal.handle, 0) << label;

    uint64_t read_pointer = 0;
    uint64_t write_pointer = 0;
    uint64_t doorbell_pointer = 0;
    ASSERT_SUCCESS(
        hsa_amd_queue_get_info(desc.queue, HSA_AMD_QUEUE_INFO_READ_POINTER, &read_pointer));
    ASSERT_SUCCESS(
        hsa_amd_queue_get_info(desc.queue, HSA_AMD_QUEUE_INFO_WRITE_POINTER, &write_pointer));
    ASSERT_SUCCESS(
        hsa_amd_queue_get_info(desc.queue, HSA_AMD_QUEUE_INFO_DOORBELL_ID, &doorbell_pointer));
    ASSERT_NE(read_pointer, 0u);
    ASSERT_NE(write_pointer, 0u);
    ASSERT_NE(doorbell_pointer, 0u);

    auto* raw_read_pointer = reinterpret_cast<volatile uint64_t*>(read_pointer);
    auto* raw_write_pointer = reinterpret_cast<volatile uint64_t*>(write_pointer);
    EXPECT_EQ(hsa_queue_load_read_index_relaxed(desc.queue), *raw_read_pointer);

    hsa_queue_store_write_index_relaxed(desc.queue, 64);
    EXPECT_EQ(hsa_queue_load_write_index_relaxed(desc.queue), 64u);
    EXPECT_EQ(*raw_write_pointer, 64u);
    EXPECT_EQ(hsa_queue_add_write_index_relaxed(desc.queue, 32), 64u);
    EXPECT_EQ(*raw_write_pointer, 96u);
    EXPECT_EQ(hsa_queue_cas_write_index_relaxed(desc.queue, 96, 128), 96u);
    EXPECT_EQ(*raw_write_pointer, 128u);
    hsa_queue_store_write_index_relaxed(desc.queue, 0);

    ASSERT_SUCCESS(hsa_queue_destroy(desc.queue)) << label;
  };

  create_and_destroy(HSA_AMD_QUEUE_CREATE_SYSTEM_MEM, "system memory");
  create_and_destroy(HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF, "device ring buffer");
  create_and_destroy(HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR, "device queue descriptor");
  create_and_destroy(HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF |
                         HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR,
                     "device ring buffer and descriptor");
#else
  // The gtest vendored under rocrtst/ predates GTEST_SKIP(); use the standard
  // [ SKIPPED ] marker instead.
  fprintf(stdout, "[ SKIPPED ] SdmaQueueCreateDestroyTest: HSA headers predate "
                  "queue read/write pointer queries\n");
#endif
}

void QueueCreateTest::AqlQueueInfoTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(*gpu_device1(), HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));
  queue_size = std::min<uint32_t>(queue_size, 1024);

  hsa_queue_t* queue = nullptr;
  ASSERT_SUCCESS(hsa_queue_create(*gpu_device1(), queue_size, HSA_QUEUE_TYPE_MULTI, nullptr,
                                  nullptr, UINT32_MAX, UINT32_MAX, &queue));
  ASSERT_NE(queue, nullptr);

  hsa_agent_t agent = {};
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_AGENT, &agent));
  EXPECT_EQ(agent.handle, gpu_device1()->handle);

  uint64_t doorbell = 0;
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_DOORBELL_ID, &doorbell));
  EXPECT_NE(doorbell, 0u);

  // Only counted queues carry a use count. Other queues report (uint32_t)-1.
  uint32_t use_count = 0;
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_QUEUE_INFO_USE_COUNT, &use_count));
  EXPECT_EQ(use_count, UINT32_MAX);

  uint32_t hw_id = UINT32_MAX;
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_QUEUE_INFO_HW_ID, &hw_id));
  EXPECT_EQ(hw_id, queue->id);

  uint8_t major = 0;
  uint8_t minor = 0;
  ASSERT_SUCCESS(hsa_amd_queue_get_info(
      queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_DISPATCH_PKT_VERSION_MAJOR, &major));
  ASSERT_SUCCESS(hsa_amd_queue_get_info(
      queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_DISPATCH_PKT_VERSION_MINOR, &minor));
  ASSERT_SUCCESS(hsa_amd_queue_get_info(
      queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_BARRIER_PKT_VERSION_MAJOR, &major));
  ASSERT_SUCCESS(hsa_amd_queue_get_info(
      queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_BARRIER_PKT_VERSION_MINOR, &minor));

  uint64_t metadata_ring = 0;
  ASSERT_SUCCESS(
      hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_RING_BUFFER,
                             &metadata_ring));

  uint8_t properties[8] = {};
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_PROPERTIES, properties));

  // A healthy idle queue has not faulted.
  bool vm_fault = true;
  uint64_t vm_fault_address = 0;
  uint32_t vm_fault_reason = 0;
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_VM_FAULT_STATUS, &vm_fault));
  EXPECT_FALSE(vm_fault);
  ASSERT_SUCCESS(
      hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_VM_FAULT_ADDRESS, &vm_fault_address));
  ASSERT_SUCCESS(
      hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_VM_FAULT_REASON, &vm_fault_reason));

  hsa_amd_queue_engine_t engine = HSA_AMD_QUEUE_ENGINE_SDMA;
  ASSERT_SUCCESS(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_ENGINE_TYPE, &engine));
  EXPECT_EQ(engine, HSA_AMD_QUEUE_ENGINE_COMPUTE);

  // These attributes only apply to SDMA queues.
  uint32_t sdma_engine_id = 0;
  EXPECT_EQ(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_SDMA_ENGINE_ID, &sdma_engine_id),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
  uint64_t pointer = 0;
  EXPECT_EQ(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_READ_POINTER, &pointer),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_get_info(queue, HSA_AMD_QUEUE_INFO_WRITE_POINTER, &pointer),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_get_info(queue, static_cast<hsa_queue_info_attribute_t>(0x7FFF),
                                   &pointer),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);

  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void QueueCreateTest::AqlQueuePriorityAndCuMaskTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  set_kernel_file_name("test_case_template_kernels.hsaco");
  set_kernel_name("square");
  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, gpu_device1()));

  uint32_t queue_size = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(*gpu_device1(), HSA_AGENT_INFO_QUEUE_MAX_SIZE, &queue_size));
  queue_size = std::min<uint32_t>(queue_size, 1024);

  hsa_queue_t* queue = nullptr;
  ASSERT_SUCCESS(hsa_queue_create(*gpu_device1(), queue_size, HSA_QUEUE_TYPE_MULTI, nullptr,
                                  nullptr, UINT32_MAX, UINT32_MAX, &queue));
  ASSERT_NE(queue, nullptr);

  DispatchAndVerify(queue, "default priority");

  const hsa_amd_queue_priority_t priorities[] = {
      HSA_AMD_QUEUE_PRIORITY_LOW, HSA_AMD_QUEUE_PRIORITY_HIGH, HSA_AMD_QUEUE_PRIORITY_NORMAL};
  const char* labels[] = {"low priority", "high priority", "normal priority"};
  for (size_t i = 0; i < sizeof(priorities) / sizeof(priorities[0]); ++i) {
    ASSERT_SUCCESS(hsa_amd_queue_set_priority(queue, priorities[i])) << labels[i];
    DispatchAndVerify(queue, labels[i]);
  }

  EXPECT_EQ(hsa_amd_queue_set_priority(nullptr, HSA_AMD_QUEUE_PRIORITY_NORMAL),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);

  // Round-trip the CU mask: read it, write it back, and read it again.
  uint32_t num_cus = 0;
  ASSERT_SUCCESS(hsa_agent_get_info(
      *gpu_device1(), static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
      &num_cus));
  const uint32_t mask_bits = (num_cus + 31) / 32 * 32;
  const uint32_t mask_dwords = mask_bits / 32;
  std::vector<uint32_t> mask(mask_dwords, 0xDEADBEEF);
  ASSERT_SUCCESS(hsa_amd_queue_cu_get_mask(queue, mask_bits, mask.data()));

  hsa_status_t err = hsa_amd_queue_cu_set_mask(queue, mask_bits, mask.data());
  ASSERT_TRUE(err == HSA_STATUS_SUCCESS || err == static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED))
      << "status " << err;

  std::vector<uint32_t> mask_after(mask_dwords, 0xDEADBEEF);
  ASSERT_SUCCESS(hsa_amd_queue_cu_get_mask(queue, mask_bits, mask_after.data()));
  // A reduced mask is clipped by the runtime, so it can legitimately differ.
  if (err == HSA_STATUS_SUCCESS) {
    EXPECT_EQ(mask, mask_after);
  }
  DispatchAndVerify(queue, "cu mask round trip");

  // Asking for more bits than the queue tracks zero-fills the remainder.
  std::vector<uint32_t> wide(mask_dwords + 2, 0xDEADBEEF);
  ASSERT_SUCCESS(hsa_amd_queue_cu_get_mask(queue, (mask_dwords + 2) * 32, wide.data()));
  EXPECT_EQ(wide[mask_dwords], 0u);
  EXPECT_EQ(wide[mask_dwords + 1], 0u);

  // Argument checks.
  EXPECT_EQ(hsa_amd_queue_cu_get_mask(queue, 0, mask.data()), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_cu_get_mask(queue, 33, mask.data()), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_cu_get_mask(queue, mask_bits, nullptr),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_cu_set_mask(queue, 33, mask.data()), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_cu_set_mask(queue, mask_bits, nullptr),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);

  ASSERT_SUCCESS(hsa_queue_destroy(queue));
}

void QueueCreateTest::InvalidArgsTest() {
  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  auto make_valid_desc = []() {
    hsa_amd_queue_create_desc_t desc = {};
    desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.queue_size_bytes = kQueueSizeBytes;
    desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
    desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.flags = static_cast<hsa_amd_queue_create_flag_t>(HSA_AMD_QUEUE_CREATE_SYSTEM_MEM);
    desc.engine.compute.private_segment_size = HSA_AMD_PRIVATE_SEGMENT_SIZE_DEFAULT;
    return desc;
  };

  hsa_amd_queue_create_desc_t desc = make_valid_desc();
  auto make_valid_sdma_desc = []() {
    hsa_amd_queue_create_desc_t desc = {};
    desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    desc.engine_type = HSA_AMD_QUEUE_ENGINE_SDMA;
    desc.queue_size_bytes = kSdmaQueueSizeBytes;
    desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    desc.flags = static_cast<hsa_amd_queue_create_flag_t>(HSA_AMD_QUEUE_CREATE_SYSTEM_MEM);
    desc.engine.sdma.sdma_engine_id = HSA_AMD_SDMA_ENGINE_ID_ANY;
    return desc;
  };

  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), nullptr, 1),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 0),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);

  uint32_t cu_mask = 0x1;

  desc = make_valid_desc();
  desc.engine.compute.cu_mask_count = 1;
  desc.engine.compute.cu_mask = nullptr;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.engine.compute.cu_mask_count = 0;
  desc.engine.compute.cu_mask = &cu_mask;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.engine.compute.cu_mask_count = 1;
  desc.engine.compute.cu_mask = &cu_mask;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION + 1;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.queue_size_bytes = 0;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.queue_size_bytes = 3;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.queue_size_bytes = sizeof(hsa_kernel_dispatch_packet_t) / 2;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.engine.compute.type = static_cast<hsa_queue_type32_t>(HSA_QUEUE_TYPE_COOPERATIVE + 1);
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.priority = static_cast<hsa_amd_queue_priority_t>(UINT32_MAX);
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_desc();
  desc.reserved[0] = 1;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_sdma_desc();
  desc.engine.sdma.reserved[0] = 1;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), &desc, 1), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_EQ(desc.queue, nullptr);

  desc = make_valid_sdma_desc();
  EXPECT_EQ(hsa_amd_queue_create(*cpu_device(), &desc, 1), HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT_EQ(desc.queue, nullptr);

  hsa_amd_queue_create_desc_t descs[2] = {make_valid_desc(), make_valid_desc()};
  descs[1].queue_size_bytes = 3;
  EXPECT_EQ(hsa_amd_queue_create(*gpu_device1(), descs, 2),
            HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT_NE(descs[0].queue, nullptr);
  EXPECT_EQ(descs[1].queue, nullptr);
  ASSERT_SUCCESS(hsa_queue_destroy(descs[0].queue));
}
