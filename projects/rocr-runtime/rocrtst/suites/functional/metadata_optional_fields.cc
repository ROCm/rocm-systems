/*
 * Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/metadata_optional_fields.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <thread>

#include "common/base_rocr_utils.h"
#include "common/common.h"
#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"

namespace {

#ifdef ROCRTST_EMULATOR_BUILD
constexpr uint32_t kNumBufferElements = 4;
#else
constexpr uint32_t kNumBufferElements = 256;
#endif

constexpr int kIterations = 5;
#ifdef ROCRTST_EMULATOR_BUILD
// Emulated CP packet processing and kernel execution are far slower than hardware
constexpr uint64_t kInterruptTimeoutMs = 120000;
constexpr uint64_t kCompletionTimeoutMs = 600000;
#else
// The completion interrupt is expected within this time of the packet being released
constexpr uint64_t kInterruptTimeoutMs = 2000;
constexpr uint64_t kCompletionTimeoutMs = 10000;
#endif
constexpr auto kInterruptWakeLimit = std::chrono::milliseconds(kInterruptTimeoutMs / 2);
// A blocked InterruptSignal wait spins for 200 us before it sleeps on its event. Submit the packet
// well after that, so the waiter can only be woken by the interrupt.
constexpr auto kWaiterSleepDelay = std::chrono::milliseconds(20);

const char* FieldName(MetadataOptionalFields::EmptyField field) {
  switch (field) {
    case MetadataOptionalFields::EmptyField::kNone:
      return "no empty field";
    case MetadataOptionalFields::EmptyField::kEventId:
      return "empty event_id";
    case MetadataOptionalFields::EmptyField::kKernelDescriptor:
      return "empty kernel_descriptor";
    case MetadataOptionalFields::EmptyField::kKernargPreload:
      return "empty kernarg preload";
    case MetadataOptionalFields::EmptyField::kAll:
      return "all fields empty";
  }
  return "";
}

// Writes the header of a metadata packet's four 64-byte lines. The header is the same dword in
// each of them, and must be written before the AQL packet's header.
template <class MetadataPacket>
void SetMetadataHeaders(uint32_t header, MetadataPacket* packet) {
  packet->header0 = header;
  packet->header1 = header;
  packet->header2 = header;
  packet->header3 = header;
}

// Atomically publishes the AQL packet: header in the low 16 bits and setup in the high 16 bits
void PublishAqlPacket(uint16_t header, uint16_t setup, void* queue_packet) {
  __atomic_store_n(reinterpret_cast<uint32_t*>(queue_packet),
                   static_cast<uint32_t>(header) | (static_cast<uint32_t>(setup) << 16),
                   __ATOMIC_RELEASE);
}

bool VerifyResult(const uint32_t* result, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    if (result[i] != i * i) return false;
  }
  return true;
}

}  // namespace

MetadataOptionalFields::MetadataOptionalFields(void) : TestBase() {
  set_num_iteration(kIterations);
  set_title("  *** Metadata Prefetch Optional Fields Tests ***");
  set_description(
      "  *** Submits packets whose metadata prefetch packet leaves one field empty, and checks "
      "the packet still completes and its completion interrupt is delivered ***");
  set_kernel_file_name("test_case_template_kernels_argpreload.hsaco");
  set_kernel_name("square");
}

MetadataOptionalFields::~MetadataOptionalFields(void) {}

void MetadataOptionalFields::SetUp(void) {
  // The completion interrupt needs InterruptSignal, which needs HSA_ENABLE_INTERRUPT
  set_enable_interrupt(true);
  TestBase::SetUp();
  if (test_skipped_) return;

  ASSERT_SUCCESS(rocrtst::SetDefaultAgents(this));
  hsa_agent_t* gpu_dev = gpu_device1();
  ASSERT_SUCCESS(rocrtst::SetPoolsTypical(this));

  hsa_queue_t* queue = nullptr;
  ASSERT_SUCCESS(rocrtst::CreateQueue(*gpu_dev, &queue));
  ASSERT_NE(queue, nullptr);
  set_main_queue(queue);

  hsa_status_t err = rocrtst::EnableMetadataPrefetch(this, queue);
  if (err == HSA_STATUS_ERROR_INVALID_QUEUE) {
    markAsSkip();
    std::cout << "Test not applicable as GPU does not support metadata prefetch. Skipping."
              << std::endl;
    return;
  }
  ASSERT_EQ(HSA_STATUS_SUCCESS, err);

  ASSERT_SUCCESS(hsa_amd_queue_get_info(
      queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_BARRIER_PKT_VERSION_MAJOR,
      &barrier_version_major_));
  ASSERT_SUCCESS(hsa_amd_queue_get_info(
      queue, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_BARRIER_PKT_VERSION_MINOR,
      &barrier_version_minor_));

  uint64_t timestamp_frequency = 0;
  ASSERT_SUCCESS(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &timestamp_frequency));
  timeout_ticks_ = timestamp_frequency * kInterruptTimeoutMs / 1000;

  ASSERT_SUCCESS(rocrtst::LoadKernelFromObjFile(this, gpu_dev));
  ASSERT_SUCCESS(rocrtst::InitializeAQLPacket(this, &aql()));

  const hsa_agent_t agents[2] = {*gpu_device1(), *cpu_device()};
  const size_t buffer_bytes = kNumBufferElements * sizeof(uint32_t);
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(cpu_pool(), buffer_bytes, 0, &src_buffer_));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, agents, nullptr, src_buffer_));
  for (uint32_t i = 0; i < kNumBufferElements; ++i) {
    static_cast<uint32_t*>(src_buffer_)[i] = i;
  }
  ASSERT_SUCCESS(hsa_amd_memory_pool_allocate(cpu_pool(), buffer_bytes, 0, &dst_buffer_));
  ASSERT_SUCCESS(hsa_amd_agents_allow_access(2, agents, nullptr, dst_buffer_));

  // Kernel arguments of the "square" kernel (OpenCL argument layout)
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
  } local_args = {};
  local_args.dstArray = static_cast<uint32_t*>(dst_buffer_);
  local_args.srcArray = static_cast<uint32_t*>(src_buffer_);
  local_args.size = kNumBufferElements;
  ASSERT_SUCCESS(rocrtst::AllocAndSetKernArgs(this, &local_args, sizeof(local_args)));

  aql().workgroup_size_x = kNumBufferElements;
  aql().grid_size_x = kNumBufferElements;

  // Fill every field of the metadata packet, from the same state as the AQL packet
  std::memset(&metadata_prefetch(), 0, sizeof(metadata_prefetch()));
  ASSERT_SUCCESS(
      rocrtst::InitializeMetadataPrefetchPacket(this, &local_args, &aql(), &metadata_prefetch()));
  full_metadata_ = metadata_prefetch();
  // A signal without a KFD event reports event_id 0. Its blocked wait polls, so the subtests
  // would pass without the completion interrupt they are meant to exercise.
  ASSERT_NE(0u, full_metadata_.event_id)
      << "The completion signal has no event; HSA_ENABLE_INTERRUPT is not in effect";
}

void MetadataOptionalFields::Run(void) {
  if (Skip()) return;
  TestBase::Run();
}

void MetadataOptionalFields::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void MetadataOptionalFields::DisplayResults(void) const {
  if (Skip()) return;
  TestBase::DisplayResults();
}

void MetadataOptionalFields::Close(void) {
  if (!Skip()) {
    // SetUp() may have stopped before allocating the buffers
    if (src_buffer_ != nullptr) {
      EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(src_buffer_));
    }
    if (dst_buffer_ != nullptr) {
      EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_pool_free(dst_buffer_));
    }
  }
  TestBase::Close();
}

void MetadataOptionalFields::ClearField(EmptyField field,
                                        hsa_amd_metadata_kernel_dispatch_packet_t* metadata) {
  switch (field) {
    case EmptyField::kNone:
      break;
    case EmptyField::kEventId:
      metadata->event_id = 0;
      break;
    case EmptyField::kKernelDescriptor:
      // Includes the descriptor's kernarg preload length and offset
      std::memset(&metadata->kernel_descriptor, 0, sizeof(metadata->kernel_descriptor));
      break;
    case EmptyField::kKernargPreload:
      metadata->kernel_descriptor.kernarg_preload.length = 0;
      metadata->kernel_descriptor.kernarg_preload.offset = 0;
      std::memset(metadata->kernarg_preload_0_14, 0, sizeof(metadata->kernarg_preload_0_14));
      std::memset(metadata->kernarg_preload_15_29, 0, sizeof(metadata->kernarg_preload_15_29));
      std::memset(metadata->kernarg_preload_30_31, 0, sizeof(metadata->kernarg_preload_30_31));
      break;
    case EmptyField::kAll:
      std::memset(metadata, 0, sizeof(*metadata));
      break;
  }
}

bool MetadataOptionalFields::MetadataConsumed(
    const hsa_amd_metadata_kernel_dispatch_packet_t* packet) {
  return packet->header0 == HSA_PACKET_TYPE_INVALID && packet->header1 == HSA_PACKET_TYPE_INVALID &&
         packet->header2 == HSA_PACKET_TYPE_INVALID && packet->header3 == HSA_PACKET_TYPE_INVALID;
}

bool MetadataOptionalFields::WaitForInterrupt(hsa_signal_t signal,
                                              const std::function<void()>& submit) {
  std::atomic<bool> waiter_started{false};
  bool woke = false;
  std::thread waiter([&] {
    waiter_started = true;
    // A wait that times out still reads the signal's value, so it too can return a satisfied
    // value; only a wake well before the timeout shows the interrupt arrived
    const auto start = std::chrono::steady_clock::now();
    const hsa_signal_value_t value = hsa_signal_wait_scacquire(
        signal, HSA_SIGNAL_CONDITION_LT, 1, timeout_ticks_, HSA_WAIT_STATE_BLOCKED);
    woke = value < 1 && std::chrono::steady_clock::now() - start < kInterruptWakeLimit;
  });
  while (!waiter_started) std::this_thread::yield();
  std::this_thread::sleep_for(kWaiterSleepDelay);
  submit();
  waiter.join();

  if (!woke) {
    // Tell a missed interrupt from work that never ran: the signal's value is still updated
    const uint64_t completion_ticks = timeout_ticks_ / kInterruptTimeoutMs * kCompletionTimeoutMs;
    EXPECT_LT(hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, completion_ticks,
                                        HSA_WAIT_STATE_ACTIVE),
              1)
        << "The packet did not complete";
  }
  return woke;
}

void MetadataOptionalFields::DispatchWithEmptyField(EmptyField field) {
  // RunCustomTestProlog() does not check for a fatal failure in SetUp()
  if (Skip() || ::testing::Test::HasFatalFailure()) return;
  std::cout << "  *** Kernel dispatch metadata packet, " << FieldName(field) << " ***" << std::endl;

  hsa_queue_t* queue = main_queue();
  hsa_amd_metadata_kernel_dispatch_packet_t metadata = full_metadata_;
  ClearField(field, &metadata);

  uint32_t aql_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  aql_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  aql_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;

  uint32_t metadata_header = HSA_PACKET_TYPE_KERNEL_DISPATCH;
  metadata_header |= metadata_prefetch_dispatch_version_major()
                     << HSA_AMD_METADATA_PACKET_HEADER_VERSION_MAJOR;
  metadata_header |= metadata_prefetch_dispatch_version_minor()
                     << HSA_AMD_METADATA_PACKET_HEADER_VERSION_MINOR;

  for (int i = 0; i < kIterations; ++i) {
    std::memset(dst_buffer_, 0xFF, kNumBufferElements * sizeof(uint32_t));
    hsa_signal_store_screlease(aql().completion_signal, 1);

    hsa_amd_metadata_kernel_dispatch_packet_t* queue_metadata = nullptr;
    auto submit = [&] {
      uint64_t index = 0;
      hsa_kernel_dispatch_packet_t* queue_aql = WriteAQLToQueue(this, &index);
      queue_metadata = reinterpret_cast<hsa_amd_metadata_kernel_dispatch_packet_t*>(
                           metadata_prefetch_queue_base()) +
                       (index & (queue->size - 1));
      std::memcpy(queue_metadata, &metadata, sizeof(metadata));
      // The metadata header must be valid before the AQL header; neither needs to be atomic
      SetMetadataHeaders(metadata_header, queue_metadata);
      PublishAqlPacket(aql_header, aql().setup, queue_aql);
      hsa_signal_store_screlease(queue->doorbell_signal, index);
    };

    const bool interrupted = WaitForInterrupt(aql().completion_signal, submit);
    EXPECT_TRUE(interrupted) << "Completion interrupt not delivered within " << kInterruptTimeoutMs
                             << " ms, iteration " << i << ", " << FieldName(field);
    EXPECT_TRUE(VerifyResult(static_cast<const uint32_t*>(dst_buffer_), kNumBufferElements))
        << "Wrong kernel output, iteration " << i << ", " << FieldName(field);
    if (queue_metadata != nullptr) {
      EXPECT_TRUE(MetadataConsumed(queue_metadata))
          << "Metadata packet not consumed, iteration " << i << ", " << FieldName(field);
    }
    // A missed interrupt leaves the same result on every iteration
    if (!interrupted) break;
  }
}

void MetadataOptionalFields::BarrierWithEmptyField(EmptyField field) {
  if (Skip() || ::testing::Test::HasFatalFailure()) return;
  ASSERT_TRUE(field == EmptyField::kNone || field == EmptyField::kEventId);
  std::cout << "  *** Barrier-AND metadata packet, " << FieldName(field) << " ***" << std::endl;

  hsa_queue_t* queue = main_queue();
  const uint32_t queue_mask = queue->size - 1;

  hsa_signal_t signal = {0};
  ASSERT_SUCCESS(hsa_signal_create(1, 0, nullptr, &signal));
  uint32_t event_id = 0;
  ASSERT_SUCCESS(hsa_amd_signal_get_event_id(signal, &event_id));
  ASSERT_NE(0u, event_id)
      << "The completion signal has no event; HSA_ENABLE_INTERRUPT is not in effect";

  uint32_t metadata_header = HSA_PACKET_TYPE_BARRIER_AND;
  metadata_header |= barrier_version_major_ << HSA_AMD_METADATA_PACKET_HEADER_VERSION_MAJOR;
  metadata_header |= barrier_version_minor_ << HSA_AMD_METADATA_PACKET_HEADER_VERSION_MINOR;

  uint16_t barrier_header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE;
  barrier_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_ACQUIRE_FENCE_SCOPE;
  barrier_header |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_RELEASE_FENCE_SCOPE;

  for (int i = 0; i < kIterations; ++i) {
    hsa_signal_store_screlease(signal, 1);

    auto submit = [&] {
      hsa_barrier_and_packet_t barrier = {};
      barrier.completion_signal = signal;

      const uint64_t index = hsa_queue_add_write_index_scacq_screl(queue, 1);
      while (index - hsa_queue_load_read_index_scacquire(queue) >= queue->size) {
      }
      auto* queue_barrier = reinterpret_cast<hsa_barrier_and_packet_t*>(queue->base_address) +
                            (index & queue_mask);
      auto* queue_metadata =
          reinterpret_cast<hsa_amd_metadata_barrier_packet_t*>(metadata_prefetch_queue_base()) +
          (index & queue_mask);

      std::memset(queue_metadata, 0, sizeof(*queue_metadata));
      queue_metadata->event_id = field == EmptyField::kEventId ? 0 : event_id;
      SetMetadataHeaders(metadata_header, queue_metadata);

      // The CP may read the slot as soon as the header is valid, so the header goes last
      std::memcpy(reinterpret_cast<uint8_t*>(queue_barrier) + sizeof(uint32_t),
                  reinterpret_cast<const uint8_t*>(&barrier) + sizeof(uint32_t),
                  sizeof(barrier) - sizeof(uint32_t));
      PublishAqlPacket(barrier_header, 0, queue_barrier);
      hsa_signal_store_screlease(queue->doorbell_signal, index);
    };

    const bool interrupted = WaitForInterrupt(signal, submit);
    EXPECT_TRUE(interrupted) << "Completion interrupt not delivered within " << kInterruptTimeoutMs
                             << " ms, iteration " << i << ", " << FieldName(field);
    if (!interrupted) break;
  }
  EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_signal_destroy(signal));
}
