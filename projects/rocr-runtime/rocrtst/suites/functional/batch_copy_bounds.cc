/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * SPDX-License-Identifier: MIT
 */

#include "suites/functional/batch_copy_bounds.h"

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "hsa/hsa.h"
#include "hsa/hsa_ext_amd.h"
#include "common/common.h"

namespace {

// Smallest per-entry size that still produces a distinguishable payload; the
// entry count is what each test varies.
constexpr size_t kEntryBytes = 64;

// v1's num_entries field cannot express anything past its own width, so this
// is the real ceiling for LINEAR, SWAP and the broadcast API maximum - not a
// policy choice. See hsa_amd_memory_copy_op_t::num_entries in hsa_ext_amd.h.
constexpr uint32_t kV1FieldWidthMax = std::numeric_limits<uint16_t>::max();
// v1's indirect forms have a tighter explicit bound than the 16-bit field
// width, so this is the one v1 bound with a real one-past-it to drive.
constexpr uint32_t kV1MaxIndirectEntries = 1024;

void Note(const std::string& text) { std::cout << "[   INFO   ] " << text << std::endl; }

std::string AgentName(hsa_agent_t agent) {
  char name[64] = {0};
  hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name);
  return std::string(name);
}

hsa_status_t CollectAgent(hsa_agent_t agent, void* data) {
  BatchCopyAgentSet* set = static_cast<BatchCopyAgentSet*>(data);
  hsa_device_type_t type;
  const hsa_status_t err = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (err != HSA_STATUS_SUCCESS) return err;
  if (type == HSA_DEVICE_TYPE_GPU) set->gpus.push_back(agent);
  if (type == HSA_DEVICE_TYPE_CPU) set->cpus.push_back(agent);
  return HSA_STATUS_SUCCESS;
}

// First allocatable global pool on this agent; fine_grained restricts to a
// fine-grained pool since the host side is read/written directly by the CPU.
hsa_amd_memory_pool_t FindPool(hsa_agent_t agent, bool fine_grained) {
  struct Query {
    bool fine_grained;
    hsa_amd_memory_pool_t pool;
  } query = {fine_grained, {0}};

  const hsa_status_t status = hsa_amd_agent_iterate_memory_pools(
      agent,
      [](hsa_amd_memory_pool_t p, void* data) {
        Query* q = static_cast<Query*>(data);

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

        if (q->fine_grained) {
          uint32_t flags = 0;
          if (hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) !=
                  HSA_STATUS_SUCCESS ||
              (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) == 0)
            return HSA_STATUS_SUCCESS;
        }

        q->pool = p;
        return HSA_STATUS_INFO_BREAK;
      },
      &query);

  EXPECT_TRUE(status == HSA_STATUS_SUCCESS || status == HSA_STATUS_INFO_BREAK)
      << "pool iteration failed on " << AgentName(agent) << " with status " << status;
  return query.pool;
}

// Owns a pool allocation across an early return from an ASSERT_*.
struct PoolAlloc {
  void* ptr = nullptr;
  PoolAlloc() = default;
  PoolAlloc(const PoolAlloc&) = delete;
  PoolAlloc& operator=(const PoolAlloc&) = delete;
  ~PoolAlloc() {
    if (ptr != nullptr) hsa_amd_memory_pool_free(ptr);
  }
  hsa_status_t Allocate(hsa_amd_memory_pool_t pool, size_t bytes) {
    return hsa_amd_memory_pool_allocate(pool, bytes, 0, &ptr);
  }
  // Give up ownership without freeing: used only when a copy may still be
  // in flight at the deadline, since freeing pages an engine is mid-write to
  // faults the device. Leaking is the smaller cost in an already-failing run.
  void Disown() { ptr = nullptr; }
};

struct ScopedSignal {
  hsa_signal_t signal = {0};
  ScopedSignal() = default;
  ScopedSignal(const ScopedSignal&) = delete;
  ScopedSignal& operator=(const ScopedSignal&) = delete;
  ~ScopedSignal() {
    if (signal.handle != 0) hsa_signal_destroy(signal);
  }
  hsa_status_t Create(hsa_signal_value_t initial) {
    return hsa_signal_create(initial, 0, nullptr, &signal);
  }
  // See PoolAlloc::Disown(). An outstanding copy still holds this as its
  // completion signal and will write it when it lands.
  void Disown() { signal.handle = 0; }
};

// Bound every device wait so a copy that never completes fails at a named call
// site instead of wedging the device. ROCRTST_WAIT_TIMEOUT_SEC overrides 60s.
uint64_t WaitTimeoutSeconds() {
  constexpr uint64_t kDefaultSeconds = 60;
  const char* env = std::getenv("ROCRTST_WAIT_TIMEOUT_SEC");
  if (env == nullptr) return kDefaultSeconds;
  errno = 0;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env, &end, 10);
  if (errno != 0 || end == env || *end != '\0' || parsed == 0) return kDefaultSeconds;
  return static_cast<uint64_t>(parsed);
}

uint64_t WaitTimeoutTicks() {
  uint64_t ticks_per_second = 0;
  if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &ticks_per_second) !=
          HSA_STATUS_SUCCESS ||
      ticks_per_second == 0)
    return UINT64_MAX;
  return ticks_per_second * WaitTimeoutSeconds();
}

hsa_signal_value_t WaitForValue(hsa_signal_t signal, hsa_signal_value_t want,
                                 uint64_t timeout_ticks) {
  uint64_t start = 0;
  const bool have_clock =
      hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &start) == HSA_STATUS_SUCCESS;
  while (true) {
    const hsa_signal_value_t value = hsa_signal_wait_scacquire(
        signal, HSA_SIGNAL_CONDITION_EQ, want, timeout_ticks, HSA_WAIT_STATE_BLOCKED);
    if (value == want) return value;
    if (!have_clock || timeout_ticks == UINT64_MAX) return value;
    uint64_t now = 0;
    if (hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &now) != HSA_STATUS_SUCCESS) return value;
    if (now - start >= timeout_ticks) return value;
  }
}

hsa_signal_value_t WaitForCompletion(hsa_signal_t signal, uint64_t timeout_ticks) {
  return WaitForValue(signal, 0, timeout_ticks);
}

hsa_amd_memory_copy_op_t NewOp(uint16_t type, hsa_signal_t completion) {
  hsa_amd_memory_copy_op_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION;
  op.type = type;
  op.completion_signal = completion;
  return op;
}

hsa_amd_memory_copy_op_v2_t NewOpV2(uint16_t type, hsa_signal_t completion) {
  hsa_amd_memory_copy_op_v2_t op;
  std::memset(&op, 0, sizeof(op));
  op.version = HSA_AMD_MEMORY_COPY_OP_V2_VERSION;
  op.type = type;
  op.completion_signal = completion;
  return op;
}

// Distinct per byte offset so a copy that lands the right number of bytes in
// the wrong entry is still caught.
void FillPattern(uint8_t* p, size_t n) {
  for (size_t i = 0; i < n; ++i) p[i] = static_cast<uint8_t>((i * 131u + (i >> 9)) & 0xff);
}

}  // namespace

void BatchCopyBounds::SetUp() {
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_init());
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_iterate_agents(CollectAgent, &agents_));
  // A run with no GPU is a broken environment, not a valid result, and a skip
  // would report as a pass.
  ASSERT_FALSE(agents_.gpus.empty()) << "no GPU agent on this system";
  ASSERT_FALSE(agents_.cpus.empty()) << "no CPU agent on this system";
  gpu_ = agents_.gpus.front();
  cpu_ = agents_.cpus.front();

  host_pool_ = FindPool(cpu_, /*fine_grained=*/true);
  device_pool_ = FindPool(gpu_, /*fine_grained=*/false);
  ASSERT_NE(0u, host_pool_.handle) << "no fine-grained host pool on " << AgentName(cpu_);
  ASSERT_NE(0u, device_pool_.handle) << "no allocatable pool on " << AgentName(gpu_);

  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MAJOR, &ext_major_));
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MINOR, &ext_minor_));
}

void BatchCopyBounds::TearDown() { EXPECT_EQ(HSA_STATUS_SUCCESS, hsa_shut_down()); }

void BatchCopyBounds::ExpectRejected(const hsa_amd_memory_copy_op_t& op, hsa_status_t want,
                                     const char* what) {
  EXPECT_EQ(want, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr)) << what;
}

void BatchCopyBounds::ExpectRejectedV2(const hsa_amd_memory_copy_op_v2_t& op, hsa_status_t want,
                                       const char* what) {
  EXPECT_EQ(want, hsa_amd_memory_async_batch_copy_v2(&op, 1, 0, nullptr, nullptr)) << what;
}

bool BatchCopyBounds::V2Available() const {
  const bool available = (ext_major_ > HSA_AMD_INTERFACE_VERSION_MAJOR) ||
                          (ext_major_ == HSA_AMD_INTERFACE_VERSION_MAJOR && ext_minor_ >= 44);
  if (!available) {
    std::string reason = AgentName(gpu_) + "'s runtime reports AMD extension interface " +
                          std::to_string(ext_major_) + "." + std::to_string(ext_minor_) +
                          ", below 1.44; the v2 batch copy entry point is not driven on this run";
    rocrtst::SkipCurrentTest(reason.c_str());
  }
  return available;
}

// v1's real ceiling is num_entries' own field width, not a separately
// checked value, so the destination is read back and compared byte for
// byte: a truncating implementation would still raise a correct-looking signal.
TEST_F(BatchCopyBounds, V1LinearAtFieldWidthMaxCopiesEveryEntry) {
  constexpr uint32_t kEntries = kV1FieldWidthMax;
  constexpr size_t kTotal = static_cast<size_t>(kEntries) * kEntryBytes;

  PoolAlloc host_src, host_check;
  PoolAlloc device_dst;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host_src.Allocate(host_pool_, kTotal));
  ASSERT_EQ(HSA_STATUS_SUCCESS, host_check.Allocate(host_pool_, kTotal));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device_dst.Allocate(device_pool_, kTotal));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host_src.ptr));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host_check.ptr));

  uint8_t* const src = static_cast<uint8_t*>(host_src.ptr);
  uint8_t* const check = static_cast<uint8_t*>(host_check.ptr);
  uint8_t* const dst = static_cast<uint8_t*>(device_dst.ptr);
  FillPattern(src, kTotal);
  std::memset(check, 0, kTotal);

  std::vector<void*> src_list(kEntries);
  std::vector<void*> dst_list(kEntries);
  std::vector<hsa_agent_t> dst_agents(kEntries, gpu_);
  std::vector<size_t> sizes(kEntries, kEntryBytes);
  for (uint32_t i = 0; i < kEntries; ++i) {
    src_list[i] = src + static_cast<size_t>(i) * kEntryBytes;
    dst_list[i] = dst + static_cast<size_t>(i) * kEntryBytes;
  }

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  op.num_entries = static_cast<uint16_t>(kEntries);
  op.src_list = src_list.data();
  op.src_agent = cpu_;
  op.dst_list = dst_list.data();
  op.dst_agent_list = dst_agents.data();
  op.size_list = sizes.data();

  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_memory_async_batch_copy(&op, 1, 0, nullptr))
      << "a linear batch of " << kEntries << " entries was refused at num_entries' own field "
      << "width - the field cannot even express a larger count";

  if (WaitForCompletion(done.signal, WaitTimeoutTicks()) != 0) {
    // The copy owns these buffers until it lands, and it has not landed.
    host_src.Disown();
    host_check.Disown();
    device_dst.Disown();
    done.Disown();
    FAIL() << "a linear batch of " << kEntries << " entries did not complete within "
           << WaitTimeoutSeconds() << " s";
  }

  ScopedSignal readback;
  ASSERT_EQ(HSA_STATUS_SUCCESS, readback.Create(1));
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_async_copy(check, cpu_, dst, gpu_, kTotal, 0, nullptr, readback.signal));
  if (WaitForCompletion(readback.signal, WaitTimeoutTicks()) != 0) {
    host_src.Disown();
    host_check.Disown();
    device_dst.Disown();
    readback.Disown();
    FAIL() << "the readback copy did not complete within " << WaitTimeoutSeconds() << " s";
  }

  ASSERT_EQ(0, std::memcmp(check, src, kTotal))
      << "a linear batch of " << kEntries << " entries did not copy every entry";
  Note("v1 linear multi copied " + std::to_string(kEntries) + " entries of " +
       std::to_string(kEntryBytes) + " bytes");
}

// v1's indirect forms are the one bound with a real one-past-it to drive
// (1025 still fits the 16-bit field). The same count is also driven through
// the linear form, which must fail for a different, named reason.
TEST_F(BatchCopyBounds, V1IndirectEntryCountAboveTheMaximumIsRejected) {
  constexpr uint32_t kOver = kV1MaxIndirectEntries + 1;
  static_assert(kOver <= std::numeric_limits<uint16_t>::max(),
                "the indirect bound has to leave room for one-past inside the 16-bit field");

  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  std::vector<void*> src_list(kOver, host.ptr);
  std::vector<void*> dst_list(kOver, device.ptr);
  std::vector<hsa_agent_t> dst_agents(kOver, gpu_);
  std::vector<size_t> sizes(kOver, kEntryBytes);

  // Last destination agent is deliberately invalid. The count check runs
  // before the per-entry agent check, so this is refused for the count; if
  // the bound were ever removed, INVALID_AGENT would catch the mismatch instead.
  std::vector<hsa_agent_t> bad_agents = dst_agents;
  bad_agents.back() = {0};

  const uint16_t indirect_types[] = {HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC,
                                     HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST,
                                     HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST};
  for (const uint16_t type : indirect_types) {
    hsa_amd_memory_copy_op_t op = NewOp(type, done.signal);
    op.num_entries = static_cast<uint16_t>(kOver);
    op.src_list = src_list.data();
    op.src_agent = gpu_;
    op.dst_list = dst_list.data();
    op.dst_agent_list = bad_agents.data();
    op.size_list = sizes.data();
    ExpectRejected(op, HSA_STATUS_ERROR_INVALID_ARGUMENT,
                   "indirect above the indirect maximum, type the loop is on");
  }

  // Same count through the linear form: INVALID_AGENT here means the count
  // was accepted and only the agent was refused, unlike the indirect form above.
  hsa_amd_memory_copy_op_t linear = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  linear.num_entries = static_cast<uint16_t>(kOver);
  linear.src_list = src_list.data();
  linear.src_agent = cpu_;
  linear.dst_list = dst_list.data();
  linear.dst_agent_list = bad_agents.data();
  linear.size_list = sizes.data();
  ExpectRejected(linear, HSA_STATUS_ERROR_INVALID_AGENT,
                 "the linear form accepts a count the indirect form refuses");

  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected batch decremented its completion signal";
}

// reserved1 must stay refused when non-zero so a later version can give
// those bytes a meaning; checked here for v1's single-element array.
TEST_F(BatchCopyBounds, V1ReservedFieldNonZeroIsRejected) {
  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  auto valid = [&]() {
    hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
    op.src = host.ptr;
    op.src_agent = cpu_;
    op.dst = device.ptr;
    op.dst_agent = gpu_;
    op.size = kEntryBytes;
    return op;
  };

  constexpr size_t kReservedElements = sizeof(decltype(hsa_amd_memory_copy_op_t::reserved1)) /
                                       sizeof(decltype(hsa_amd_memory_copy_op_t::reserved1[0]));
  for (size_t i = 0; i < kReservedElements; ++i) {
    hsa_amd_memory_copy_op_t op = valid();
    op.reserved1[i] = 1;
    ExpectRejected(op, HSA_STATUS_ERROR_INVALID_ARGUMENT,
                   "a reserved1 element the loop is on was set");
  }

  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected batch decremented its completion signal";
}

// An unrecognised version must be refused outright, not reinterpreted:
// v1's struct has never changed shape, so this checks the field is load-bearing.
TEST_F(BatchCopyBounds, V1WrongVersionIsRejected) {
  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  op.src = host.ptr;
  op.src_agent = cpu_;
  op.dst = device.ptr;
  op.dst_agent = gpu_;
  op.size = kEntryBytes;
  op.version = HSA_AMD_MEMORY_COPY_OP_VERSION + 1;
  ExpectRejected(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "a version the runtime does not recognise");

  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected batch decremented its completion signal";
}

// v2's LINEAR bound is HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES (262144), checked
// explicitly rather than by a field width since num_entries is a size_t here.
// As with the v1 case, the count has to actually move every entry.
TEST_F(BatchCopyBounds, V2LinearAtMaxEntriesCopiesEveryEntry) {
  if (!V2Available()) return;

  constexpr size_t kEntries = HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES;
  constexpr size_t kTotal = kEntries * kEntryBytes;

  PoolAlloc host_src, host_check;
  PoolAlloc device_dst;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host_src.Allocate(host_pool_, kTotal));
  ASSERT_EQ(HSA_STATUS_SUCCESS, host_check.Allocate(host_pool_, kTotal));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device_dst.Allocate(device_pool_, kTotal));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host_src.ptr));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host_check.ptr));

  uint8_t* const src = static_cast<uint8_t*>(host_src.ptr);
  uint8_t* const check = static_cast<uint8_t*>(host_check.ptr);
  uint8_t* const dst = static_cast<uint8_t*>(device_dst.ptr);
  FillPattern(src, kTotal);
  std::memset(check, 0, kTotal);

  std::vector<void*> src_list(kEntries);
  std::vector<void*> dst_list(kEntries);
  std::vector<hsa_agent_t> dst_agents(kEntries, gpu_);
  std::vector<size_t> sizes(kEntries, kEntryBytes);
  for (size_t i = 0; i < kEntries; ++i) {
    src_list[i] = src + i * kEntryBytes;
    dst_list[i] = dst + i * kEntryBytes;
  }

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  op.num_entries = kEntries;
  op.src_list = src_list.data();
  op.src_agent = cpu_;
  op.dst_list = dst_list.data();
  op.dst_agent_list = dst_agents.data();
  op.size_list = sizes.data();

  size_t fail_index = 0;
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_async_batch_copy_v2(&op, 1, 0, nullptr, &fail_index))
      << "a v2 linear batch of " << kEntries << " entries was refused at the documented maximum";

  if (WaitForCompletion(done.signal, WaitTimeoutTicks()) != 0) {
    host_src.Disown();
    host_check.Disown();
    device_dst.Disown();
    done.Disown();
    FAIL() << "a v2 linear batch of " << kEntries << " entries did not complete within "
           << WaitTimeoutSeconds() << " s";
  }

  ScopedSignal readback;
  ASSERT_EQ(HSA_STATUS_SUCCESS, readback.Create(1));
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_memory_async_copy(check, cpu_, dst, gpu_, kTotal, 0, nullptr, readback.signal));
  if (WaitForCompletion(readback.signal, WaitTimeoutTicks()) != 0) {
    host_src.Disown();
    host_check.Disown();
    device_dst.Disown();
    readback.Disown();
    FAIL() << "the readback copy did not complete within " << WaitTimeoutSeconds() << " s";
  }

  ASSERT_EQ(0, std::memcmp(check, src, kTotal))
      << "a v2 linear batch of " << kEntries << " entries did not copy every entry";
  Note("v2 linear multi copied " + std::to_string(kEntries) + " entries of " +
       std::to_string(kEntryBytes) + " bytes");
}

// One past the v2 maximum must be refused before anything is queued: the
// completion signal must stay at its initial value, or a caller's wait would hang.
TEST_F(BatchCopyBounds, V2LinearEntryCountAboveTheMaximumIsRejectedWithNothingStarted) {
  if (!V2Available()) return;

  constexpr size_t kOver = HSA_AMD_MEMORY_COPY_OP_V2_MAX_ENTRIES + 1;

  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  std::vector<void*> src_list(kOver, host.ptr);
  std::vector<void*> dst_list(kOver, device.ptr);
  std::vector<hsa_agent_t> dst_agents(kOver, gpu_);
  std::vector<size_t> sizes(kOver, kEntryBytes);

  // Last agent is invalid: the count bound (num_entries > MAX) is checked
  // before the per-entry agent loop, so this still returns INVALID_ARGUMENT
  // today; it only changes outcome if the bound is ever removed.
  std::vector<hsa_agent_t> bad_agents = dst_agents;
  bad_agents.back() = {0};

  hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  op.num_entries = kOver;
  op.src_list = src_list.data();
  op.src_agent = cpu_;
  op.dst_list = dst_list.data();
  op.dst_agent_list = bad_agents.data();
  op.size_list = sizes.data();

  constexpr size_t kSentinel = static_cast<size_t>(-1);
  size_t fail_index = kSentinel;
  EXPECT_EQ(HSA_STATUS_ERROR_INVALID_ARGUMENT,
            hsa_amd_memory_async_batch_copy_v2(&op, 1, 0, nullptr, &fail_index))
      << "a v2 linear batch one entry above the maximum was accepted";
  EXPECT_EQ(kSentinel, fail_index)
      << "fail_index was written for a validation error; it is written only for errors "
         "after validation has passed";
  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v2 batch decremented its completion signal before anything was queued";
}

// v2's BROADCAST bound stayed at v1's value (65535 destinations, the value
// HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS reports) even though
// num_entries widened to size_t.
TEST_F(BatchCopyBounds, V2BroadcastEntryCountAboveTheMaximumIsRejected) {
  if (!V2Available()) return;

  constexpr size_t kOver = static_cast<size_t>(std::numeric_limits<uint16_t>::max()) + 1;

  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  std::vector<void*> dst_list(kOver, device.ptr);
  std::vector<hsa_agent_t> dst_agents(kOver, gpu_);

  // Last agent is invalid: the count bound is checked before the per-entry
  // agent loop, so this still returns INVALID_ARGUMENT today; it only
  // changes outcome if the bound is ever removed.
  std::vector<hsa_agent_t> bad_agents = dst_agents;
  bad_agents.back() = {0};

  hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done.signal);
  op.num_entries = kOver;
  op.src = device.ptr;
  op.src_agent = gpu_;
  op.dst_list = dst_list.data();
  op.dst_agent_list = bad_agents.data();
  op.size = kEntryBytes;

  ExpectRejectedV2(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "v2 broadcast above the maximum");
  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v2 batch decremented its completion signal";
}

// v2's RECT bound also stayed at v1's value - the SDMA rect packet still
// counts rects in 16 bits - so num_entries above the uint16_t maximum is
// refused even though the field itself could hold it.
TEST_F(BatchCopyBounds, V2RectEntryCountAboveTheMaximumIsRejected) {
  if (!V2Available()) return;

  constexpr size_t kOver = static_cast<size_t>(std::numeric_limits<uint16_t>::max()) + 1;

  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  std::vector<hsa_amd_memory_copy_rect_ptr_t> rect_src(kOver), rect_dst(kOver);
  std::vector<hsa_dim3_t> ranges(kOver);
  std::vector<hsa_agent_t> dst_agents(kOver, gpu_);
  for (size_t i = 0; i < kOver; ++i) {
    std::memset(&rect_src[i], 0, sizeof(rect_src[i]));
    std::memset(&rect_dst[i], 0, sizeof(rect_dst[i]));
    rect_src[i].pitched_ptr.base = host.ptr;
    rect_src[i].pitched_ptr.pitch = kEntryBytes;
    rect_src[i].pitched_ptr.slice = kEntryBytes;
    rect_dst[i].pitched_ptr.base = device.ptr;
    rect_dst[i].pitched_ptr.pitch = kEntryBytes;
    rect_dst[i].pitched_ptr.slice = kEntryBytes;
    ranges[i] = {1, 1, 1};
  }

  // Last agent is invalid: the count bound is checked before the per-entry
  // agent loop, so this still returns INVALID_ARGUMENT today; it only
  // changes outcome if the bound is ever removed.
  std::vector<hsa_agent_t> bad_agents = dst_agents;
  bad_agents.back() = {0};

  hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_RECT, done.signal);
  op.num_entries = kOver;
  op.rect_src = rect_src.data();
  op.src_agent = cpu_;
  op.rect_dst = rect_dst.data();
  op.dst_agent_list = bad_agents.data();
  op.range_list = ranges.data();

  ExpectRejectedV2(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "v2 rect above the maximum");
  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v2 batch decremented its completion signal";
}

// A submission-time failure (fail_index set after validation passes) must
// leave every op before fail_index completed and the rest untouched. op[0]
// is a normal linear copy; op[1] is a rect the SDMA builder rejects.
TEST_F(BatchCopyBounds, V2FailIndexNamesTheRejectedOpAndEarlierOpsComplete) {
  if (!V2Available()) return;

  constexpr size_t kPitch = (size_t(1) << 20) + 4;
  constexpr size_t kRectBytes = 4 * kPitch;

  PoolAlloc host, device, rect_src_buf, rect_dst_buf;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, rect_src_buf.Allocate(host_pool_, kRectBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, rect_dst_buf.Allocate(device_pool_, kRectBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));
  ASSERT_EQ(HSA_STATUS_SUCCESS,
            hsa_amd_agents_allow_access(1, &gpu_, nullptr, rect_src_buf.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(2));

  hsa_amd_memory_copy_op_v2_t ops[2];
  ops[0] = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  ops[0].src = host.ptr;
  ops[0].src_agent = cpu_;
  ops[0].dst = device.ptr;
  ops[0].dst_agent = gpu_;
  ops[0].size = kEntryBytes;

  hsa_amd_memory_copy_rect_ptr_t rsrc, rdst;
  std::memset(&rsrc, 0, sizeof(rsrc));
  std::memset(&rdst, 0, sizeof(rdst));
  rsrc.pitched_ptr.base = rect_src_buf.ptr;
  rsrc.pitched_ptr.pitch = kPitch;
  rsrc.pitched_ptr.slice = 2 * kPitch;
  rdst.pitched_ptr.base = rect_dst_buf.ptr;
  rdst.pitched_ptr.pitch = kPitch;
  rdst.pitched_ptr.slice = 2 * kPitch;
  // range.y > 1 and range.z > 1 with rows not packed keep the pitch in the rect packet, and a
  // 1-byte-wide range forces 1-byte elements, so a (1<<20)+4 pitch exceeds the packet pitch
  // field on every GFX and the SDMA rect builder rejects the op.
  hsa_dim3_t range = {1, 2, 2};
  hsa_agent_t rect_dst_agent = gpu_;

  ops[1] = NewOpV2(HSA_AMD_MEMORY_COPY_OP_RECT, done.signal);
  ops[1].num_entries = 1;
  ops[1].rect_src = &rsrc;
  ops[1].src_agent = cpu_;
  ops[1].rect_dst = &rdst;
  ops[1].dst_agent_list = &rect_dst_agent;
  ops[1].range_list = &range;

  size_t fail_index = static_cast<size_t>(-1);
  const hsa_status_t status = hsa_amd_memory_async_batch_copy_v2(ops, 2, 0, nullptr, &fail_index);
  // INVALID_ARGUMENT from the SDMA rect builder or the SDMA=0 fallback; OUT_OF_RESOURCES where
  // the agent's host-to-device blit is not SDMA (FULL-profile APU nodes, or no SDMA queue left).
  EXPECT_TRUE(status == HSA_STATUS_ERROR_INVALID_ARGUMENT ||
              status == HSA_STATUS_ERROR_OUT_OF_RESOURCES)
      << "a batch with op[1]'s oversized rect pitch was not refused at submission (status "
      << status << ")";
  EXPECT_EQ(1u, fail_index) << "fail_index did not name the rejected rect op";

  // Wait for every op the runtime reports queued, whatever the outcome, before the buffers
  // are freed; an unknown count or a missed deadline leaks them instead.
  const size_t queued = (status == HSA_STATUS_SUCCESS) ? 2 : fail_index;
  const hsa_signal_value_t want = static_cast<hsa_signal_value_t>(2 - queued);
  const hsa_signal_value_t v = WaitForValue(done.signal, want, WaitTimeoutTicks());

  if (v != want) {
    host.Disown();
    device.Disown();
    rect_src_buf.Disown();
    rect_dst_buf.Disown();
    done.Disown();
    FAIL() << "completion signal at " << v << " with " << queued << " op(s) reported queued; "
           << "buffers leaked rather than freed under a possibly running copy";
  }
  EXPECT_EQ(1, v) << "completion signal did not settle at 1 (op[0] done, op[1] never queued)";
}

// v2's reserved1 grew from one element to four; every element is still
// refusable for the same reason v1's is.
TEST_F(BatchCopyBounds, V2ReservedFieldNonZeroIsRejected) {
  if (!V2Available()) return;

  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  auto valid = [&]() {
    hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
    op.src = host.ptr;
    op.src_agent = cpu_;
    op.dst = device.ptr;
    op.dst_agent = gpu_;
    op.size = kEntryBytes;
    return op;
  };

  constexpr size_t kReservedElements = sizeof(decltype(hsa_amd_memory_copy_op_v2_t::reserved1)) /
                                       sizeof(decltype(hsa_amd_memory_copy_op_v2_t::reserved1[0]));
  for (size_t i = 0; i < kReservedElements; ++i) {
    hsa_amd_memory_copy_op_v2_t op = valid();
    op.reserved1[i] = 1;
    ExpectRejectedV2(op, HSA_STATUS_ERROR_INVALID_ARGUMENT,
                     "a v2 reserved1 element the loop is on was set");
  }

  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v2 batch decremented its completion signal";
}

// Same check as V1WrongVersionIsRejected, but V2_VERSION is an independent
// counter from v1's version field.
TEST_F(BatchCopyBounds, V2WrongVersionIsRejected) {
  if (!V2Available()) return;

  PoolAlloc host, device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, host.Allocate(host_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));
  ASSERT_EQ(HSA_STATUS_SUCCESS, hsa_amd_agents_allow_access(1, &gpu_, nullptr, host.ptr));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR, done.signal);
  op.src = host.ptr;
  op.src_agent = cpu_;
  op.dst = device.ptr;
  op.dst_agent = gpu_;
  op.size = kEntryBytes;
  op.version = HSA_AMD_MEMORY_COPY_OP_V2_VERSION + 1;
  ExpectRejectedV2(op, HSA_STATUS_ERROR_INVALID_ARGUMENT,
                   "a v2 version the runtime does not recognise");

  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v2 batch decremented its completion signal";
}

// A zero-sized broadcast is refused at validation on both entry points, as the
// other copy types are, so the outcome does not depend on the selected engine.
TEST_F(BatchCopyBounds, V1BroadcastZeroSizeIsRejected) {
  PoolAlloc device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  void* dst_list[1] = {device.ptr};
  hsa_agent_t dst_agents[1] = {gpu_};

  hsa_amd_memory_copy_op_t op = NewOp(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done.signal);
  op.num_entries = 1;
  op.src = device.ptr;
  op.src_agent = gpu_;
  op.dst_list = dst_list;
  op.dst_agent_list = dst_agents;
  op.size = 0;

  ExpectRejected(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "v1 zero-sized broadcast");
  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v1 batch decremented its completion signal";
}

TEST_F(BatchCopyBounds, V2BroadcastZeroSizeIsRejected) {
  if (!V2Available()) return;

  PoolAlloc device;
  ASSERT_EQ(HSA_STATUS_SUCCESS, device.Allocate(device_pool_, kEntryBytes));

  ScopedSignal done;
  ASSERT_EQ(HSA_STATUS_SUCCESS, done.Create(1));

  void* dst_list[1] = {device.ptr};
  hsa_agent_t dst_agents[1] = {gpu_};

  hsa_amd_memory_copy_op_v2_t op = NewOpV2(HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST, done.signal);
  op.num_entries = 1;
  op.src = device.ptr;
  op.src_agent = gpu_;
  op.dst_list = dst_list;
  op.dst_agent_list = dst_agents;
  op.size = 0;

  ExpectRejectedV2(op, HSA_STATUS_ERROR_INVALID_ARGUMENT, "v2 zero-sized broadcast");
  EXPECT_EQ(1, hsa_signal_load_scacquire(done.signal))
      << "a rejected v2 batch decremented its completion signal";
}
