/*
Copyright (c) 2026 - present Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// ~RdcMetricFetcherImpl() stops the fetcher's worker thread. It stored the stop
// flag without the worker's mutex, so a worker that had checked the flag but not
// yet started to wait missed the wake-up, and the destructor waited for it
// forever. rdcd and embedded RDC destroy their fetcher when they stop.
//
// librdc cannot be loaded without a GPU (it initializes amdsmi when loaded), so
// this binary builds the metric fetcher itself. Building and destroying a
// fetcher makes no amdsmi calls. The amdsmi calls the other tests reach are
// replaced by the fakes below; the binary links libamd_smi only for the calls
// no test makes.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>  // NOLINT(build/c++11)
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "rdc/rdc.h"
#include "rdc_lib/impl/RdcMetricFetcherImpl.h"
#include "rdc_lib/impl/SmiUtils.h"

// Several threads build and destroy fetchers at once, which hits that window
// within seconds. If the destructor can hang again, this test hangs until the
// ctest or CI runner timeout stops it.
TEST(MetricFetcherLifetimeTest, DestroyingFetchersDoesNotHang) {
  constexpr int kThreads = 16;
  constexpr int kFetchersPerThread = 1000;

  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([] {
      for (int f = 0; f < kFetchersPerThread; f++) {
        amd::rdc::RdcMetricFetcherImpl fetcher;
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

// RDC_FI_GPU_MEMORY_CUR_BANDWIDTH. Without an instantaneous memory activity, rdcd
// derives the activity from the memory-activity accumulator of two samples. The
// bandwidth is then N/A without a rate: for the first sample, and when firmware
// time stalled or went back, the accumulator went back, or more than 60 s passed.
namespace {

// The GPU, alone on the only socket unless a test lists more. Its processor handle points here.
struct FakeGpu {
  amdsmi_gpu_metrics_t metrics;
  amdsmi_vram_info_t vram_info;
};
FakeGpu g_gpu;
int g_socket;
int g_placeholder;                 // a processor whose type AMD SMI cannot report
bool g_with_placeholder = false;   // listed after the GPU: the GPU table retries at every use
int g_listings = 0;                // listings of the sockets so far
int g_gpu_listed_until = INT_MAX;  // the listing from which on the GPU is no longer listed
FakeGpu g_more_gpus[3];            // GPUs 1 to 3, on the same socket
int g_more_gpus_listed = 0;        // how many of them are listed after the GPU

constexpr uint64_t kFirmwareMs = 100000;  // firmware timestamps are in 10 ns units

class MemoryBandwidthTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_gpu = {};
    g_gpu.metrics.average_umc_activity = std::numeric_limits<uint16_t>::max();
    g_gpu.metrics.firmware_timestamp = 1000 * kFirmwareMs;
    g_gpu.metrics.mem_activity_acc = 1000;
    g_gpu.vram_info.vram_max_bandwidth = 2000;
    amd::rdc::reset_flat_gpu_table();
  }

  rdc_status_t fetch(rdc_field_value* value) {
    *value = {};
    return fetcher_.fetch_smi_field(0, RDC_FI_GPU_MEMORY_CUR_BANDWIDTH, value);
  }

  // Fetches a first sample, which has no rate yet, then one at firmware_ms with
  // the accumulator at mem_activity_acc.
  rdc_status_t fetch_second(uint64_t firmware_ms, uint64_t mem_activity_acc,
                            rdc_field_value* value) {
    rdc_field_value first;
    EXPECT_EQ(fetch(&first), RDC_ST_SMI_ERROR);
    EXPECT_EQ(first.status, RDC_ST_NOT_SUPPORTED);
    g_gpu.metrics.firmware_timestamp = firmware_ms * kFirmwareMs;
    g_gpu.metrics.mem_activity_acc = mem_activity_acc;
    return fetch(value);
  }

  amd::rdc::RdcMetricFetcherImpl fetcher_;
};

}  // namespace

// Fakes for the amdsmi calls the tests reach.
amdsmi_status_t amdsmi_get_socket_handles(uint32_t* socket_count,
                                          amdsmi_socket_handle* socket_handles) {
  if (socket_handles != nullptr && *socket_count > 0) {
    socket_handles[0] = &g_socket;
    g_listings++;
  }
  *socket_count = 1;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_processor_handles(amdsmi_socket_handle, uint32_t* processor_count,
                                             amdsmi_processor_handle* processor_handles) {
  std::vector<amdsmi_processor_handle> listed;
  if (g_listings < g_gpu_listed_until) {
    listed.push_back(&g_gpu);
  }
  for (int g = 0; g < g_more_gpus_listed; g++) {
    listed.push_back(&g_more_gpus[g]);
  }
  if (g_with_placeholder) {
    listed.push_back(&g_placeholder);
  }
  if (processor_handles != nullptr) {
    for (uint32_t p = 0; p < *processor_count && p < listed.size(); p++) {
      processor_handles[p] = listed[p];
    }
  }
  *processor_count = static_cast<uint32_t>(listed.size());
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_processor_type(amdsmi_processor_handle processor_handle,
                                          amdsmi_processor_type_t* processor_type) {
  if (processor_handle == &g_placeholder) {
    return AMDSMI_STATUS_UNKNOWN_ERROR;
  }
  *processor_type = AMDSMI_PROCESSOR_TYPE_AMD_GPU;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_metrics_info(amdsmi_processor_handle processor_handle,
                                            amdsmi_gpu_metrics_t* pgpu_metrics) {
  *pgpu_metrics = static_cast<FakeGpu*>(processor_handle)->metrics;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_vram_info(amdsmi_processor_handle processor_handle,
                                         amdsmi_vram_info_t* info) {
  *info = static_cast<FakeGpu*>(processor_handle)->vram_info;
  return AMDSMI_STATUS_SUCCESS;
}

// The accumulator grows by the activity percentage every firmware millisecond.
TEST_F(MemoryBandwidthTest, ReportsTheAccumulatorRate) {
  rdc_field_value value;
  EXPECT_EQ(fetch_second(2000, 1000 + 25 * 1000, &value), RDC_ST_OK);  // 25% for 1 s
  EXPECT_EQ(value.status, RDC_ST_OK);
  EXPECT_EQ(value.value.l_int, 500);
}

TEST_F(MemoryBandwidthTest, ReportsZeroWithoutMemoryTraffic) {
  rdc_field_value value;
  EXPECT_EQ(fetch_second(2000, 1000, &value), RDC_ST_OK);
  EXPECT_EQ(value.status, RDC_ST_OK);
  EXPECT_EQ(value.value.l_int, 0);
}

// With an instantaneous memory activity, a first sample has a bandwidth too.
TEST_F(MemoryBandwidthTest, ReportsTheInstantaneousActivity) {
  g_gpu.metrics.average_umc_activity = 40;
  rdc_field_value value;
  EXPECT_EQ(fetch(&value), RDC_ST_OK);
  EXPECT_EQ(value.status, RDC_ST_OK);
  EXPECT_EQ(value.value.l_int, 800);  // 40% of 2000
}

TEST_F(MemoryBandwidthTest, NotAvailableWhenFirmwareTimeStalls) {
  rdc_field_value value;
  EXPECT_EQ(fetch_second(1000, 1000, &value), RDC_ST_SMI_ERROR);
  EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
}

TEST_F(MemoryBandwidthTest, NotAvailableWhenFirmwareTimeGoesBack) {
  rdc_field_value value;
  EXPECT_EQ(fetch_second(900, 2000, &value), RDC_ST_SMI_ERROR);
  EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
}

TEST_F(MemoryBandwidthTest, NotAvailableWhenTheAccumulatorGoesBack) {
  rdc_field_value value;
  EXPECT_EQ(fetch_second(2000, 0, &value), RDC_ST_SMI_ERROR);
  EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
}

// amd-smi copies the accumulator from a 32-bit driver field, where UINT32_MAX means not
// available. That value never changes: taken as data, it gave a rate of 0 from the second
// sample on, and so a bandwidth of 0 for a GPU without an instantaneous activity.
TEST_F(MemoryBandwidthTest, NotAvailableWhenTheAccumulatorIsTheThirtyTwoBitMarker) {
  const uint64_t marker = std::numeric_limits<uint32_t>::max();
  g_gpu.metrics.mem_activity_acc = marker;
  rdc_field_value value;
  EXPECT_EQ(fetch_second(2000, marker, &value), RDC_ST_SMI_ERROR);
  EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
  EXPECT_EQ(value.value.l_int, 0);
}

// The ECC getters look the GPU up again after fetch_smi_field() did. A GPU that is no longer
// listed in between reads as not found, which the getter returns instead of calling AMD SMI
// with no handle.
class EccLookupTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_with_placeholder = true;
    amd::rdc::set_flat_gpu_table_retry_period(std::chrono::milliseconds(0));
  }
  void TearDown() override {
    g_with_placeholder = false;
    g_gpu_listed_until = INT_MAX;
    amd::rdc::set_flat_gpu_table_retry_period(std::chrono::milliseconds(5000));
    amd::rdc::reset_flat_gpu_table();
  }
  amd::rdc::RdcMetricFetcherImpl fetcher_;
};

TEST_F(EccLookupTest, AGpuThatIsNoLongerListedReadsNotFound) {
  // RDC_FI_ECC_UMC_CE and RDC_FI_ECC_UMC_DE go through get_ecc(), RDC_FI_ECC_CORRECT_TOTAL and
  // RDC_FI_ECC_DEFERRED_TOTAL through get_ecc_total().
  for (rdc_field_t field : {RDC_FI_ECC_UMC_CE, RDC_FI_ECC_UMC_DE, RDC_FI_ECC_CORRECT_TOTAL,
                            RDC_FI_ECC_DEFERRED_TOTAL}) {
    g_gpu_listed_until = INT_MAX;
    amd::rdc::reset_flat_gpu_table();
    ASSERT_EQ(amd::rdc::get_flat_gpu_table()->size(), 2u);  // the GPU and the placeholder
    // fetch_smi_field() lists the processors once and finds the GPU; the getter's own lookup
    // lists them again, without the GPU.
    g_gpu_listed_until = g_listings + 2;
    rdc_field_value value = {};
    fetcher_.fetch_smi_field(0, field, &value);
    EXPECT_EQ(value.status, RDC_ST_NOT_FOUND) << "field " << field;
    EXPECT_EQ(g_listings, g_gpu_listed_until) << "field " << field << ": not two lookups";
  }
}

TEST_F(MemoryBandwidthTest, NotAvailableWhenSamplesAreMoreThanAMinuteApart) {
  rdc_field_value value;
  EXPECT_EQ(fetch_second(1000 + 61000, 1000 + 61000 * 10, &value), RDC_ST_SMI_ERROR);
  EXPECT_EQ(value.status, RDC_ST_NOT_SUPPORTED);
}

// Each ECC field reads its own block's count of its own kind, and the totals add up the blocks
// that report a status. The fake GPU's block with bit b counts 3b + 1 correctable, 3b + 2
// uncorrectable and 3b + 3 deferred errors; g_ecc_without_status reports no status. The GPU
// memory fields keep AMD SMI's value when the read succeeds, and its status when it fails.
namespace {
amdsmi_gpu_block_t g_ecc_without_status = AMDSMI_GPU_BLOCK_INVALID;
amdsmi_status_t g_memory_status = AMDSMI_STATUS_SUCCESS;
amdsmi_event_group_t g_counter_group = AMDSMI_EVNT_GRP_INVALID;  // of the last counter asked for
// The event of the last counter created; none is UINT32_MAX.
amdsmi_event_type_t g_counter_type = static_cast<amdsmi_event_type_t>(UINT32_MAX);

int64_t ecc_base(uint64_t block) {
  int64_t bit = 0;
  while (((block >> bit) & 1) == 0) {
    bit++;
  }
  return 3 * bit;
}
}  // namespace

amdsmi_status_t amdsmi_get_gpu_ecc_status(amdsmi_processor_handle, amdsmi_gpu_block_t block,
                                          amdsmi_ras_err_state_t* state) {
  if (block == g_ecc_without_status) {
    return AMDSMI_STATUS_NOT_SUPPORTED;
  }
  *state = AMDSMI_RAS_ERR_STATE_ENABLED;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_ecc_count(amdsmi_processor_handle, amdsmi_gpu_block_t block,
                                         amdsmi_error_count_t* ec) {
  ec->correctable_count = ecc_base(block) + 1;
  ec->uncorrectable_count = ecc_base(block) + 2;
  ec->deferred_count = ecc_base(block) + 3;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_memory_usage(amdsmi_processor_handle, amdsmi_memory_type_t,
                                            uint64_t* used) {
  *used = 1000;
  return g_memory_status;
}

amdsmi_status_t amdsmi_get_gpu_memory_total(amdsmi_processor_handle, amdsmi_memory_type_t,
                                            uint64_t* total) {
  *total = 2000;
  return g_memory_status;
}

amdsmi_status_t amdsmi_gpu_counter_group_supported(amdsmi_processor_handle,
                                                   amdsmi_event_group_t group) {
  g_counter_group = group;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_available_counters(amdsmi_processor_handle, amdsmi_event_group_t,
                                                  uint32_t* available) {
  *available = 1;
  return AMDSMI_STATUS_SUCCESS;
}

// Each counter gets a handle of its own; reading a destroyed one is counted.
namespace {
std::mutex g_counters_mutex;
amdsmi_event_handle_t g_next_counter = 1;
std::set<amdsmi_event_handle_t> g_destroyed_counters;
int g_reads_of_destroyed_counters = 0;
}  // namespace

amdsmi_status_t amdsmi_gpu_create_counter(amdsmi_processor_handle, amdsmi_event_type_t type,
                                          amdsmi_event_handle_t* handle) {
  std::lock_guard<std::mutex> lock(g_counters_mutex);
  g_counter_type = type;
  *handle = g_next_counter++;
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_gpu_control_counter(amdsmi_event_handle_t, amdsmi_counter_command_t, void*) {
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_gpu_destroy_counter(amdsmi_event_handle_t handle) {
  std::lock_guard<std::mutex> lock(g_counters_mutex);
  g_destroyed_counters.insert(handle);
  return AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_gpu_read_counter(amdsmi_event_handle_t handle,
                                        amdsmi_counter_value_t* value) {
  std::lock_guard<std::mutex> lock(g_counters_mutex);
  if (g_destroyed_counters.count(handle) != 0) {
    g_reads_of_destroyed_counters++;
  }
  *value = {};
  value->value = 1;
  return AMDSMI_STATUS_SUCCESS;
}

namespace {
class FieldReadTest : public ::testing::Test {
 protected:
  void SetUp() override { amd::rdc::reset_flat_gpu_table(); }
  void TearDown() override {
    g_ecc_without_status = AMDSMI_GPU_BLOCK_INVALID;
    g_memory_status = AMDSMI_STATUS_SUCCESS;
  }
  rdc_field_value fetch(rdc_field_t field) {
    rdc_field_value value = {};
    fetcher_.fetch_smi_field(0, field, &value);
    return value;
  }
  amd::rdc::RdcMetricFetcherImpl fetcher_;
};
}  // namespace

TEST_F(FieldReadTest, EachEccFieldReadsItsOwnBlockAndKind) {
  const struct {
    rdc_field_t ce, ue, de;
    amdsmi_gpu_block_t block;
  } kBlocks[] = {
      {RDC_FI_ECC_SDMA_CE, RDC_FI_ECC_SDMA_UE, RDC_FI_ECC_SDMA_DE, AMDSMI_GPU_BLOCK_SDMA},
      {RDC_FI_ECC_GFX_CE, RDC_FI_ECC_GFX_UE, RDC_FI_ECC_GFX_DE, AMDSMI_GPU_BLOCK_GFX},
      {RDC_FI_ECC_MMHUB_CE, RDC_FI_ECC_MMHUB_UE, RDC_FI_ECC_MMHUB_DE, AMDSMI_GPU_BLOCK_MMHUB},
      {RDC_FI_ECC_ATHUB_CE, RDC_FI_ECC_ATHUB_UE, RDC_FI_ECC_ATHUB_DE, AMDSMI_GPU_BLOCK_ATHUB},
      {RDC_FI_ECC_PCIE_BIF_CE, RDC_FI_ECC_PCIE_BIF_UE, RDC_FI_ECC_PCIE_BIF_DE,
       AMDSMI_GPU_BLOCK_PCIE_BIF},
      {RDC_FI_ECC_HDP_CE, RDC_FI_ECC_HDP_UE, RDC_FI_ECC_HDP_DE, AMDSMI_GPU_BLOCK_HDP},
      {RDC_FI_ECC_XGMI_WAFL_CE, RDC_FI_ECC_XGMI_WAFL_UE, RDC_FI_ECC_XGMI_WAFL_DE,
       AMDSMI_GPU_BLOCK_XGMI_WAFL},
      {RDC_FI_ECC_DF_CE, RDC_FI_ECC_DF_UE, RDC_FI_ECC_DF_DE, AMDSMI_GPU_BLOCK_DF},
      {RDC_FI_ECC_SMN_CE, RDC_FI_ECC_SMN_UE, RDC_FI_ECC_SMN_DE, AMDSMI_GPU_BLOCK_SMN},
      {RDC_FI_ECC_SEM_CE, RDC_FI_ECC_SEM_UE, RDC_FI_ECC_SEM_DE, AMDSMI_GPU_BLOCK_SEM},
      {RDC_FI_ECC_MP0_CE, RDC_FI_ECC_MP0_UE, RDC_FI_ECC_MP0_DE, AMDSMI_GPU_BLOCK_MP0},
      {RDC_FI_ECC_MP1_CE, RDC_FI_ECC_MP1_UE, RDC_FI_ECC_MP1_DE, AMDSMI_GPU_BLOCK_MP1},
      {RDC_FI_ECC_FUSE_CE, RDC_FI_ECC_FUSE_UE, RDC_FI_ECC_FUSE_DE, AMDSMI_GPU_BLOCK_FUSE},
      {RDC_FI_ECC_UMC_CE, RDC_FI_ECC_UMC_UE, RDC_FI_ECC_UMC_DE, AMDSMI_GPU_BLOCK_UMC},
      {RDC_FI_ECC_MCA_CE, RDC_FI_ECC_MCA_UE, RDC_FI_ECC_MCA_DE, AMDSMI_GPU_BLOCK_MCA},
      {RDC_FI_ECC_VCN_CE, RDC_FI_ECC_VCN_UE, RDC_FI_ECC_VCN_DE, AMDSMI_GPU_BLOCK_VCN},
      {RDC_FI_ECC_JPEG_CE, RDC_FI_ECC_JPEG_UE, RDC_FI_ECC_JPEG_DE, AMDSMI_GPU_BLOCK_JPEG},
      {RDC_FI_ECC_IH_CE, RDC_FI_ECC_IH_UE, RDC_FI_ECC_IH_DE, AMDSMI_GPU_BLOCK_IH},
      {RDC_FI_ECC_MPIO_CE, RDC_FI_ECC_MPIO_UE, RDC_FI_ECC_MPIO_DE, AMDSMI_GPU_BLOCK_MPIO},
  };
  for (const auto& b : kBlocks) {
    for (const auto& [field, count] :
         {std::pair{b.ce, 1}, std::pair{b.ue, 2}, std::pair{b.de, 3}}) {
      const rdc_field_value value = fetch(field);
      EXPECT_EQ(value.status, RDC_ST_OK) << "field " << field;
      EXPECT_EQ(value.value.l_int, ecc_base(b.block) + count) << "field " << field;
    }
  }
}

TEST_F(FieldReadTest, EccTotalsAddUpTheBlocksWithAStatus) {
  g_ecc_without_status = AMDSMI_GPU_BLOCK_UMC;
  int64_t totals[3] = {};
  for (uint64_t b = AMDSMI_GPU_BLOCK_FIRST; b <= AMDSMI_GPU_BLOCK_LAST; b *= 2) {
    for (int k = 0; k < 3 && b != AMDSMI_GPU_BLOCK_UMC; k++) {
      totals[k] += ecc_base(b) + k + 1;
    }
  }
  EXPECT_EQ(fetch(RDC_FI_ECC_CORRECT_TOTAL).value.l_int, totals[0]);
  EXPECT_EQ(fetch(RDC_FI_ECC_UNCORRECT_TOTAL).value.l_int, totals[1]);
  EXPECT_EQ(fetch(RDC_FI_ECC_DEFERRED_TOTAL).value.l_int, totals[2]);
  // The block without a status reads as its error.
  EXPECT_EQ(fetch(RDC_FI_ECC_UMC_CE).status, RDC_ST_NOT_SUPPORTED);
  EXPECT_EQ(fetch(RDC_FI_ECC_UMC_DE).status, RDC_ST_NOT_SUPPORTED);
}

TEST_F(FieldReadTest, MemoryFieldsKeepTheStatusOfTheirRead) {
  EXPECT_EQ(fetch(RDC_FI_GPU_MEMORY_USAGE).value.l_int, 1000);
  EXPECT_EQ(fetch(RDC_FI_GPU_MEMORY_TOTAL).value.l_int, 2000);
  g_memory_status = AMDSMI_STATUS_NOT_SUPPORTED;
  EXPECT_EQ(fetch(RDC_FI_GPU_MEMORY_USAGE).status, RDC_ST_NOT_SUPPORTED);
  EXPECT_EQ(fetch(RDC_FI_GPU_MEMORY_TOTAL).status, RDC_ST_NOT_SUPPORTED);
}

// RdcWatchTableImpl reads the fields without its lock, so the unwatch of an event field can
// destroy the field's counter while a read of the counter runs. No counter is read once it is
// destroyed.
TEST_F(FieldReadTest, NoCounterIsReadAfterItIsDestroyed) {
  const RdcFieldKey key{0, RDC_EVNT_XGMI_0_NOP_TX};
  const rdc_status_t first = fetcher_.acquire_smi_handle(key);
  if (first == RDC_ST_PERM_ERROR) {
    GTEST_SKIP() << "Creating a counter needs CAP_DAC_OVERRIDE";
  }
  ASSERT_EQ(first, RDC_ST_OK);
  std::atomic<bool> stop{false};
  std::thread watches([this, &key, &stop] {
    while (!stop) {
      fetcher_.delete_smi_handle(key);
      fetcher_.acquire_smi_handle(key);
    }
  });
  for (int i = 0; i < 100000; i++) {
    fetch(RDC_EVNT_XGMI_0_NOP_TX);
  }
  stop = true;
  watches.join();
  EXPECT_EQ(fetcher_.delete_smi_handle(key), RDC_ST_OK);
  std::lock_guard<std::mutex> lock(g_counters_mutex);
  EXPECT_EQ(g_reads_of_destroyed_counters, 0);
}

// Each XGMI event field counts its own AMD SMI event, in that event's group.
TEST_F(FieldReadTest, EachXgmiEventFieldCountsItsOwnEvent) {
  const struct {
    rdc_field_t field;
    amdsmi_event_type_t type;
    amdsmi_event_group_t group;
  } kEvents[] = {
      {RDC_EVNT_XGMI_0_NOP_TX, AMDSMI_EVNT_XGMI_0_NOP_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_0_REQ_TX, AMDSMI_EVNT_XGMI_0_REQUEST_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_0_RESP_TX, AMDSMI_EVNT_XGMI_0_RESPONSE_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_0_BEATS_TX, AMDSMI_EVNT_XGMI_0_BEATS_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_1_NOP_TX, AMDSMI_EVNT_XGMI_1_NOP_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_1_REQ_TX, AMDSMI_EVNT_XGMI_1_REQUEST_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_1_RESP_TX, AMDSMI_EVNT_XGMI_1_RESPONSE_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_1_BEATS_TX, AMDSMI_EVNT_XGMI_1_BEATS_TX, AMDSMI_EVNT_GRP_XGMI},
      {RDC_EVNT_XGMI_0_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_0, AMDSMI_EVNT_GRP_XGMI_DATA_OUT},
      {RDC_EVNT_XGMI_1_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_1, AMDSMI_EVNT_GRP_XGMI_DATA_OUT},
      {RDC_EVNT_XGMI_2_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_2, AMDSMI_EVNT_GRP_XGMI_DATA_OUT},
      {RDC_EVNT_XGMI_3_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_3, AMDSMI_EVNT_GRP_XGMI_DATA_OUT},
      {RDC_EVNT_XGMI_4_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_4, AMDSMI_EVNT_GRP_XGMI_DATA_OUT},
      {RDC_EVNT_XGMI_5_THRPUT, AMDSMI_EVNT_XGMI_DATA_OUT_5, AMDSMI_EVNT_GRP_XGMI_DATA_OUT},
  };
  for (const auto& e : kEvents) {
    g_counter_group = AMDSMI_EVNT_GRP_INVALID;
    g_counter_type = static_cast<amdsmi_event_type_t>(UINT32_MAX);
    const rdc_status_t result = fetcher_.acquire_smi_handle({0, e.field});
    EXPECT_EQ(g_counter_group, e.group) << "field " << e.field;
    // Creating a counter needs CAP_DAC_OVERRIDE, which an unprivileged run cannot raise.
    if (result == RDC_ST_PERM_ERROR) {
      continue;
    }
    EXPECT_EQ(result, RDC_ST_OK) << "field " << e.field;
    EXPECT_EQ(g_counter_type, e.type) << "field " << e.field;
    EXPECT_EQ(fetcher_.delete_smi_handle({0, e.field}), RDC_ST_OK) << "field " << e.field;
  }
}

// The policies reset GPUs through the fetcher, and ask it which GPUs a reset also resets: the
// GPUs that AMD SMI reports as linked to the GPU by XGMI, or as INTERNAL, unless either GPU is
// on UALink. Four GPUs: GPU 0 and the three of g_more_gpus.
namespace {
// amdsmi_topo_get_link_type() of two GPUs; no entry: PCIE.
std::map<std::pair<amdsmi_processor_handle, amdsmi_processor_handle>, amdsmi_link_type_t> g_links;
bool g_links_fail = false;  // amdsmi_topo_get_link_type() fails
// amdsmi_get_gpu_fabric_info() of a GPU on UALink. No entry: NOT_SUPPORTED, as for a GPU without
// a UALink sysfs directory.
std::map<amdsmi_processor_handle, amdsmi_status_t> g_fabric;
std::vector<amdsmi_processor_handle> g_resets;  // the GPUs amdsmi_reset_gpu() was called for
amdsmi_status_t g_reset_status = AMDSMI_STATUS_SUCCESS;

amdsmi_processor_handle gpu_handle(int gpu) {
  return gpu == 0 ? static_cast<amdsmi_processor_handle>(&g_gpu) : &g_more_gpus[gpu - 1];
}

class GpuResetTest : public ::testing::Test {
 protected:
  void SetUp() override {
    g_more_gpus_listed = 3;
    amd::rdc::reset_flat_gpu_table();
  }
  void TearDown() override {
    g_more_gpus_listed = 0;
    g_links.clear();
    g_links_fail = false;
    g_fabric.clear();
    g_resets.clear();
    g_reset_status = AMDSMI_STATUS_SUCCESS;
    amd::rdc::reset_flat_gpu_table();
  }
  void link(int a, int b, amdsmi_link_type_t type) {
    g_links[{gpu_handle(a), gpu_handle(b)}] = type;
    g_links[{gpu_handle(b), gpu_handle(a)}] = type;
  }
  amd::rdc::RdcMetricFetcherImpl fetcher_;
};
}  // namespace

// A call for a GPU that AMD SMI could not find, which RDC must not make, fails the test.
amdsmi_status_t amdsmi_topo_get_link_type(amdsmi_processor_handle src, amdsmi_processor_handle dst,
                                          uint64_t* hops, amdsmi_link_type_t* type) {
  if (src == nullptr || dst == nullptr) {
    ADD_FAILURE() << "amdsmi_topo_get_link_type() without a GPU";
  }
  const auto it = g_links.find({src, dst});
  *hops = 1;
  *type = it == g_links.end() ? AMDSMI_LINK_TYPE_PCIE : it->second;
  // A call that fails may still have written the type.
  return g_links_fail ? AMDSMI_STATUS_NOT_SUPPORTED : AMDSMI_STATUS_SUCCESS;
}

amdsmi_status_t amdsmi_get_gpu_fabric_info(amdsmi_processor_handle handle,
                                           amdsmi_fabric_info_t* info) {
  if (handle == nullptr) {
    ADD_FAILURE() << "amdsmi_get_gpu_fabric_info() without a GPU";
  }
  *info = {};
  const auto it = g_fabric.find(handle);
  return it == g_fabric.end() ? AMDSMI_STATUS_NOT_SUPPORTED : it->second;
}

amdsmi_status_t amdsmi_reset_gpu(amdsmi_processor_handle handle) {
  if (handle == nullptr) {
    ADD_FAILURE() << "amdsmi_reset_gpu() without a GPU";
  }
  g_resets.push_back(handle);
  return g_reset_status;
}

TEST_F(GpuResetTest, ResetsTheGpuOfTheIndex) {
  EXPECT_EQ(fetcher_.reset_gpu(2), RDC_ST_OK);
  EXPECT_EQ(g_resets, std::vector<amdsmi_processor_handle>{gpu_handle(2)});
}

TEST_F(GpuResetTest, ReturnsTheStatusOfAFailedReset) {
  g_reset_status = AMDSMI_STATUS_NOT_SUPPORTED;
  EXPECT_EQ(fetcher_.reset_gpu(1), RDC_ST_NOT_SUPPORTED);
  EXPECT_EQ(g_resets, std::vector<amdsmi_processor_handle>{gpu_handle(1)});
}

TEST_F(GpuResetTest, ResetsNoGpuThatAmdSmiCannotFind) {
  EXPECT_NE(fetcher_.reset_gpu(4), RDC_ST_OK);
  EXPECT_TRUE(g_resets.empty());
}

// The same GPU needs no link: amd-smi need not answer.
TEST_F(GpuResetTest, AGpuResetsWithItself) {
  g_links_fail = true;
  EXPECT_TRUE(fetcher_.resets_with(1, 1));
}

// A reset of one GPU of an XGMI hive resets the others. amd-smi reports INTERNAL for the same
// GPU, as for another partition of it (it reports XGMI between the partitions of an MI300A).
TEST_F(GpuResetTest, AGpuResetsWithTheGpusLinkedToItByXgmiOrAsInternal) {
  link(0, 1, AMDSMI_LINK_TYPE_XGMI);
  link(0, 2, AMDSMI_LINK_TYPE_INTERNAL);
  EXPECT_TRUE(fetcher_.resets_with(0, 1));
  EXPECT_TRUE(fetcher_.resets_with(1, 0));
  EXPECT_TRUE(fetcher_.resets_with(0, 2));
  EXPECT_FALSE(fetcher_.resets_with(0, 3)) << "a GPU linked by PCIe";
  link(1, 3, AMDSMI_LINK_TYPE_UNKNOWN);
  EXPECT_FALSE(fetcher_.resets_with(1, 3)) << "a link of an unknown type";
}

// UALink GPUs share a KFD hive ID, so amd-smi reports them as linked by XGMI, but each resets
// alone, also one whose UALink files amd-smi cannot read.
TEST_F(GpuResetTest, AGpuOnUalinkResetsAlone) {
  for (int other = 1; other < 4; other++) {
    link(0, other, AMDSMI_LINK_TYPE_XGMI);
  }
  g_fabric[gpu_handle(1)] = AMDSMI_STATUS_SUCCESS;
  g_fabric[gpu_handle(2)] = AMDSMI_STATUS_NO_DATA;
  g_fabric[gpu_handle(3)] = AMDSMI_STATUS_UNKNOWN_ERROR;
  EXPECT_FALSE(fetcher_.resets_with(0, 1));
  EXPECT_FALSE(fetcher_.resets_with(1, 0));
  EXPECT_FALSE(fetcher_.resets_with(0, 2));
  EXPECT_TRUE(fetcher_.resets_with(0, 3)) << "a GPU whose fabric read fails is not on UALink";
}

// amd-smi cannot read the links: RDC cannot tell that the GPUs share a hive, and resets each.
TEST_F(GpuResetTest, ALinkThatCannotBeReadIsNone) {
  link(0, 1, AMDSMI_LINK_TYPE_XGMI);
  g_links_fail = true;
  EXPECT_FALSE(fetcher_.resets_with(0, 1));
}

// A policy names a GPU partition by its entity index: the processor at the partition's place on
// its socket, here GPU 1.
TEST_F(GpuResetTest, APartitionIsTheProcessorAtItsPlaceOnItsSocket) {
  rdc_entity_info_t info = {};
  info.device_index = 0;
  info.instance_index = 1;
  info.entity_role = RDC_DEVICE_ROLE_PARTITION_INSTANCE;
  info.device_type = RDC_DEVICE_TYPE_GPU;
  const uint32_t partition = rdc_get_entity_index_from_info(info);
  link(0, 1, AMDSMI_LINK_TYPE_INTERNAL);
  EXPECT_TRUE(fetcher_.resets_with(0, partition));
  EXPECT_EQ(fetcher_.reset_gpu(partition), RDC_ST_OK);
  EXPECT_EQ(g_resets, std::vector<amdsmi_processor_handle>{gpu_handle(1)});
}

TEST_F(GpuResetTest, AGpuThatAmdSmiCannotFindResetsWithNone) {
  EXPECT_FALSE(fetcher_.resets_with(0, 4));
  EXPECT_FALSE(fetcher_.resets_with(4, 0));
  EXPECT_FALSE(fetcher_.resets_with(4, 4));
}

// A fetcher that cannot reset GPUs, as the metric fetcher interface has it by default: it resets
// no GPU, and takes each GPU to reset alone.
TEST(MetricFetcherDefaults, ResetNoGpuAndTakeEachToResetAlone) {
  class Reads : public amd::rdc::RdcMetricFetcher {
   public:
    rdc_status_t acquire_smi_handle(RdcFieldKey) override { return RDC_ST_OK; }
    rdc_status_t delete_smi_handle(RdcFieldKey) override { return RDC_ST_OK; }
    rdc_status_t fetch_smi_field(uint32_t, rdc_field_t, rdc_field_value*) override {
      return RDC_ST_NOT_SUPPORTED;
    }
    rdc_status_t bulk_fetch_smi_fields(rdc_gpu_field_t*, uint32_t,
                                       std::vector<rdc_gpu_field_value_t>&) override {
      return RDC_ST_NOT_SUPPORTED;
    }
  } fetcher;
  EXPECT_EQ(fetcher.reset_gpu(0), RDC_ST_NOT_SUPPORTED);
  EXPECT_TRUE(fetcher.resets_with(1, 1));
  EXPECT_FALSE(fetcher.resets_with(1, 2));
}
