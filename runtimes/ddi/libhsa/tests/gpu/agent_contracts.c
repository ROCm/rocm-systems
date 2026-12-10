// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Agent controls, clock correlation and versioned extension dispatch. */
#include "memory_contracts.h"
#include <hsa/hsa_ext_image.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <hsa/hsa_ven_amd_pc_sampling.h>
#include <stdatomic.h>

/* This tools entry point is declared by the C++ header hsa_api_trace.h. */
extern hsa_status_t hsa_amd_enable_high_precision_timestamps(void);

static void info(hsa_agent_t agent, hsa_amd_agent_info_t attr, void *value) {
  CHECK(hsa_agent_get_info(agent, (hsa_agent_info_t)attr, value));
}

static void clocks(void) {
  hsa_amd_clock_counters_t counters;
  info(host.agent, HSA_AMD_AGENT_INFO_CLOCK_COUNTERS, &counters);
  REQUIRE(!counters.gpu_clock_counter && !counters.cpu_clock_counter &&
          !counters.system_clock_counter && !counters.system_clock_frequency);
  uint64_t translated = UINT64_MAX;
  EXPECT(hsa_amd_profiling_convert_tick_to_system_domain(host.agent, 0,
                                                         &translated),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_profiling_convert_tick_to_system_domain(device.agent, 0, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(translated == UINT64_MAX);
  for (unsigned precise = 0; precise < 2; ++precise) {
    if (precise)
      CHECK(hsa_amd_enable_high_precision_timestamps());
    uint64_t before, after;
    CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &before));
    info(device.agent, HSA_AMD_AGENT_INFO_CLOCK_COUNTERS, &counters);
    CHECK(hsa_amd_profiling_convert_tick_to_system_domain(
        device.agent, counters.gpu_clock_counter, &translated));
    CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP, &after));
    REQUIRE(after >= before && counters.gpu_clock_counter);
    /* The conversion uses a fresh correlation sample. Allow one measured
       call interval on either side for sample skew and scheduler delays. */
    const uint64_t elapsed = after - before;
    REQUIRE(translated >= before || before - translated <= elapsed);
    REQUIRE(translated <= after || translated - after <= elapsed);
  }
}

static void controls(void) {
  const hsa_agent_t gpu = device.agent;
  hsa_amd_coherency_type_t original, actual;
  CHECK(hsa_amd_coherency_get_type(gpu, &original));
  EXPECT(hsa_amd_coherency_get_type(host.agent, &actual),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_coherency_get_type(gpu, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_coherency_set_type(host.agent, original),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_coherency_set_type(gpu, (hsa_amd_coherency_type_t)2),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  /* GFX1201 retains the compatibility setting for queries. This does not
     establish a hardware coherence guarantee. Restore the original value. */
  const hsa_amd_coherency_type_t other =
      original == HSA_AMD_COHERENCY_TYPE_COHERENT
          ? HSA_AMD_COHERENCY_TYPE_NONCOHERENT
          : HSA_AMD_COHERENCY_TYPE_COHERENT;
  CHECK(hsa_amd_coherency_set_type(gpu, other));
  CHECK(hsa_amd_coherency_get_type(gpu, &actual));
  REQUIRE(actual == other);
  CHECK(hsa_amd_coherency_set_type(gpu, original));
  EXPECT(hsa_amd_agent_preload(host.agent, 0), HSA_STATUS_ERROR_INVALID_AGENT);
  CHECK(hsa_amd_agent_preload(gpu, HSA_AMD_AGENT_PRELOAD_SKIP_BLITS));
  CHECK(hsa_amd_agent_preload(gpu, HSA_AMD_AGENT_PRELOAD_SKIP_CLOCK_SYNC));
  CHECK(hsa_amd_agent_preload(gpu, 0));

  /* This target has no asynchronous scratch reclaim. */
  uint64_t limit;
  info(gpu, HSA_AMD_AGENT_INFO_SCRATCH_LIMIT_CURRENT, &limit);
  REQUIRE(limit == 0);
  EXPECT(hsa_amd_agent_set_async_scratch_limit(host.agent, 0),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_agent_set_async_scratch_limit(gpu, 0),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  size_t maximum, current;
  info(gpu, HSA_AMD_AGENT_INFO_MAX_PERSISTING_L2_CACHE_SIZE, &maximum);
  info(gpu, HSA_AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE, &current);
  REQUIRE(current <= maximum && maximum < SIZE_MAX);
  size_t too_large = maximum + 1;
  EXPECT(hsa_amd_agent_set_attribute(
             gpu, HSA_AMD_AGENT_ATTRIBUTE_REQUEST_PERSISTING_L2_CACHE_SIZE,
             &too_large),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  size_t after;
  info(gpu, HSA_AMD_AGENT_INFO_REQUEST_PERSISTING_L2_CACHE_SIZE, &after);
  REQUIRE(after == current);
}

/* Each legacy loader table ends at its minor version's last entry. */
static void loader_tables(void) {
  const size_t lengths[] = {sizeof(hsa_ven_amd_loader_1_00_pfn_t),
                            sizeof(hsa_ven_amd_loader_1_01_pfn_t),
                            sizeof(hsa_ven_amd_loader_1_02_pfn_t),
                            sizeof(hsa_ven_amd_loader_1_03_pfn_t),
                            sizeof(hsa_ven_amd_loader_1_04_pfn_t)};
  hsa_ven_amd_loader_1_04_pfn_t full;
  CHECK(hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1,
                                             sizeof(full), &full));
  for (uint16_t minor = 0; minor < COUNT(lengths); ++minor) {
    _Alignas(
        hsa_ven_amd_loader_1_04_pfn_t) unsigned char bytes[sizeof(full) + 1];
    memset(bytes, 0xa5, sizeof(bytes));
    CHECK(hsa_system_get_extension_table(HSA_EXTENSION_AMD_LOADER, 1, minor,
                                         bytes));
    REQUIRE(!memcmp(bytes, &full, lengths[minor]));
    for (size_t i = lengths[minor]; i < sizeof(bytes); ++i)
      REQUIRE(bytes[i] == 0xa5);
  }
}

/* Compare the two table layouts without starting a sampling session. */
static void sampling_table(void) {
  uint16_t minor;
  bool supported;
  CHECK(hsa_system_major_extension_supported(HSA_EXTENSION_AMD_PC_SAMPLING, 1,
                                             &minor, &supported));
  if (!supported)
    return;
  hsa_ven_amd_pc_sampling_1_00_pfn_t full, legacy;
  CHECK(hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_PC_SAMPLING, 1,
                                             sizeof(full), &full));
  CHECK(hsa_system_get_extension_table(HSA_EXTENSION_AMD_PC_SAMPLING, 1, 0,
                                       &legacy));
  REQUIRE(!memcmp(&legacy, &full, sizeof(full)));
  REQUIRE(full.hsa_ven_amd_pcs_iterate_configuration &&
          full.hsa_ven_amd_pcs_flush);
}

static void image_table(void) {
  hsa_ext_images_1_pfn_t full;
  CHECK(hsa_system_get_major_extension_table(HSA_EXTENSION_IMAGES, 1,
                                             sizeof(full), &full));
  hsa_ext_images_1_00_pfn_t legacy;
  CHECK(hsa_system_get_extension_table(HSA_EXTENSION_IMAGES, 1, 0, &legacy));
  REQUIRE(!memcmp(&legacy, &full, sizeof(legacy)));

  /* This provider copies the requested prefix, even when a minor table is
     only partially present. Never call through a partial function pointer. */
  union {
    hsa_ext_images_1_pfn_t table;
    unsigned char bytes[sizeof(full) + 1];
  } prefix;
  for (size_t n = 1; n <= sizeof(prefix.bytes); ++n) {
    memset(&prefix, 0xa5, sizeof(prefix));
    CHECK(hsa_system_get_major_extension_table(HSA_EXTENSION_IMAGES, 1, n,
                                               &prefix));
    size_t written = n < sizeof(full) ? n : sizeof(full);
    REQUIRE(!memcmp(&prefix, &full, written));
    for (size_t i = written; i < sizeof(prefix.bytes); ++i)
      REQUIRE(prefix.bytes[i] == 0xa5);
  }
  const hsa_ext_sampler_descriptor_v3_t desc = {
      .coordinate_mode = HSA_EXT_SAMPLER_COORDINATE_MODE_UNNORMALIZED,
      .filter_mode = HSA_EXT_SAMPLER_FILTER_MODE_NEAREST,
      .mipmap_filter_mode = HSA_EXT_SAMPLER_FILTER_MODE_NONE};
  hsa_ext_sampler_t sampler;
  CHECK(full.hsa_ext_sampler_create_v3(device.agent, &desc, &sampler));
  CHECK(legacy.hsa_ext_sampler_destroy(device.agent, sampler));
}

/* Reject bad arguments before acquiring any monitoring resources. */
static void spm_arguments(void) {
  EXPECT(hsa_amd_spm_acquire(host.agent), HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_spm_release(host.agent), HSA_STATUS_ERROR_INVALID_AGENT);
  uint32_t timeout = 3, copied = 5;
  bool loss = true;
  EXPECT(
      hsa_amd_spm_set_dest_buffer(device.agent, 0, NULL, &copied, NULL, &loss),
      HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_spm_set_dest_buffer(device.agent, SIZE_MAX, &timeout, &copied,
                                     NULL, &loss),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(timeout == 3 && copied == 5 && loss);
}

static atomic_uint shutdowns;

static hsa_status_t system_event(const hsa_amd_event_t *event, void *data) {
  REQUIRE(event && data == &shutdowns);
  if (event->event_type != HSA_AMD_SYSTEM_SHUTDOWN_EVENT)
    return HSA_STATUS_ERROR;
  atomic_fetch_add(&shutdowns, 1);
  return HSA_STATUS_SUCCESS;
}

int main(void) {
  EXPECT(hsa_amd_register_system_event_handler(system_event, &shutdowns),
         HSA_STATUS_ERROR_NOT_INITIALIZED);
  start();
  controls();
  clocks();
  loader_tables();
  sampling_table();
  image_table();
  spm_arguments();

  /* Only the last reference retires the callback. Registration belongs to
     that session and must not survive reinitialization. */
  EXPECT(hsa_amd_register_system_event_handler(NULL, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_register_system_event_handler(system_event, &shutdowns));
  CHECK(hsa_init());
  CHECK(hsa_shut_down());
  REQUIRE(atomic_load(&shutdowns) == 0);
  CHECK(hsa_shut_down());
  REQUIRE(atomic_load(&shutdowns) == 1);
  CHECK(hsa_init());
  CHECK(hsa_shut_down());
  REQUIRE(atomic_load(&shutdowns) == 1);
  return 0;
}
