// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* CPU-only signal and queue lifetimes, pool queries, and prefetch rejection. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ext_image.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#define REQUIRE(condition)                                                      \
  do {                                                                          \
    if (!(condition)) {                                                         \
      fprintf(stderr, "CPU signal check failed at line %d: %s\n", __LINE__,     \
              #condition);                                                      \
      return 1;                                                                 \
    }                                                                           \
  } while (0)

struct cpu_info {
  hsa_agent_t agent;
  hsa_amd_memory_pool_t pool;
};

static hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void *data) {
  bool capable = false;
  hsa_status_t status = hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE, &capable);
  if (status == HSA_STATUS_SUCCESS && capable) {
    *(hsa_amd_memory_pool_t *)data = pool;
  }
  return status;
}

static hsa_status_t find_cpu_pool(hsa_agent_t agent, void *data) {
  hsa_device_type_t kind;
  hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &kind);
  if (status != HSA_STATUS_SUCCESS || kind != HSA_DEVICE_TYPE_CPU) {
    return HSA_STATUS_ERROR;
  }
  struct cpu_info *cpu = data;
  cpu->agent = agent;
  return hsa_amd_agent_iterate_memory_pools(agent, find_pool, &cpu->pool);
}

static hsa_status_t find_queue_region(hsa_region_t region, void *data) {
  // A software queue uses host storage even without a GPU allocator.
  hsa_region_segment_t segment;
  hsa_status_t status =
      hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
  if (status == HSA_STATUS_SUCCESS && segment == HSA_REGION_SEGMENT_GLOBAL)
    *(hsa_region_t *)data = region;
  return status;
}

static int soft_queue_id(hsa_agent_t cpu, uint64_t *id) {
  hsa_region_t region = {0};
  REQUIRE(hsa_agent_iterate_regions(cpu, find_queue_region, &region) ==
          HSA_STATUS_SUCCESS);
  REQUIRE(region.handle != 0);
  hsa_signal_t doorbell;
  REQUIRE(hsa_signal_create(0, 0, NULL, &doorbell) == HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = NULL;
  REQUIRE(hsa_soft_queue_create(region, 16, HSA_QUEUE_TYPE_SINGLE,
                                HSA_QUEUE_FEATURE_AGENT_DISPATCH, doorbell,
                                &queue) == HSA_STATUS_SUCCESS);
  *id = queue->id;
  REQUIRE(hsa_queue_destroy(queue) == HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_destroy(doorbell) == HSA_STATUS_SUCCESS);
  return 0;
}

/* CPU agents report zero for each image attribute. Check the exact number of
   bytes written, including ROCr's 32-bit image limits on 64-bit hosts. */
static int check_image_attributes(hsa_agent_t cpu) {
  static const struct {
    unsigned attribute;
    size_t bytes;
  } cases[] = {
      {HSA_EXT_AGENT_INFO_IMAGE_1D_MAX_ELEMENTS, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_IMAGE_1DA_MAX_ELEMENTS, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_IMAGE_1DB_MAX_ELEMENTS, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_IMAGE_2D_MAX_ELEMENTS, sizeof(uint32_t[2])},
      {HSA_EXT_AGENT_INFO_IMAGE_2DA_MAX_ELEMENTS, sizeof(uint32_t[2])},
      {HSA_EXT_AGENT_INFO_IMAGE_2DDEPTH_MAX_ELEMENTS, sizeof(uint32_t[2])},
      {HSA_EXT_AGENT_INFO_IMAGE_2DADEPTH_MAX_ELEMENTS, sizeof(uint32_t[2])},
      {HSA_EXT_AGENT_INFO_IMAGE_3D_MAX_ELEMENTS, sizeof(uint32_t[3])},
      {HSA_EXT_AGENT_INFO_IMAGE_ARRAY_MAX_LAYERS, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_MAX_IMAGE_RD_HANDLES, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_MAX_IMAGE_RORW_HANDLES, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_MAX_SAMPLER_HANDLERS, sizeof(uint32_t)},
      {HSA_EXT_AGENT_INFO_IMAGE_LINEAR_ROW_PITCH_ALIGNMENT, sizeof(size_t)},
      {HSA_EXT_AGENT_INFO_IMAGE_SUPPORT, sizeof(bool)},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const hsa_agent_info_t attribute = (hsa_agent_info_t)cases[i].attribute;
    const bool dimension = cases[i].attribute <= HSA_EXT_AGENT_INFO_IMAGE_ARRAY_MAX_LAYERS;
    for (unsigned query = 0; query < (dimension ? 2u : 1u); ++query) {
      union {
        size_t alignment;
        uint32_t limits[3];
        bool support;
        unsigned char bytes[4 * sizeof(size_t)];
      } storage;
      memset(&storage, 0xff, sizeof(storage));
      hsa_status_t status = query ? hsa_amd_image_get_info_max_dim(cpu, attribute, &storage)
                                  : hsa_agent_get_info(cpu, attribute, &storage);
      REQUIRE(status == HSA_STATUS_SUCCESS);
      for (size_t j = 0; j < sizeof(storage.bytes); ++j) {
        REQUIRE(storage.bytes[j] == (j < cases[i].bytes ? 0 : 0xff));
      }
    }
  }
  return 0;
}

static int check_group(hsa_agent_t cpu) {
  hsa_signal_t member, replacement, observed;
  hsa_signal_group_t group;
  const hsa_signal_condition_t condition = HSA_SIGNAL_CONDITION_EQ;
  const hsa_signal_value_t target = 5;
  hsa_signal_value_t value;
  REQUIRE(hsa_signal_destroy((hsa_signal_t){0}) == HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(hsa_signal_create(target, 0, NULL, &member) == HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_group_create(1, &member, 1, &cpu, &group) ==
          HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_group_wait_any_relaxed(group, &condition, &target,
                                            HSA_WAIT_STATE_ACTIVE, &observed,
                                            &value) == HSA_STATUS_SUCCESS);
  REQUIRE(observed.handle == member.handle && value == target);
  REQUIRE(hsa_signal_destroy(member) == HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_create(target, 0, NULL, &replacement) == HSA_STATUS_SUCCESS);
  /* The stale group must never report the replacement as its own member. */
  REQUIRE(hsa_signal_group_wait_any_relaxed(group, &condition, &target,
                                            HSA_WAIT_STATE_ACTIVE, &observed,
                                            &value) == HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(hsa_signal_group_destroy(group) == HSA_STATUS_SUCCESS);

  const hsa_signal_t duplicates[] = {replacement, replacement};
  const hsa_agent_t consumers[] = {cpu, cpu};
  REQUIRE(hsa_signal_group_create(1, &replacement, 0, NULL, &group) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(hsa_signal_group_create(1, &replacement, 2, consumers, &group) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(hsa_signal_group_create(2, duplicates, 1, &cpu, &group) ==
          HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(hsa_signal_destroy(replacement) == HSA_STATUS_SUCCESS);
  return 0;
}

int main(void) {
  uint64_t queue_ids[4];
  for (unsigned generation = 0; generation < 4; ++generation) {
    hsa_status_t initialized = hsa_init();
    if (generation == 0 && initialized != HSA_STATUS_SUCCESS) {
      fprintf(stderr, "CPU-only HSA initialization unavailable: %#x\n",
              (unsigned)initialized);
      return 77;
    }
    REQUIRE(initialized == HSA_STATUS_SUCCESS);
    hsa_signal_t signals[2049];
    for (unsigned i = 0; i < 2049; ++i) {
      REQUIRE(hsa_signal_create((hsa_signal_value_t)i, 0, NULL, &signals[i]) ==
              HSA_STATUS_SUCCESS);
    }
    for (unsigned i = 0; i < 2049; ++i) {
      hsa_signal_add_scacq_screl(signals[i], 7);
      REQUIRE(hsa_signal_load_scacquire(signals[i]) == (hsa_signal_value_t)i + 7);
      REQUIRE(hsa_signal_destroy(signals[i]) == HSA_STATUS_SUCCESS);
    }
    struct cpu_info cpu = {0};
    REQUIRE(hsa_iterate_agents(find_cpu_pool, &cpu) == HSA_STATUS_SUCCESS);
    REQUIRE(cpu.pool.handle != 0);
    /* Only the numeric ID survives final shutdown. It must remain unique. */
    REQUIRE(soft_queue_id(cpu.agent, &queue_ids[generation]) == 0);
    for (unsigned earlier = 0; earlier < generation; ++earlier)
      REQUIRE(queue_ids[earlier] != queue_ids[generation]);
    REQUIRE(check_image_attributes(cpu.agent) == 0);
    uint16_t minor = 0;
    REQUIRE(hsa_system_get_info(HSA_AMD_SYSTEM_INFO_EXT_VERSION_MINOR, &minor) ==
            HSA_STATUS_SUCCESS);
    REQUIRE(minor == HSA_AMD_INTERFACE_VERSION_MINOR);
    uint32_t limit = UINT32_MAX;
    REQUIRE(hsa_agent_get_info(
                cpu.agent, (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS,
                &limit) == HSA_STATUS_SUCCESS);
    REQUIRE(limit == 0);
    REQUIRE(check_group(cpu.agent) == 0);
    uint32_t hops = UINT32_MAX;
    REQUIRE(hsa_amd_agent_memory_pool_get_info(
                cpu.agent, cpu.pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
                &hops) == HSA_STATUS_SUCCESS);
    REQUIRE(hops == 0);
    /* LINK_INFO has exactly hops entries. Keep a canary where an erroneous
       extra record would go when the agent owns the pool. */
    hsa_amd_memory_pool_link_info_t canary = {.numa_distance = UINT32_MAX};
    REQUIRE(hsa_amd_agent_memory_pool_get_info(
                cpu.agent, cpu.pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO,
                &canary) == HSA_STATUS_SUCCESS);
    REQUIRE(canary.numa_distance == UINT32_MAX);
    const hsa_signal_value_t initial[] = {3, -4, 9};
    hsa_amd_signal_batch_t batch;
    /* System pools ignore the device-only cache policy. */
    REQUIRE(hsa_amd_signal_batch_create(3, initial, 0, NULL, HSA_AMD_SIGNAL_UNCACHED,
                                       cpu.pool, &batch, signals) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_signal_destroy(signals[1]) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_amd_signal_batch_destroy(batch) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_signal_load_scacquire(signals[0]) == initial[0]);
    REQUIRE(hsa_signal_load_scacquire(signals[2]) == initial[2]);
    REQUIRE(hsa_signal_destroy(signals[0]) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_signal_destroy(signals[2]) == HSA_STATUS_SUCCESS);

    int backing = 0;
    REQUIRE(hsa_signal_create(1, 0, NULL, &signals[0]) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_signal_create(1, 0, NULL, &signals[1]) == HSA_STATUS_SUCCESS);
    /* This CPU-only runtime has no active migration provider. Reject before
       accepting work or changing either signal, including a pending dependency. */
    REQUIRE(hsa_amd_svm_prefetch_async(&backing, sizeof(backing), cpu.agent, 1,
                                      &signals[0], signals[1]) ==
            (hsa_status_t)HSA_STATUS_ERROR_NOT_SUPPORTED);
    REQUIRE(hsa_signal_load_scacquire(signals[0]) == 1);
    REQUIRE(hsa_signal_load_scacquire(signals[1]) == 1);
    REQUIRE(hsa_signal_destroy(signals[0]) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_signal_destroy(signals[1]) == HSA_STATUS_SUCCESS);
    REQUIRE(hsa_shut_down() == HSA_STATUS_SUCCESS);
  }
  return 0;
}
