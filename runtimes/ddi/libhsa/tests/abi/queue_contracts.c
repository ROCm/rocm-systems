// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Exercise host-managed queue storage and rejection through the public ABI. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdlib.h>

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "queue check failed at line %d, %s\n", __LINE__,         \
              #condition);                                                     \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static hsa_status_t find_cpu(hsa_agent_t agent, void *data) {
  hsa_device_type_t type;
  REQUIRE(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) ==
          HSA_STATUS_SUCCESS);
  if (type == HSA_DEVICE_TYPE_CPU)
    *(hsa_agent_t *)data = agent;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_region(hsa_region_t region, void *data) {
  hsa_region_segment_t segment;
  REQUIRE(hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment) ==
          HSA_STATUS_SUCCESS);
  if (segment == HSA_REGION_SEGMENT_GLOBAL)
    *(hsa_region_t *)data = region;
  return HSA_STATUS_SUCCESS;
}

static void check_closed_batch(void) {
  hsa_queue_t sentinel = {0};
  hsa_amd_queue_create_desc_t batch[2] = {0};
  for (unsigned i = 0; i < 2; ++i) {
    batch[i].version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    batch[i].priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
    batch[i].queue_size_bytes = 4096;
    batch[i].queue = &sentinel;
  }
  REQUIRE(hsa_amd_queue_create((hsa_agent_t){0}, batch, 2) ==
          HSA_STATUS_ERROR_NOT_INITIALIZED);
  REQUIRE(!batch[0].queue && !batch[1].queue);
}

static void check_rejections(hsa_agent_t cpu, hsa_queue_t *soft) {
  const hsa_status_t argument = HSA_STATUS_ERROR_INVALID_ARGUMENT;
  const hsa_status_t queue = HSA_STATUS_ERROR_INVALID_QUEUE;
  const hsa_amd_queue_priority_t normal = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  uint32_t mask = UINT32_MAX;
  REQUIRE(hsa_queue_destroy(NULL) == argument);
  REQUIRE(hsa_queue_inactivate(NULL) == argument);
  REQUIRE(hsa_amd_profiling_set_profiler_enabled(NULL, 1) == argument);
  REQUIRE(hsa_amd_queue_set_priority(NULL, normal) == queue);
  REQUIRE(hsa_amd_queue_set_priority(soft, normal) == queue);
  REQUIRE(hsa_amd_queue_cu_set_mask(soft, 32, &mask) == queue);
  REQUIRE(hsa_amd_queue_cu_get_mask(soft, 32, &mask) == queue);
  REQUIRE(mask == UINT32_MAX);
  REQUIRE(hsa_amd_queue_get_info(soft, HSA_QUEUE_INFO_HW_ID, &mask) == queue);
  REQUIRE(hsa_amd_counted_queue_release(NULL) == argument);

  hsa_queue_t *out = NULL;
  REQUIRE(hsa_queue_create(cpu, 64, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0,
                           &out) == HSA_STATUS_ERROR_INVALID_AGENT);
  REQUIRE(hsa_amd_counted_queue_acquire(cpu, HSA_QUEUE_TYPE_MULTI, normal, NULL,
                                        NULL, 0, &out) ==
          HSA_STATUS_ERROR_INVALID_AGENT);
  /* A failed batch cannot leave an earlier queue pointer looking like a
     successful acquisition. Use a live sentinel and check every output. */
  hsa_amd_queue_create_desc_t batch[2] = {0};
  for (unsigned i = 0; i < 2; ++i) {
    batch[i].version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
    batch[i].priority = normal;
    batch[i].queue_size_bytes = 4096;
    batch[i].queue = soft;
  }
  REQUIRE(hsa_amd_queue_create(cpu, batch, 2) ==
          HSA_STATUS_ERROR_INVALID_AGENT);
  REQUIRE(batch[0].queue == NULL && batch[1].queue == NULL);
}

struct reservation {
  uint64_t (*add)(const hsa_queue_t *, uint64_t);
  uint64_t (*cas)(const hsa_queue_t *, uint64_t, uint64_t);
};

#define ORDER(suffix)                                                          \
  { hsa_queue_add_write_index_##suffix, hsa_queue_cas_write_index_##suffix }

/* Check the sequential values of every ordering and legacy alias across
   ring wrap. No producer or consumer runs concurrently. */
static void check_indices(hsa_queue_t *queue) {
  const struct reservation orders[] = {
      ORDER(relaxed), ORDER(scacquire), ORDER(screlease), ORDER(scacq_screl),
      ORDER(acquire), ORDER(release),   ORDER(acq_rel)};
  REQUIRE(hsa_queue_load_read_index_relaxed(queue) == 0);
  REQUIRE(hsa_queue_load_write_index_relaxed(queue) == 0);
  for (size_t j = 0; j < sizeof(orders) / sizeof(orders[0]); ++j) {
    const uint64_t i = 2 * j;
    REQUIRE(orders[j].add(queue, 1) == i);
    REQUIRE(orders[j].cas(queue, i, i + 2) == i + 1);
    REQUIRE(hsa_queue_load_write_index_scacquire(queue) == i + 1);
    REQUIRE(orders[j].cas(queue, i + 1, i + 2) == i + 1);
    REQUIRE(hsa_queue_load_write_index_relaxed(queue) == i + 2);
    hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)(i + 1));
    REQUIRE(hsa_signal_load_scacquire(queue->doorbell_signal) ==
            (hsa_signal_value_t)(i + 1));
    hsa_queue_store_read_index_screlease(queue, i + 2);
    REQUIRE(hsa_queue_load_read_index_scacquire(queue) == i + 2);
  }
}

/* Only this thread owns the single-producer queue. Cross the low word
   boundary to catch truncated indices, keeping the two cursors together. */
static void check_stores(hsa_queue_t *queue) {
  const uint64_t base = UINT32_MAX;
  hsa_queue_store_write_index_relaxed(queue, base);
  REQUIRE(hsa_queue_load_write_index_acquire(queue) == base);
  hsa_queue_store_read_index_relaxed(queue, base);
  REQUIRE(hsa_queue_load_read_index_acquire(queue) == base);
  hsa_queue_store_write_index_release(queue, base + 1);
  REQUIRE(hsa_queue_load_write_index_scacquire(queue) == base + 1);
  hsa_queue_store_read_index_release(queue, base + 1);
  REQUIRE(hsa_queue_load_read_index_scacquire(queue) == base + 1);
  hsa_queue_store_write_index_screlease(queue, base + 2);
  REQUIRE(hsa_queue_load_write_index_relaxed(queue) == base + 2);
  hsa_queue_store_read_index_screlease(queue, base + 2);
  REQUIRE(hsa_queue_load_read_index_relaxed(queue) == base + 2);
}

int main(void) {
  check_closed_batch();
  if (hsa_init() != HSA_STATUS_SUCCESS)
    return 77;
  hsa_agent_t cpu = {0};
  hsa_region_t region = {0};
  REQUIRE(hsa_iterate_agents(find_cpu, &cpu) == HSA_STATUS_SUCCESS);
  REQUIRE(cpu.handle);
  REQUIRE(hsa_agent_iterate_regions(cpu, find_region, &region) ==
          HSA_STATUS_SUCCESS);
  REQUIRE(region.handle);
  hsa_signal_t bell;
  REQUIRE(hsa_signal_create(-1, 0, NULL, &bell) == HSA_STATUS_SUCCESS);
  hsa_queue_t *queue = NULL;
  REQUIRE(hsa_soft_queue_create(region, 8, HSA_QUEUE_TYPE_MULTI,
                                HSA_QUEUE_FEATURE_AGENT_DISPATCH, bell,
                                &queue) == HSA_STATUS_SUCCESS);
  REQUIRE(queue && queue->type == HSA_QUEUE_TYPE_MULTI && queue->size == 8);
  REQUIRE(queue->features == HSA_QUEUE_FEATURE_AGENT_DISPATCH);
  REQUIRE(queue->doorbell_signal.handle == bell.handle);
  const hsa_agent_dispatch_packet_t *ring = queue->base_address;
  for (unsigned i = 0; i < queue->size; ++i)
    REQUIRE((ring[i].header & 0xff) == HSA_PACKET_TYPE_INVALID);
  check_rejections(cpu, queue);
  check_indices(queue);
  REQUIRE(hsa_queue_inactivate(queue) == HSA_STATUS_SUCCESS);
  REQUIRE(hsa_queue_destroy(queue) == HSA_STATUS_SUCCESS);
  queue = NULL;
  REQUIRE(hsa_soft_queue_create(region, 8, HSA_QUEUE_TYPE_SINGLE,
                                HSA_QUEUE_FEATURE_AGENT_DISPATCH, bell,
                                &queue) == HSA_STATUS_SUCCESS);
  REQUIRE(queue && queue->type == HSA_QUEUE_TYPE_SINGLE);
  check_stores(queue);
  REQUIRE(hsa_queue_destroy(queue) == HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_destroy(bell) == HSA_STATUS_SUCCESS);
  REQUIRE(hsa_shut_down() == HSA_STATUS_SUCCESS);
  check_closed_batch();
  return 0;
}
