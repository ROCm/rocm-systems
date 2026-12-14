// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Private tooling hook with the public descriptor ABI.
extern hsa_status_t rocddi_hsa_queue_intercept_create_v1(
    hsa_agent_t agent, hsa_amd_queue_create_desc_t *descriptors, uint32_t count);
extern bool intercepted_packets(uint64_t expected);

static void check(const char *operation, hsa_status_t status) {
  if (status != HSA_STATUS_SUCCESS) {
    fprintf(stderr, "%s failed with status 0x%x\n", operation, (unsigned)status);
    exit(1);
  }
}

static hsa_status_t find_gpu(hsa_agent_t agent, void *out) {
  hsa_device_type_t type;
  hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status == HSA_STATUS_SUCCESS && type == HSA_DEVICE_TYPE_GPU)
    *(hsa_agent_t *)out = agent;
  return status;
}

static void publish(hsa_queue_t *queue, uint64_t id, hsa_signal_t done, bool local) {
  hsa_barrier_and_packet_t body = {0};
  body.completion_signal = done;
  hsa_barrier_and_packet_t *slot =
      (hsa_barrier_and_packet_t *)queue->base_address + (id & (queue->size - 1));
  if ((__atomic_load_n(&slot->header, __ATOMIC_ACQUIRE) & 0xff) != HSA_PACKET_TYPE_INVALID)
    abort();
  memcpy((char *)slot + sizeof(slot->header), (const char *)&body + sizeof(body.header),
         sizeof(body) - sizeof(body.header));
  if (local) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    (void)((const volatile unsigned char *)slot)[sizeof(*slot) - 1];
  }
  const uint16_t header =
      (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (1 << HSA_PACKET_HEADER_BARRIER) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&slot->header, header, __ATOMIC_RELEASE);
  if (local) {
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    (void)__atomic_load_n(&slot->header, __ATOMIC_ACQUIRE);
  }
  hsa_signal_store_screlease(queue->doorbell_signal, (hsa_signal_value_t)id);
}

static hsa_queue_t *descriptor_queue(hsa_agent_t gpu, bool local) {
  hsa_amd_queue_create_desc_t desc = {0};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = HSA_AMD_QUEUE_ENGINE_COMPUTE;
  desc.engine.compute.type = HSA_QUEUE_TYPE_MULTI;
  desc.queue_size_bytes = 64 * sizeof(hsa_barrier_and_packet_t);
  desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  desc.flags = local ? HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF
                     : HSA_AMD_QUEUE_CREATE_SYSTEM_MEM;
  check("intercept create", rocddi_hsa_queue_intercept_create_v1(gpu, &desc, 1));
  return desc.queue;
}

static uint64_t run(hsa_queue_t *queue, bool local) {
  hsa_signal_t done;
  check("signal create", hsa_signal_create(0, 0, NULL, &done));
  // Publish each pair in reverse reservation order. Run through wrap so
  // slot reuse depends on invalidation preceding the proxy's read index.
  const uint64_t count = 2 * (uint64_t)queue->size;
  for (uint64_t i = 0; i < count; i += 2) {
    hsa_signal_store_screlease(done, 2);
    if (hsa_queue_add_write_index_relaxed(queue, 2) != i) abort();
    publish(queue, i + 1, done, local);
    publish(queue, i, done, local);
    // The runner's watchdog leaves all GPU-reachable owners in place on timeout.
    while (hsa_signal_load_scacquire(done) != 0 ||
           hsa_queue_load_read_index_scacquire(queue) != i + 2)
      sched_yield();
  }
  check("queue destroy", hsa_queue_destroy(queue));
  check("signal destroy", hsa_signal_destroy(done));
  printf("intercepted %s ring completed %llu packets\n", local ? "local" : "system",
         (unsigned long long)count);
  return count;
}

int main(void) {
  hsa_agent_t gpu = {0};
  check("init", hsa_init());
  check("iterate agents", hsa_iterate_agents(find_gpu, &gpu));
  run(descriptor_queue(gpu, false), false);
  run(descriptor_queue(gpu, true), true);
  // The linked legacy tool replaces the standard queue creation slot and
  // registers a forwarding callback through the AMD table.
  hsa_queue_t *queue = NULL;
  check("tool queue create",
        hsa_queue_create(gpu, 64, HSA_QUEUE_TYPE_MULTI, NULL, NULL, 0, 0, &queue));
  if (!intercepted_packets(0)) {
    fputs("Legacy tool did not register its callback\n", stderr);
    return 1;
  }
  const uint64_t expected = run(queue, false);
  if (!intercepted_packets(expected)) {
    fputs("Legacy tool did not intercept every packet\n", stderr);
    return 1;
  }
  check("shutdown", hsa_shut_down());
  return 0;
}
