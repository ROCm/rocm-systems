// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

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

static hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void *out) {
  bool allocatable;
  hsa_status_t status = hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allocatable);
  if (status != HSA_STATUS_SUCCESS || !allocatable) return status;
  uint32_t flags;
  status = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if (status == HSA_STATUS_SUCCESS && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED))
    *(hsa_amd_memory_pool_t *)out = pool;
  return status;
}

struct copy_request {
  uint32_t *words;
  hsa_queue_t *public_queue;
  hsa_status_t destroy_status;
  hsa_status_t copy_status;
  atomic_bool finished;
};

static void copy_in_callback(void *arg) {
  struct copy_request *request = arg;
  request->destroy_status = hsa_queue_destroy(request->public_queue);
  request->copy_status = hsa_memory_copy(request->words + 1, request->words, sizeof(uint32_t));
  atomic_store_explicit(&request->finished, true, memory_order_release);
}

int main(void) {
  hsa_agent_t gpu = {0};
  hsa_amd_memory_pool_t pool = {0};
  check("init", hsa_init());
  check("iterate agents", hsa_iterate_agents(find_gpu, &gpu));
  check("iterate pools", hsa_amd_agent_iterate_memory_pools(gpu, find_pool, &pool));

  // GPU-only access rules out the host copy path even on a fully mapped BAR.
  // The default same-GPU copy route uses a private AQL dispatch queue.
  size_t size;
  void *memory;
  hsa_amd_vmem_alloc_handle_t handle;
  hsa_amd_memory_access_desc_t access = {HSA_ACCESS_PERMISSION_RW, gpu};
  check("granule", hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &size));
  check("reserve", hsa_amd_vmem_address_reserve(&memory, size, 0, 0));
  check("create", hsa_amd_vmem_handle_create(pool, size, MEMORY_TYPE_PINNED, 0, &handle));
  check("map", hsa_amd_vmem_map(memory, size, 0, handle, 0));
  check("set access", hsa_amd_vmem_set_access(memory, size, &access, 1));
  uint32_t words[2] = {99, 11};
  check("seed", hsa_memory_copy(memory, words, sizeof(words)));

  struct copy_request request = {.words = memory};
  check("public queue create", hsa_queue_create(
      gpu, 256, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, 0, &request.public_queue));
  check("schedule copy", hsa_amd_async_function(copy_in_callback, &request));
  const struct timespec delay = {.tv_nsec = 1000000};
  while (!atomic_load_explicit(&request.finished, memory_order_acquire))
    nanosleep(&delay, NULL);
  if (request.destroy_status != HSA_STATUS_ERROR_INVALID_RUNTIME_STATE) {
    fprintf(stderr, "public queue destruction inside callback returned 0x%x\n",
            (unsigned)request.destroy_status);
    return 1;
  }
  check("callback copy", request.copy_status);
  check("read back", hsa_memory_copy(words, memory, sizeof(words)));
  if (words[0] != 99 || words[1] != 99) {
    fprintf(stderr, "unexpected copy result %u %u\n", words[0], words[1]);
    return 1;
  }
  check("public queue destroy", hsa_queue_destroy(request.public_queue));
  check("unmap", hsa_amd_vmem_unmap(memory, size));
  check("release", hsa_amd_vmem_handle_release(handle));
  check("free", hsa_amd_vmem_address_free(memory, size));
  check("shutdown", hsa_shut_down());
  puts("HSA callback copy and queue retirement passed");
  return 0;
}
