// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef HSA_TEST_MEMORY_CONTRACTS_H
#define HSA_TEST_MEMORY_CONTRACTS_H

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(test)                                                          \
  do {                                                                         \
    if (!(test)) {                                                             \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test);               \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)
#define EXPECT(call, expected)                                                 \
  do {                                                                         \
    unsigned actual_status = (call);                                           \
    unsigned expected_status = (expected);                                     \
    if (actual_status != expected_status) {                                    \
      fprintf(stderr, "%s:%d: %s returned %#x, expected %#x\n", __FILE__,      \
              __LINE__, #call, actual_status, expected_status);                \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)
#define CHECK(call) EXPECT(call, HSA_STATUS_SUCCESS)
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))

struct endpoint {
  hsa_agent_t agent;
  hsa_amd_memory_pool_t pool;
  uint32_t flags;
  size_t granule;
};

static struct endpoint host = {
    .flags = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED};
static struct endpoint device = {
    .flags = HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED};

static hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void *arg) {
  struct endpoint *endpoint = arg;
  hsa_amd_segment_t segment;
  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT,
                                     &segment));
  if (!endpoint->pool.handle && segment == HSA_AMD_SEGMENT_GLOBAL) {
    bool allowed;
    uint32_t flags;
    CHECK(hsa_amd_memory_pool_get_info(
        pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed));
    CHECK(hsa_amd_memory_pool_get_info(
        pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags));
    if (allowed && (flags & endpoint->flags)) {
      endpoint->pool = pool;
      CHECK(hsa_amd_memory_pool_get_info(
          pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE,
          &endpoint->granule));
    }
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t find_agent(hsa_agent_t agent, void *arg) {
  (void)arg;
  hsa_device_type_t type;
  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  if (type != HSA_DEVICE_TYPE_CPU && type != HSA_DEVICE_TYPE_GPU)
    return HSA_STATUS_SUCCESS;
  struct endpoint *endpoint = type == HSA_DEVICE_TYPE_CPU ? &host : &device;
  if (!endpoint->pool.handle) {
    endpoint->agent = agent;
    CHECK(hsa_amd_agent_iterate_memory_pools(agent, find_pool, endpoint));
  }
  return HSA_STATUS_SUCCESS;
}

static void start(void) {
  CHECK(hsa_init());
  CHECK(hsa_iterate_agents(find_agent, NULL));
  REQUIRE(host.pool.handle && device.pool.handle && host.granule &&
          device.granule);
}

static inline hsa_amd_pointer_info_t describe(void *address) {
  hsa_amd_pointer_info_t info = {.size = sizeof(info)};
  CHECK(hsa_amd_pointer_info(address, &info, NULL, NULL, NULL));
  return info;
}

static inline hsa_signal_t signal_with_value(hsa_signal_value_t value) {
  hsa_signal_t signal;
  CHECK(hsa_signal_create(value, 0, NULL, &signal));
  return signal;
}

// The runner bounds each process. Retry spurious wakes and reject a negative
// completion, which indicates that the asynchronous operation failed.
static inline void join(hsa_signal_t signal) {
  hsa_signal_value_t value;
  do {
    value = hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1,
                                      UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
  } while (value > 0);
  REQUIRE(value == 0);
}
#endif
