// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Run with an empty ROCR_VISIBLE_DEVICES. CPU topology and host operations
// remain available even though no GPU can provide native allocation backing.
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#define REQUIRE(test)                                                          \
  do {                                                                         \
    if (!(test)) {                                                             \
      fprintf(stderr, "CPU memory check failed at line %d: %s\n", __LINE__,     \
              #test);                                                          \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)
#define CHECK(call) REQUIRE((call) == HSA_STATUS_SUCCESS)

static hsa_status_t check_region(hsa_region_t region, void *arg) {
  bool allowed;
  CHECK(hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED,
                            &allowed));
  REQUIRE(!allowed);
  size_t maximum;
  CHECK(hsa_region_get_info(region, HSA_REGION_INFO_ALLOC_MAX_SIZE, &maximum));
  REQUIRE(maximum == 0);
  void *ptr = NULL;
  REQUIRE(hsa_memory_allocate(region, 1, &ptr) ==
          HSA_STATUS_ERROR_INVALID_ALLOCATION);
  *(bool *)arg = true;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t check_pool(hsa_amd_memory_pool_t pool, void *arg) {
  bool allowed;
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed));
  REQUIRE(!allowed);
  size_t maximum;
  CHECK(hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_ALLOC_MAX_SIZE,
                                     &maximum));
  REQUIRE(maximum == 0);
  long page = sysconf(_SC_PAGESIZE);
  REQUIRE(page > 0);
  hsa_amd_vmem_alloc_handle_t handle = {0};
  REQUIRE(hsa_amd_vmem_handle_create(pool, (size_t)page, MEMORY_TYPE_NONE, 0,
                                     &handle) ==
          HSA_STATUS_ERROR_INVALID_ALLOCATION);
  void *ptr = NULL;
  REQUIRE(hsa_amd_memory_pool_allocate(pool, (size_t)page, 0, &ptr) ==
          HSA_STATUS_ERROR_INVALID_ALLOCATION);
  *(bool *)arg = true;
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t check_cpu(hsa_agent_t agent, void *arg) {
  hsa_device_type_t type;
  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  REQUIRE(type == HSA_DEVICE_TYPE_CPU);
  bool region = false, pool = false;
  CHECK(hsa_amd_agent_iterate_memory_pools(agent, check_pool, &pool));
  CHECK(hsa_agent_iterate_regions(agent, check_region, &region));
  REQUIRE(pool && region);
  *(hsa_agent_t *)arg = agent;
  return HSA_STATUS_SUCCESS;
}

static void wait_for_copy(hsa_signal_t done) {
  hsa_signal_value_t value;
  do {
    value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1,
                                      UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
  } while (value > 0);
  REQUIRE(value == 0);
}

int main(void) {
  CHECK(hsa_init());
  hsa_agent_t cpu = {0};
  CHECK(hsa_iterate_agents(check_cpu, &cpu));
  REQUIRE(cpu.handle != 0);

  // The failed allocations must leave the session usable through shutdown.
  uint32_t src = 0x12345678, dst = 0, gated_dst = 0;
  hsa_signal_t gate, gated_done, done;
  CHECK(hsa_signal_create(1, 0, NULL, &gate));
  CHECK(hsa_signal_create(1, 0, NULL, &gated_done));
  CHECK(hsa_signal_create(1, 0, NULL, &done));
  CHECK(hsa_amd_memory_async_copy(&gated_dst, cpu, &src, cpu, sizeof(src), 1,
                                  &gate, gated_done));

  // Independent work must finish while the first worker waits on the host.
  // Reset and reuse the same completion signal across successive submissions.
  for (unsigned i = 0; i < 8; ++i) {
    dst = 0;
    hsa_signal_store_screlease(done, 1);
    CHECK(hsa_amd_memory_async_copy(&dst, cpu, &src, cpu, sizeof(src), 0, NULL,
                                    done));
    wait_for_copy(done);
    REQUIRE(dst == src);
  }
  REQUIRE(hsa_signal_load_scacquire(gated_done) == 1);
  hsa_signal_store_screlease(gate, 0);
  wait_for_copy(gated_done);
  REQUIRE(gated_dst == src);
  CHECK(hsa_signal_destroy(done));

  // Shutdown must cancel the pending wait and join all copy workers.
  hsa_signal_store_screlease(gate, 1);
  hsa_signal_store_screlease(gated_done, 1);
  gated_dst = 0;
  CHECK(hsa_amd_memory_async_copy(&gated_dst, cpu, &src, cpu, sizeof(src), 1,
                                  &gate, gated_done));
  CHECK(hsa_shut_down());
  REQUIRE(gated_dst == 0);
  return 0;
}
