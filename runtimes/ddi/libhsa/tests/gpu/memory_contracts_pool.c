// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compare the pool-wide claim with the actual access matrix. Validate legacy
// region sizes separately because a group region describes dispatch resources.
#include "memory_contracts.h"
#include <stddef.h>

struct access_matrix {
  hsa_amd_memory_pool_t pool;
  hsa_agent_t owner;
  bool all;
};

static hsa_status_t check_access(hsa_agent_t agent, void *arg) {
  struct access_matrix *matrix = arg;
  hsa_amd_memory_pool_access_t access;
  uint32_t hops;
  CHECK(hsa_amd_agent_memory_pool_get_info(
      agent, matrix->pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access));
  CHECK(hsa_amd_agent_memory_pool_get_info(
      agent, matrix->pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_NUM_LINK_HOPS,
      &hops));
  REQUIRE(access <= HSA_AMD_MEMORY_POOL_ACCESS_DISALLOWED_BY_DEFAULT);
  if (agent.handle == matrix->owner.handle)
    REQUIRE(hops == 0 &&
            access == HSA_AMD_MEMORY_POOL_ACCESS_ALLOWED_BY_DEFAULT);
  if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    REQUIRE(hops == 0);
    matrix->all = false;
  }

  // This provider collapses a topology route into one record. Guard the
  // first unused element also when the caller and pool share a node.
  hsa_amd_memory_pool_link_info_t links[2];
  REQUIRE(hops <= 1);
  memset(links, 0xa5, sizeof(links));
  CHECK(hsa_amd_agent_memory_pool_get_info(
      agent, matrix->pool, HSA_AMD_AGENT_MEMORY_POOL_INFO_LINK_INFO, links));
  for (size_t i = 0; i < sizeof(links[hops]); ++i)
    REQUIRE(((unsigned char *)&links[hops])[i] == 0xa5);
  if (hops)
    REQUIRE(links[0].link_type <= HSA_AMD_LINK_INFO_TYPE_XGMI);
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t check_pool(hsa_amd_memory_pool_t pool, void *arg) {
  struct access_matrix matrix = {pool, *(hsa_agent_t *)arg, true};
  CHECK(hsa_iterate_agents(check_access, &matrix));
  bool all;
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_ACCESSIBLE_BY_ALL, &all));
  REQUIRE(all == matrix.all);
  bool allowed;
  size_t granule, recommended;
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed));
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_GRANULE, &granule));
  CHECK(hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_REC_GRANULE, &recommended));
  if (allowed)
    REQUIRE(granule && recommended >= granule && recommended % granule == 0);
  else
    REQUIRE(!granule && !recommended);
  return HSA_STATUS_SUCCESS;
}

static void *decline_allocation(size_t bytes) {
  REQUIRE(bytes && bytes % sizeof(hsa_agent_t) == 0);
  return NULL;
}

static void legacy_allocation(hsa_region_t region, size_t granule,
                              size_t alignment) {
  void *ptr;
  CHECK(hsa_memory_allocate(region, granule, &ptr));
  REQUIRE(ptr && alignment && (uintptr_t)ptr % alignment == 0);
  CHECK(hsa_memory_assign_agent(ptr, host.agent, HSA_ACCESS_PERMISSION_RW));
  EXPECT(
      hsa_memory_assign_agent(ptr, (hsa_agent_t){0}, HSA_ACCESS_PERMISSION_RW),
      HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_memory_assign_agent(ptr, host.agent, HSA_ACCESS_PERMISSION_NONE),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_agents_allow_access(1, &device.agent, NULL, ptr));
  CHECK(hsa_amd_pointer_info_set_userdata(ptr, &host));

  unsigned char *last = (unsigned char *)ptr + granule - 1;
  hsa_amd_pointer_info_t info;
  memset(&info, 0xa5, sizeof(info));
  const uint32_t prefix = offsetof(hsa_amd_pointer_info_t, userData);
  info.size = prefix;
  CHECK(hsa_amd_pointer_info(last, &info, NULL, NULL, NULL));
  REQUIRE(info.size == prefix && info.type == HSA_EXT_POINTER_TYPE_HSA);
  REQUIRE(info.hostBaseAddress == ptr && info.sizeInBytes >= granule);
  for (size_t i = prefix; i < sizeof(info); ++i)
    REQUIRE(((unsigned char *)&info)[i] == 0xa5);

  uint32_t count = 0;
  hsa_agent_t *agents = NULL;
  info.size = sizeof(info);
  EXPECT(hsa_amd_pointer_info(last, &info, decline_allocation, &count, &agents),
         HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  CHECK(hsa_amd_pointer_info(last, &info, malloc, &count, &agents));
  REQUIRE(info.userData == &host);
  bool gpu = false;
  for (uint32_t i = 0; i < count; ++i)
    gpu |= agents[i].handle == device.agent.handle;
  REQUIRE(gpu);
  free(agents);

  bool migrates = true;
  EXPECT(hsa_amd_memory_pool_can_migrate(host.pool, device.pool, &migrates),
         HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  REQUIRE(!migrates);
  EXPECT(hsa_amd_memory_migrate(ptr, device.pool, 0),
         HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  REQUIRE(describe(last).userData == &host);
  CHECK(hsa_memory_free(ptr));
}

struct regions {
  bool host, group;
};

static hsa_status_t check_region(hsa_region_t region, void *arg) {
  struct regions *seen = arg;
  hsa_region_segment_t segment;
  size_t size, maximum;
  bool allowed, host_accessible;
  void *base;
  uint32_t width, clock;
  CHECK(hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment));
  CHECK(hsa_region_get_info(region, HSA_REGION_INFO_SIZE, &size));
  CHECK(hsa_region_get_info(region, HSA_REGION_INFO_ALLOC_MAX_SIZE, &maximum));
  CHECK(hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED,
                            &allowed));
  CHECK(hsa_region_get_info(
      region, (hsa_region_info_t)HSA_AMD_REGION_INFO_HOST_ACCESSIBLE,
      &host_accessible));
  CHECK(hsa_region_get_info(region, (hsa_region_info_t)HSA_AMD_REGION_INFO_BASE,
                            &base));
  CHECK(hsa_region_get_info(
      region, (hsa_region_info_t)HSA_AMD_REGION_INFO_BUS_WIDTH, &width));
  CHECK(hsa_region_get_info(
      region, (hsa_region_info_t)HSA_AMD_REGION_INFO_MAX_CLOCK_FREQUENCY,
      &clock));
  REQUIRE(maximum <= size);
  if (segment == HSA_REGION_SEGMENT_GROUP) {
    REQUIRE(!allowed && !host_accessible && maximum > 0);
    void *ptr;
    EXPECT(hsa_memory_allocate(region, 1, &ptr),
           HSA_STATUS_ERROR_INVALID_ALLOCATION);
    seen->group = true;
  } else if (segment == HSA_REGION_SEGMENT_GLOBAL && allowed &&
             host_accessible && !seen->host) {
    uint32_t flags;
    CHECK(hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags));
    if (flags & HSA_REGION_GLOBAL_FLAG_FINE_GRAINED) {
      size_t granule, alignment;
      CHECK(hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_GRANULE,
                                &granule));
      CHECK(hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALIGNMENT,
                                &alignment));
      REQUIRE(granule && granule <= maximum);
      legacy_allocation(region, granule, alignment);
      seen->host = true;
    }
  }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t check_agent(hsa_agent_t agent, void *arg) {
  (void)arg;
  CHECK(hsa_amd_agent_iterate_memory_pools(agent, check_pool, &agent));
  return HSA_STATUS_SUCCESS;
}

// A host group may have a CPU-only alias and a second registration visible
// to all GPUs. Releasing one alias must preserve both until the final unlock.
static void overlapping_locks(void) {
  void *page;
  REQUIRE(posix_memalign(&page, host.granule, host.granule) == 0);
  void *alias = NULL, *cpu = NULL;
  hsa_agent_t bad = {0};
  EXPECT(hsa_amd_memory_lock_to_pool(page, 64, NULL, 0, device.pool, 0, &alias),
         HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  EXPECT(hsa_amd_memory_lock(page, 64, &bad, 1, &alias),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_memory_lock(page, 64, &host.agent, 0, &alias),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(!alias);
  CHECK(hsa_amd_memory_lock_to_pool(page, 128, &host.agent, 1, host.pool, 0,
                                    &cpu));
  REQUIRE(cpu == page);
  CHECK(hsa_amd_memory_lock(page, 64, NULL, 0, &alias));
  hsa_amd_pointer_info_t info = describe(alias);
  REQUIRE(info.type == HSA_EXT_POINTER_TYPE_LOCKED &&
          info.hostBaseAddress == page);
  REQUIRE(info.sizeInBytes == 64);

  // The provider also accepts a locked agent alias in pool_free.
  CHECK(hsa_amd_memory_pool_free(alias));
  REQUIRE(describe(alias).type == HSA_EXT_POINTER_TYPE_LOCKED);
  REQUIRE(describe((unsigned char *)page + 127).sizeInBytes == 128);
  CHECK(hsa_amd_memory_unlock(page));
  EXPECT(hsa_amd_memory_unlock(page), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(describe(page).type == HSA_EXT_POINTER_TYPE_UNKNOWN);
  free(page);
}

// Two requests fit the same native mapping. Only the new extent and metadata
// may be visible after the first registration ends, even if the VA is reused.
static void replace_small_allocation(void) {
  void *ptr;
  CHECK(hsa_amd_memory_pool_allocate(device.pool, device.granule, 0, &ptr));
  CHECK(hsa_amd_pointer_info_set_userdata(ptr, &device));
  CHECK(hsa_amd_memory_pool_free(ptr));
  REQUIRE(describe(ptr).type == HSA_EXT_POINTER_TYPE_UNKNOWN);
  EXPECT(hsa_amd_memory_pool_free(ptr), HSA_STATUS_ERROR_INVALID_ALLOCATION);

  CHECK(hsa_amd_memory_pool_allocate(device.pool, 17, 0, &ptr));
  hsa_amd_pointer_info_t info = describe((char *)ptr + 16);
  REQUIRE(info.type == HSA_EXT_POINTER_TYPE_HSA && !info.userData);
  REQUIRE(info.sizeInBytes == 17 && info.agentOwner.handle == device.agent.handle);
  REQUIRE(describe((char *)ptr + 17).type == HSA_EXT_POINTER_TYPE_UNKNOWN);
  CHECK(hsa_amd_memory_pool_free(ptr));
}

int main(void) {
  start();
  replace_small_allocation();
  CHECK(hsa_iterate_agents(check_agent, NULL));
  overlapping_locks();
  struct regions seen = {0};
  CHECK(hsa_agent_iterate_regions(device.agent, check_region, &seen));
  REQUIRE(seen.host && seen.group);
  unsigned char buffer[16] = {0};
  EXPECT(hsa_memory_register(buffer, 0), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_memory_register(buffer, sizeof(buffer)));
  CHECK(hsa_memory_deregister(buffer, sizeof(buffer)));
  CHECK(hsa_memory_free(NULL));
  CHECK(hsa_shut_down());
  return 0;
}
