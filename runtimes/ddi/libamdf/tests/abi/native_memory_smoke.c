// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* CPU CREATE/REGISTER and explicit subrange mapping; optional GPU allocation.
 * Set AMDF_REQUIRE_GPU=1 to require native GPU memory qualification. */
#define _POSIX_C_SOURCE 200809L
#include <amdf/amdf.h>
#include <amdf/gpu.h>
#ifdef ROCDDI_TEST_SHARED_HSA
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#endif
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(condition)                                                       \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "AMDF memory check failed at line %d: %s\n", __LINE__,   \
              #condition);                                                     \
      return 1;                                                                \
    }                                                                          \
  } while (0)
#define INIT(record, tag)                                                      \
  do {                                                                         \
    memset(&(record), 0, sizeof(record));                                      \
    (record).type = (tag);                                                     \
    (record).structure_size = (uint32_t)sizeof(record);                        \
  } while (0)
#define API_ERROR(code) amdf_make_api_status(AMDF_STATUS_CODE_##code)

static int check_mapping(const amdf_api_t *api, amdf_memory_t *memory,
                         unsigned char *registered_base, uint64_t identity) {
  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  map.byte_offset = 3;
  map.byte_length = 257;
  map.flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
  amdf_host_mapping_t *mapping = NULL;
  CHECK(api->memory_map(memory, &map, &mapping) == AMDF_STATUS_OK);
  amdf_host_mapping_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO);
  CHECK(api->host_mapping_query_info(mapping, &info) == AMDF_STATUS_OK);
  CHECK(info.pointer != NULL && info.memory_byte_offset == 3 &&
        info.byte_length == 257);
  CHECK((info.flags & map.flags) == map.flags);
  CHECK(info.byte_offset_granularity == 1 && info.byte_length_granularity == 1);
  if (registered_base)
    CHECK(info.pointer == registered_base + 3);
  if (identity)
    CHECK((uintptr_t)info.pointer == identity + map.byte_offset);
  volatile unsigned char *bytes = (volatile unsigned char *)info.pointer;
  bytes[0] = 0xa5;
  bytes[256] = 0x5a;
  CHECK(bytes[0] == 0xa5 && bytes[256] == 0x5a);
  if (registered_base) {
    CHECK(info.properties == (AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                              AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK));
    CHECK(info.cache_line_size != 0);
    CHECK(info.flush.kind == AMDF_CACHE_TRANSITION_KIND_RANGE);
    CHECK(info.invalidate.kind == AMDF_CACHE_TRANSITION_KIND_RANGE);
  } else {
    CHECK(info.cache_line_size != 0);
    CHECK(info.flush.host_operation == AMDF_HOST_CACHE_OPERATION_FLUSH);
    CHECK(info.invalidate.host_operation ==
          AMDF_HOST_CACHE_OPERATION_INVALIDATE);
  }
  CHECK(api->host_mapping_cache_control(
            mapping, AMDF_HOST_CACHE_OPERATION_FLUSH, 1, 255) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_cache_control(mapping,
                                        AMDF_HOST_CACHE_OPERATION_INVALIDATE, 1,
                                        255) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_cache_control(mapping,
                                        AMDF_HOST_CACHE_OPERATION_FLUSH, 257,
                                        0) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_cache_control(mapping,
                                        AMDF_HOST_CACHE_OPERATION_FLUSH, 257,
                                        1) == API_ERROR(INVALID_ARGUMENT));
  amdf_host_mapping_info_t saved;
  info.structure_size = 0;
  memcpy(&saved, &info, sizeof(saved));
  CHECK(api->host_mapping_query_info(mapping, &info) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(memcmp(&saved, &info, sizeof(info)) == 0);
  CHECK(api->host_mapping_destroy(mapping) == AMDF_STATUS_OK);
  return 0;
}

static int check_pair_identity(const amdf_api_t *api,
                               amdf_memory_scope_t *scope,
                               const amdf_memory_create_info_t *create,
                               amdf_memory_t *memory, int registered) {
  /* Separate CREATE calls have distinct known backing. Two REGISTER calls over
   * the same address have no proven physical identity. The API distinguishes
   * those cases even though both reject a cross-resource cache-pair query. */
  amdf_memory_t *peer = NULL;
  CHECK(api->memory_create(scope, create, &peer, NULL) == AMDF_STATUS_OK);
  amdf_memory_t *resources[2] = {memory, peer};
  amdf_host_mapping_t *mappings[2] = {NULL, NULL};
  amdf_memory_site_t sites[2];
  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  map.byte_length = create->byte_length;
  map.flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
  for (unsigned i = 0; i < 2; ++i) {
    CHECK(api->memory_map(resources[i], &map, &mappings[i]) == AMDF_STATUS_OK);
    INIT(sites[i], AMDF_STRUCTURE_TYPE_MEMORY_SITE);
    sites[i].kind = AMDF_MEMORY_SITE_KIND_HOST;
    sites[i].value.host.mapping = mappings[i];
  }
  amdf_memory_pair_info_t pair;
  INIT(pair, AMDF_STRUCTURE_TYPE_MEMORY_PAIR_INFO);
  /* A single qualified mapping always describes shared backing with itself. */
  amdf_memory_pair_info_t saved;
  memcpy(&saved, &pair, sizeof(saved));
  CHECK(api->memory_query_pair_info(&sites[0], &sites[0], &pair) ==
        AMDF_STATUS_OK);
  CHECK((pair.flags & AMDF_MEMORY_PAIR_FLAG_SHARED_BACKING_REACHABLE) != 0);
  memcpy(&saved, &pair, sizeof(saved));
  CHECK(api->memory_query_pair_info(&sites[0], &sites[1], &pair) ==
        (registered ? API_ERROR(UNSUPPORTED) : API_ERROR(FAILED_PRECONDITION)));
  CHECK(memcmp(&saved, &pair, sizeof(pair)) == 0);
  for (unsigned i = 0; i < 2; ++i)
    CHECK(api->host_mapping_destroy(mappings[i]) == AMDF_STATUS_OK);
  CHECK(api->memory_destroy(peer, NULL) == AMDF_STATUS_OK);
  return 0;
}

static int check_cpu_profile(const amdf_api_t *api, amdf_memory_scope_t *scope,
                             const amdf_memory_profile_t *profile) {
  const int registered =
      (profile->roles & AMDF_MEMORY_PROFILE_ROLE_REGISTER) != 0;
  CHECK((profile->roles & AMDF_MEMORY_PROFILE_ROLE_HOST_MAP) != 0);
  const amdf_memory_construction_capabilities_t *limits =
      registered ? &profile->registration : &profile->allocation;
  CHECK(limits->byte_length_granularity == 1);
  CHECK(limits->native_byte_length_granularity != 0);
  CHECK(limits->native_byte_length_prefix == 0);
  unsigned char *host = NULL;
  if (registered) {
    CHECK(limits->registered_host_pointer_alignment == 1);
    CHECK(limits->registered_host_properties ==
          (AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
           AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK));
    host = (unsigned char *)malloc(8192);
    CHECK(host != NULL);
    memset(host, 0, 8192);
  }
  amdf_memory_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
  create.memory_profile_ordinal = profile->ordinal;
  create.byte_length = 4097;
  create.required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
  create.registered_host_pointer = registered ? host + 1 : NULL;
  create.registered_host_properties =
      registered
          ? limits->registered_host_properties
          : (amdf_host_memory_properties_t)AMDF_HOST_MEMORY_PROPERTY_NONE;
  amdf_memory_t *memory = NULL;
  CHECK(api->memory_create(scope, &create, &memory, NULL) == AMDF_STATUS_OK);
  amdf_memory_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_INFO);
  CHECK(api->memory_query_info(memory, &info) == AMDF_STATUS_OK);
  CHECK(info.byte_length == 4097 && info.access_count == 0);
  const uint64_t expected_native_length =
      (info.byte_length + limits->native_byte_length_prefix +
       limits->native_byte_length_granularity - 1) /
      limits->native_byte_length_granularity *
      limits->native_byte_length_granularity;
  CHECK(info.source_byte_offset ==
        (registered ? (uint64_t)(uintptr_t)(host + 1) &
                          (limits->native_byte_length_granularity - 1)
                    : limits->native_byte_length_prefix));
  CHECK(registered || info.native_allocation_byte_length ==
                          expected_native_length);
  CHECK(info.native_allocation_granularity ==
        limits->native_byte_length_granularity);
  CHECK(check_mapping(api, memory, registered ? host + 1 : NULL, 0) == 0);
  CHECK(check_pair_identity(api, scope, &create, memory, registered) == 0);
  if (registered)
    CHECK(host[4] == 0xa5 && host[260] == 0x5a);
  uint64_t address = UINT64_C(0xfeedface);
  CHECK(api->memory_query_address(memory, 0, AMDF_MEMORY_ADDRESS_GPU,
                                  &address) == API_ERROR(OUT_OF_RANGE));
  CHECK(address == UINT64_C(0xfeedface));
  amdf_memory_map_info_t read_only;
  INIT(read_only, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  read_only.flags = AMDF_MEMORY_MAP_FLAG_READ;
  amdf_host_mapping_t *view = NULL;
  CHECK(api->memory_map(memory, &read_only, &view) == API_ERROR(INVALID_ARGUMENT));
  CHECK(!view);
  read_only.byte_length = 1;
  CHECK(api->memory_map(memory, &read_only, &view) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_cache_control(view, UINT32_MAX, 0, 1) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(api->host_mapping_cache_control(view, AMDF_HOST_CACHE_OPERATION_FLUSH, 0,
                                        1) == API_ERROR(FAILED_PRECONDITION));
  CHECK(api->host_mapping_cache_control(view, AMDF_HOST_CACHE_OPERATION_FLUSH, 0,
                                        0) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_destroy(view) == AMDF_STATUS_OK);

  amdf_memory_export_info_t export_info;
  INIT(export_info, AMDF_STRUCTURE_TYPE_MEMORY_EXPORT_INFO);
  export_info.external_memory_type = AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD;
  amdf_external_memory_t external = {0};
  external.byte_length = UINT64_MAX;
  CHECK(api->memory_export(memory, &export_info, &external) ==
        API_ERROR(INVALID_ARGUMENT));
  export_info.byte_length = 1;
  CHECK(api->memory_export(memory, &export_info, &external) ==
        API_ERROR(UNSUPPORTED));
  CHECK(external.byte_length == UINT64_MAX);
  CHECK(api->memory_destroy(memory, NULL) == AMDF_STATUS_OK);
  if (registered) {
    host[1] = 0x7a;
    CHECK(host[1] == 0x7a);
    free(host);
  }
  if (!registered) {
    create.placement.kind = AMDF_MEMORY_PLACEMENT_KIND_HOST_NUMA;
    create.placement.node = UINT32_MAX;
    amdf_memory_t *unplaced = NULL;
    CHECK(api->memory_create(scope, &create, &unplaced, NULL) ==
          API_ERROR(OUT_OF_RANGE));
    CHECK(!unplaced);
    create.placement.kind = AMDF_MEMORY_PLACEMENT_KIND_NONE;
    create.placement.node = 0;
  }
  create.registered_host_pointer = NULL;
  create.byte_length = 0;
  amdf_memory_t *sentinel = (amdf_memory_t *)&create;
  memory = sentinel;
  CHECK(api->memory_create(scope, &create, &memory, NULL) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(memory == sentinel);
  return 0;
}

static int
check_gpu_registration(const amdf_api_t *api, amdf_memory_scope_t *scope,
                       const amdf_memory_profile_t *profile,
                       const amdf_memory_access_capabilities_t *capabilities,
                       const amdf_memory_device_access_t *access) {
  CHECK((profile->roles & AMDF_MEMORY_PROFILE_ROLE_REGISTER) != 0);
  CHECK(profile->registration.registered_host_pointer_alignment == 1);
  CHECK(profile->registration.minimum_alignment == 1);
  CHECK(capabilities->device_address.minimum_alignment == 1);
  CHECK((capabilities->guaranteed_flags &
         (AMDF_MEMORY_FLAG_HOST_COHERENT | AMDF_MEMORY_FLAG_DEVICE_ADDRESS)) ==
        (AMDF_MEMORY_FLAG_HOST_COHERENT | AMDF_MEMORY_FLAG_DEVICE_ADDRESS));
  const long page_value = sysconf(_SC_PAGESIZE);
  CHECK(page_value > 0);
  const size_t page = (size_t)page_value;
  CHECK((page & (page - 1)) == 0);
  void *allocation = NULL;
  CHECK(posix_memalign(&allocation, page, page * 3) == 0);
  unsigned char *host = (unsigned char *)allocation + 37;
  const uint64_t bytes = (uint64_t)page + 1;
  memset(allocation, 0, page * 3);

  amdf_memory_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
  create.memory_profile_ordinal = profile->ordinal;
  create.access_count = 1;
  create.required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
  create.byte_length = bytes;
  create.registered_host_pointer = host;
  create.registered_host_properties =
      profile->registration.registered_host_properties;
  create.accesses = access;
  amdf_memory_t *memory = NULL;
  CHECK(api->memory_create(scope, &create, &memory, NULL) == AMDF_STATUS_OK);

  amdf_memory_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_INFO);
  CHECK(api->memory_query_info(memory, &info) == AMDF_STATUS_OK);
  const uint64_t source_offset = (uint64_t)(uintptr_t)host & (page - 1);
  const uint64_t native_length =
      (source_offset + bytes + page - 1) & ~((uint64_t)page - 1);
  CHECK(info.memory_class == AMDF_MEMORY_CLASS_SYSTEM);
  CHECK(info.flags == AMDF_MEMORY_FLAG_HOST_VISIBLE);
  CHECK(info.source_byte_offset == source_offset);
  CHECK(info.byte_length == bytes);
  CHECK(info.native_allocation_byte_length == native_length);
  CHECK(info.native_allocation_granularity == page);
  CHECK(info.physical_backing_id.words[0] == 0);
  CHECK(info.physical_backing_id.words[1] == 0);

  amdf_memory_access_info_t actual;
  INIT(actual, AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_INFO);
  CHECK(api->memory_query_access_info(memory, 0, &actual) == AMDF_STATUS_OK);
  CHECK(actual.access == access->requirements.access);
  CHECK((actual.flags & AMDF_MEMORY_FLAG_HOST_COHERENT) != 0);
  CHECK((actual.flags & AMDF_MEMORY_FLAG_DEVICE_ADDRESS) != 0);
  uint64_t gpu_address = 0;
  CHECK(api->memory_query_address(memory, 0, AMDF_MEMORY_ADDRESS_GPU,
                                  &gpu_address) == AMDF_STATUS_OK);
  const uint64_t common_bits = (uint64_t)(uintptr_t)host | gpu_address;
  const uint64_t common_alignment = common_bits & (~common_bits + 1);
  CHECK(info.alignment == common_alignment);

  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  map.byte_length = bytes;
  map.flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
  amdf_host_mapping_t *mapping = NULL;
  CHECK(api->memory_map(memory, &map, &mapping) == AMDF_STATUS_OK);
  amdf_host_mapping_info_t host_info;
  INIT(host_info, AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO);
  CHECK(api->host_mapping_query_info(mapping, &host_info) == AMDF_STATUS_OK);
  CHECK(host_info.pointer == host);
  CHECK(host_info.properties == (AMDF_HOST_MEMORY_PROPERTY_READ_CACHED |
                                 AMDF_HOST_MEMORY_PROPERTY_WRITE_BACK));
  CHECK(host_info.flush.kind == AMDF_CACHE_TRANSITION_KIND_RANGE);
  CHECK(host_info.invalidate.kind == AMDF_CACHE_TRANSITION_KIND_RANGE);
  CHECK(api->host_mapping_cache_control(mapping,
                                        AMDF_HOST_CACHE_OPERATION_FLUSH, 0,
                                        bytes) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_destroy(mapping) == AMDF_STATUS_OK);

  create.minimum_alignment = 64;
  amdf_memory_t *sentinel = (amdf_memory_t *)&create;
  amdf_memory_t *rejected = sentinel;
  CHECK(api->memory_create(scope, &create, &rejected, NULL) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(rejected == sentinel);
  create.minimum_alignment = 1;
  create.registered_host_pointer = (void *)(UINTPTR_MAX - 7);
  CHECK(api->memory_create(scope, &create, &rejected, NULL) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(rejected == sentinel);

  CHECK(api->memory_destroy(memory, NULL) == AMDF_STATUS_OK);
  host[0] = 0xa5;
  CHECK(host[0] == 0xa5);
  free(allocation);
  return 0;
}

#ifdef ROCDDI_TEST_SHARED_HSA
/* The primary VM is shared by the two frontends. A borrowed HSA lock
 * rejects release before native mutation. Retrying must still find the
 * AMDF owner in the instance's list of host-visible allocations. */
static int check_hsa_borrow(const amdf_api_t *api, amdf_memory_t *memory,
                            uint64_t address, uint64_t length) {
  void *host = (void *)(uintptr_t)address;
  void *device = NULL;
  CHECK(hsa_init() == HSA_STATUS_SUCCESS);
  CHECK(hsa_amd_memory_lock(host, (size_t)length, NULL, 0, &device) ==
        HSA_STATUS_SUCCESS);
  CHECK(device == host);
  for (int attempt = 0; attempt < 2; ++attempt) {
    amdf_memory_release_info_t release = {0};
    CHECK(api->memory_destroy(memory, &release) == API_ERROR(BUSY));
    CHECK(release.status == API_ERROR(BUSY));
    CHECK(release.abandoned_byte_length == 0);
  }
  CHECK(hsa_amd_memory_unlock(host) == HSA_STATUS_SUCCESS);
  CHECK(hsa_shut_down() == HSA_STATUS_SUCCESS);
  return 0;
}
#endif

/* Two activated handles can share one VM. Admission still uses exact handles,
 * and each access record must name the requesting device. */
static int check_shared_vm(const amdf_api_t *api, const amdf_gpu_api_t *gpu,
                           amdf_endpoint_t *endpoint,
                           amdf_memory_scope_t *scope,
                           amdf_memory_device_access_t first,
                           uint32_t allocation_profile,
                           uint32_t registration_profile) {
  amdf_gpu_device_create_info_t create_device;
  INIT(create_device, AMDF_STRUCTURE_TYPE_GPU_DEVICE_CREATE_INFO);
  amdf_device_t *second = NULL;
  CHECK(gpu->device_create(endpoint, &create_device, &second) ==
        AMDF_STATUS_OK);
  amdf_memory_device_access_t access[] = {first, first};
  amdf_memory_profile_t profile;
  INIT(profile, AMDF_STRUCTURE_TYPE_MEMORY_PROFILE);
  amdf_memory_access_capabilities_t caps[2];
  for (unsigned i = 0; i != 2; ++i)
    INIT(caps[i], AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES);
  profile.ordinal = UINT32_MAX;
  CHECK(api->memory_scope_query_device_profile(scope, allocation_profile, 2,
                                               access, &profile, caps) ==
        API_ERROR(INVALID_ARGUMENT));
  access[1].device = second;
  access[1].requirements.access = AMDF_MEMORY_ACCESS_READ;
  CHECK(api->memory_scope_query_device_profile(scope, allocation_profile, 2,
                                               access, &profile,
                                               caps) == API_ERROR(UNSUPPORTED));
  CHECK(profile.ordinal == UINT32_MAX);
  access[1].requirements = first.requirements;
  CHECK(api->memory_scope_query_device_profile(scope, allocation_profile, 2,
                                               access, &profile,
                                               caps) == AMDF_STATUS_OK);
  CHECK(profile.ordinal == allocation_profile);
  amdf_memory_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
  create.memory_profile_ordinal = allocation_profile;
  create.access_count = 2;
  create.accesses = access;
  create.byte_length = profile.allocation.native_byte_length_granularity;
  create.required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
  amdf_memory_t *source = NULL;
  CHECK(api->memory_create(scope, &create, &source, NULL) == AMDF_STATUS_OK);
  amdf_memory_info_t source_info;
  INIT(source_info, AMDF_STRUCTURE_TYPE_MEMORY_INFO);
  CHECK(api->memory_query_info(source, &source_info) == AMDF_STATUS_OK);
  CHECK(source_info.access_count == 2);
  uint64_t address[2];
  for (unsigned i = 0; i != 2; ++i) {
    amdf_gpu_device_info_t device;
    INIT(device, AMDF_STRUCTURE_TYPE_GPU_DEVICE_INFO);
    CHECK(gpu->device_query_info(access[i].device, &device) == AMDF_STATUS_OK);
    amdf_memory_access_info_t info;
    INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_INFO);
    CHECK(api->memory_query_access_info(source, i, &info) == AMDF_STATUS_OK);
    CHECK(info.ordinal == i &&
          amdf_device_id_is_equal(&info.device_id, &device.id));
    CHECK(api->memory_query_address(source, i, AMDF_MEMORY_ADDRESS_GPU,
                                    &address[i]) == AMDF_STATUS_OK);
  }
  CHECK(address[0] == address[1]);
  uint64_t unchanged = UINT64_MAX;
  CHECK(api->memory_query_address(source, 0, UINT32_MAX, &unchanged) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(api->memory_query_address(source, 0, AMDF_MEMORY_ADDRESS_XDNA_FIRMWARE,
                                  &unchanged) == API_ERROR(UNSUPPORTED));
  CHECK(unchanged == UINT64_MAX);

  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  map.byte_offset = 37;
  map.byte_length = 512;
  map.flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
  amdf_host_mapping_t *mapping = NULL;
  CHECK(api->memory_map(source, &map, &mapping) == AMDF_STATUS_OK);
  amdf_host_mapping_info_t host;
  INIT(host, AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO);
  CHECK(api->host_mapping_query_info(mapping, &host) == AMDF_STATUS_OK);
  CHECK(api->memory_scope_query_device_profile(scope, registration_profile, 1,
                                               &access[1], &profile,
                                               caps) == AMDF_STATUS_OK);
  create.memory_profile_ordinal = registration_profile;
  create.access_count = 1;
  create.accesses = &access[1];
  create.registered_host_pointer = host.pointer;
  create.registered_host_properties =
      profile.registration.registered_host_properties;
  create.byte_length = map.byte_length;
  amdf_memory_t *alias = NULL;
  CHECK(api->memory_create(scope, &create, &alias, NULL) == AMDF_STATUS_OK);
  amdf_memory_info_t alias_info;
  INIT(alias_info, AMDF_STRUCTURE_TYPE_MEMORY_INFO);
  CHECK(api->memory_query_info(alias, &alias_info) == AMDF_STATUS_OK);
  CHECK(alias_info.byte_length == map.byte_length);
  CHECK(alias_info.source_byte_offset ==
        source_info.source_byte_offset + map.byte_offset);
  CHECK(alias_info.native_allocation_byte_length ==
        source_info.native_allocation_byte_length);
  CHECK(memcmp(&alias_info.physical_backing_id,
               &source_info.physical_backing_id,
               sizeof(source_info.physical_backing_id)) == 0);
  uint64_t alias_address;
  CHECK(api->memory_query_address(alias, 0, AMDF_MEMORY_ADDRESS_GPU,
                                  &alias_address) == AMDF_STATUS_OK);
  CHECK(alias_address == address[1] + map.byte_offset);
  CHECK(check_mapping(api, alias, host.pointer, 0) == 0);
  CHECK(api->memory_destroy(alias, NULL) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_destroy(mapping) == AMDF_STATUS_OK);
  CHECK(api->memory_destroy(source, NULL) == AMDF_STATUS_OK);
  CHECK(api->device_destroy(second) == AMDF_STATUS_OK);
  return 0;
}

static int check_rejected_imports(const amdf_api_t *api,
                                  amdf_memory_scope_t *scope) {
  amdf_memory_import_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_IMPORT_INFO);
  amdf_external_memory_t cases[6] = {0};
  cases[0].type = AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD;
  cases[0].payload.file_descriptor = -1;
  cases[1].type = AMDF_EXTERNAL_MEMORY_TYPE_OPAQUE_FD;
  cases[1].payload.file_descriptor = -1;
  cases[2].type = AMDF_EXTERNAL_MEMORY_TYPE_HOST_POINTER;
  cases[3].type = AMDF_EXTERNAL_MEMORY_TYPE_DEVICE_ADDRESS;
  cases[4].type = AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD;
  cases[4].source_byte_offset = UINT64_MAX;
  cases[5].type = UINT32_MAX;
  for (unsigned i = 0; i != sizeof(cases) / sizeof(cases[0]); ++i) {
    cases[i].byte_length = 1;
    amdf_external_memory_t saved;
    memcpy(&saved, &cases[i], sizeof(saved));
    amdf_memory_release_info_t release = {UINT64_MAX, UINT64_MAX};
    amdf_memory_t *memory = NULL;
    CHECK(api->memory_import(scope, &info, &cases[i], &memory, &release) ==
          API_ERROR(INVALID_ARGUMENT));
    CHECK(!memory && memcmp(&saved, &cases[i], sizeof(saved)) == 0);
    CHECK(release.status == AMDF_STATUS_OK &&
          release.abandoned_byte_length == 0);
  }
  return 0;
}

static int check_gpu_memory(const amdf_api_t *api, amdf_instance_t *instance,
                            amdf_memory_scope_t *scope, uint32_t lifetime) {
#ifndef ROCDDI_TEST_SHARED_HSA
  (void)lifetime;
#endif
  const void *extension = NULL;
  CHECK(api->query_extension(AMDF_EXTENSION_GPU, 1, 1, &extension) ==
        AMDF_STATUS_OK);
  const amdf_gpu_api_t *gpu = (const amdf_gpu_api_t *)extension;
  uint32_t count = 0;
  CHECK(api->endpoint_enumerate(instance, 0, NULL, &count) == AMDF_STATUS_OK);
  CHECK(count != 0);
  amdf_endpoint_summary_t *summaries =
      (amdf_endpoint_summary_t *)calloc(count, sizeof(*summaries));
  CHECK(summaries != NULL);
  CHECK(api->endpoint_enumerate(instance, count, summaries, &count) ==
        AMDF_STATUS_OK);
  unsigned tested = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (summaries[i].engine_kind != AMDF_ENGINE_KIND_GPU)
      continue;
    amdf_endpoint_t *endpoint = NULL;
    CHECK(api->endpoint_open(instance, &summaries[i].id, &endpoint) ==
          AMDF_STATUS_OK);
    amdf_gpu_device_create_info_t device_create;
    INIT(device_create, AMDF_STRUCTURE_TYPE_GPU_DEVICE_CREATE_INFO);
    amdf_device_t *device = NULL;
    amdf_status_t create_status =
        gpu->device_create(endpoint, &device_create, &device);
    if (create_status != AMDF_STATUS_OK)
      fprintf(stderr, "AMDF GPU device creation status: 0x%016" PRIx64 "\n",
              create_status);
    CHECK(create_status == AMDF_STATUS_OK);
    amdf_gpu_device_info_t device_info;
    INIT(device_info, AMDF_STRUCTURE_TYPE_GPU_DEVICE_INFO);
    CHECK(gpu->device_query_info(device, &device_info) == AMDF_STATUS_OK);
    CHECK((device_info.features & AMDF_GPU_DEVICE_FEATURE_HOST_REGISTRATION) !=
          0);
    amdf_memory_reservation_capabilities_t unsupported;
    INIT(unsupported, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES);
    unsupported.mapping_granularity = UINT64_MAX;
    CHECK(api->device_query_memory_reservation_capabilities(device, 0, &unsupported) ==
          API_ERROR(UNSUPPORTED));
    CHECK(unsupported.mapping_granularity == UINT64_MAX);
    amdf_memory_device_access_t access;
    memset(&access, 0, sizeof(access));
    access.device = device;
    access.requirements.access =
        AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE;
    access.requirements.flags = AMDF_MEMORY_FLAG_DEVICE_ADDRESS;
    access.requirements.address_kinds = UINT64_C(1) << AMDF_MEMORY_ADDRESS_GPU;
    amdf_memory_scope_info_t scope_info;
    INIT(scope_info, AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO);
    CHECK(api->memory_scope_query_info(scope, &scope_info) == AMDF_STATUS_OK);
    unsigned allocated = 0, registered = 0;
    uint32_t allocation_profile = UINT32_MAX, registration_profile = UINT32_MAX;
    for (uint32_t ordinal = 0; ordinal < scope_info.memory_profile_count;
         ++ordinal) {
      amdf_memory_profile_t profile;
      amdf_memory_access_capabilities_t caps;
      amdf_memory_program_atomics_t promised;
      INIT(profile, AMDF_STRUCTURE_TYPE_MEMORY_PROFILE);
      INIT(caps, AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES);
      INIT(promised, AMDF_STRUCTURE_TYPE_MEMORY_PROGRAM_ATOMICS);
      caps.next = &promised;
      amdf_status_t status = api->memory_scope_query_device_profile(
          scope, ordinal, 1, &access, &profile, &caps);
      if (status == API_ERROR(UNSUPPORTED))
        continue;
      CHECK(status == AMDF_STATUS_OK);
      if (profile.roles & AMDF_MEMORY_PROFILE_ROLE_IMPORT) {
        CHECK(profile.memory_class == AMDF_MEMORY_CLASS_SYSTEM);
        CHECK(profile.import.minimum_alignment != 0);
        CHECK(profile.import.maximum_byte_length != 0);
        CHECK(profile.external_memory_support_count == 1);
        CHECK(profile.external_memory_support[0].type ==
              AMDF_EXTERNAL_MEMORY_TYPE_DMA_BUF_FD);
        CHECK((profile.external_memory_support[0].flags &
               AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_IMPORT) != 0);
        CHECK((profile.external_memory_support[0].flags &
               AMDF_EXTERNAL_MEMORY_SUPPORT_FLAG_FOREIGN_API) == 0);
      }
      CHECK((caps.guaranteed_access & access.requirements.access) ==
            caps.guaranteed_access);
      CHECK((caps.supported_access & access.requirements.access) ==
            access.requirements.access);
      if (profile.roles & AMDF_MEMORY_PROFILE_ROLE_REGISTER) {
        CHECK(check_gpu_registration(api, scope, &profile, &caps, &access) ==
              0);
        registration_profile = ordinal;
        ++registered;
        continue;
      }
      if (!(profile.roles & AMDF_MEMORY_PROFILE_ROLE_CREATE))
        continue;
      amdf_memory_create_info_t create;
      INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
      create.memory_profile_ordinal = ordinal;
      create.byte_length = profile.allocation.native_byte_length_granularity;
      create.minimum_alignment = profile.allocation.minimum_alignment;
      create.access_count = 1;
      create.accesses = &access;
      create.required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
      amdf_memory_t *memory = NULL;
      CHECK(api->memory_create(scope, &create, &memory, NULL) == AMDF_STATUS_OK);
      amdf_memory_access_info_t actual;
      amdf_memory_program_atomics_t achieved;
      INIT(actual, AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_INFO);
      INIT(achieved, AMDF_STRUCTURE_TYPE_MEMORY_PROGRAM_ATOMICS);
      actual.next = &achieved;
      actual.ordinal = UINT32_MAX;
      achieved.structure_size--;
      achieved.operations.system_scope_32 = UINT64_MAX;
      CHECK(api->memory_query_access_info(memory, 0, &actual) ==
            API_ERROR(INVALID_ARGUMENT));
      CHECK(actual.ordinal == UINT32_MAX &&
            achieved.operations.system_scope_32 == UINT64_MAX);
      achieved.structure_size++;
      CHECK(api->memory_query_access_info(memory, 0, &actual) ==
            AMDF_STATUS_OK);
      CHECK(actual.access == access.requirements.access);
      CHECK(memcmp(&promised.operations, &achieved.operations,
                   sizeof(achieved.operations)) == 0);
      amdf_memory_site_t site;
      INIT(site, AMDF_STRUCTURE_TYPE_MEMORY_SITE);
      site.kind = AMDF_MEMORY_SITE_KIND_PROGRAM;
      site.value.program.memory = memory;
      amdf_memory_pair_info_t pair;
      amdf_memory_pair_atomics_t both;
      INIT(pair, AMDF_STRUCTURE_TYPE_MEMORY_PAIR_INFO);
      INIT(both, AMDF_STRUCTURE_TYPE_MEMORY_PAIR_ATOMICS);
      pair.next = &both;
      CHECK(api->memory_query_pair_info(&site, &site, &pair) == AMDF_STATUS_OK);
      CHECK(pair.release.executor == AMDF_CACHE_TRANSITION_EXECUTOR_PROGRAM);
      CHECK(pair.acquire.executor == AMDF_CACHE_TRANSITION_EXECUTOR_PROGRAM);
      CHECK(memcmp(&both.producer, &achieved.operations,
                   sizeof(both.producer)) == 0);
      CHECK(memcmp(&both.consumer, &achieved.operations,
                   sizeof(both.consumer)) == 0);
      uint64_t address = 0;
      CHECK(api->memory_query_address(memory, 0, AMDF_MEMORY_ADDRESS_GPU,
                                      &address) == AMDF_STATUS_OK);
      CHECK(address >= caps.device_address.minimum_address &&
            address <= caps.device_address.maximum_address);
      uint64_t identity =
          (actual.flags & AMDF_MEMORY_FLAG_HOST_ADDRESS_IDENTITY) ? address : 0;
      CHECK(check_mapping(api, memory, NULL, identity) == 0);
#ifdef ROCDDI_TEST_SHARED_HSA
      if (lifetime == AMDF_NATIVE_LIFETIME_PROCESS && count == 1 && identity)
        CHECK(check_hsa_borrow(api, memory, identity, create.byte_length) == 0);
#endif
      CHECK(api->memory_destroy(memory, NULL) == AMDF_STATUS_OK);
      allocation_profile = ordinal;
      ++allocated;
    }
    CHECK(allocated != 0);
    CHECK(registered != 0);
    CHECK(check_shared_vm(api, gpu, endpoint, scope, access, allocation_profile,
                          registration_profile) == 0);
    CHECK(api->device_destroy(device) == AMDF_STATUS_OK);
    CHECK(api->endpoint_close(endpoint) == AMDF_STATUS_OK);
    ++tested;
  }
  free(summaries);
  CHECK(tested != 0);
  printf("AMDF GPU one-access memory passed on %u endpoints\n", tested);
  return 0;
}

int main(int argc, char **argv) {
  const amdf_api_t *api = NULL;
  CHECK(amdf_query_api(AMDF_ABI_VERSION_LATEST, AMDF_ABI_VERSION_LATEST,
                       &api) == AMDF_STATUS_OK);
  uint32_t first = AMDF_NATIVE_LIFETIME_PROCESS;
  uint32_t last = AMDF_NATIVE_LIFETIME_INSTANCE;
  if (argc == 2) {
    if (strcmp(argv[1], "process") == 0)
      last = AMDF_NATIVE_LIFETIME_PROCESS;
    else if (strcmp(argv[1], "instance") == 0)
      first = AMDF_NATIVE_LIFETIME_INSTANCE;
    else
      return 2;
  } else if (argc != 1) {
    return 2;
  }
  for (uint32_t lifetime = first; lifetime <= last; ++lifetime) {
    amdf_instance_create_info_t create;
    INIT(create, AMDF_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    create.native_lifetime = lifetime;
    amdf_instance_t *instance = NULL;
    CHECK(api->instance_create(&create, &instance) == AMDF_STATUS_OK);
    amdf_memory_scope_t *scope = NULL;
    uint32_t count = 0;
    CHECK(api->instance_enumerate_memory_scopes(instance, 1, &scope, &count) ==
          AMDF_STATUS_OK);
    CHECK(count == 1 && scope != NULL);
    amdf_memory_scope_info_t info;
    INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO);
    CHECK(api->memory_scope_query_info(scope, &info) == AMDF_STATUS_OK);
    unsigned creates = 0, registrations = 0;
    for (uint32_t ordinal = 0; ordinal < info.memory_profile_count; ++ordinal) {
      amdf_memory_profile_t profile;
      INIT(profile, AMDF_STRUCTURE_TYPE_MEMORY_PROFILE);
      amdf_status_t status = api->memory_scope_query_device_profile(
          scope, ordinal, 0, NULL, &profile, NULL);
      if (status == API_ERROR(UNSUPPORTED))
        continue;
      CHECK(status == AMDF_STATUS_OK);
      if (!(profile.roles & (AMDF_MEMORY_PROFILE_ROLE_CREATE |
                             AMDF_MEMORY_PROFILE_ROLE_REGISTER)))
        continue;
      CHECK(check_cpu_profile(api, scope, &profile) == 0);
      if (profile.roles & AMDF_MEMORY_PROFILE_ROLE_CREATE)
        ++creates;
      if (profile.roles & AMDF_MEMORY_PROFILE_ROLE_REGISTER)
        ++registrations;
    }
    CHECK(creates != 0 && registrations != 0);
    CHECK(check_rejected_imports(api, scope) == 0);
    if (getenv("AMDF_REQUIRE_GPU") != NULL)
      CHECK(check_gpu_memory(api, instance, scope, lifetime) == 0);
    CHECK(api->instance_destroy(instance) == AMDF_STATUS_OK);
  }
  puts("AMDF CPU CREATE/REGISTER, subrange mapping, cache control, and cleanup "
       "passed");
  return 0;
}
