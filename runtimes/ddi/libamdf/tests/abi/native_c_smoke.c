// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* AMDF v20 negotiation and inert instance checks. No endpoint is activated. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <amdf/amdf.h>
#include <amdf/gpu.h>
#ifdef _WIN32
#include <malloc.h>
#endif

#define CHECK(condition) do { \
  if (!(condition)) { \
    fprintf(stderr, "AMDF ABI check failed at line %d: %s\n", __LINE__, #condition); \
    return 1; \
  } \
} while (0)
#define INIT(record, tag) do { \
  memset(&(record), 0, sizeof(record)); \
  (record).type = (tag); \
  (record).structure_size = (uint32_t)sizeof(record); \
} while (0)
#define API_ERROR(code) amdf_make_api_status(AMDF_STATUS_CODE_##code)

struct allocation_counts {
  uint32_t allocations;
  uint32_t frees;
};

static void *AMDF_CALL tracked_allocate(void *user_data, uint64_t byte_length,
                                        uint64_t minimum_alignment) {
  struct allocation_counts *counts = (struct allocation_counts *)user_data;
  ++counts->allocations;
  const size_t alignment = (size_t)minimum_alignment;
  const size_t length = (size_t)byte_length;
  if (length > SIZE_MAX - (alignment - 1))
    return NULL;
#ifdef _WIN32
  return _aligned_malloc(length, alignment);
#else
  return aligned_alloc(alignment, (length + alignment - 1) & ~(alignment - 1));
#endif
}

static void AMDF_CALL tracked_free(void *user_data, void *allocation) {
  struct allocation_counts *counts = (struct allocation_counts *)user_data;
  ++counts->frees;
#ifdef _WIN32
  _aligned_free(allocation);
#else
  free(allocation);
#endif
}

static int check_short_final_reservation(const amdf_api_t *api,
                                         amdf_instance_t *instance) {
  amdf_memory_reservation_capabilities_t caps;
  INIT(caps, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES);
  CHECK(api->instance_query_host_memory_reservation_capabilities(instance,
                                                                 &caps) ==
        AMDF_STATUS_OK);
  CHECK(caps.mapping_granularity != 0 &&
        caps.mapping_granularity <= UINT64_MAX / 5);
  const uint64_t page = caps.mapping_granularity;
  amdf_memory_reservation_access_t access = {0};
  access.address_domain_ordinal = AMDF_ADDRESS_DOMAIN_ORDINAL_NONE;
  access.access = AMDF_MEMORY_ACCESS_READ;
  access.mapping_granularity = page * 4;
  amdf_memory_reservation_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO);
  create.byte_length = page * 5;
  create.access_count = 1;
  create.accesses = &access;
  amdf_memory_reservation_t *reservation = NULL;
  CHECK(api->memory_reservation_create(instance, &create, &reservation) ==
        AMDF_STATUS_OK);
  amdf_memory_reservation_access_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_ACCESS_INFO);
  CHECK(api->memory_reservation_query_access_info(reservation, 0, &info) ==
        AMDF_STATUS_OK);
  CHECK(info.byte_length == page * 5 && info.mapping_granularity == page * 4);
  CHECK(api->memory_reservation_query_access_info(reservation, 1, &info) ==
        API_ERROR(OUT_OF_RANGE));
  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  amdf_host_mapping_t *view = NULL;
  map.flags = AMDF_MEMORY_MAP_FLAG_WRITE;
  CHECK(api->memory_reservation_map(reservation, 0, &map, &view) ==
        API_ERROR(INVALID_ARGUMENT));
  map.byte_length = page;
  CHECK(api->memory_reservation_map(reservation, 0, &map, &view) ==
        API_ERROR(UNSUPPORTED));
  CHECK(!view);
  amdf_memory_mapping_update_t update = {0};
  update.byte_length = page;
  CHECK(api->memory_reservation_update(reservation, 0, 1, &update) ==
        API_ERROR(OUT_OF_RANGE));
  update.target_byte_offset = page * 4;
  update.previous_source_byte_offset = page;
  CHECK(api->memory_reservation_update(reservation, 0, 1, &update) ==
        API_ERROR(INVALID_ARGUMENT));
  update.previous_source_byte_offset = 0;
  update.access = AMDF_MEMORY_ACCESS_READ;
  CHECK(api->memory_reservation_update(reservation, 0, 1, &update) ==
        API_ERROR(INVALID_ARGUMENT));
  update.access = 0;
  CHECK(api->memory_reservation_update(reservation, 1, 1, &update) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(api->memory_reservation_update(reservation, 0, 1, &update) ==
        AMDF_STATUS_OK);
  CHECK(api->memory_reservation_destroy(reservation) == AMDF_STATUS_OK);
  return 0;
}

static int check_reservation_replacement(const amdf_api_t *api,
                                         amdf_instance_t *instance,
                                         amdf_memory_scope_t *scope) {
  amdf_memory_reservation_capabilities_t caps;
  INIT(caps, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CAPABILITIES);
  CHECK(api->instance_query_host_memory_reservation_capabilities(
            instance, &caps) == AMDF_STATUS_OK);
  const uint64_t page = caps.mapping_granularity;
  amdf_memory_create_info_t backing;
  INIT(backing, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
  backing.byte_length = 2 * page;
  backing.required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
  /* The direct view can be planned with HOST_VISIBLE alone. The alias also
   * requires the backing to support reservation mappings. */
  amdf_memory_profile_pair_query_t query;
  INIT(query, AMDF_STRUCTURE_TYPE_MEMORY_PROFILE_PAIR_QUERY);
  query.required_flags = backing.required_flags;
  query.producer.kind = query.consumer.kind = AMDF_MEMORY_SITE_KIND_HOST;
  query.producer.value.host_access = AMDF_MEMORY_MAP_FLAG_WRITE;
  query.consumer.value.host_access = AMDF_MEMORY_MAP_FLAG_READ;
  query.consumer.flags = AMDF_MEMORY_PROFILE_SITE_FLAG_HOST_RESERVATION;
  amdf_memory_pair_info_t plan;
  INIT(plan, AMDF_STRUCTURE_TYPE_MEMORY_PAIR_INFO);
  plan.flags = UINT64_MAX;
  CHECK(api->memory_scope_query_pair_info(scope, &query, &plan) ==
        API_ERROR(UNSUPPORTED));
  CHECK(plan.flags == UINT64_MAX);
  backing.required_flags |= AMDF_MEMORY_FLAG_HOST_MAPPING_SOURCE;
  query.required_flags = backing.required_flags;
  CHECK(api->memory_scope_query_pair_info(scope, &query, &plan) == AMDF_STATUS_OK);
  amdf_memory_t *source = NULL;
  CHECK(api->memory_create(scope, &backing, &source, NULL) == AMDF_STATUS_OK);

  amdf_memory_reservation_access_t access = {0};
  access.address_domain_ordinal = AMDF_ADDRESS_DOMAIN_ORDINAL_NONE;
  access.access = AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_WRITE;
  access.mapping_granularity = page;
  amdf_memory_reservation_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_RESERVATION_CREATE_INFO);
  create.byte_length = 2 * page;
  create.access_count = 1;
  create.accesses = &access;
  amdf_memory_reservation_t *reservation = NULL;
  create.minimum_alignment = 3;
  CHECK(api->memory_reservation_create(instance, &create, &reservation) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(!reservation);
  create.minimum_alignment = 0;
  CHECK(api->memory_reservation_create(instance, &create, &reservation) ==
        AMDF_STATUS_OK);

  /* Establish the borrowed view while both pages are still holes. */
  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  map.byte_length = 2 * page;
  map.flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
  amdf_host_mapping_t *view = NULL, *original = NULL;
  CHECK(api->memory_reservation_map(reservation, 1, &map, &view) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(!view);
  CHECK(api->memory_reservation_map(reservation, 0, &map, &view) ==
        AMDF_STATUS_OK);
  CHECK(api->memory_map(source, &map, &original) == AMDF_STATUS_OK);
  amdf_host_mapping_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO);
  CHECK(api->host_mapping_query_info(original, &info) == AMDF_STATUS_OK);
  volatile unsigned char *bytes = info.pointer;
  bytes[0] = 0x35;
  bytes[page] = 0x71;
  CHECK(api->host_mapping_query_info(view, &info) == AMDF_STATUS_OK);
  volatile unsigned char *alias = info.pointer;
  CHECK(info.byte_length == 2 * page && alias != bytes);

  /* A reverse-order batch exchanges the two pages. */
  amdf_memory_mapping_update_t edits[2] = {0};
  for (unsigned i = 0; i != 2; ++i) {
    edits[i].target_byte_offset = (1 - i) * page;
    edits[i].source_byte_offset = i * page;
    edits[i].byte_length = page;
    edits[i].memory = source;
    edits[i].access = access.access;
  }
  amdf_memory_mapping_update_t duplicate[2] = {edits[0], edits[0]};
  CHECK(api->memory_reservation_update(reservation, 0, 2, duplicate) ==
        API_ERROR(INVALID_ARGUMENT));
  edits[0].access = AMDF_MEMORY_ACCESS_WRITE;
  CHECK(api->memory_reservation_update(reservation, 0, 2, edits) ==
        API_ERROR(UNSUPPORTED));
  edits[0].access = access.access;
  CHECK(api->memory_reservation_update(reservation, 0, 2, edits) ==
        AMDF_STATUS_OK);
  CHECK(alias[0] == 0x71 && alias[page] == 0x35);
  /* Ordinary views identify their own source. Reservation views need the
   * caller's installed source even when both views address the same bytes. */
  amdf_memory_site_t direct, projected;
  INIT(direct, AMDF_STRUCTURE_TYPE_MEMORY_SITE);
  INIT(projected, AMDF_STRUCTURE_TYPE_MEMORY_SITE);
  direct.kind = projected.kind = AMDF_MEMORY_SITE_KIND_HOST;
  direct.value.host.mapping = original;
  projected.value.host.mapping = view;
  amdf_memory_pair_info_t pair;
  INIT(pair, AMDF_STRUCTURE_TYPE_MEMORY_PAIR_INFO);
  CHECK(api->memory_query_pair_info(&direct, &projected, &pair) ==
        API_ERROR(INVALID_ARGUMENT));
  projected.value.host.source_memory = source;
  CHECK(api->memory_query_pair_info(&direct, &projected, &pair) ==
        AMDF_STATUS_OK);
  CHECK(pair.flags & AMDF_MEMORY_PAIR_FLAG_SHARED_BACKING_REACHABLE);
  CHECK(pair.flags == plan.flags && pair.release.kind == plan.release.kind &&
        pair.acquire.kind == plan.acquire.kind);
  direct.value.host.source_memory = source;
  CHECK(api->memory_query_pair_info(&direct, &projected, &pair) ==
        API_ERROR(INVALID_ARGUMENT));
  alias[page] = 0x4d;
  CHECK(api->host_mapping_cache_control(view, AMDF_HOST_CACHE_OPERATION_FLUSH,
                                        page, 1) == AMDF_STATUS_OK);
  CHECK(bytes[0] == 0x4d);

  /* The first destination in sorted order is valid. An invalid later edit
   * must reject the whole batch without changing either translation. */
  for (unsigned i = 0; i != 2; ++i) {
    edits[i].previous_memory = source;
    edits[i].previous_source_byte_offset = edits[i].source_byte_offset;
    edits[i].source_byte_offset = edits[i].target_byte_offset;
  }
  edits[0].reserved = 1;
  CHECK(api->memory_reservation_update(reservation, 0, 2, edits) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(alias[0] == 0x71 && alias[page] == 0x4d);
  edits[0].reserved = 0;
  edits[0].source_byte_offset = 1;
  CHECK(api->memory_reservation_update(reservation, 0, 2, edits) ==
        API_ERROR(UNSUPPORTED));
  CHECK(alias[0] == 0x71 && alias[page] == 0x4d);
  edits[0].source_byte_offset = 2 * page;
  CHECK(api->memory_reservation_update(reservation, 0, 2, edits) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(alias[0] == 0x71 && alias[page] == 0x4d);
  edits[0].source_byte_offset = page;
  CHECK(api->memory_reservation_update(reservation, 0, 2, edits) ==
        AMDF_STATUS_OK);
  CHECK(alias[0] == 0x4d && alias[page] == 0x71);

  CHECK(api->memory_reservation_detach(reservation, 1) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(api->memory_reservation_detach(reservation, 0) == AMDF_STATUS_OK);
  CHECK(api->memory_reservation_update(reservation, 0, 0, NULL) ==
        AMDF_STATUS_OK);
  edits[0].previous_memory = NULL;
  edits[0].source_byte_offset = 0;
  CHECK(api->memory_reservation_update(reservation, 0, 1, edits) ==
        AMDF_STATUS_OK);
  CHECK(alias[page] == 0x4d);
  CHECK(api->host_mapping_destroy(view) == AMDF_STATUS_OK);
  CHECK(api->memory_reservation_destroy(reservation) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_destroy(original) == AMDF_STATUS_OK);
  CHECK(api->memory_destroy(source, NULL) == AMDF_STATUS_OK);
  return 0;
}

int main(void) {
  const amdf_api_t *api = NULL;
  CHECK(amdf_query_api(AMDF_ABI_VERSION(1), AMDF_ABI_VERSION_LATEST, &api) ==
        AMDF_STATUS_OK);
  CHECK(api != NULL && api->abi_version == AMDF_ABI_VERSION_LATEST);
  CHECK(api->structure_size >= sizeof(*api));
  amdf_api_t original;
  memcpy(&original, api, sizeof(original));
  const amdf_api_t *again = NULL;
  CHECK(amdf_query_api(1, UINT32_MAX, &again) == AMDF_STATUS_OK);
  CHECK(again == api);
  CHECK(amdf_query_api(2, 2, &again) == API_ERROR(VERSION_MISMATCH));
  CHECK(again == api);
  CHECK(amdf_query_api(3, 3, &again) == API_ERROR(VERSION_MISMATCH));
  CHECK(again == api);
  CHECK(amdf_query_api(5, 5, &again) == API_ERROR(VERSION_MISMATCH));
  CHECK(amdf_query_api(11, 11, &again) == API_ERROR(VERSION_MISMATCH));
  CHECK(amdf_query_api(12, 12, &again) == API_ERROR(VERSION_MISMATCH));
  CHECK(amdf_query_api(19, 19, &again) == API_ERROR(VERSION_MISMATCH));
  CHECK(amdf_query_api(20, 20, &again) == AMDF_STATUS_OK);
  CHECK(again == api);
  CHECK(amdf_query_api(2, 1, &again) == API_ERROR(INVALID_ARGUMENT));
  CHECK(again == api);
  CHECK(amdf_query_api(2, 2, NULL) == API_ERROR(INVALID_ARGUMENT));
  /* Every negotiated v20 slot exists, including operations whose native
   * backend reports Unsupported. */
  CHECK(api->instance_create != NULL);
  CHECK(api->instance_destroy != NULL);
  CHECK(api->endpoint_enumerate != NULL);
  CHECK(api->endpoint_open != NULL);
  CHECK(api->endpoint_query_info != NULL);
  CHECK(api->endpoint_close != NULL);
  CHECK(api->query_extension != NULL);
  CHECK(api->endpoint_query_queue_family_info != NULL);
  CHECK(api->device_query_queue_family_placement_info != NULL);
  CHECK(api->device_destroy != NULL);
  CHECK(api->instance_enumerate_memory_scopes != NULL);
  CHECK(api->device_enumerate_memory_scopes != NULL);
  CHECK(api->memory_scope_query_info != NULL);
  CHECK(api->memory_scope_query_device_profile != NULL);
  CHECK(api->memory_create != NULL);
  CHECK(api->memory_import != NULL);
  CHECK(api->memory_query_info != NULL);
  CHECK(api->memory_query_access_info != NULL);
  CHECK(api->memory_export != NULL);
  CHECK(api->external_memory_release != NULL);
  CHECK(api->memory_query_pair_info != NULL);
  CHECK(api->memory_map != NULL);
  CHECK(api->host_mapping_query_info != NULL);
  CHECK(api->host_mapping_cache_control != NULL);
  CHECK(api->host_mapping_destroy != NULL);
  CHECK(api->memory_destroy != NULL);
  CHECK(api->kernel_queue_query_info != NULL);
  CHECK(api->kernel_queue_query_status != NULL);
  CHECK(api->kernel_queue_wait != NULL);
  CHECK(api->kernel_queue_destroy != NULL);
  CHECK(api->user_queue_query_info != NULL);
  CHECK(api->user_queue_map != NULL);
  CHECK(api->user_queue_mapping_query_info != NULL);
  CHECK(api->user_queue_mapping_flush != NULL);
  CHECK(api->user_queue_mapping_destroy != NULL);
  CHECK(api->user_queue_query_status != NULL);
  CHECK(api->user_queue_wait_consumed != NULL);
  CHECK(api->user_queue_destroy != NULL);
  CHECK(api->memory_query_address != NULL);
  CHECK(api->memory_scope_query_pair_info != NULL);
  CHECK(api->kernel_queue_refresh_status != NULL);
  CHECK(api->kernel_queue_request_notification != NULL);
  CHECK(api->device_query_memory_reservation_capabilities != NULL);
  CHECK(api->instance_query_host_memory_reservation_capabilities != NULL);
  CHECK(api->memory_reservation_create != NULL);
  CHECK(api->memory_reservation_map != NULL);
  CHECK(api->memory_reservation_query_access_info != NULL);
  CHECK(api->memory_reservation_update != NULL);
  CHECK(api->memory_reservation_detach != NULL);
  CHECK(api->memory_reservation_destroy != NULL);
  CHECK(api->kernel_queue_update_memory != NULL);
  CHECK(api->memory_scope_sample_observation != NULL);
  const void *extension = NULL;
  CHECK(api->query_extension(AMDF_EXTENSION_GPU, 1, 1, &extension) == AMDF_STATUS_OK);
  CHECK(extension != NULL);
  const amdf_gpu_api_t *gpu = (const amdf_gpu_api_t *)extension;
  CHECK(gpu->structure_size == offsetof(amdf_gpu_api_t, device_query_queue_clock_info)
        && gpu->extension_version == 1);
  CHECK(gpu->endpoint_query_info && gpu->device_create && gpu->device_query_info);
  CHECK(gpu->user_queue_create);
  CHECK(gpu->kernel_queue_create && gpu->kernel_queue_submit);
  amdf_gpu_api_t original_gpu;
  memcpy(&original_gpu, gpu, gpu->structure_size);
  CHECK(api->query_extension(UINT32_MAX, 1, 1, &extension) == API_ERROR(UNSUPPORTED));
  CHECK(extension == gpu);
  const size_t gpu_extents[] = {
      0,
      offsetof(amdf_gpu_api_t, device_query_queue_clock_info),
      offsetof(amdf_gpu_api_t, event_create),
      offsetof(amdf_gpu_api_t, user_queue_query_scratch),
      offsetof(amdf_gpu_api_t, user_queue_set_dispatch_timestamps),
      offsetof(amdf_gpu_api_t, user_queue_inactivate),
      sizeof(amdf_gpu_api_t)};
  for (uint32_t v = 1; v <= AMDF_GPU_EXTENSION_VERSION_LATEST; ++v) {
    CHECK(api->query_extension(AMDF_EXTENSION_GPU, 1, v, &extension) ==
          AMDF_STATUS_OK);
    const amdf_gpu_api_t *table = (const amdf_gpu_api_t *)extension;
    CHECK(table->extension_version == v &&
          table->structure_size == gpu_extents[v]);
    if (v >= 2)
      CHECK(table->device_query_clock_sample &&
            table->device_query_queue_clock_info);
    if (v >= 3)
      CHECK(table->event_create && table->event_query_info &&
            table->event_destroy && table->event_signal && table->event_wait);
    if (v >= 4)
      CHECK(table->user_queue_query_scratch &&
            table->user_queue_resume_scratch && table->user_queue_trim_scratch);
    if (v >= 5)
      CHECK(table->user_queue_set_dispatch_timestamps);
    if (v >= 6)
      CHECK(table->user_queue_inactivate && table->kernel_queue_inactivate);
  }
  const void *latest = extension;
  CHECK(api->query_extension(AMDF_EXTENSION_GPU, 7, UINT32_MAX, &extension) ==
        API_ERROR(VERSION_MISMATCH));
  CHECK(extension == latest);
  CHECK(api->query_extension(AMDF_EXTENSION_OBSERVATION, 2, 1, &extension) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(api->query_extension(AMDF_EXTENSION_OBSERVATION, 2, UINT32_MAX, &extension) ==
        API_ERROR(VERSION_MISMATCH));
  CHECK(extension == latest);
  CHECK(api->query_extension(AMDF_EXTENSION_OBSERVATION, 1, 1, &extension) == AMDF_STATUS_OK);
  const amdf_observation_api_t *clocks = extension;
  amdf_observation_clock_info_t clock;
  CHECK(clocks->query_host_clock_info(NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(clocks->query_host_clock_info(&clock) == AMDF_STATUS_OK);
  CHECK(clock.frequency_hz && clock.counter_bit_count <= 64 && !clock.reserved);
  uint64_t first, second;
  CHECK(clocks->query_host_clock(NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(clocks->query_host_clock(&first) == AMDF_STATUS_OK);
  CHECK(clocks->query_host_clock(&second) == AMDF_STATUS_OK);
  CHECK(second >= first);

  amdf_instance_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
  amdf_instance_t *instance = NULL;
  for (uint32_t lifetime = AMDF_NATIVE_LIFETIME_PROCESS;
       lifetime <= AMDF_NATIVE_LIFETIME_INSTANCE; ++lifetime) {
    create.native_lifetime = lifetime;
    CHECK(api->instance_create(&create, &instance) == AMDF_STATUS_OK);
    CHECK(instance != NULL);
    uint32_t count = UINT32_MAX;
    CHECK(api->instance_enumerate_memory_scopes(instance, 0, NULL, &count) == API_ERROR(BUFFER_TOO_SMALL));
    CHECK(count != 0);
    amdf_memory_scope_t *scope = NULL;
    CHECK(api->instance_enumerate_memory_scopes(instance, 1, &scope, &count) == AMDF_STATUS_OK);
    amdf_memory_scope_info_t info;
    INIT(info, AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO);
    CHECK(api->memory_scope_query_info(scope, &info) == AMDF_STATUS_OK);
    CHECK(info.kind == AMDF_MEMORY_SCOPE_KIND_SYSTEM);
    CHECK(info.flags & AMDF_MEMORY_SCOPE_FLAG_SYSTEM_BACKED);
    amdf_memory_scope_observation_t observation;
    INIT(observation, AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_OBSERVATION);
    if (info.flags & AMDF_MEMORY_SCOPE_FLAG_AVAILABLE_BYTES) {
      CHECK(info.capacity_byte_length > 0);
      CHECK(api->memory_scope_sample_observation(scope, &observation) ==
            AMDF_STATUS_OK);
      CHECK(observation.capacity_byte_length > 0 &&
            observation.available_byte_length <=
                observation.capacity_byte_length);
    } else {
      CHECK(api->memory_scope_sample_observation(scope, &observation) ==
            API_ERROR(UNSUPPORTED));
    }
    CHECK(check_short_final_reservation(api, instance) == 0);
    CHECK(check_reservation_replacement(api, instance, scope) == 0);
    info.type = AMDF_STRUCTURE_TYPE_MEMORY_INFO;
    amdf_memory_scope_info_t before;
    memcpy(&before, &info, sizeof(before));
    CHECK(api->memory_scope_query_info(scope, &info) == API_ERROR(INVALID_ARGUMENT));
    CHECK(memcmp(&before, &info, sizeof(info)) == 0);
    CHECK(api->instance_destroy(instance) == AMDF_STATUS_OK);
    instance = NULL;
  }
  create.reserved = 1;
  amdf_instance_t *sentinel = (amdf_instance_t *)&create;
  instance = sentinel;
  CHECK(api->instance_create(&create, &instance) == API_ERROR(INVALID_ARGUMENT));
  CHECK(instance == sentinel);
  create.reserved = 0;
  create.native_lifetime = AMDF_NATIVE_LIFETIME_PROCESS;
  struct allocation_counts counts = {0};
  create.host_allocator.user_data = &counts;
  create.host_allocator.allocate = tracked_allocate;
  create.host_allocator.free = tracked_free;
  CHECK(api->instance_create(&create, &instance) == AMDF_STATUS_OK);
  amdf_memory_scope_t *scope = NULL;
  uint32_t scope_count = 0;
  CHECK(api->instance_enumerate_memory_scopes(instance, 1, &scope,
                                               &scope_count) == AMDF_STATUS_OK);
  amdf_memory_create_info_t memory_create;
  INIT(memory_create, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
  memory_create.byte_length = 4097;
  amdf_memory_t *memory = NULL;
  amdf_memory_release_info_t release_info = {UINT64_MAX, UINT64_MAX};
  CHECK(api->memory_create(scope, &memory_create, &memory,
                           &release_info) == AMDF_STATUS_OK);
  CHECK(release_info.status == AMDF_STATUS_OK &&
        release_info.abandoned_byte_length == 0);
  CHECK(api->memory_destroy(memory, &release_info) == AMDF_STATUS_OK);
  CHECK(release_info.status == AMDF_STATUS_OK &&
        release_info.abandoned_byte_length == 0);
  memory_create.byte_length = 0;
  memory = (amdf_memory_t *)&memory_create;
  release_info.status = UINT64_MAX;
  release_info.abandoned_byte_length = UINT64_MAX;
  CHECK(api->memory_create(scope, &memory_create, &memory, &release_info) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(memory == (amdf_memory_t *)&memory_create);
  CHECK(release_info.status == AMDF_STATUS_OK &&
        release_info.abandoned_byte_length == 0);
  release_info.status = UINT64_MAX;
  release_info.abandoned_byte_length = UINT64_MAX;
  CHECK(api->memory_destroy(NULL, &release_info) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(release_info.status == AMDF_STATUS_OK &&
        release_info.abandoned_byte_length == 0);
  CHECK(api->instance_destroy(instance) == AMDF_STATUS_OK);
  CHECK(counts.allocations > 1 && counts.allocations == counts.frees);
  instance = sentinel;
  create.host_allocator.allocate = NULL;
  CHECK(api->instance_create(&create, &instance) == API_ERROR(INVALID_ARGUMENT));
  CHECK(instance == sentinel);
  CHECK(memcmp(&original, api, sizeof(original)) == 0);
  CHECK(memcmp(&original_gpu, gpu, gpu->structure_size) == 0);
  puts("AMDF v20 negotiation, allocator, release record, host reservation, "
       "and inert lifetimes passed");
  return 0;
}
