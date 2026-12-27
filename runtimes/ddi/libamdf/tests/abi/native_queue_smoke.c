// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* AMDF_REQUIRE_GPU=1 qualifies empty queues without publishing user packets.
 * AMDF_REQUIRE_KERNEL_SDMA=1 additionally submits GFX1201 kernel SDMA NOPs. */
#include <sys/eventfd.h>
#include <unistd.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <amdf/amdf.h>
#include <amdf/gpu.h>

#define CHECK(condition) do { \
  if (!(condition)) { \
    fprintf(stderr, "AMDF queue check failed at line %d: %s\n", __LINE__, #condition); \
    return 1; \
  } \
} while (0)
#define INIT(record, tag) do { \
  memset(&(record), 0, sizeof(record)); \
  (record).type = (tag); (record).structure_size = (uint32_t)sizeof(record); \
} while (0)
#define API_ERROR(code) amdf_make_api_status(AMDF_STATUS_CODE_##code)

static int check_idle_scratch(const amdf_gpu_api_t *gpu,
                              amdf_user_queue_t *queue) {
  amdf_gpu_aql_scratch_request_t request;
  INIT(request, AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_REQUEST);
  CHECK(gpu->user_queue_query_scratch(queue, &request) == AMDF_STATUS_OK);
  CHECK(!request.byte_length && !request.wave_count);
  CHECK(request.host_notification_address && !(request.host_notification_address % 8));
  request.structure_size = (uint32_t)offsetof(
      amdf_gpu_aql_scratch_request_t, host_notification_address) + 1;
  request.host_notification_address = UINT64_MAX;
  CHECK(gpu->user_queue_query_scratch(queue, &request) == AMDF_STATUS_OK);
  CHECK(request.host_notification_address == UINT64_MAX);
  amdf_gpu_queue_scratch_t empty = {0};
  CHECK(gpu->user_queue_resume_scratch(queue, &empty) ==
        API_ERROR(FAILED_PRECONDITION));
  CHECK(gpu->user_queue_trim_scratch(queue) == AMDF_STATUS_OK);
  CHECK(gpu->user_queue_trim_scratch(queue) == AMDF_STATUS_OK);
  return 0;
}

static int check_family(const amdf_api_t *api, const amdf_gpu_api_t *gpu,
                        amdf_device_t *device, const amdf_gpu_device_info_t *device_info,
                        const amdf_queue_family_info_t *family) {
  amdf_gpu_user_queue_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_GPU_USER_QUEUE_CREATE_INFO);
  create.queue_family_ordinal = family->ordinal;
  create.priority = AMDF_QUEUE_PRIORITY_NORMAL;
  create.producer_mode = AMDF_QUEUE_PRODUCER_MODE_SINGLE;
  create.required_capabilities = AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER;
  create.ring_byte_length = family->minimum_ring_byte_length;
  amdf_queue_family_placement_info_t placement;
  INIT(placement, AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_PLACEMENT_INFO);
  CHECK(api->device_query_queue_family_placement_info(
            device, family->ordinal, &placement) == AMDF_STATUS_OK);
  CHECK(placement.ordinal == family->ordinal);
  CHECK(placement.placement_capabilities & AMDF_QUEUE_PLACEMENT_CAPABILITY_HOST_LOCAL);
  amdf_user_queue_t *queues[2] = {NULL, NULL};
  amdf_user_queue_mapping_t *mappings[2] = {NULL, NULL};
  amdf_user_queue_info_t info[2];
  amdf_user_queue_mapping_info_t mapped[2];
  amdf_gpu_aql_scratch_service_info_t service;
  INIT(service, AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_SERVICE_INFO);
  amdf_gpu_user_queue_create_info_t bad_create = create;
  bad_create.priority = UINT32_MAX;
  CHECK(gpu->user_queue_create(device, &bad_create, &queues[0]) ==
        API_ERROR(INVALID_ARGUMENT));
  bad_create = create;
  bad_create.producer_mode = UINT32_MAX;
  CHECK(gpu->user_queue_create(device, &bad_create, &queues[0]) ==
        API_ERROR(INVALID_ARGUMENT));
  bad_create = create;
  bad_create.placement = AMDF_QUEUE_PLACEMENT_COUNT;
  CHECK(gpu->user_queue_create(device, &bad_create, &queues[0]) ==
        API_ERROR(INVALID_ARGUMENT));
  if (family->command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
    bad_create = create;
    bad_create.flags = AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS;
    CHECK(gpu->user_queue_create(device, &bad_create, &queues[0]) ==
          API_ERROR(UNSUPPORTED));
    bad_create = create;
    bad_create.next = &service;
    CHECK(gpu->user_queue_create(device, &bad_create, &queues[0]) ==
          API_ERROR(UNSUPPORTED));
  }
  CHECK(!queues[0]);
  for (unsigned i = 0; i != 2; ++i) {
    create.placement = i == 1 && (placement.placement_capabilities &
                                  AMDF_QUEUE_PLACEMENT_CAPABILITY_DEVICE_LOCAL)
                           ? AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL
                           : AMDF_QUEUE_PLACEMENT_HOST_LOCAL;
    const int aperture_release =
        create.placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL &&
        family->command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL;
    const uint32_t publication = placement.host_publication[create.placement];
    CHECK(publication & AMDF_QUEUE_HOST_PUBLICATION_FLAG_KNOWN);
    CHECK(!!(publication & AMDF_QUEUE_HOST_PUBLICATION_FLAG_DEVICE_READ) ==
          aperture_release);
    if (family->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
        (family->format_features & AMDF_GPU_AQL_FORMAT_FEATURE_DISPATCH_TIMESTAMPS)) {
      create.flags = AMDF_GPU_USER_QUEUE_FLAG_DISPATCH_TIMESTAMPS;
    }
    if (i == 1 && family->command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
        (family->format_features & AMDF_GPU_AQL_FORMAT_FEATURE_SCRATCH_SERVICE)) {
      create.next = &service;
    }
    amdf_status_t queue_status = gpu->user_queue_create(device, &create, &queues[i]);
    if (queue_status != AMDF_STATUS_OK)
      fprintf(stderr, "family ordinal=%u command=%u iteration=%u status=0x%016llx\n",
              family->ordinal, family->command_type, i,
              (unsigned long long)queue_status);
    CHECK(queue_status == AMDF_STATUS_OK);
    if (create.next) CHECK(check_idle_scratch(gpu, queues[i]) == 0);
    INIT(info[i], AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO);
    CHECK(api->user_queue_query_info(queues[i], &info[i]) == AMDF_STATUS_OK);
    CHECK(info[i].command_type == family->command_type);
    CHECK(info[i].format_version == family->format_version);
    CHECK(info[i].ring_byte_length == create.ring_byte_length);
    CHECK(info[i].placement == create.placement);
    CHECK(amdf_queue_id_is_valid(&info[i].queue_id));
    CHECK(api->user_queue_map(queues[i], NULL, &mappings[i]) == AMDF_STATUS_OK);
    INIT(mapped[i], AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO);
    CHECK(api->user_queue_mapping_query_info(mappings[i], &mapped[i]) == AMDF_STATUS_OK);
    CHECK(amdf_queue_id_is_equal(&info[i].queue_id, &mapped[i].queue_id));
    CHECK(mapped[i].ring_address != 0 && mapped[i].doorbell_address != 0);
    CHECK(mapped[i].read_index_address != 0 && mapped[i].write_index_address != 0);
    CHECK(mapped[i].index_bits == 64 && mapped[i].doorbell_bits == 64);
    CHECK(mapped[i].read_index_address % 8 == 0 && mapped[i].write_index_address % 8 == 0);
    CHECK(mapped[i].doorbell_address % 8 == 0);
    if (aperture_release) {
      CHECK(mapped[i].host_publish_executor == AMDF_CACHE_TRANSITION_EXECUTOR_HOST_API);
      CHECK(mapped[i].host_publish_fence == AMDF_HOST_CACHE_FENCE_NONE);
    } else if (create.placement == AMDF_QUEUE_PLACEMENT_DEVICE_LOCAL) {
      CHECK(mapped[i].host_publish_executor == AMDF_CACHE_TRANSITION_EXECUTOR_HOST_DIRECT);
      CHECK(mapped[i].host_publish_fence == AMDF_HOST_CACHE_FENCE_X86_SFENCE);
    }
    CHECK(api->user_queue_mapping_flush(mappings[i]) ==
          (aperture_release ? AMDF_STATUS_OK : API_ERROR(UNSUPPORTED)));
    if (create.flags) {
      CHECK(gpu->user_queue_set_dispatch_timestamps(queues[i], 0) == AMDF_STATUS_OK);
      CHECK(gpu->user_queue_set_dispatch_timestamps(queues[i], 1) == AMDF_STATUS_OK);
    } else if (family->command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL) {
      CHECK(gpu->user_queue_set_dispatch_timestamps(queues[i], 1) ==
            API_ERROR(UNSUPPORTED));
    }
    CHECK(api->user_queue_destroy(queues[i]) == API_ERROR(BUSY));
    CHECK(api->device_destroy(device) == API_ERROR(BUSY));
    amdf_user_queue_status_t status;
    INIT(status, AMDF_STRUCTURE_TYPE_USER_QUEUE_STATUS);
    CHECK(api->user_queue_query_status(queues[i], &status) == AMDF_STATUS_OK);
    CHECK(status.state == AMDF_QUEUE_STATE_ACTIVE && status.terminal_status == AMDF_STATUS_OK);
    CHECK(status.producer_index == 0 && status.consumed_index == 0);
    CHECK(api->user_queue_wait_consumed(queues[i], 0, 0, 0) == AMDF_STATUS_OK);
    amdf_user_queue_info_t invalid, saved;
    INIT(invalid, AMDF_STRUCTURE_TYPE_MEMORY_INFO);
    memcpy(&saved, &invalid, sizeof(saved));
    CHECK(api->user_queue_query_info(queues[i], &invalid) == API_ERROR(INVALID_ARGUMENT));
    CHECK(memcmp(&saved, &invalid, sizeof(saved)) == 0);
  }
  CHECK(!amdf_queue_id_is_equal(&info[0].queue_id, &info[1].queue_id));
  CHECK(mapped[0].ring_address != mapped[1].ring_address);
  CHECK(mapped[0].read_index_address != mapped[1].read_index_address);
  CHECK(gpu->user_queue_inactivate(queues[1]) == AMDF_STATUS_OK);
  CHECK(gpu->user_queue_inactivate(queues[1]) == AMDF_STATUS_OK);
  CHECK(api->user_queue_wait_consumed(queues[1], 0, 0, 0) == API_ERROR(FAILED_PRECONDITION));
  if (create.next) {
    amdf_gpu_aql_scratch_request_t request;
    INIT(request, AMDF_STRUCTURE_TYPE_GPU_AQL_SCRATCH_REQUEST);
    request.byte_length = UINT64_MAX;
    CHECK(gpu->user_queue_query_scratch(queues[1], &request) ==
          API_ERROR(FAILED_PRECONDITION));
    CHECK(request.byte_length == UINT64_MAX);
  }
  CHECK(api->user_queue_mapping_query_info(mappings[1], &mapped[1]) == AMDF_STATUS_OK);
  CHECK(api->user_queue_destroy(queues[1]) == API_ERROR(BUSY));
  for (unsigned i = 0; i != 2; ++i) {
    CHECK(api->user_queue_mapping_destroy(mappings[i]) == AMDF_STATUS_OK);
    CHECK(api->user_queue_destroy(queues[i]) == AMDF_STATUS_OK);
  }
  if (create.next && (device_info->features & AMDF_GPU_DEVICE_FEATURE_NATIVE_EVENTS)) {
    /* Repeat the scratch-service creation with a live notification event.
     * Destroying the borrowing queue must leave the caller's event usable. */
    amdf_gpu_event_create_info_t event_create;
    INIT(event_create, AMDF_STRUCTURE_TYPE_GPU_EVENT_CREATE_INFO);
    CHECK(gpu->event_create(device, &event_create, &service.event) == AMDF_STATUS_OK);
    amdf_user_queue_t *queue = NULL;
    CHECK(gpu->user_queue_create(device, &create, &queue) == AMDF_STATUS_OK);
    CHECK(check_idle_scratch(gpu, queue) == 0);
    CHECK(api->user_queue_destroy(queue) == AMDF_STATUS_OK);
    amdf_gpu_event_info_t event;
    INIT(event, AMDF_STRUCTURE_TYPE_GPU_EVENT_INFO);
    CHECK(gpu->event_query_info(service.event, &event) == AMDF_STATUS_OK);
    CHECK(amdf_device_id_is_equal(&event.device_id, &device_info->id));
    CHECK(event.reset_epoch == device_info->reset_epoch && event.mailbox_address);
    CHECK(api->device_destroy(device) == API_ERROR(BUSY));
    /* An empty poll may observe a spurious wake. Signals are wake hints. */
    amdf_status_t poll = gpu->event_wait(service.event, 0);
    CHECK(poll == API_ERROR(DEADLINE_EXCEEDED) || poll == AMDF_STATUS_OK);
    CHECK(gpu->event_signal(service.event) == AMDF_STATUS_OK);
    CHECK(gpu->event_wait(service.event, UINT64_C(1000000000)) == AMDF_STATUS_OK);
    CHECK(gpu->event_destroy(service.event) == AMDF_STATUS_OK);
    puts("AMDF scratch notification event survived queue destruction");
  }
  return 0;
}

static int check_device_producer(const amdf_api_t *api, const amdf_gpu_api_t *gpu,
                                 amdf_endpoint_t *endpoint, amdf_device_t *device,
                                 const amdf_gpu_device_info_t *device_info,
                                 const amdf_queue_family_info_t *family) {
  amdf_gpu_user_queue_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_GPU_USER_QUEUE_CREATE_INFO);
  create.queue_family_ordinal = family->ordinal;
  create.priority = AMDF_QUEUE_PRIORITY_NORMAL;
  create.producer_mode = AMDF_QUEUE_PRODUCER_MODE_SINGLE;
  create.required_capabilities = AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER;
  create.ring_byte_length = family->minimum_ring_byte_length;
  amdf_user_queue_t *queue = NULL;
  CHECK(gpu->user_queue_create(device, &create, &queue) == AMDF_STATUS_OK);
  amdf_user_queue_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_USER_QUEUE_INFO);
  CHECK(api->user_queue_query_info(queue, &info) == AMDF_STATUS_OK);
  CHECK(info.capabilities & AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER);
  CHECK(info.command_type == family->command_type);
  CHECK(info.format_features == family->format_features);
  amdf_user_queue_mapping_t *mapping = NULL;
  CHECK(api->user_queue_map(queue, device, &mapping) == AMDF_STATUS_OK);
  amdf_user_queue_mapping_info_t mapped;
  INIT(mapped, AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO);
  CHECK(api->user_queue_mapping_query_info(mapping, &mapped) == AMDF_STATUS_OK);
  CHECK(amdf_device_id_is_equal(&mapped.producer_device_id, &device_info->id));
  CHECK(amdf_queue_id_is_equal(&mapped.queue_id, &info.queue_id));
  CHECK(mapped.producer_reset_epoch == device_info->reset_epoch);
  CHECK(mapped.queue_reset_epoch == info.reset_epoch);
  CHECK(mapped.command_type == family->command_type);
  CHECK(mapped.format_version == family->format_version);
  CHECK(mapped.format_features == family->format_features);
  CHECK(mapped.ring_byte_length == create.ring_byte_length);
  CHECK(mapped.ring_address != 0 && mapped.read_index_address != 0);
  CHECK(mapped.write_index_address != 0 && mapped.doorbell_address != 0);
  CHECK((mapped.read_index_address | mapped.write_index_address |
         mapped.doorbell_address) % 8 == 0);
  CHECK(mapped.index_bits == 64 && mapped.doorbell_bits == 64);
  CHECK(mapped.host_publish_executor == AMDF_CACHE_TRANSITION_EXECUTOR_NONE);
  CHECK(mapped.host_publish_fence == AMDF_HOST_CACHE_FENCE_NONE);
  /* A second device handle shares this VM. The mapping must identify and
   * retain the requested producer, even when its native addresses coincide. */
  amdf_gpu_device_create_info_t create_peer;
  INIT(create_peer, AMDF_STRUCTURE_TYPE_GPU_DEVICE_CREATE_INFO);
  amdf_device_t *peer = NULL;
  CHECK(gpu->device_create(endpoint, &create_peer, &peer) == AMDF_STATUS_OK);
  amdf_gpu_device_info_t peer_info;
  INIT(peer_info, AMDF_STRUCTURE_TYPE_GPU_DEVICE_INFO);
  CHECK(gpu->device_query_info(peer, &peer_info) == AMDF_STATUS_OK);
  amdf_user_queue_mapping_t *peer_view = NULL;
  CHECK(api->user_queue_map(queue, peer, &peer_view) == AMDF_STATUS_OK);
  amdf_user_queue_mapping_info_t peer_mapping;
  INIT(peer_mapping, AMDF_STRUCTURE_TYPE_USER_QUEUE_MAPPING_INFO);
  CHECK(api->user_queue_mapping_query_info(peer_view, &peer_mapping) == AMDF_STATUS_OK);
  CHECK(amdf_device_id_is_equal(&peer_mapping.producer_device_id, &peer_info.id));
  CHECK(amdf_queue_id_is_equal(&peer_mapping.queue_id, &mapped.queue_id));
  CHECK(peer_mapping.ring_address == mapped.ring_address);
  CHECK(api->device_destroy(peer) == API_ERROR(BUSY));
  CHECK(api->user_queue_mapping_destroy(peer_view) == AMDF_STATUS_OK);
  CHECK(api->device_destroy(peer) == AMDF_STATUS_OK);
  CHECK(api->user_queue_destroy(queue) == API_ERROR(BUSY));
  CHECK(api->user_queue_mapping_destroy(mapping) == AMDF_STATUS_OK);
  CHECK(api->user_queue_destroy(queue) == AMDF_STATUS_OK);
  return 0;
}

static int check_clocks(const amdf_api_t *api, const amdf_gpu_api_t *gpu,
                        amdf_device_t *device, uint32_t ordinal) {
  const void *extension = NULL;
  CHECK(api->query_extension(AMDF_EXTENSION_OBSERVATION, 1, 1, &extension) ==
        AMDF_STATUS_OK);
  const amdf_observation_api_t *clocks = extension;
  amdf_observation_clock_info_t info = {0};
  amdf_observation_clock_sample_t sample = {0};
  info.frequency_hz = UINT64_MAX;
  sample.timestamp = UINT64_MAX;
  CHECK(gpu->device_query_queue_clock_info(device, UINT32_MAX, &info) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(gpu->device_query_clock_sample(device, UINT32_MAX, &sample) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(info.frequency_hz == UINT64_MAX && sample.timestamp == UINT64_MAX);
  CHECK(gpu->device_query_queue_clock_info(device, ordinal, &info) ==
        AMDF_STATUS_OK);
  CHECK(info.frequency_hz && info.counter_bit_count <= 64 && !info.reserved);
  uint64_t before, after;
  CHECK(clocks->query_host_clock(&before) == AMDF_STATUS_OK);
  CHECK(gpu->device_query_clock_sample(device, ordinal, &sample) ==
        AMDF_STATUS_OK);
  CHECK(clocks->query_host_clock(&after) == AMDF_STATUS_OK);
  CHECK(sample.clock.frequency_hz && !sample.clock.reserved);
  CHECK(before <= sample.host.before &&
        sample.host.before <= sample.host.after && sample.host.after <= after);
  return 0;
}

static int check_notification_validation(const amdf_api_t *api,
                                         amdf_kernel_queue_t *queue) {
  amdf_native_event_t event = {0};
  event.type = AMDF_NATIVE_EVENT_TYPE_EVENTFD;
  CHECK(api->kernel_queue_request_notification(queue, 0, &event) ==
        API_ERROR(INVALID_ARGUMENT));
  event.reserved = 1;
  CHECK(api->kernel_queue_request_notification(queue, 1, &event) ==
        API_ERROR(INVALID_ARGUMENT));
  event.reserved = 0;
  event.payload.file_descriptor = -1;
  CHECK(api->kernel_queue_request_notification(queue, 1, &event) ==
        API_ERROR(INVALID_ARGUMENT));
  event.payload.file_descriptor = (int64_t)INT32_MAX + 1;
  CHECK(api->kernel_queue_request_notification(queue, 1, &event) ==
        API_ERROR(INVALID_ARGUMENT));
  event.type = AMDF_NATIVE_EVENT_TYPE_WIN32_EVENT;
  event.payload.native_handle = NULL;
  CHECK(api->kernel_queue_request_notification(queue, 1, &event) ==
        API_ERROR(INVALID_ARGUMENT));
  event.type = UINT32_MAX;
  CHECK(api->kernel_queue_request_notification(queue, 1, &event) ==
        API_ERROR(INVALID_ARGUMENT));
  return 0;
}

/* Opt-in GFX1201 command execution. One 256-byte, zero-filled SDMA indirect
 * buffer contains only one-dword NOP packets and has no indirect operands.
 * Keep all owners live until both completion points are checked retired. */
static int check_kernel_sdma(const amdf_api_t *api, const amdf_gpu_api_t *gpu,
                             amdf_instance_t *instance, amdf_device_t *device,
                             amdf_kernel_queue_t *queue, uint64_t *retired) {
  amdf_memory_scope_t *scope = NULL;
  uint32_t count = 0;
  CHECK(api->instance_enumerate_memory_scopes(instance, 1, &scope, &count) ==
        AMDF_STATUS_OK);
  CHECK(count == 1);
  amdf_memory_device_access_t access = {0};
  access.device = device;
  access.requirements.access =
      AMDF_MEMORY_ACCESS_READ | AMDF_MEMORY_ACCESS_EXECUTE;
  access.requirements.flags =
      AMDF_MEMORY_FLAG_DEVICE_ADDRESS | AMDF_MEMORY_FLAG_HOST_COHERENT;
  access.requirements.address_kinds = UINT64_C(1) << AMDF_MEMORY_ADDRESS_GPU;
  amdf_memory_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_MEMORY_CREATE_INFO);
  amdf_memory_scope_info_t scope_info;
  INIT(scope_info, AMDF_STRUCTURE_TYPE_MEMORY_SCOPE_INFO);
  CHECK(api->memory_scope_query_info(scope, &scope_info) == AMDF_STATUS_OK);
  uint32_t ordinal = 0;
  for (; ordinal < scope_info.memory_profile_count; ++ordinal) {
    amdf_memory_profile_t profile;
    amdf_memory_access_capabilities_t caps;
    INIT(profile, AMDF_STRUCTURE_TYPE_MEMORY_PROFILE);
    INIT(caps, AMDF_STRUCTURE_TYPE_MEMORY_ACCESS_CAPABILITIES);
    amdf_status_t result = api->memory_scope_query_device_profile(
        scope, ordinal, 1, &access, &profile, &caps);
    if (result == API_ERROR(UNSUPPORTED)) continue;
    CHECK(result == AMDF_STATUS_OK);
    if ((profile.roles & AMDF_MEMORY_PROFILE_ROLE_CREATE) &&
        (profile.roles & AMDF_MEMORY_PROFILE_ROLE_HOST_MAP))
      break;
  }
  CHECK(ordinal < scope_info.memory_profile_count);
  create.memory_profile_ordinal = ordinal;
  create.byte_length = 256;
  create.required_flags = AMDF_MEMORY_FLAG_HOST_VISIBLE;
  create.access_count = 1;
  create.accesses = &access;
  amdf_memory_t *memory = NULL;
  CHECK(api->memory_create(scope, &create, &memory, NULL) == AMDF_STATUS_OK);
  amdf_memory_map_info_t map;
  INIT(map, AMDF_STRUCTURE_TYPE_MEMORY_MAP_INFO);
  map.byte_length = create.byte_length;
  map.flags = AMDF_MEMORY_MAP_FLAG_READ | AMDF_MEMORY_MAP_FLAG_WRITE;
  amdf_host_mapping_t *view = NULL;
  CHECK(api->memory_map(memory, &map, &view) == AMDF_STATUS_OK);
  amdf_host_mapping_info_t host;
  INIT(host, AMDF_STRUCTURE_TYPE_HOST_MAPPING_INFO);
  CHECK(api->host_mapping_query_info(view, &host) == AMDF_STATUS_OK);
  memset(host.pointer, 0, 256);
  CHECK(api->host_mapping_cache_control(view, AMDF_HOST_CACHE_OPERATION_FLUSH,
                                        0, 256) == AMDF_STATUS_OK);
  CHECK(api->host_mapping_destroy(view) == AMDF_STATUS_OK);

  amdf_gpu_kernel_command_t command = {0};
  command.memory = memory;
  command.byte_length = 128;
  amdf_gpu_kernel_queue_submission_info_t submit;
  INIT(submit, AMDF_STRUCTURE_TYPE_GPU_KERNEL_QUEUE_SUBMISSION_INFO);
  submit.command_count = 1;
  submit.commands = &command;
  uint64_t point = UINT64_MAX;
  command.byte_offset = 4;
  CHECK(gpu->kernel_queue_submit(queue, &submit, &point) ==
        API_ERROR(INVALID_ARGUMENT));
  command.byte_offset = 0;
  command.access_ordinal = 1;
  CHECK(gpu->kernel_queue_submit(queue, &submit, &point) ==
        API_ERROR(OUT_OF_RANGE));
  command.access_ordinal = 0;
  command.byte_length = UINT64_C(1) << 32;
  CHECK(gpu->kernel_queue_submit(queue, &submit, &point) ==
        API_ERROR(OUT_OF_RANGE));
  CHECK(point == UINT64_MAX);
  command.byte_length = 256;

  int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  CHECK(fd >= 0);
  amdf_native_event_t event = {0};
  event.type = AMDF_NATIVE_EVENT_TYPE_EVENTFD;
  event.payload.file_descriptor = fd;
  CHECK(api->kernel_queue_request_notification(queue, 1, &event) ==
        API_ERROR(OUT_OF_RANGE));
  for (unsigned i = 0; i != 2; ++i) {
    CHECK(gpu->kernel_queue_submit(queue, &submit, &point) == AMDF_STATUS_OK);
    CHECK(point > *retired);
    CHECK(api->kernel_queue_request_notification(queue, point, &event) ==
          API_ERROR(UNSUPPORTED));
    amdf_kernel_queue_status_t status;
    INIT(status, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_STATUS);
    CHECK(api->kernel_queue_refresh_status(queue, &status) == AMDF_STATUS_OK);
    CHECK(status.state == AMDF_QUEUE_STATE_ACTIVE);
    CHECK(status.retired_submission == *retired ||
          status.retired_submission == point);
    CHECK(api->kernel_queue_wait(queue, point, UINT64_C(5000000000), 0) ==
          AMDF_STATUS_OK);
    CHECK(api->kernel_queue_wait(queue, point, 0, 0) == AMDF_STATUS_OK);
    CHECK(api->kernel_queue_query_status(queue, &status) == AMDF_STATUS_OK);
    CHECK(status.retired_submission == point &&
          status.terminal_status == AMDF_STATUS_OK);
    *retired = point;
  }
  CHECK(close(fd) == 0);
  CHECK(api->memory_destroy(memory, NULL) == AMDF_STATUS_OK);
  return 0;
}

static int check_kernel_queue(const amdf_api_t *api, const amdf_gpu_api_t *gpu,
                              amdf_device_t *device, uint32_t ordinal,
                              amdf_instance_t *submit_instance) {
  amdf_gpu_kernel_queue_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_GPU_KERNEL_QUEUE_CREATE_INFO);
  create.queue_family_ordinal = ordinal;
  amdf_kernel_queue_t *queue = NULL;
  CHECK(gpu->kernel_queue_create(device, &create, &queue) == AMDF_STATUS_OK);
  amdf_kernel_queue_info_t info;
  INIT(info, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_INFO);
  amdf_kernel_queue_progress_observation_t observation;
  INIT(observation, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_PROGRESS_OBSERVATION);
  info.next = &observation;
  CHECK(api->kernel_queue_query_info(queue, &info) == AMDF_STATUS_OK);
  CHECK(info.maximum_pending_submission_count == 1);
  CHECK(!observation.address);
  CHECK(check_notification_validation(api, queue) == 0);
  amdf_gpu_kernel_queue_submission_info_t invalid;
  INIT(invalid, AMDF_STRUCTURE_TYPE_GPU_KERNEL_QUEUE_SUBMISSION_INFO);
  uint64_t point = UINT64_MAX;
  CHECK(gpu->kernel_queue_submit(queue, &invalid, &point) ==
        API_ERROR(INVALID_ARGUMENT));
  CHECK(point == UINT64_MAX);
  uint64_t retired = 0;
  if (submit_instance)
    CHECK(check_kernel_sdma(api, gpu, submit_instance, device, queue, &retired) == 0);
  CHECK(gpu->kernel_queue_inactivate(queue) == AMDF_STATUS_OK);
  CHECK(gpu->kernel_queue_inactivate(queue) == AMDF_STATUS_OK);
  amdf_kernel_queue_status_t status;
  INIT(status, AMDF_STRUCTURE_TYPE_KERNEL_QUEUE_STATUS);
  CHECK(api->kernel_queue_query_status(queue, &status) == AMDF_STATUS_OK);
  CHECK(status.state == AMDF_QUEUE_STATE_FAILED && status.retired_submission == retired);
  status.retired_submission = UINT64_MAX;
  CHECK(api->kernel_queue_refresh_status(queue, &status) == AMDF_STATUS_OK);
  CHECK(status.state == AMDF_QUEUE_STATE_FAILED && status.retired_submission == retired);
  CHECK(status.terminal_status == API_ERROR(FAILED_PRECONDITION));
  CHECK(api->kernel_queue_destroy(queue) == AMDF_STATUS_OK);
  return 0;
}

int main(int argc, char **argv) {
  const amdf_api_t *api = NULL;
  CHECK(amdf_query_api(AMDF_ABI_VERSION_LATEST, AMDF_ABI_VERSION_LATEST,
                       &api) == AMDF_STATUS_OK);
  const void *extension = NULL;
  CHECK(api->query_extension(AMDF_EXTENSION_GPU, AMDF_GPU_EXTENSION_VERSION_6,
                             AMDF_GPU_EXTENSION_VERSION_6, &extension) == AMDF_STATUS_OK);
  const amdf_gpu_api_t *gpu = (const amdf_gpu_api_t *)extension;
  CHECK(api->device_query_queue_family_placement_info(NULL, 0, NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(api->user_queue_mapping_flush(NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(gpu->user_queue_inactivate(NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(gpu->kernel_queue_inactivate(NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(gpu->user_queue_set_dispatch_timestamps(NULL, 0) == API_ERROR(INVALID_ARGUMENT));
  CHECK(gpu->user_queue_query_scratch(NULL, NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(gpu->user_queue_resume_scratch(NULL, NULL) == API_ERROR(INVALID_ARGUMENT));
  CHECK(gpu->user_queue_trim_scratch(NULL) == API_ERROR(INVALID_ARGUMENT));
  const char *sdma_option = getenv("AMDF_REQUIRE_KERNEL_SDMA");
  const int require_sdma = sdma_option && strcmp(sdma_option, "1") == 0;
  unsigned submissions_checked = 0;
  if (getenv("AMDF_REQUIRE_GPU") == NULL) {
    CHECK(!require_sdma);
    puts("AMDF native GPU queues disabled; set AMDF_REQUIRE_GPU=1 to require qualification");
    return 0;
  }
  amdf_instance_create_info_t create;
  INIT(create, AMDF_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
  CHECK(argc == 1 || (argc == 2 && strcmp(argv[1], "instance") == 0));
  create.native_lifetime = argc == 2 ? AMDF_NATIVE_LIFETIME_INSTANCE
                                     : AMDF_NATIVE_LIFETIME_PROCESS;
  amdf_instance_t *instance = NULL;
  CHECK(api->instance_create(&create, &instance) == AMDF_STATUS_OK);
  uint32_t count = 0;
  CHECK(api->endpoint_enumerate(instance, 0, NULL, &count) == AMDF_STATUS_OK);
  CHECK(count != 0);
  amdf_endpoint_summary_t *summaries = (amdf_endpoint_summary_t *)calloc(count, sizeof(*summaries));
  CHECK(summaries != NULL);
  CHECK(api->endpoint_enumerate(instance, count, summaries, &count) == AMDF_STATUS_OK);
  unsigned families = 0;
  unsigned device_producer_families = 0;
  for (uint32_t i = 0; i < count; ++i) {
    if (summaries[i].engine_kind != AMDF_ENGINE_KIND_GPU) continue;
    amdf_endpoint_t *endpoint = NULL;
    CHECK(api->endpoint_open(instance, &summaries[i].id, &endpoint) == AMDF_STATUS_OK);
    amdf_endpoint_info_t endpoint_info;
    INIT(endpoint_info, AMDF_STRUCTURE_TYPE_ENDPOINT_INFO);
    CHECK(api->endpoint_query_info(endpoint, &endpoint_info) == AMDF_STATUS_OK);
    amdf_gpu_device_create_info_t device_create;
    INIT(device_create, AMDF_STRUCTURE_TYPE_GPU_DEVICE_CREATE_INFO);
    amdf_device_t *device = NULL;
    CHECK(gpu->device_create(endpoint, &device_create, &device) == AMDF_STATUS_OK);
    amdf_gpu_device_info_t device_info;
    INIT(device_info, AMDF_STRUCTURE_TYPE_GPU_DEVICE_INFO);
    CHECK(gpu->device_query_info(device, &device_info) == AMDF_STATUS_OK);
    CHECK(api->endpoint_close(endpoint) == API_ERROR(BUSY));
    amdf_gpu_endpoint_info_t native;
    INIT(native, AMDF_STRUCTURE_TYPE_GPU_ENDPOINT_INFO);
    CHECK(gpu->endpoint_query_info(endpoint, &native) == AMDF_STATUS_OK);
    const int gfx1201 = native.gfx_ip.major == 12 && native.gfx_ip.minor == 0 &&
                        native.gfx_ip.stepping == 1;
    for (uint32_t ordinal = 0; ordinal < endpoint_info.queue_family_count; ++ordinal) {
      amdf_queue_family_info_t family;
      INIT(family, AMDF_STRUCTURE_TYPE_QUEUE_FAMILY_INFO);
      CHECK(api->endpoint_query_queue_family_info(endpoint, ordinal, &family) == AMDF_STATUS_OK);
      CHECK(check_clocks(api, gpu, device, ordinal) == 0);
      if (family.publication_modes & AMDF_QUEUE_PUBLICATION_MODE_KERNEL) {
        const int submit = require_sdma && gfx1201 &&
                           family.command_type == AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA;
        CHECK(check_kernel_queue(api, gpu, device, ordinal, submit ? instance : NULL) == 0);
        if (submit) ++submissions_checked;
      }
      if (!(family.publication_modes & AMDF_QUEUE_PUBLICATION_MODE_USER) ||
          !(family.user_queue_capabilities & AMDF_USER_QUEUE_CAPABILITY_HOST_PRODUCER) ||
          !(family.producer_modes & AMDF_QUEUE_PRODUCER_MODE_BIT_SINGLE)) continue;
      if (family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_PM4 &&
          family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_AQL &&
          family.command_type != AMDF_QUEUE_COMMAND_TYPE_GPU_SDMA) continue;
      CHECK(check_family(api, gpu, device, &device_info, &family) == 0);
      if (family.user_queue_capabilities & AMDF_USER_QUEUE_CAPABILITY_DEVICE_PRODUCER) {
        CHECK(check_device_producer(api, gpu, endpoint, device, &device_info, &family) == 0);
        ++device_producer_families;
      }
      ++families;
    }
    CHECK(api->device_destroy(device) == AMDF_STATUS_OK);
    if (device_info.features & AMDF_GPU_DEVICE_FEATURE_DEVICE_RECREATION) {
      device = NULL;
      CHECK(gpu->device_create(endpoint, &device_create, &device) == AMDF_STATUS_OK);
      CHECK(api->device_destroy(device) == AMDF_STATUS_OK);
    }
    CHECK(api->endpoint_close(endpoint) == AMDF_STATUS_OK);
  }
  free(summaries);
  CHECK(families != 0);
  CHECK(!require_sdma || submissions_checked != 0);
  if (submissions_checked)
    printf("AMDF two checked SDMA kernel submissions on %u families\n",
           submissions_checked);
  CHECK(api->instance_destroy(instance) == AMDF_STATUS_OK);
  printf("AMDF fresh user queues passed for %u GPU families; %u device-producer mappings\n",
         families, device_producer_families);
  return 0;
}
