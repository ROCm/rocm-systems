// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* GFX1201 queue descriptor, placement, controls and counted ownership. */
#define _POSIX_C_SOURCE 200809L
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(condition)                                                     \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "queue check failed at line %d, %s\n", __LINE__,         \
              #condition);                                                     \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define EXPECT(call, expected) check(#call, (call), (expected), __LINE__)
#define CHECK(call) EXPECT(call, HSA_STATUS_SUCCESS)

static void check(const char *name, hsa_status_t status, hsa_status_t expected,
                  int line) {
  if (status != expected) {
    fprintf(stderr, "line %d, %s returned %#x, expected %#x\n", line, name,
            (unsigned)status, (unsigned)expected);
    exit(1);
  }
}

static hsa_status_t find_gpu(hsa_agent_t agent, void *out) {
  hsa_device_type_t type;
  CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
  if (type == HSA_DEVICE_TYPE_GPU) {
    char name[64];
    CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, name));
    if (!strcmp(name, "gfx1201"))
      *(hsa_agent_t *)out = agent;
  }
  return HSA_STATUS_SUCCESS;
}

static void agent_info(hsa_agent_t gpu, hsa_amd_agent_info_t attr, void *out) {
  CHECK(hsa_agent_get_info(gpu, (hsa_agent_info_t)attr, out));
}

static void check_capabilities(hsa_agent_t gpu) {
  /* The first query submits a barrier on a private queue. The cached query
     must overwrite the same eight bytes and leave adjacent bytes untouched. */
  uint8_t first[9] = {0}, cached[9];
  memset(cached, 0xff, sizeof(cached));
  agent_info(gpu, HSA_AMD_AGENT_INFO_AQL_EXTENSIONS, first);
  agent_info(gpu, HSA_AMD_AGENT_INFO_AQL_EXTENSIONS, cached);
  REQUIRE(first[8] == 0 && cached[8] == 0xff && !memcmp(first, cached, 8));
  const unsigned defined = (1u << HSA_AMD_AQL_PROPERTY_EXT_DISPATCH) |
                           (1u << HSA_AMD_AQL_PROPERTY_SIGNAL_HINTS);
  REQUIRE(!(first[0] & ~defined));
  for (unsigned i = 1; i < 8; ++i)
    REQUIRE(first[i] == 0);
}

static uint32_t info32(hsa_queue_t *q, hsa_queue_info_attribute_t attr) {
  uint32_t words[2] = {0, 0x12345678};
  CHECK(hsa_amd_queue_get_info(q, attr, words));
  REQUIRE(words[1] == 0x12345678);
  return words[0];
}

static uint64_t info64(hsa_queue_t *q, hsa_queue_info_attribute_t attr) {
  uint64_t value = UINT64_MAX;
  CHECK(hsa_amd_queue_get_info(q, attr, &value));
  return value;
}

static uint32_t hardware(hsa_queue_t *q, hsa_agent_t gpu,
                         hsa_amd_queue_engine_t engine) {
  REQUIRE(q && q->base_address && q->doorbell_signal.handle);
  hsa_agent_t owner = {0};
  CHECK(hsa_amd_queue_get_info(q, HSA_AMD_QUEUE_INFO_AGENT, &owner));
  REQUIRE(owner.handle == gpu.handle);
  REQUIRE(info32(q, HSA_AMD_QUEUE_INFO_ENGINE_TYPE) == (uint32_t)engine);
  REQUIRE(info64(q, HSA_AMD_QUEUE_INFO_DOORBELL_ID) != 0);
  REQUIRE(hsa_queue_load_read_index_scacquire(q) == 0);
  REQUIRE(hsa_queue_load_write_index_scacquire(q) == 0);
  uint32_t tail = UINT32_MAX;
  EXPECT(hsa_amd_queue_get_info(q, HSA_AMD_QUEUE_INFO_SUBMISSION_TAIL_BYTES,
                                &tail),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  return info32(q, HSA_QUEUE_INFO_HW_ID);
}

static hsa_amd_queue_create_desc_t descriptor(hsa_amd_queue_engine_t engine) {
  hsa_amd_queue_create_desc_t desc = {0};
  desc.version = HSA_AMD_QUEUE_CREATE_DESC_VERSION;
  desc.engine_type = engine;
  desc.priority = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  desc.queue_size_bytes = 4096;
  if (engine == HSA_AMD_QUEUE_ENGINE_SDMA) {
    desc.queue_size_bytes = 65536;
    desc.engine.sdma.sdma_engine_id = HSA_AMD_SDMA_ENGINE_ID_ANY;
  }
  return desc;
}

static void check_compute(hsa_agent_t gpu, hsa_queue_t *q) {
  REQUIRE(q->type == HSA_QUEUE_TYPE_MULTI && q->size == 64);
  REQUIRE(q->features & HSA_QUEUE_FEATURE_KERNEL_DISPATCH);
  REQUIRE(info32(q, HSA_QUEUE_INFO_USE_COUNT) == UINT32_MAX);
  bool fault = true;
  CHECK(hsa_amd_queue_get_info(q, HSA_AMD_QUEUE_INFO_VM_FAULT_STATUS, &fault));
  REQUIRE(!fault);
  uint8_t properties[8];
  memset(properties, 0xff, sizeof(properties));
  CHECK(hsa_amd_queue_get_info(q, HSA_AMD_QUEUE_INFO_PROPERTIES, properties));
  REQUIRE(!memcmp(properties, (uint8_t[8]){0}, 8));
  for (unsigned attr =
           HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_DISPATCH_PKT_VERSION_MAJOR;
       attr <= HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_BARRIER_PKT_VERSION_MINOR;
       ++attr) {
    uint8_t version[2] = {0, 0x37};
    CHECK(hsa_amd_queue_get_info(q, (hsa_queue_info_attribute_t)attr, version));
    REQUIRE(version[0] == UINT8_MAX && version[1] == 0x37);
  }
  REQUIRE(info64(q, HSA_AMD_QUEUE_INFO_PREFETCH_METADATA_RING_BUFFER) == 0);
  uint64_t value;
  EXPECT(hsa_amd_queue_get_info(q, HSA_AMD_QUEUE_INFO_READ_POINTER, &value),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_profiling_set_profiler_enabled(q, 1));
  CHECK(hsa_amd_profiling_set_profiler_enabled(q, 0));
  CHECK(hsa_amd_queue_set_priority(q, HSA_AMD_QUEUE_PRIORITY_LOW));
  EXPECT(hsa_amd_queue_set_priority(q, (hsa_amd_queue_priority_t)3),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_queue_set_priority(q, HSA_AMD_QUEUE_PRIORITY_NORMAL));

  /* The caller mask in the descriptor selected only the first WGP. A rejected
     half-WGP update must preserve it. A reset must expose all physical CUs. */
  uint32_t units;
  agent_info(gpu, HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT, &units);
  REQUIRE(units >= 4 && units <= 128);
  uint32_t mask[6];
  const uint32_t half = 1, pair = 12;
  EXPECT(hsa_amd_queue_cu_set_mask(q, 32, &half),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_queue_cu_set_mask(q, 31, &pair),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_queue_cu_get_mask(q, 0, mask),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  memset(mask, 0xff, sizeof(mask));
  CHECK(hsa_amd_queue_cu_get_mask(q, 160, mask));
  REQUIRE(mask[0] == 3 && !mask[1] && !mask[2] && !mask[3] && !mask[4]);
  REQUIRE(mask[5] == UINT32_MAX);
  CHECK(hsa_amd_queue_cu_set_mask(q, 32, &pair));
  CHECK(hsa_amd_queue_cu_get_mask(q, 32, mask));
  REQUIRE(mask[0] == pair);
  CHECK(hsa_amd_queue_cu_set_mask(q, 0, NULL));
  CHECK(hsa_amd_queue_cu_get_mask(q, 160, mask));
  for (unsigned i = 0; i < 160; ++i)
    REQUIRE(((mask[i / 32] >> (i % 32)) & 1) == (unsigned)(i < units));
  REQUIRE(mask[5] == UINT32_MAX);
}

static void unexpected_error(hsa_status_t status, hsa_queue_t *q, void *data) {
  (void)q;
  (void)data;
  fprintf(stderr, "unexpected SDMA event %#x\n", (unsigned)status);
  abort();
}

static uint32_t check_sdma(hsa_agent_t gpu, hsa_queue_t *q) {
  REQUIRE(q->type == HSA_QUEUE_TYPE_SINGLE && q->size == 65536);
  REQUIRE(info32(q, HSA_QUEUE_INFO_USE_COUNT) == UINT32_MAX);
  uint32_t engines;
  agent_info(gpu, HSA_AMD_AGENT_INFO_NUM_SDMA_ENG, &engines);
  uint32_t id = info32(q, HSA_AMD_QUEUE_INFO_SDMA_ENGINE_ID);
  REQUIRE(id < engines);
  const uint64_t read = info64(q, HSA_AMD_QUEUE_INFO_READ_POINTER);
  const uint64_t write = info64(q, HSA_AMD_QUEUE_INFO_WRITE_POINTER);
  REQUIRE(read && write && read != write && !(read % 8) && !(write % 8));
  EXPECT(hsa_amd_queue_set_priority(q, HSA_AMD_QUEUE_PRIORITY_NORMAL),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_amd_profiling_set_profiler_enabled(q, 1),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  return id;
}

static void check_external_semaphores(hsa_agent_t gpu, hsa_queue_t *compute,
                                      hsa_queue_t *sdma) {
  /* KFD has no external semaphore import. A nonzero placeholder exercises
     the provider's unsupported branch. Neither call may submit a packet. */
  const hsa_amd_external_semaphore_handle_descriptor_t desc = {
      .type = HSA_AMD_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD,
      .handle.fd = -1};
  hsa_amd_external_semaphore_t empty = {0}, placeholder = {.handle = 1};
  EXPECT(hsa_amd_external_semaphore_handle_open(gpu, NULL, &empty),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_external_semaphore_handle_open(gpu, &desc, &empty),
         (hsa_status_t)HSA_STATUS_ERROR_NOT_SUPPORTED);
  REQUIRE(!empty.handle);
  EXPECT(hsa_amd_queue_signal_external_semaphore(NULL, placeholder, 1),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_amd_queue_wait_external_semaphore(NULL, placeholder, 1),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_amd_queue_signal_external_semaphore(sdma, placeholder, 1),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_amd_queue_wait_external_semaphore(sdma, placeholder, 1),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_amd_queue_signal_external_semaphore(compute, empty, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_queue_wait_external_semaphore(compute, empty, 1),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_queue_signal_external_semaphore(compute, placeholder, 1),
         (hsa_status_t)HSA_STATUS_ERROR_NOT_SUPPORTED);
  EXPECT(hsa_amd_queue_wait_external_semaphore(compute, placeholder, 1),
         (hsa_status_t)HSA_STATUS_ERROR_NOT_SUPPORTED);
  REQUIRE(hsa_queue_load_write_index_relaxed(compute) == 0);
}

static void check_batch(hsa_agent_t gpu) {
  /* A recognized but unavailable engine precedes a malformed descriptor.
     Both neighboring successful queues must remain independently usable. */
  hsa_amd_queue_create_desc_t batch[] = {
      descriptor(HSA_AMD_QUEUE_ENGINE_COMPUTE),
      descriptor(HSA_AMD_QUEUE_ENGINE_AIE),
      descriptor(HSA_AMD_QUEUE_ENGINE_SDMA),
      descriptor(HSA_AMD_QUEUE_ENGINE_COMPUTE),
  };
  uint32_t mask = 3;
  batch[0].engine.compute.cu_mask = &mask;
  batch[0].engine.compute.cu_mask_count = 32;
  batch[0].engine.compute.private_segment_size = 16;
  batch[2].callback = unexpected_error;
  batch[3].reserved[19] = 1;
  EXPECT(hsa_amd_queue_create(gpu, batch, 4),
         HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);
  REQUIRE(batch[0].queue && !batch[1].queue && batch[2].queue &&
          !batch[3].queue);
  mask = 0;
  hsa_queue_t *compute = batch[0].queue, *sdma = batch[2].queue;
  REQUIRE(hardware(compute, gpu, HSA_AMD_QUEUE_ENGINE_COMPUTE) !=
          hardware(sdma, gpu, HSA_AMD_QUEUE_ENGINE_SDMA));
  REQUIRE(compute->id != sdma->id);
  check_external_semaphores(gpu, compute, sdma);
  EXPECT(hsa_amd_counted_queue_release(compute), HSA_STATUS_ERROR);
  check_compute(gpu, compute);
  uint32_t engine = check_sdma(gpu, sdma);
  CHECK(hsa_queue_inactivate(sdma));
  CHECK(hsa_queue_destroy(sdma));
  /* Exercise explicit engine selection and local ring placement after the
     system queue's callback worker has been joined. */
  hsa_amd_queue_create_desc_t local = descriptor(HSA_AMD_QUEUE_ENGINE_SDMA);
  local.engine.sdma.sdma_engine_id = engine;
  local.flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF;
  CHECK(hsa_amd_queue_create(gpu, &local, 1));
  REQUIRE(hardware(local.queue, gpu, HSA_AMD_QUEUE_ENGINE_SDMA) !=
          hardware(compute, gpu, HSA_AMD_QUEUE_ENGINE_COMPUTE));
  REQUIRE(check_sdma(gpu, local.queue) == engine);
  CHECK(hsa_queue_destroy(local.queue));
  CHECK(hsa_queue_inactivate(compute));
  CHECK(hsa_queue_destroy(compute));
}

static void rejected(hsa_agent_t gpu, hsa_amd_queue_create_desc_t desc,
                     hsa_status_t expected) {
  hsa_queue_t sentinel = {0};
  desc.queue = &sentinel;
  EXPECT(hsa_amd_queue_create(gpu, &desc, 1), expected);
  REQUIRE(!desc.queue);
}

static void check_invalid_descriptors(hsa_agent_t gpu) {
  const hsa_status_t argument = HSA_STATUS_ERROR_INVALID_ARGUMENT;
  const hsa_status_t unsupported = HSA_STATUS_ERROR_INVALID_QUEUE_CREATION;
  const hsa_amd_queue_create_desc_t compute =
      descriptor(HSA_AMD_QUEUE_ENGINE_COMPUTE);
  const hsa_amd_queue_create_desc_t sdma =
      descriptor(HSA_AMD_QUEUE_ENGINE_SDMA);
  hsa_amd_queue_create_desc_t desc = compute;
  EXPECT(hsa_amd_queue_create(gpu, NULL, 1), argument);
  EXPECT(hsa_amd_queue_create(gpu, &desc, 0), argument);
  desc.version++;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.flags = UINT16_MAX;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.reserved_header[2] = 1;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.traffic_class = 1;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.engine_type = UINT8_MAX;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.queue_size_bytes = 32;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.engine.compute.reserved[2] = 1;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.engine.compute.cu_mask_count = 32;
  rejected(gpu, desc, argument);
  uint32_t half = 1;
  desc.engine.compute.cu_mask = &half;
  rejected(gpu, desc, argument);
  desc = compute;
  desc.engine.compute.private_segment_size = UINT32_MAX - 1;
  rejected(gpu, desc, HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  /* The PCIe GFX1201 lacks the coherent host link for local AQL control. */
  desc = compute;
  desc.flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR;
  rejected(gpu, desc, unsupported);
  /* Both SDMA ring placements require a coherent mapping when the
     descriptor itself is local. Neither can supply one on this GPU. */
  desc = sdma;
  desc.flags = HSA_AMD_QUEUE_CREATE_DEVICE_MEM_QUEUE_DESCRIPTOR;
  rejected(gpu, desc, unsupported);
  desc.flags |= HSA_AMD_QUEUE_CREATE_DEVICE_MEM_RING_BUF;
  rejected(gpu, desc, unsupported);
  desc = sdma;
  desc.priority = HSA_AMD_QUEUE_PRIORITY_LOW;
  rejected(gpu, desc, unsupported);
  desc = sdma;
  desc.engine.sdma.reserved[6] = 1;
  rejected(gpu, desc, argument);
}

static hsa_queue_t *acquire(hsa_agent_t gpu,
                            hsa_amd_queue_priority_t priority) {
  hsa_queue_t *q = NULL;
  CHECK(hsa_amd_counted_queue_acquire(gpu, HSA_QUEUE_TYPE_MULTI, priority, NULL,
                                      NULL, 0, &q));
  REQUIRE(q && q->type == HSA_QUEUE_TYPE_MULTI);
  return q;
}

/* Reconstruct sharing from just the live logical handles after every change. */
static void check_live(hsa_queue_t **live, const uint32_t *ids,
                       unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    uint32_t expected = 0;
    for (unsigned j = 0; j < count; ++j) {
      REQUIRE(i == j || live[i] != live[j]);
      if (ids[i] == ids[j]) {
        REQUIRE(live[i]->id == live[j]->id);
        REQUIRE(live[i]->base_address == live[j]->base_address);
        REQUIRE(live[i]->doorbell_signal.handle ==
                live[j]->doorbell_signal.handle);
        ++expected;
      }
    }
    REQUIRE(info32(live[i], HSA_QUEUE_INFO_USE_COUNT) == expected);
  }
}

/* Reserve through one logical handle, then publish through its sibling.
   Hardware completion checks the common ring, indices and doorbell. */
static void shared_dispatch(hsa_queue_t *a, hsa_queue_t *b) {
  hsa_signal_t done;
  CHECK(hsa_signal_create(1, 0, NULL, &done));
  REQUIRE(hsa_queue_add_write_index_relaxed(a, 1) == 0);
  REQUIRE(hsa_queue_load_write_index_scacquire(b) == 1);
  hsa_barrier_and_packet_t *slot = b->base_address;
  const hsa_barrier_and_packet_t packet = {.completion_signal = done};
  memcpy((char *)slot + sizeof(slot->header),
         (const char *)&packet + sizeof(packet.header),
         sizeof(packet) - sizeof(packet.header));
  uint16_t header =
      (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&slot->header, header, __ATOMIC_RELEASE);
  hsa_signal_store_screlease(b->doorbell_signal, 0);
  while (hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_EQ, 0, UINT64_MAX,
                                   HSA_WAIT_STATE_BLOCKED) != 0)
    ;
  CHECK(hsa_signal_destroy(done));
}

static void check_counted(hsa_agent_t gpu) {
  const hsa_amd_queue_priority_t normal = HSA_AMD_QUEUE_PRIORITY_NORMAL;
  hsa_queue_t *out = NULL;
  EXPECT(hsa_amd_counted_queue_acquire(gpu, HSA_QUEUE_TYPE_SINGLE, normal, NULL,
                                       NULL, 0, &out),
         HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);
  EXPECT(hsa_amd_counted_queue_acquire(gpu, HSA_QUEUE_TYPE_MULTI,
                                       (hsa_amd_queue_priority_t)UINT32_MAX,
                                       NULL, NULL, 0, &out),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_counted_queue_acquire(gpu, HSA_QUEUE_TYPE_MULTI, normal, NULL,
                                       NULL, 0, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(!out);
  hsa_queue_t *low = acquire(gpu, HSA_AMD_QUEUE_PRIORITY_LOW);
  const uint32_t low_id = hardware(low, gpu, HSA_AMD_QUEUE_ENGINE_COMPUTE);
  EXPECT(hsa_amd_queue_set_priority(low, HSA_AMD_QUEUE_PRIORITY_NORMAL),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_amd_queue_cu_set_mask(low, 0, NULL),
         HSA_STATUS_ERROR_INVALID_QUEUE);
  EXPECT(hsa_queue_inactivate(low), HSA_STATUS_ERROR_INVALID_QUEUE);
  uint32_t pool[2] = {0};
  for (unsigned order = 0; order < 24; ++order) {
    hsa_queue_t *live[4];
    uint32_t ids[4];
    unsigned uses[2] = {0};
    for (unsigned i = 0; i < 4; ++i) {
      live[i] = acquire(gpu, HSA_AMD_QUEUE_PRIORITY_NORMAL);
      ids[i] = hardware(live[i], gpu, HSA_AMD_QUEUE_ENGINE_COMPUTE);
      REQUIRE(ids[i] != low_id);
      if (!order && i < 2)
        pool[i] = ids[i];
      unsigned slot = ids[i] == pool[0] ? 0 : 1;
      REQUIRE(ids[i] == pool[slot] && uses[slot] <= uses[1 - slot]);
      ++uses[slot];
      check_live(live, ids, i + 1);
    }
    if (order == 23) {
      unsigned sibling = 1;
      while (sibling < 4 && ids[sibling] != ids[0])
        ++sibling;
      REQUIRE(sibling < 4);
      shared_dispatch(live[0], live[sibling]);
    }
    /* Mixed-radix selection visits all 4! release orders. Compact the live
       set before releasing a handle so it can never be queried afterward. */
    unsigned rank = order;
    for (unsigned n = 4; n; --n) {
      unsigned i = rank % n;
      rank /= n;
      hsa_queue_t *victim = live[i];
      live[i] = live[n - 1];
      ids[i] = ids[n - 1];
      CHECK(hsa_amd_counted_queue_release(victim));
      check_live(live, ids, n - 1);
      REQUIRE(info32(low, HSA_QUEUE_INFO_USE_COUNT) == 1);
    }
  }
  CHECK(hsa_amd_counted_queue_release(low));
}

static void check_cooperative(hsa_agent_t gpu) {
  bool supported;
  agent_info(gpu, HSA_AMD_AGENT_INFO_COOPERATIVE_QUEUES, &supported);
  hsa_amd_queue_create_desc_t req = descriptor(HSA_AMD_QUEUE_ENGINE_COMPUTE);
  req.engine.compute.type = HSA_QUEUE_TYPE_COOPERATIVE;
  if (!supported) {
    rejected(gpu, req, HSA_STATUS_ERROR_INVALID_QUEUE_CREATION);
    return;
  }
  CHECK(hsa_amd_queue_create(gpu, &req, 1));
  hsa_queue_t *first = req.queue;
  uint32_t mask = 3;
  req.engine.compute.cu_mask = &mask;
  req.engine.compute.cu_mask_count = 32;
  req.priority = HSA_AMD_QUEUE_PRIORITY_LOW;
  CHECK(hsa_amd_queue_create(gpu, &req, 1));
  REQUIRE(req.queue == first);
  CHECK(hsa_queue_destroy(first));
  uint32_t applied;
  CHECK(hsa_amd_queue_cu_get_mask(req.queue, 32, &applied));
  REQUIRE(applied == mask);
  CHECK(hsa_queue_inactivate(req.queue));
  rejected(gpu, req, HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  CHECK(hsa_queue_destroy(req.queue));
}

static hsa_agent_t init_gpu(void) {
  CHECK(hsa_init());
  hsa_agent_t gpu = {0};
  CHECK(hsa_iterate_agents(find_gpu, &gpu));
  REQUIRE(gpu.handle);
  return gpu;
}

int main(void) {
  REQUIRE(!unsetenv("HSA_CU_MASK"));
  REQUIRE(!setenv("GPU_MAX_HW_QUEUES", "2", 1));
  hsa_agent_t gpu = init_gpu();
  check_capabilities(gpu);
  check_invalid_descriptors(gpu);
  check_batch(gpu);
  check_cooperative(gpu);
  check_counted(gpu);
  CHECK(hsa_shut_down());

  /* Reinitialization resamples process policy. Resetting the queue's mask
     cannot escape this generation's restriction to the first WGP. */
  REQUIRE(!setenv("HSA_CU_MASK", "0:0-1", 1));
  gpu = init_gpu();
  hsa_queue_t *queue = NULL;
  CHECK(hsa_queue_create(gpu, 1, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, UINT32_MAX,
                         UINT32_MAX, &queue));
  uint32_t minimum, mask;
  CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &minimum));
  REQUIRE(queue->size == minimum);
  EXPECT(hsa_amd_queue_cu_set_mask(queue, 0, NULL),
         (hsa_status_t)HSA_STATUS_CU_MASK_REDUCED);
  CHECK(hsa_amd_queue_cu_get_mask(queue, 32, &mask));
  REQUIRE(mask == 3);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_shut_down());
  puts("GFX1201 queue batches, controls, counted release orders and mask reset "
       "passed");
  return 0;
}
