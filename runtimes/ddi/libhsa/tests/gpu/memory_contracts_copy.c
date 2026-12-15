// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Exercise both the default copy routes and HSA_ENABLE_SDMA=0. Two contiguous
// GPU-only mappings force device copies even on a machine with a full BAR.
#include "memory_contracts.h"

enum { bytes = 1024 };

static void profile(hsa_signal_t done) {
  hsa_amd_profiling_async_copy_time_t time;
  CHECK(hsa_amd_profiling_get_async_copy_time(done, &time));
  REQUIRE(time.end && time.start <= time.end);
}

static void staged(unsigned char *first, unsigned char *second, size_t span) {
  unsigned char input[bytes], output[bytes];
  for (size_t i = 0; i < bytes; ++i)
    input[i] = (unsigned char)(i * 13 + (i >> 5));
  CHECK(hsa_amd_memory_fill(first, 0xa5a5a5a5, bytes / 4));
  CHECK(hsa_memory_copy(output, first, bytes));
  for (size_t i = 0; i < bytes; ++i)
    REQUIRE(output[i] == 0xa5);
  CHECK(hsa_memory_copy(first, input, bytes));
  CHECK(hsa_memory_copy(second, first, bytes));
  CHECK(hsa_memory_copy(output, second, bytes));
  REQUIRE(!memcmp(input, output, bytes));

  hsa_signal_t gate = signal_with_value(1);
  hsa_signal_t uploaded = signal_with_value(1);
  hsa_signal_t downloaded = signal_with_value(1);
  hsa_agent_t automatic = {0};
  memset(output + 2, 0xc3, bytes - 3);
  CHECK(hsa_amd_memory_async_copy(second + 1, automatic, input + 2, automatic,
                                  bytes - 3, 1, &gate, uploaded));
  CHECK(hsa_amd_memory_async_copy(output + 2, host.agent, second + 1,
                                  device.agent, bytes - 3, 1, &uploaded,
                                  downloaded));
  // Pending copies retain their backing. An attempted multi-mapping change
  // cannot revoke even the unborrowed mapping while its neighbor is busy.
  hsa_amd_memory_access_desc_t revoke = {HSA_ACCESS_PERMISSION_NONE,
                                         device.agent};
  EXPECT(hsa_amd_vmem_unmap(first, span), HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  EXPECT(hsa_amd_vmem_set_access(first, span, &revoke, 1),
         HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  hsa_access_permission_t grant;
  CHECK(hsa_amd_vmem_get_access(first, &grant, device.agent));
  REQUIRE(grant == HSA_ACCESS_PERMISSION_RW);
  REQUIRE(hsa_signal_load_scacquire(uploaded) == 1);
  REQUIRE(hsa_signal_load_scacquire(downloaded) == 1);
  // A pending operation has no timestamps to publish. The same query
  // succeeds below after completion.
  hsa_amd_profiling_async_copy_time_t pending = {17, 23};
  EXPECT(hsa_amd_profiling_get_async_copy_time(uploaded, &pending),
         HSA_STATUS_ERROR);
  REQUIRE(pending.start == 17 && pending.end == 23);
  EXPECT(hsa_amd_profiling_get_async_copy_time(uploaded, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  input[17] ^= 0xff;
  hsa_signal_store_screlease(gate, 0);
  join(uploaded);
  join(downloaded);
  REQUIRE(!memcmp(input, output, bytes));
  profile(uploaded);
  profile(downloaded);
  CHECK(hsa_signal_destroy(downloaded));
  CHECK(hsa_signal_destroy(uploaded));
  CHECK(hsa_signal_destroy(gate));
}

// Alternate symbols and change arguments across a full private AQL ring.
// Then release independent workers together to exercise exclusive checkout.
static void reuse_compute_queue(unsigned char *first, unsigned char *second) {
  uint32_t output[bytes / sizeof(uint32_t)];
  CHECK(hsa_amd_memory_fill(second, 0, COUNT(output)));
  for (size_t i = 0; i < COUNT(output); ++i) {
    CHECK(hsa_amd_memory_fill(first, (uint32_t)i + 1, 1));
    CHECK(hsa_memory_copy(second + i * sizeof(uint32_t), first,
                          sizeof(uint32_t)));
  }

  enum { parts = 4, chunk = bytes / parts };
  hsa_signal_t gate = signal_with_value(1), done = signal_with_value(parts);
  for (size_t i = 0; i < parts; ++i) {
    CHECK(hsa_amd_memory_async_copy(first + i * chunk, device.agent,
                                    second + (parts - 1 - i) * chunk,
                                    device.agent, chunk, 1, &gate, done));
  }
  hsa_signal_store_screlease(gate, 0);
  join(done);
  CHECK(hsa_memory_copy(output, first, sizeof(output)));
  size_t words = chunk / sizeof(uint32_t);
  for (size_t i = 0; i < COUNT(output); ++i)
    REQUIRE(output[i] == (parts - 1 - i / words) * words + i % words + 1);
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
}

// Cover aligned vector tails and independent misalignment of each operand.
// Check untouched bytes on both sides of every copy.
static void copy_edges(unsigned char *first, unsigned char *second) {
  unsigned char input[bytes], expected[bytes], output[bytes];
  for (size_t i = 0; i < bytes; ++i)
    input[i] = (unsigned char)(i * 17 + 11);
  memset(expected, 0xc3, bytes);
  CHECK(hsa_memory_copy(first, input, bytes));
  CHECK(hsa_memory_copy(second, expected, bytes));

  const struct {
    size_t src, dst, size;
  } cases[] = {{0, 16, 1}, {32, 48, 15}, {64, 80, 16}, {96, 112, 17},
               {145, 160, 63}, {224, 241, 64}, {337, 354, 65},
               {448, 464, 255}};
  for (size_t i = 0; i < COUNT(cases); ++i) {
    CHECK(hsa_memory_copy(second + cases[i].dst, first + cases[i].src,
                          cases[i].size));
    memcpy(expected + cases[i].dst, input + cases[i].src, cases[i].size);
  }
  CHECK(hsa_memory_copy(output, second, bytes));
  REQUIRE(!memcmp(output, expected, bytes));
}

// Cross the 4 MiB staging boundary with an ordinary host allocation. The
// upload and download own different buffers but can use the same queue.
static void staged_chunks(unsigned char *local, size_t size) {
  unsigned char *input = malloc(size), *output = malloc(size);
  REQUIRE(input && output);
  for (size_t i = 0; i < size; ++i)
    input[i] = (unsigned char)(i * 29 + (i >> 16));
  CHECK(hsa_memory_copy(local, input, size));
  CHECK(hsa_memory_copy(output, local, size));
  REQUIRE(!memcmp(input, output, size));
  free(output);
  free(input);
}

static void engines(unsigned char *first, unsigned char *second, bool compute) {
  hsa_agent_t gpu = device.agent;
  uint32_t available = UINT32_MAX, preferred = UINT32_MAX;
  EXPECT(hsa_amd_memory_copy_engine_status(gpu, gpu, &available),
         compute ? HSA_STATUS_ERROR_OUT_OF_RESOURCES : HSA_STATUS_SUCCESS);
  CHECK(hsa_amd_memory_get_preferred_copy_engine(gpu, gpu, &preferred));
  if (compute)
    REQUIRE(!available && !preferred);
  else
    REQUIRE(preferred && !(preferred & (preferred - 1)) &&
            (preferred & available));
  hsa_signal_t done = signal_with_value(1);
  EXPECT(hsa_amd_memory_async_copy_on_engine(second, gpu, first, gpu, bytes, 0,
                                             NULL, done, 3, true),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  hsa_agent_t automatic = {0};
  EXPECT(hsa_amd_memory_async_copy_on_engine(second, automatic, first,
                                             automatic, 0, 0, NULL, done,
                                             compute ? 1 : preferred, true),
         compute ? HSA_STATUS_ERROR_INVALID_ARGUMENT : HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_load_scacquire(done) == 1);
  for (uint32_t remaining = available; remaining; remaining &= remaining - 1) {
    uint32_t engine = remaining & -remaining;
    CHECK(hsa_amd_memory_fill(first, engine, bytes / 4));
    CHECK(hsa_amd_memory_fill(second, 0, bytes / 4));
    hsa_signal_store_screlease(done, 1);
    CHECK(hsa_amd_memory_async_copy_on_engine(second, gpu, first, gpu, bytes, 0,
                                              NULL, done, engine, true));
    join(done);
    profile(done);
    uint32_t copied[bytes / 4];
    CHECK(hsa_memory_copy(copied, second, bytes));
    for (size_t i = 0; i < COUNT(copied); ++i)
      REQUIRE(copied[i] == engine);
  }
  CHECK(hsa_signal_destroy(done));
}

static void rectangular(unsigned char *local, bool compute) {
  unsigned char input[bytes], expected[bytes];
  for (size_t i = 0; i < bytes; ++i)
    input[i] = (unsigned char)(i ^ (i >> 3));
  memset(expected, 0x66, bytes);
  if (!compute)
    for (unsigned z = 0; z < 2; ++z)
      for (unsigned y = 0; y < 2; ++y)
        memcpy(expected + z * 400 + (y + 2) * 80 + 8,
               input + z * 256 + (y + 1) * 64 + 4, 32);
  CHECK(hsa_memory_copy(local, input, bytes));

  // Retain the page cover until unlock. Use an interior, non-page-aligned
  // interval to check translation between the host and GPU aliases.
  void *storage;
  REQUIRE(posix_memalign(&storage, host.granule, 2 * host.granule) == 0);
  unsigned char *output = (unsigned char *)storage + 16;
  memset(output, 0x66, bytes);
  void *alias = NULL;
  EXPECT(hsa_amd_memory_lock_to_pool(output, bytes, &device.agent, 1,
                                     device.pool, 0, &alias),
         HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  hsa_agent_t requested[] = {host.agent, device.agent};
  CHECK(hsa_amd_memory_lock_to_pool(output, bytes, requested, 2, host.pool, 0,
                                    &alias));
  CHECK(hsa_amd_pointer_info_set_userdata(alias, &host));
  hsa_amd_pointer_info_t info = describe(output + bytes - 1);
  REQUIRE(info.type == HSA_EXT_POINTER_TYPE_LOCKED && info.userData == &host);
  REQUIRE(info.hostBaseAddress == output && info.agentBaseAddress == alias);
  REQUIRE(info.sizeInBytes == bytes);
  hsa_pitched_ptr_t src = {local, 64, 256}, dst = {alias, 80, 400};
  hsa_dim3_t from = {4, 1, 0}, to = {8, 2, 0}, range = {32, 2, 2};
  hsa_signal_t gate = signal_with_value(1), done = signal_with_value(1);
  EXPECT(hsa_amd_memory_async_copy_rect(&dst, &to, &src, &from, &range,
                                        host.agent, hsaDeviceToHost, 1, &gate,
                                        done),
         HSA_STATUS_ERROR_INVALID_AGENT);
  EXPECT(hsa_amd_memory_async_copy_rect(&dst, &to, &src, &from, &range,
                                        device.agent, hsaDeviceToHost, 1, &gate,
                                        done),
         compute ? HSA_STATUS_ERROR_NOT_SUPPORTED : HSA_STATUS_SUCCESS);
  REQUIRE(hsa_signal_load_scacquire(done) == 1);
  if (!compute) {
    EXPECT(hsa_amd_memory_unlock(output), HSA_STATUS_ERROR_OUT_OF_RESOURCES);
    hsa_signal_store_screlease(gate, 0);
    join(done);
    profile(done);
  }
  REQUIRE(!memcmp(output, expected, bytes));
  CHECK(hsa_amd_memory_unlock(output));
  free(storage);
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
}

static void fanout(unsigned char *first, unsigned char *second, bool compute) {
  uint32_t limit;
  CHECK(hsa_agent_get_info(
      device.agent,
      (hsa_agent_info_t)HSA_AMD_AGENT_INFO_MAX_BROADCAST_DESTINATIONS, &limit));
  REQUIRE(limit == (compute ? 0 : UINT16_MAX));
  void *memory;
  CHECK(hsa_amd_memory_pool_allocate(host.pool, bytes, 0, &memory));
  CHECK(hsa_amd_agents_allow_access(1, &device.agent, NULL, memory));
  unsigned char *output = memory;
  memset(output, 0xa5, bytes);
  CHECK(hsa_amd_memory_fill(first, 0x11111111, bytes / 4));
  CHECK(hsa_amd_memory_fill(second, 0x22222222, bytes / 4));
  hsa_agent_t agents[] = {host.agent, host.agent};
  void *src[] = {first, second}, *dst[] = {output, output + 128};
  void *copies[] = {output + 256, output + 512};
  size_t lengths[] = {64, 96};
  hsa_signal_t gate = signal_with_value(1), done = signal_with_value(2);
  hsa_amd_memory_copy_op_t ops[] = {
      {.version = HSA_AMD_MEMORY_COPY_OP_VERSION,
       .type = HSA_AMD_MEMORY_COPY_OP_LINEAR,
       .completion_signal = done,
       .num_entries = 2,
       .src_agent = device.agent,
       .src_list = src,
       .dst_agent_list = agents,
       .dst_list = dst,
       .size_list = lengths},
      {.version = HSA_AMD_MEMORY_COPY_OP_VERSION,
       .type = HSA_AMD_MEMORY_COPY_OP_LINEAR_BROADCAST,
       .completion_signal = done,
       .num_entries = 2,
       .src_agent = device.agent,
       .src = second,
       .dst_agent_list = agents,
       .dst_list = copies,
       .size = 80}};
  if (compute) {
    EXPECT(hsa_amd_memory_async_batch_copy(&ops[0], 1, 1, &gate),
           HSA_STATUS_ERROR_NOT_SUPPORTED);
    EXPECT(hsa_amd_memory_async_batch_copy(&ops[1], 1, 1, &gate),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
  } else {
    // The valid prefix of a rejected batch must never be submitted.
    ops[1].traffic_class = 1;
    EXPECT(hsa_amd_memory_async_batch_copy(ops, 2, 1, &gate),
           HSA_STATUS_ERROR_NOT_SUPPORTED);
    ops[1].traffic_class = 0;
    ops[1].wait.function = 1;
    EXPECT(hsa_amd_memory_async_batch_copy(ops, 2, 1, &gate),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
    ops[1].wait.function = 0;
    ops[1].version = 0;
    EXPECT(hsa_amd_memory_async_batch_copy(ops, 2, 1, &gate),
           HSA_STATUS_ERROR_INVALID_ARGUMENT);
    // A submitted prefix would be blocked by the gate and retain memory.
    CHECK(hsa_amd_agents_allow_access(1, &device.agent, NULL, memory));
    ops[1].version = HSA_AMD_MEMORY_COPY_OP_VERSION;
    CHECK(hsa_amd_memory_async_batch_copy(ops, 2, 1, &gate));
    EXPECT(hsa_amd_memory_pool_free(memory), HSA_STATUS_ERROR_OUT_OF_RESOURCES);
    EXPECT(hsa_amd_agents_allow_access(1, &device.agent, NULL, memory),
           HSA_STATUS_ERROR_OUT_OF_RESOURCES);
  }
  REQUIRE(hsa_signal_load_scacquire(done) == 2);
  if (!compute) {
    hsa_signal_store_screlease(gate, 0);
    join(done);
  }
  unsigned char expected[bytes];
  memset(expected, 0xa5, bytes);
  if (!compute) {
    memset(expected, 0x11, 64);
    memset(expected + 128, 0x22, 96);
    memset(expected + 256, 0x22, 80);
    memset(expected + 512, 0x22, 80);
  }
  REQUIRE(!memcmp(expected, output, bytes));
  CHECK(hsa_amd_memory_pool_free(memory));
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(gate));
}

// Use valid storage for every control and pointer slot even when the target
// rejects the corresponding operation before publication.
static void unsupported_batch(void *first, void *second, void *slots_memory,
                              hsa_signal_t gate, hsa_signal_t done) {
  char name[64];
  CHECK(hsa_agent_get_info(device.agent, HSA_AGENT_INFO_NAME, name));
  if (strcmp(name, "gfx1201"))
    return;
  void **slot = slots_memory;
  slot[0] = first;
  slot[1] = second;
  hsa_amd_memory_copy_op_t op = {.version = HSA_AMD_MEMORY_COPY_OP_VERSION,
                                 .type = HSA_AMD_MEMORY_COPY_OP_LINEAR_SWAP,
                                 .completion_signal = done,
                                 .src_agent = device.agent,
                                 .dst_agent = device.agent,
                                 .src = first,
                                 .dst = second,
                                 .src_size = 64,
                                 .dst_size = 32};
  EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 1, &gate),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  op.dst_size = 64;
  EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 1, &gate),
         HSA_STATUS_ERROR_NOT_SUPPORTED);
  op.unused_size = 0;
  op.type = HSA_AMD_MEMORY_COPY_OP_LINEAR;
  op.signal.operation = HSA_AMD_MEMORY_COPY_SIGNAL_WRITE;
  op.signal.addr = slot + 2;
  EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 1, &gate),
         HSA_STATUS_ERROR_NOT_SUPPORTED);
  op.signal.operation = HSA_AMD_MEMORY_COPY_SIGNAL_NONE;
  op.signal.addr = NULL;
  for (uint16_t type = HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC;
       type <= HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRCDST; ++type) {
    op.type = type;
    op.src = type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_DST ? first : slot;
    op.dst =
        type == HSA_AMD_MEMORY_COPY_OP_LINEAR_INDIRECT_SRC ? second : slot + 1;
    EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 1, &gate),
           HSA_STATUS_ERROR_NOT_SUPPORTED);
  }
  void *sources[] = {slot};
  void *destinations[] = {slot + 1};
  size_t sizes[] = {64};
  op.num_entries = 1;
  op.src_list = sources;
  op.dst_list = destinations;
  op.dst_agent_list = &device.agent;
  op.size_list = sizes;
  EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 1, &gate),
         HSA_STATUS_ERROR_NOT_SUPPORTED);
}

static void batch_boxes(void *first, void *second, bool compute) {
  void *memory;
  CHECK(hsa_amd_memory_pool_allocate(host.pool, bytes, 0, &memory));
  CHECK(hsa_amd_agents_allow_access(1, &device.agent, NULL, memory));
  hsa_signal_t deps[] = {signal_with_value(1), signal_with_value(1)};
  hsa_signal_t done = signal_with_value(1);
  if (!compute)
    unsupported_batch(first, second, memory, deps[0], done);

  unsigned char input[bytes], expected[bytes];
  for (size_t i = 0; i < bytes; ++i)
    input[i] = (unsigned char)(i * 17 + (i >> 6));
  CHECK(hsa_memory_copy(first, input, bytes));
  CHECK(hsa_amd_memory_fill(second, 0xe7e7e7e7, bytes / 4));
  memset(memory, 0xaa, bytes);
  memset(expected, 0xaa, bytes);
  hsa_amd_memory_copy_rect_ptr_t sources[] = {{{first, 64, 256}, {12, 1, 0}},
                                              {{second, 64, 256}, {0, 0, 0}}};
  hsa_amd_memory_copy_rect_ptr_t destinations[] = {
      {{memory, 80, 400}, {4, 1, 0}}, {{memory, 80, 400}, {48, 2, 0}}};
  hsa_dim3_t ranges[] = {{28, 2, 2}, {16, 1, 0}};
  hsa_agent_t agents[] = {host.agent, host.agent};
  hsa_amd_memory_copy_op_t op = {.version = HSA_AMD_MEMORY_COPY_OP_VERSION,
                                 .type = HSA_AMD_MEMORY_COPY_OP_RECT,
                                 .completion_signal = done,
                                 .src_agent = device.agent,
                                 .dst_agent_list = agents,
                                 .num_entries = 2,
                                 .rect_src = sources,
                                 .rect_dst = destinations,
                                 .range_list = ranges};
  // Invalid final depth rejects the entire batch. The accepted replacement
  // must capture the arrays before return and wait on both dependencies.
  EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 2, deps),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  ranges[1].z = 2;
  EXPECT(hsa_amd_memory_async_batch_copy(&op, 1, 2, deps),
         compute ? HSA_STATUS_ERROR_NOT_SUPPORTED : HSA_STATUS_SUCCESS);
  memset(ranges, 0, sizeof(ranges));
  hsa_signal_store_screlease(deps[1], 0);
  REQUIRE(hsa_signal_load_scacquire(done) == 1);
  REQUIRE(!memcmp(memory, expected, bytes));
  hsa_signal_store_screlease(deps[0], 0);
  if (!compute) {
    join(done);
    for (unsigned z = 0; z < 2; ++z) {
      for (unsigned y = 1; y <= 2; ++y)
        memcpy(expected + z * 400 + y * 80 + 4, input + z * 256 + y * 64 + 12,
               28);
      memset(expected + z * 400 + 2 * 80 + 48, 0xe7, 16);
    }
  }
  REQUIRE(!memcmp(memory, expected, bytes));
  CHECK(hsa_amd_memory_pool_free(memory));
  CHECK(hsa_signal_destroy(done));
  CHECK(hsa_signal_destroy(deps[1]));
  CHECK(hsa_signal_destroy(deps[0]));
}

// Reuse download storage across differently sized and unaligned pool views.
// Guard both ends and vary the data so a stale completion cannot pass.
static void pool_readback(void) {
  enum { extent = 1024 * 1024 + 8192 };
  unsigned char *input = malloc(extent), *output = malloc(extent + 2);
  REQUIRE(input && output);
  void *a, *b;
  CHECK(hsa_amd_memory_pool_allocate(device.pool, extent, 0, &a));
  CHECK(hsa_amd_memory_pool_allocate(device.pool, extent, 0, &b));
  const size_t lengths[] = {4097, 1023, 1024, 4095, extent - 7};
  for (size_t j = 0; j < COUNT(lengths); ++j) {
    size_t n = lengths[j];
    for (size_t i = 0; i < n; ++i)
      input[i] = (unsigned char)(i * 17 + j);
    CHECK(hsa_memory_copy((char *)a + 3, input, n));
    CHECK(hsa_memory_copy((char *)b + 7, (char *)a + 3, n));
    output[0] = 0x3c;
    output[n + 1] = 0xc3;
    CHECK(hsa_memory_copy(output + 1, (char *)b + 7, n));
    REQUIRE(output[0] == 0x3c && output[n + 1] == 0xc3);
    REQUIRE(!memcmp(input, output + 1, n));
  }
  CHECK(hsa_amd_memory_pool_free(b));
  CHECK(hsa_amd_memory_pool_free(a));
  free(output);
  free(input);
}

int main(int argc, char **argv) {
  bool compute = argc == 2 && !strcmp(argv[1], "compute");
  REQUIRE(argc == 1 || compute);
  start();
  pool_readback();
  CHECK(hsa_amd_profiling_async_copy_enable(true));
  size_t size = device.granule;
  const size_t staged_size = 4 * 1024 * 1024 + 31;
  if (compute)
    size = ((staged_size + size - 1) / size) * size;
  REQUIRE(size >= bytes);
  void *va;
  CHECK(hsa_amd_vmem_address_reserve(&va, 2 * size, 0, 0));
  unsigned char *first = va, *second = first + size;
  hsa_amd_vmem_alloc_handle_t handle;
  CHECK(hsa_amd_vmem_handle_create(device.pool, 2 * size, MEMORY_TYPE_PINNED, 0,
                                   &handle));
  CHECK(hsa_amd_vmem_map(first, size, 0, handle, 0));
  hsa_amd_memory_access_desc_t rw = {HSA_ACCESS_PERMISSION_RW, device.agent};
  EXPECT(hsa_amd_vmem_set_access(first, 2 * size, &rw, 1),
         HSA_STATUS_ERROR_INVALID_ALLOCATION);
  CHECK(hsa_amd_vmem_map(second, size, size, handle, 0));
  CHECK(hsa_amd_vmem_handle_release(handle));
  CHECK(hsa_amd_vmem_set_access(first, 2 * size, &rw, 1));
  REQUIRE(!describe(first).hostBaseAddress &&
          !describe(second).hostBaseAddress);
  staged(first, second, 2 * size);
  if (compute) {
    staged_chunks(first, staged_size);
    reuse_compute_queue(first, second);
    copy_edges(first, second);
  }
  engines(first, second, compute);
  rectangular(first, compute);
  fanout(first, second, compute);
  batch_boxes(first, second, compute);
  CHECK(hsa_amd_vmem_unmap(first, 2 * size));
  CHECK(hsa_amd_vmem_address_free(va, 2 * size));
  CHECK(hsa_shut_down());
  printf("Memory copy checks passed with SDMA %s\n",
         compute ? "disabled" : "enabled");
  return 0;
}
