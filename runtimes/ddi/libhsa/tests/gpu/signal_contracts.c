// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* IPC attachment, hardware completion and independent batch members. */
#include "memory_contracts.h"
#include <sched.h>
#include <spawn.h>
#include <stdatomic.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* The runner bounds the process. A single wait may return spuriously. */
static void wait_for(hsa_signal_t signal, hsa_signal_value_t target) {
  while (hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_EQ, target,
                                   UINT64_MAX,
                                   HSA_WAIT_STATE_BLOCKED) != target)
    ;
}

static volatile hsa_signal_value_t *pointer(hsa_signal_t signal) {
  volatile hsa_signal_value_t *p = NULL;
  CHECK(hsa_amd_signal_value_pointer(signal, &p));
  REQUIRE(p && __atomic_load_n(p, __ATOMIC_ACQUIRE) ==
                   hsa_signal_load_scacquire(signal));
  return p;
}

/* Hold the callback reference across the last public destroy and a new
   attach. The two flags order these operations without a scheduling delay. */
static atomic_bool entered, release_handler;

static bool hold(hsa_signal_value_t value, void *unused) {
  (void)unused;
  REQUIRE(value == 0);
  atomic_store_explicit(&entered, true, memory_order_release);
  while (!atomic_load_explicit(&release_handler, memory_order_acquire))
    sched_yield();
  return false;
}

static void importer(int fd) {
  hsa_amd_ipc_signal_t handle;
  REQUIRE(read(fd, &handle, sizeof(handle)) == (ssize_t)sizeof(handle));
  REQUIRE(close(fd) == 0);
  hsa_signal_t first, second;
  EXPECT(hsa_amd_ipc_signal_attach(NULL, &first),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_ipc_signal_attach(&handle, &first));
  CHECK(hsa_amd_ipc_signal_attach(&handle, &second));
  REQUIRE(hsa_signal_load_scacquire(first) == 7);
  hsa_amd_ipc_signal_t exported;
  CHECK(hsa_amd_ipc_signal_create(first, &exported));
  CHECK(hsa_signal_destroy(first));
  volatile hsa_signal_value_t *value = pointer(second);
  CHECK(hsa_amd_signal_async_handler(second, HSA_SIGNAL_CONDITION_EQ, 0, hold,
                                     NULL));
  /* The exporter submits a GPU barrier only after seeing our store. The
     barrier decrements the shared value to zero. Publish its observation
     back to the exporter before dropping the remaining attachment. */
  hsa_signal_store_screlease(second, 1);
  hsa_signal_condition_t condition = HSA_SIGNAL_CONDITION_EQ;
  hsa_signal_value_t zero = 0, observed = -1;
  REQUIRE(hsa_amd_signal_wait_any(1, &second, &condition, &zero, UINT64_MAX,
                                  HSA_WAIT_STATE_BLOCKED, &observed) == 0);
  REQUIRE(observed == 0 && __atomic_load_n(value, __ATOMIC_ACQUIRE) == 0);
  while (!atomic_load_explicit(&entered, memory_order_acquire))
    sched_yield();
  CHECK(hsa_signal_destroy(second));
  hsa_signal_t revived;
  CHECK(hsa_amd_ipc_signal_attach(&handle, &revived));
  atomic_store_explicit(&release_handler, true, memory_order_release);
  REQUIRE(hsa_signal_cas_scacq_screl(revived, 0, 11) == 0);
  CHECK(hsa_signal_destroy(revived));
}

static void complete(hsa_queue_t *queue, hsa_signal_t done) {
  REQUIRE(hsa_queue_add_write_index_relaxed(queue, 1) == 0);
  hsa_barrier_and_packet_t *slot = queue->base_address;
  hsa_barrier_and_packet_t packet = {.completion_signal = done};
  memcpy((char *)slot + sizeof(slot->header),
         (char *)&packet + sizeof(packet.header),
         sizeof(packet) - sizeof(packet.header));
  uint16_t header =
      (HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&slot->header, header, __ATOMIC_RELEASE);
  hsa_signal_store_screlease(queue->doorbell_signal, 0);
}

static void ipc(void) {
  hsa_signal_t shared;
  CHECK(hsa_amd_signal_create(7, 0, NULL, HSA_AMD_SIGNAL_IPC, &shared));
  hsa_amd_ipc_signal_t handle;
  EXPECT(hsa_amd_ipc_signal_create(shared, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  CHECK(hsa_amd_ipc_signal_create(shared, &handle));
  hsa_queue_t *queue;
  CHECK(hsa_queue_create(device.agent, 64, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0,
                         0, &queue));

  /* A fresh process imports the opaque token, without inheriting the owner's
     HSA state. Keep the exporting process and signal live until child exit. */
  int channel[2];
  REQUIRE(pipe(channel) == 0);
  REQUIRE(write(channel[1], &handle, sizeof(handle)) ==
          (ssize_t)sizeof(handle));
  REQUIRE(close(channel[1]) == 0);
  char fd[32];
  snprintf(fd, sizeof(fd), "%d", channel[0]);
  char *args[] = {"/proc/self/exe", "--import", fd, NULL};
  pid_t child;
  REQUIRE(posix_spawn(&child, args[0], NULL, NULL, args, environ) == 0);
  REQUIRE(close(channel[0]) == 0);
  wait_for(shared, 1);
  complete(queue, shared);
  int status;
  REQUIRE(waitpid(child, &status, 0) == child);
  REQUIRE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  REQUIRE(hsa_signal_load_scacquire(shared) == 11);
  CHECK(hsa_queue_destroy(queue));
  CHECK(hsa_signal_destroy(shared));
}

struct notification {
  hsa_signal_t trigger;
  atomic_uint calls;
};

static bool twice(hsa_signal_value_t value, void *arg) {
  struct notification *n = arg;
  REQUIRE(value == 1);
  hsa_signal_store_screlease(n->trigger, 0);
  const unsigned calls =
      atomic_fetch_add_explicit(&n->calls, 1, memory_order_release) + 1;
  return calls < 2;
}

static void batch(void) {
  /* 65 members span more than one 4 KiB signal page. Destroying the batch
     drops only its owner reference, including for interrupt-backed members. */
  hsa_signal_t signals[65];
  hsa_signal_value_t initial[COUNT(signals)];
  for (size_t i = 0; i < COUNT(signals); ++i)
    initial[i] = (hsa_signal_value_t)i;
  hsa_amd_signal_batch_t batch;
  EXPECT(hsa_amd_signal_batch_create(COUNT(signals), initial, 0, NULL,
                                     HSA_AMD_SIGNAL_IPC, host.pool, &batch,
                                     signals),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_signal_batch_create(COUNT(signals), initial, 0, NULL, 0,
                                     device.pool, &batch, signals),
         HSA_STATUS_ERROR_INVALID_MEMORY_POOL);
  CHECK(hsa_amd_signal_batch_create(COUNT(signals), initial, 1, &host.agent, 0,
                                    host.pool, &batch, signals));
  CHECK(hsa_amd_signal_batch_destroy(batch));
  for (size_t i = 0; i < COUNT(signals); ++i)
    REQUIRE(hsa_signal_load_relaxed(signals[i]) == initial[i]);
  hsa_amd_ipc_signal_t invalid;
  EXPECT(hsa_amd_ipc_signal_create(signals[0], &invalid),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  uint32_t event;
  CHECK(hsa_amd_signal_get_event_id(signals[0], &event));
  REQUIRE(event != 0);
  volatile hsa_signal_value_t *p = NULL;
  EXPECT(hsa_amd_signal_value_pointer(signals[0], &p),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(!p);
  struct notification n = {.trigger = signals[0], .calls = 0};
  CHECK(hsa_amd_signal_async_handler(n.trigger, HSA_SIGNAL_CONDITION_EQ, 1,
                                     twice, &n));
  for (unsigned i = 1; i <= 2; ++i) {
    hsa_signal_store_screlease(n.trigger, 1);
    while (atomic_load_explicit(&n.calls, memory_order_acquire) < i)
      sched_yield();
    REQUIRE(hsa_signal_load_scacquire(n.trigger) == 0);
  }
  for (size_t i = 0; i < COUNT(signals); ++i)
    CHECK(hsa_signal_destroy(signals[i]));
}

static void reject_memory_token(void) {
  /* Memory and signal IPC tokens have the same C type. An ordinary shared
     page has no signal identity and must not publish a signal handle. */
  void *data;
  CHECK(hsa_amd_memory_pool_allocate(device.pool, device.granule, 0, &data));
  CHECK(hsa_amd_memory_fill(data, 0, device.granule / sizeof(uint32_t)));
  hsa_amd_ipc_memory_t handle;
  CHECK(hsa_amd_ipc_memory_create(data, device.granule, &handle));
  hsa_signal_t output = {.handle = 23};
  EXPECT(hsa_amd_ipc_signal_attach(&handle, &output),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  REQUIRE(output.handle == 23);
  CHECK(hsa_amd_memory_pool_free(data));
}

static void polling(void) {
  hsa_signal_t signal;
  CHECK(hsa_amd_signal_create(-7, 1, &device.agent, HSA_AMD_SIGNAL_AMD_GPU_ONLY,
                              &signal));
  uint32_t event = UINT32_MAX;
  CHECK(hsa_amd_signal_get_event_id(signal, &event));
  REQUIRE(event == 0);
  EXPECT(hsa_amd_signal_get_event_id(signal, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_signal_value_pointer(signal, NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_signal_async_handler(signal, HSA_SIGNAL_CONDITION_EQ, 0, NULL,
                                      NULL),
         HSA_STATUS_ERROR_INVALID_ARGUMENT);
  EXPECT(hsa_amd_signal_async_handler(signal, HSA_SIGNAL_CONDITION_EQ, 0, hold,
                                      NULL),
         HSA_STATUS_ERROR_INVALID_SIGNAL);
  EXPECT(hsa_amd_async_function(NULL, NULL), HSA_STATUS_ERROR_INVALID_ARGUMENT);
  volatile hsa_signal_value_t *value = pointer(signal);
  __atomic_store_n(value, 31, __ATOMIC_RELEASE);
  REQUIRE(hsa_signal_load_scacquire(signal) == 31);
  hsa_signal_store_screlease(signal, 17);
  REQUIRE(__atomic_load_n(value, __ATOMIC_ACQUIRE) == 17);
  CHECK(hsa_signal_destroy(signal));
}

int main(int argc, char **argv) {
  start();
  if (argc == 3 && !strcmp(argv[1], "--import"))
    importer(atoi(argv[2]));
  else {
    REQUIRE(argc == 1);
    polling();
    batch();
    reject_memory_token();
    ipc();
  }
  CHECK(hsa_shut_down());
  return 0;
}
