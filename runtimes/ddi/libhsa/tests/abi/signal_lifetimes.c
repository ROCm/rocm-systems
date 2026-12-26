// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Exercise all permutations of six release actions through the CPU HSA ABI.
 * The actions are synchronized with a running callback. This checks public
 * behavior under these orderings. It cannot observe physical reclamation,
 * arbitrary thread schedules, or GPU access. Run with an external timeout.
 */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      fprintf(stderr, "Signal lifetime check failed at line %d (%s)\n",        \
              __LINE__, #expr);                                                \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

struct host {
  hsa_agent_t cpu;
  hsa_amd_memory_pool_t pool;
};

static hsa_status_t find_pool(hsa_amd_memory_pool_t pool, void *arg) {
  struct host *host = arg;
  bool capable = false;
  hsa_status_t status = hsa_amd_memory_pool_get_info(
      pool, HSA_AMD_MEMORY_POOL_INFO_SIGNAL_CAPABLE, &capable);
  if (status == HSA_STATUS_SUCCESS && capable)
    host->pool = pool;
  return status;
}

static hsa_status_t find_cpu(hsa_agent_t agent, void *arg) {
  struct host *host = arg;
  hsa_device_type_t type;
  hsa_status_t status = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
  if (status == HSA_STATUS_SUCCESS && type == HSA_DEVICE_TYPE_CPU &&
      !host->pool.handle) {
    host->cpu = agent;
    return hsa_amd_agent_iterate_memory_pools(agent, find_pool, host);
  }
  return status;
}

enum phase { PENDING, RUNNING, RELEASED, RETURNING, FINISHED };

/* The callback never uses a member handle. The observed value is passed by
 * value and the phase object stays live until the dispatcher acknowledges it.
 */
static bool on_ready(hsa_signal_value_t value, void *arg) {
  atomic_int *phase = arg;
  CHECK(value == 7);
  CHECK(atomic_exchange(phase, RUNNING) == PENDING);
  while (atomic_load(phase) == RUNNING)
    sched_yield();
  CHECK(atomic_exchange(phase, RETURNING) == RELEASED);
  return false;
}

/* One-shot functions run on the same serialized dispatcher. Receiving this
 * acknowledgment confirms the preceding handler has returned.
 */
static void acknowledge(void *arg) {
  atomic_int *phase = arg;
  CHECK(atomic_exchange(phase, FINISHED) == RETURNING);
}

enum action {
  MEMBER_0,
  MEMBER_1,
  BATCH,
  GROUP,
  EXTRA_INIT,
  CALLBACK,
  ACTION_COUNT
};

static void run(const struct host *host, const enum action *order) {
  hsa_signal_t signals[2];
  hsa_amd_signal_batch_t batch;
  hsa_signal_group_t group;
  const hsa_signal_value_t initial[] = {7, -5};
  atomic_int phase = PENDING;
  bool released[ACTION_COUNT] = {false};

  CHECK(hsa_init() == HSA_STATUS_SUCCESS);
  CHECK(hsa_amd_signal_batch_create(2, initial, 0, NULL, 0, host->pool, &batch,
                                    signals) == HSA_STATUS_SUCCESS);
  CHECK(hsa_signal_group_create(2, signals, 1, &host->cpu, &group) ==
        HSA_STATUS_SUCCESS);
  CHECK(hsa_amd_signal_async_handler(signals[0], HSA_SIGNAL_CONDITION_EQ, 7,
                                     on_ready, &phase) == HSA_STATUS_SUCCESS);
  while (atomic_load(&phase) == PENDING)
    sched_yield();

  for (unsigned i = 0; i < ACTION_COUNT; ++i) {
    const enum action action = order[i];
    CHECK(action < ACTION_COUNT && !released[action]);
    switch (action) {
    case MEMBER_0:
    case MEMBER_1:
      CHECK(hsa_signal_destroy(signals[action]) == HSA_STATUS_SUCCESS);
      break;
    case BATCH:
      CHECK(hsa_amd_signal_batch_destroy(batch) == HSA_STATUS_SUCCESS);
      break;
    case GROUP:
      CHECK(hsa_signal_group_destroy(group) == HSA_STATUS_SUCCESS);
      break;
    case EXTRA_INIT:
      /* The outer initialization keeps the generation live. */
      CHECK(hsa_shut_down() == HSA_STATUS_SUCCESS);
      break;
    case CALLBACK:
      CHECK(atomic_exchange(&phase, RELEASED) == RUNNING);
      CHECK(hsa_amd_async_function(acknowledge, &phase) == HSA_STATUS_SUCCESS);
      while (atomic_load(&phase) != FINISHED)
        sched_yield();
      break;
    case ACTION_COUNT:
      abort();
    }
    released[action] = true;

    /* The batch handle and each member have independent public lifetimes.
     * A group can be destroyed after a member. Only wait while both are live.
     */
    for (unsigned j = 0; j < 2; ++j)
      if (!released[j])
        CHECK(hsa_signal_load_scacquire(signals[j]) == initial[j]);
    if (!released[GROUP] && !released[MEMBER_0] && !released[MEMBER_1]) {
      const hsa_signal_condition_t conditions[] = {HSA_SIGNAL_CONDITION_NE,
                                                   HSA_SIGNAL_CONDITION_EQ};
      hsa_signal_t seen;
      hsa_signal_value_t value;
      CHECK(hsa_signal_group_wait_any_scacquire(group, conditions, initial,
                                                HSA_WAIT_STATE_ACTIVE, &seen,
                                                &value) == HSA_STATUS_SUCCESS);
      CHECK(seen.handle == signals[1].handle && value == initial[1]);
    }
  }
  CHECK(atomic_load(&phase) == FINISHED);
}

static unsigned permute(const struct host *host, enum action *order,
                        unsigned depth, unsigned used) {
  if (depth == ACTION_COUNT) {
    run(host, order);
    return 1;
  }
  unsigned count = 0;
  for (unsigned i = 0; i < ACTION_COUNT; ++i) {
    if (used & (1u << i))
      continue;
    order[depth] = (enum action)i;
    count += permute(host, order, depth + 1, used | (1u << i));
  }
  return count;
}

int main(void) {
  for (unsigned generation = 1; generation <= 2; ++generation) {
    struct host host = {0};
    enum action order[ACTION_COUNT];
    CHECK(hsa_init() == HSA_STATUS_SUCCESS);
    CHECK(hsa_iterate_agents(find_cpu, &host) == HSA_STATUS_SUCCESS);
    CHECK(host.pool.handle != 0);
    unsigned count = permute(&host, order, 0, 0);
    CHECK(count == 720);
    CHECK(hsa_shut_down() == HSA_STATUS_SUCCESS);
    printf("HSA generation %u passed %u signal release orders\n", generation,
           count);
  }
  return EXIT_SUCCESS;
}
