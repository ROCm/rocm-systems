// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/* Compare each public signal operation and its legacy spellings with the
   same sequential value model. This does not prove inter-thread ordering. */
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(test)                                                          \
  do {                                                                         \
    if (!(test)) {                                                             \
      fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #test);               \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define CHECK(call) REQUIRE((call) == HSA_STATUS_SUCCESS)

typedef hsa_signal_value_t value_t;
typedef void (*update_t)(hsa_signal_t, value_t);

struct operations {
  value_t (*exchange)(hsa_signal_t, value_t);
  value_t (*cas)(hsa_signal_t, value_t, value_t);
  update_t add, subtract, bit_and, bit_or, bit_xor;
};

#define ORDER(suffix)                                                          \
  {                                                                            \
    hsa_signal_exchange_##suffix, hsa_signal_cas_##suffix,                     \
        hsa_signal_add_##suffix, hsa_signal_subtract_##suffix,                 \
        hsa_signal_and_##suffix, hsa_signal_or_##suffix,                       \
        hsa_signal_xor_##suffix                                                \
  }

static void atomics(hsa_signal_t signal) {
  const struct operations orders[] = {
      ORDER(relaxed), ORDER(scacquire), ORDER(screlease), ORDER(scacq_screl),
      ORDER(acquire), ORDER(release),   ORDER(acq_rel)};
  /* Include both signs and bits beyond the low word without depending on
     signed C overflow in the reference calculations. */
  const value_t values[] = {-INT64_C(0x123456789), -1, 0, 1,
                            INT64_C(0xabcdef0123)};
  for (size_t i = 0; i < sizeof(orders) / sizeof(orders[0]); ++i) {
    const struct operations op = orders[i];
    for (size_t j = 0; j < sizeof(values) / sizeof(values[0]); ++j) {
      value_t x = values[j];
      hsa_signal_silent_store_relaxed(signal, x);
      REQUIRE(hsa_signal_load_relaxed(signal) == x);
      hsa_signal_silent_store_screlease(signal, ~x);
      REQUIRE(hsa_signal_load_scacquire(signal) == ~x);
      REQUIRE(op.exchange(signal, x) == ~x);
      REQUIRE(op.cas(signal, ~x, 41) == x);
      REQUIRE(hsa_signal_load_acquire(signal) == x);
      REQUIRE(op.cas(signal, x, -x) == x);
      REQUIRE(hsa_signal_load_relaxed(signal) == -x);
      hsa_signal_store_release(signal, x);
      op.add(signal, 17);
      REQUIRE(hsa_signal_load_relaxed(signal) == x + 17);
      op.subtract(signal, 29);
      REQUIRE(hsa_signal_load_relaxed(signal) == x - 12);
      hsa_signal_store_relaxed(signal, x);
      op.bit_and(signal, 0x55);
      REQUIRE(hsa_signal_load_relaxed(signal) == (x & 0x55));
      op.bit_or(signal, 0x80);
      REQUIRE(hsa_signal_load_relaxed(signal) == ((x & 0x55) | 0x80));
      op.bit_xor(signal, -1);
      REQUIRE(hsa_signal_load_relaxed(signal) == ~((x & 0x55) | 0x80));
    }
  }
}

static bool matches(hsa_signal_condition_t condition, value_t value,
                    value_t target) {
  switch (condition) {
  case HSA_SIGNAL_CONDITION_EQ:
    return value == target;
  case HSA_SIGNAL_CONDITION_NE:
    return value != target;
  case HSA_SIGNAL_CONDITION_LT:
    return value < target;
  case HSA_SIGNAL_CONDITION_GTE:
    return value >= target;
  default:
    abort();
  }
}

static void multi_wait(hsa_signal_t a, hsa_signal_t b, hsa_wait_state_t hint) {
  /* Invalid entries are ignored by wait-any. Wait-all treats them as
     satisfied and writes zero. A duplicate valid entry keeps its own
     condition and its original position. */
  hsa_signal_t signals[] = {{0}, a, b, a};
  hsa_signal_condition_t cond[] = {
      HSA_SIGNAL_CONDITION_EQ, HSA_SIGNAL_CONDITION_EQ, HSA_SIGNAL_CONDITION_LT,
      HSA_SIGNAL_CONDITION_GTE};
  for (value_t x = -2; x <= 2; ++x) {
    hsa_signal_store_screlease(a, x);
    REQUIRE(hsa_signal_wait_acquire(a, HSA_SIGNAL_CONDITION_EQ, x, 0, hint) ==
            x);
    REQUIRE(hsa_signal_wait_relaxed(a, HSA_SIGNAL_CONDITION_EQ, x, 0, hint) ==
            x);
    for (value_t y = -2; y <= 2; ++y) {
      hsa_signal_store_screlease(b, y);
      const value_t actual[] = {0, x, y, x};
      for (unsigned test = 0; test < 4; ++test) {
        cond[1] = (hsa_signal_condition_t)test;
        value_t target[] = {0, 1, -1, 1};
        unsigned first = UINT32_MAX;
        bool all = true;
        for (unsigned i = 1; i < 4; ++i) {
          if (!matches(cond[i], actual[i], target[i]))
            all = false;
          else if (first == UINT32_MAX)
            first = i;
        }
        value_t compare[4], found = 17;
        memcpy(compare, target, sizeof(compare));
        REQUIRE(hsa_amd_signal_wait_any(4, signals, cond, compare, 0, hint,
                                        &found) == first);
        REQUIRE(found == (first == UINT32_MAX ? 17 : actual[first]));
        REQUIRE(hsa_amd_signal_wait_any(4, signals, cond, compare, 0, hint,
                                        NULL) == first);
        REQUIRE(hsa_amd_signal_wait_all(4, signals, cond, compare, 0, hint,
                                        NULL) == (all ? 0u : UINT32_MAX));
        /* Aliasing output must preserve the original comparison values. */
        REQUIRE(hsa_amd_signal_wait_all(4, signals, cond, compare, 0, hint,
                                        compare) == (all ? 0u : UINT32_MAX));
        REQUIRE(compare[0] == 0);
        for (unsigned i = 1; i < 4; ++i)
          REQUIRE(compare[i] ==
                  (matches(cond[i], actual[i], target[i]) ? actual[i] : 0));
      }
    }
  }
}

int main(void) {
  CHECK(hsa_init());
  hsa_signal_t a, b;
  CHECK(hsa_signal_create(0, 0, NULL, &a));
  CHECK(hsa_signal_create(0, 0, NULL, &b));
  atomics(a);
  multi_wait(a, b, HSA_WAIT_STATE_ACTIVE);
  multi_wait(a, b, HSA_WAIT_STATE_BLOCKED);
  CHECK(hsa_signal_destroy(b));
  CHECK(hsa_signal_destroy(a));
  CHECK(hsa_shut_down());
  return 0;
}
