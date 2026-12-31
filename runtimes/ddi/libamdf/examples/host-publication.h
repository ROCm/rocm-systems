// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef AMDF_EXAMPLE_HOST_PUBLICATION_H
#define AMDF_EXAMPLE_HOST_PUBLICATION_H

#include <stdint.h>

// These PM4 and SDMA examples require a SYSTEM ring with executor NONE.
// The release store publishes the packet body. Order that store before
// notifying the device through its separate MMIO doorbell.
static inline void publish_host_index(uint64_t *write_index, uint64_t *doorbell,
                                      uint64_t value) {
  __atomic_store_n(write_index, value, __ATOMIC_RELEASE);
#if defined(__x86_64__)
  __asm__ __volatile__("sfence" ::: "memory");
#elif defined(__aarch64__)
  __asm__ __volatile__("dsb oshst" ::: "memory");
#else
#error "Host queue publication requires a device store fence"
#endif
  __atomic_store_n(doorbell, value, __ATOMIC_RELAXED);
}

#endif
