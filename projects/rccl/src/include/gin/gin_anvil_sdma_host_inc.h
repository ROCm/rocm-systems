/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef GIN_ANVIL_SDMA_HOST_INC_H_
#define GIN_ANVIL_SDMA_HOST_INC_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Host-driven batched 64-bit atomic increments of GPU memory through an SDMA engine.
 *
 * The calling host thread builds SDMA_OP_ATOMIC / SDMA_ATOMIC_ADD64 packets, writes them into a
 * dedicated SDMA ring, and rings the queue's doorbell itself. No kernel is launched. The engine
 * then performs each add on the GPU memory system, so it is coherent with GPU atomics as far as
 * the memory type allows (use device-uncached or fine-grained memory for counters that kernels
 * also modify).
 *
 * Each context owns one SDMA queue, created through AnvilLib on a private key so it never shares
 * a ring with the device-driven queues of gin_anvil_sdma_factory. One context per device per
 * process. Submit/wait on one context are serialised internally; different contexts are
 * independent.
 */
typedef struct gin_anvil_sdma_host_inc_opaque* gin_anvil_sdma_host_inc_t;

/** One increment: *gpu_addr += value, a 64-bit add. */
typedef struct {
  uint64_t* gpu_addr;  /**< GPU VA the device's SDMA engine can write; must be 8-byte aligned */
  uint64_t value;      /**< addend */
} gin_anvil_sdma_inc_t;

/**
 * Create the context for HIP device device_id: initialise Anvil, create one dedicated SDMA queue
 * on the least-loaded usable engine, and map its ring, write/read pointers and doorbell.
 *
 * @return 0 on success; -1 on failure (SDMA unavailable, queue budget exhausted, a context for
 *         this device already exists, ...).
 */
int gin_anvil_sdma_host_inc_create(int device_id, gin_anvil_sdma_host_inc_t* out_handle);

/**
 * Destroy the context. Drains the queue first (bounded wait), then destroys the SDMA queue and
 * releases its slot in the engine budget. Safe on NULL.
 */
void gin_anvil_sdma_host_inc_destroy(gin_anvil_sdma_host_inc_t handle);

/**
 * Submit n increments as one batch. Returns once the packets are on the ring and the doorbell
 * has been rung; it does not wait for the engine. Blocks (bounded) only if the ring is full.
 * Batches larger than the ring are split transparently.
 *
 * @param out_ticket  Optional. Completion ticket: pass it to gin_anvil_sdma_host_inc_poll / _wait.
 *                    Tickets are monotonic per context, and waiting on one also covers every
 *                    earlier submit.
 * @return 0 on success; -1 on bad arguments (null/misaligned address, null incs with n > 0) or
 *         when the ring did not drain in time. On error nothing past the failing chunk is
 *         submitted; chunks already published still run, and *out_ticket covers them.
 */
int gin_anvil_sdma_host_inc_submit(gin_anvil_sdma_host_inc_t handle, const gin_anvil_sdma_inc_t* incs, size_t n,
                                   uint64_t* out_ticket);

/** @return 1 if the engine has consumed every packet up to ticket, 0 if not yet, -1 on bad handle. */
int gin_anvil_sdma_host_inc_poll(gin_anvil_sdma_host_inc_t handle, uint64_t ticket);

/**
 * Spin until ticket is consumed.
 * @param timeout_us  0 = wait forever.
 * @return 0 when done, -1 on timeout or bad handle.
 */
int gin_anvil_sdma_host_inc_wait(gin_anvil_sdma_host_inc_t handle, uint64_t ticket, uint64_t timeout_us);

#ifdef __cplusplus
}
#endif

#endif  // GIN_ANVIL_SDMA_HOST_INC_H_
