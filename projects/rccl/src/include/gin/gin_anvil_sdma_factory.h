/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#ifndef GIN_ANVIL_SDMA_FACTORY_H_
#define GIN_ANVIL_SDMA_FACTORY_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Opaque handle: standalone SDMA queue table (per local peer x channels) +
 * sdmaDirty bitmask. Independent of PGAS runtime init; uses AnvilLib device paths.
 */
typedef struct gin_anvil_sdma_opaque* gin_anvil_sdma_handle_t;

/** @return 1 if SDMA Anvil path is compiled in and HIP reports at least one device, else 0 */
int gin_anvil_sdma_probe(void);

/** Per-rank record exchanged by gin_anvil_sdma_create's allgather. */
typedef struct {
  int32_t device_id;  /**< HIP ordinal on the rank's own host */
  int32_t reserved;
  uint64_t host_id;   /**< Host identity (RCCL hostHash); equal ids share a host */
} gin_anvil_sdma_peer_t;

/**
 * Create SDMA queues for every peer.
 *
 * The caller supplies a bootstrap allgather callback:
 *   int allgather(void* ctx, void* buf, size_t bytes_per_rank)
 * On entry, buf points to nRanks gin_anvil_sdma_peer_t records and
 * bytes_per_rank is sizeof(gin_anvil_sdma_peer_t). The factory fills
 * buf[myRank] before invoking allgather; after the collective, buf[r] holds
 * rank r's device ordinal and host id.
 *
 * With remote_hosts_ok set, each peer on another host (a different host_id)
 * gets SDMA queues on this GPU, keyed by its host and ordinal, and no peer
 * access; without it, such a peer fails creation.
 *
 * Each local GPU, this one included, gets a queue set of its own. Remote GPUs
 * get one set each while every queue still has an SDMA engine to itself.
 * Queues this GPU still holds from earlier creates, local or remote, count
 * against the engines too. Past that, each further remote GPU shares the set
 * carrying the fewest GPUs, and at least one remote set is always made.
 *
 * Placements persist: a remote GPU uses the same queues in every later create
 * while they are held, even if that create on its own would have made fewer
 * sets.
 *
 * @param my_device_id  HIP ordinal for this rank (typically hipGetDevice).
 * @param my_host_id    Host identity for this rank; 0 makes every peer local.
 * @param remote_hosts_ok Nonzero when every peer window is fabric-mapped.
 * @param num_channels  SDMA channels per peer pair (clamped to [1,8]).
 * @param out_gpu_handles Device pointer to array of nRanks*num_channels pointers to
 *                        SdmaQueueDeviceHandle (layout: local_pe * num_channels + ch).
 * @param out_sdma_dirty  Device pointer to a single uint64_t dirty bitmask (device memory).
 * @return 0 on success, -1 on failure.
 */
int gin_anvil_sdma_create(
    int nRanks, int myRank, int my_device_id, uint64_t my_host_id, int remote_hosts_ok,
    int (*allgather)(void* ctx, void* buf, size_t bytes_per_rank), void* allgather_ctx,
    int num_channels, gin_anvil_sdma_handle_t* out_handle, void** out_gpu_handles,
    uint64_t** out_sdma_dirty);

void gin_anvil_sdma_destroy(gin_anvil_sdma_handle_t handle);

/** Fields stored in the opaque handle for RCCL plugin / device code */
int gin_anvil_sdma_get_n_ranks(gin_anvil_sdma_handle_t handle);
int gin_anvil_sdma_get_num_channels(gin_anvil_sdma_handle_t handle);
/** 1 = spread wavefronts across channels (NCCL_GIN_ANVIL_SDMA_SPREAD_CHANNELS, default on) */
int gin_anvil_sdma_get_channel_stride(gin_anvil_sdma_handle_t handle);
/**
 * How large puts are split once ranks share SDMA queues (ginAnvilPlanSplitPut).
 * @param out_slots       Device array of out_queue_count indices into out_gpu_handles,
 *                        one per distinct queue; nullptr when puts are not split.
 * @param out_queue_count Distinct queues in out_slots; 0 when puts are not split.
 * @return Queues one split put spans; 1 when puts are not split.
 */
int gin_anvil_sdma_get_split_plan(gin_anvil_sdma_handle_t handle, const int** out_slots, int* out_queue_count);
/**
 * Device bitmask of the peers a split put has gone to (bit = peer), zeroed at create and never
 * cleared by the host. nullptr when puts are not split.
 */
uint64_t* gin_anvil_sdma_get_split_peers(gin_anvil_sdma_handle_t handle);

#ifdef __cplusplus
}

#include <mutex>

/**
 * Serializes every connect/disconnect of queues on the process-global sdma_anvil::anvil singleton, whose maps
 * and queue budget are not thread-safe. gin_anvil_sdma_create and the host-increment contexts
 * (gin_anvil_sdma_host_inc.h) both take it around their Anvil calls.
 */
std::mutex& gin_anvil_sdma_anvil_mutex();
#endif

#endif  // GIN_ANVIL_SDMA_FACTORY_H_
