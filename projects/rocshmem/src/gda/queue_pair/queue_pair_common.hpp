// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef LIBRARY_SRC_GDA_QUEUE_PAIR_COMMON_HPP_
#define LIBRARY_SRC_GDA_QUEUE_PAIR_COMMON_HPP_

/**
 * @file queue_pair_common.hpp
 *
 * @section DESCRIPTION
 * An IB QueuePair (SQ and CQ) that the device can use to perform network
 * operations. Most important rocSHMEM operations are performed by this
 * class.
 */

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

#include "util.hpp"

namespace rocshmem {

struct BufferInfo {
  uintptr_t addr;
  size_t length;
  uint32_t lkey;
};

/**
 * @brief One symmetric user-buffer registration, pre-specialized to a single
 * QueuePair's fixed (dest_pe, nic_idx).
 *
 * Because every QP talks to exactly one peer over exactly one NIC, all the
 * per-PE / per-NIC indexing can be resolved on the host at registration time,
 * leaving the device with a self-contained 32-byte record: matching an address
 * and producing the remote address + keys needs no pointer chasing. The host
 * fills one entry per (pe, nic) per registration (see GDABackend's flat entry
 * table), and each QP is handed the contiguous slice for its own (dest_pe,
 * nic_idx), scanned by registration slot.
 */
struct SymmBufferInfo {
  /**
   * @brief This PE's registered alias base (identical across all slices).
   *
   * Used to recognize whether a symmetric address falls in this registration
   * and to compute the intra-registration offset.
   */
  uintptr_t local_base;

  /**
   * @brief The peer's alias base for this slice's dest_pe.
   *
   * Remote address for a transfer is remote_base + (sym_addr - local_base).
   */
  uintptr_t remote_base;

  /**
   * @brief Registered length in bytes.
   */
  size_t length;

  /**
   * @brief Local key for this slice's nic_idx (locally-sourced buffers).
   */
  uint32_t lkey;

  /**
   * @brief Remote key for this slice's (dest_pe, nic_idx).
   */
  uint32_t rkey;
};

/**
 * @brief Scope at which WQEs are issued and completed. This is used to
 * determine how to synchronize threads and when to poll the CQ for
 * completions.
 * thread: Each thread issues WQEs independently
 * wave: Thread 0 in each wave issues WQE
 * wg: Thread 0 of WAVE 0 issues WQE
 */

enum class ThreadScope : int { thread, wave, wg };

class ActiveWFInfo {
 public:
  uint64_t activemask{0};                  // Mask of active threads in the wavefront
  uint64_t pe_group_mask{0};               // Mask of active threads with the same PE
  int pe{-1};                              // PE for the threads in pe_group_mask
  int num_pe_group_lanes{0};               // Number of active lanes in pe_group_mask
  int pe_group_logical_lane_id{0};         // Logical lane id of this thread in pe_group_mask
  int pe_group_first_phys_lane_id{0};      // Physical lane id of first thread in pe_group_mask
  int pe_group_last_phys_lane_id{0};       // Physical lane id of last thread in pe_group_mask
  ThreadScope scope{ThreadScope::thread};  // Threading scope
  bool is_pe_group_first{false};           // True if this is the first thread in pe_group_mask
  bool is_pe_group_last{false};            // True if this is the last thread in pe_group_mask

  __device__ explicit ActiveWFInfo(int pe, ThreadScope scope = ThreadScope::thread)
      : pe(pe), scope(scope) {
    // Get active lane mask
    activemask = get_active_lane_mask();

    // Get mask of active lanes with the same PE
    switch (scope) {
    case ThreadScope::thread:
      {
        pe_group_mask               = __match_any_sync(activemask, pe);
        num_pe_group_lanes          = get_active_lane_count(pe_group_mask);
        pe_group_logical_lane_id    = get_active_lane_num(pe_group_mask);
        pe_group_first_phys_lane_id = get_first_active_lane_id(pe_group_mask);
        pe_group_last_phys_lane_id  = get_last_active_lane_id(pe_group_mask);
        break;
      }
    // Only thread 0 issues the WQE, so the group is just that thread
    case ThreadScope::wave:
    case ThreadScope::wg:
      {
        pe_group_mask               = 1;
        num_pe_group_lanes          = 1;
        pe_group_logical_lane_id    = get_active_lane_num(activemask);
        pe_group_first_phys_lane_id = 0;
        pe_group_last_phys_lane_id  = 0;
      }
    }
    is_pe_group_first = (pe_group_logical_lane_id == 0);
    is_pe_group_last  = (pe_group_logical_lane_id == num_pe_group_lanes - 1);
  }

  // used in CAS based atomic operations at thread scope
  __device__ void update(int _pe, ThreadScope _scope = ThreadScope::thread) {
    // Get active lane mask
    activemask                  = get_active_lane_mask();
    pe_group_mask               = __match_any_sync(activemask, pe);
    num_pe_group_lanes          = get_active_lane_count(pe_group_mask);
    pe_group_logical_lane_id    = get_active_lane_num(pe_group_mask);
    pe_group_first_phys_lane_id = get_first_active_lane_id(pe_group_mask);
    pe_group_last_phys_lane_id  = get_last_active_lane_id(pe_group_mask);
    is_pe_group_first           = (pe_group_logical_lane_id == 0);
    is_pe_group_last            = (pe_group_logical_lane_id == num_pe_group_lanes - 1);
    scope                       = _scope;
    pe                          = _pe;
  }

  __device__ void printInfo() {
    printf(
        "PE: %d, Scope: %d, activemask: %llx, "
        "pe_group_mask: %llx, num_pe_group_lanes: %d, "
        "thread_id: %u, pe_group_logical_lane_id: %d, "
        "is_pe_group_first: %d, pe_group_first_phys_lane_id: %d, "
        "is_pe_group_last: %d, pe_group_last_phys_lane_id: %d\n",
        pe, static_cast<int>(scope), static_cast<unsigned long long>(activemask),
        static_cast<unsigned long long>(pe_group_mask), num_pe_group_lanes, threadIdx.x,
        pe_group_logical_lane_id, static_cast<int>(is_pe_group_first), pe_group_first_phys_lane_id,
        static_cast<int>(is_pe_group_last), pe_group_last_phys_lane_id);
  }

  // Lanes sharing this lane's QP. A single-lane group is this lane, whatever the scope.
  __device__ uint64_t qp_group_mask() const {
    return num_pe_group_lanes == 1 ? 1ull << __lane_id() : pe_group_mask;
  }
};

/**
 * @brief Runs body once per QP group of the wave, with that group's SQ lock held.
 *
 * The groups of one wave may post to different QPs. Spinning on one lock while the wave holds
 * another deadlocks against a wave that holds them in the opposite order: a SIMT spin loop keeps
 * the lanes that already won inside it. So leaders only try their lock; the groups that got it
 * run body, which must release it, and the others retry while holding nothing.
 *
 * Every active lane must call this. Cross-lane operations in body only see the lanes of the
 * groups that won in that round.
 *
 * @tparam SleepDelay s_sleep argument between rounds that leave lanes waiting; 0 spins.
 * @param group    Lanes that share this lane's QP, including this lane.
 * @param leader   True on the single lane of the group that takes and releases the lock.
 * @param try_lock Called on leaders; returns true if it acquired the lock.
 * @param body     Called on every lane of a group whose leader holds the lock.
 */
template <int SleepDelay, typename TryLock, typename Body>
__device__ __forceinline__ void for_each_locked_group(uint64_t group, bool leader,
                                                      TryLock&& try_lock, Body&& body) {
  bool pending = true;
  while (true) {
    bool won = pending && leader && try_lock();
    if (pending && (__ballot(won) & group)) {
      body();
      pending = false;
    }
    if (!__ballot(pending))
      break;
    if constexpr (SleepDelay > 0) {
      // sleep so we don't hammer the memory
      __builtin_amdgcn_s_sleep(SleepDelay);
    }
  }
}

/*
 * @struct QueuePairTraits<Provider>
 * @brief Defines Provider-specific types and constants.
 *
 * Each Provider subclass of QueuePairInterface<Provider> should also define a specialization
 * for QueuePairTraits<Provider> that defines the documented members:
 *   - QueuePairTraits<Provider>::OpCode
 *   - QueuePairTraits<Provider>::InlineMax
 *   - QueuePairTraits<Provider>::InlineThreshold
 *
 * Additionally, Provider subclasses of QueuePairDevice<Provider> should also provide the member:
 *   - QueuePairTraits<Provider>::Endianness
 *
 * Sample specialization code for a QueuePairProvider subclass
 * of QueuePairDevice<QueuePairProvider>:
 * @code
 * class QueuePairProvider;
 * template <> struct QueuePairTraits<QueuePairProvider> {
 *   enum class OpCode : uint8_t {
 *     RDMA_WRITE = ...,
 *     RDMA_READ  = ...,
 *     ATOMIC_CS  = ...,
 *     ATOMIC_FA  = ...,
 *   };
 *
 *   static constexpr endian::Order Endianness = endian::Order::...;
 *
 *   static constexpr size_t InlineMax       = ...;
 *   static constexpr size_t InlineThreshold = ...;
 * };
 * @endcode
 *
 * @tparam Provider Name of Provider class.
 */

/*
 * @enum QueuePairTraits<Provider>::OpCode
 * @brief Enumeration of the Provider-specific opcodes.
 *
 * @var QueuePairTraits<Provider>::OpCode::RDMA_WRITE
 * Provider-specific RDMA Write opcode.
 *
 * @var QueuePairTraits<Provider>::OpCode::RDMA_READ
 * Provider-specific RDMA Read opcode.
 *
 * @var QueuePairTraits<Provider>::OpCode::ATOMIC_CS
 * Provider-specific Compare-and-Swap opcode.
 *
 * @var QueuePairTraits<Provider>::OpCode::ATOMIC_FA
 * Provider-specific Fetch-Add opcode.
 */

/*
 * @var endian::Order QueuePairTraits<Provider>::Endianness
 * @brief Endianness order of data stored by the hardware for Provider.
 *
 * @qualifier static
 * @qualifier constexpr
 */

/*
 * @var size_t QueuePairTraits<Provider>::InlineMax
 * @brief Maximum number of bytes that can be sent inline in a WQE.
 *
 * @qualifer static
 * @qualifier constexpr
 */

/*
 * @var size_t QueuePairTraits<Provider>::InlineThreshold
 * @brief Preferred maximum number of bytes that should be sent inline in a WQE.
 *
 * @qualifer static
 * @qualifier constexpr
 */

template <typename Provider>
struct QueuePairTraits;

/*
 * @brief Atomic Memory Operation fetching behavior.
 */
enum class AMOFetchType {
  Blocking,
  NonBlocking,
  NonFetching,
};

}  // namespace rocshmem

#endif  // LIBRARY_SRC_GDA_QUEUE_PAIR_COMMON_HPP_
