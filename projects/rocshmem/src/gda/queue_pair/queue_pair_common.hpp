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

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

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

enum class APIScope {
  Thread,    /* Individual communications for all active threads in the wavefront. */
  Wavefront, /* Single collaborative communication for entire wavefront. */
  Workgroup, /* Single collaborative communication for entire workgroup. */
};

template <APIScope Scope>
__device__ __forceinline__ bool is_scope_leader() {
  if constexpr (Scope == APIScope::Thread) {
    return true;
  } else if constexpr (Scope == APIScope::Wavefront) {
    return is_thread_zero_in_wave();
  } else if constexpr (Scope == APIScope::Workgroup) {
    return is_thread_zero_in_block();
  }
}

enum class WFCollectivity {
  Thread,  /* All N active threads individually post WQEs to M different QPs, M <= N */
  Fanout,  /* All N active threads individually post WQEs to N different QPs */
  Uniform, /* All N active threads individually post WQEs to 1 QP */
};

/*
 * @struct PostGroup<WFCollectivity>
 * @brief Lightweight, reusable container to help calculate information
 * about the threads that passed the same 32-bit identifier (typically a QP number or PE rank).
 */
template <WFCollectivity>
class PostGroup;

namespace gda {
template <typename F, typename... Args>
__device__ __forceinline__ std::invoke_result_t<F, Args...> invoke_from_lane(bool is_lane, F&& f,
                                                                             Args&&... args) {
  static_assert(!std::is_reference_v<std::invoke_result_t<F, Args...>>,
                "returning a reference from invoke_from_lane is most likely a mistake");
  if (is_lane) {
    /* constexpr functions are implicitly __host__ __device__, but std::invoke isn't constexpr
     * until C++20: just invoke the Callable object f directly, member pointers are awful anyway */
    return std::forward<F>(f)(std::forward<Args>(args)...);
  }
  if constexpr (!std::is_void_v<std::invoke_result_t<F, Args...>>) {
    static_assert(std::is_trivially_default_constructible_v<std::invoke_result_t<F, Args...>>);
    return std::invoke_result_t<F, Args...>{};
  }
}

// disambiguation tag type for PostGroup<C> constructors
struct from_mask_t {};
constexpr inline from_mask_t from_mask{};
}  // namespace gda

// General case: active threads each post WQEs to any arbitrary combination of QPs
template <>
class PostGroup<WFCollectivity::Thread> {
 private:
  uint64_t group_mask;
  __device__ __forceinline__ explicit PostGroup(gda::from_mask_t, uint64_t group_mask)
      : group_mask{group_mask} {}

 public:
  template <typename K = uint32_t>
  __device__ __forceinline__ explicit PostGroup(K key)
      : PostGroup{gda::from_mask, __match_any(key)} {}

  __device__ __forceinline__ PostGroup reconverge() const {
    return PostGroup{gda::from_mask, mask() & __ballot(1)};
  }
  __device__ __forceinline__ uint64_t mask() const { return group_mask; }
  __device__ __forceinline__ int size() const { return get_active_lane_count(mask()); }
  __device__ __forceinline__ int thread_id() const { return get_active_lane_num(mask()); }
  __device__ __forceinline__ int first_lane_id() const { return get_first_active_lane_id(mask()); }
  __device__ __forceinline__ int last_lane_id() const { return get_last_active_lane_id(mask()); }
  __device__ __forceinline__ bool is_first() const { return thread_id() == 0; }
  __device__ __forceinline__ bool is_last() const { return thread_id() == size() - 1; }

  template <typename F, typename... Args>
  __device__ __forceinline__ decltype(auto) invoke_from_first(F&& f, Args&&... args) const {
    return gda::invoke_from_lane(is_first(), std::forward<F>(f), std::forward<Args>(args)...);
  }
  template <typename F, typename... Args>
  __device__ __forceinline__ decltype(auto) invoke_from_last(F&& f, Args&&... args) const {
    return gda::invoke_from_lane(is_last(), std::forward<F>(f), std::forward<Args>(args)...);
  }
  template <typename T>
  __device__ __forceinline__ T broadcast_first(T val) const {
    return __shfl(val, first_lane_id());
  }
  template <typename T>
  __device__ __forceinline__ T broadcast_last(T val) const {
    return __shfl(val, last_lane_id());
  }
};

// Active threads each post WQEs to different QPs
template <>
class PostGroup<WFCollectivity::Fanout> {
 public:
  __device__ __forceinline__ constexpr explicit PostGroup() = default;
  template <typename K = uint32_t>
  __device__ __forceinline__ constexpr explicit PostGroup([[maybe_unused]] K key) : PostGroup{} {
    assert(__match_any(key) == mask());
  }

  __device__ __forceinline__ constexpr PostGroup reconverge() const { return PostGroup{}; }
  __device__ __forceinline__ uint64_t mask() const { return __lanemask_eq(); }
  __device__ __forceinline__ constexpr int size() const { return 1; }
  __device__ __forceinline__ constexpr int thread_id() const { return 0; }
  __device__ __forceinline__ int first_lane_id() const { return __lane_id(); }
  __device__ __forceinline__ int last_lane_id() const { return __lane_id(); }
  __device__ __forceinline__ constexpr bool is_first() const { return true; }
  __device__ __forceinline__ constexpr bool is_last() const { return true; }

  template <typename F, typename... Args>
  __device__ __forceinline__ decltype(auto) invoke_from_first(F&& f, Args&&... args) const {
    return std::forward<F>(f)(std::forward<Args>(args)...);
  }
  template <typename F, typename... Args>
  __device__ __forceinline__ decltype(auto) invoke_from_last(F&& f, Args&&... args) const {
    return std::forward<F>(f)(std::forward<Args>(args)...);
  }
  template <typename T>
  __device__ __forceinline__ T broadcast_first(T val) const {
    return val;
  }
  template <typename T>
  __device__ __forceinline__ T broadcast_last(T val) const {
    return val;
  }
};

// Active threads each post WQEs to the same QP
template <>
class PostGroup<WFCollectivity::Uniform> {
 private:
  uint64_t group_mask;
  __device__ __forceinline__ explicit PostGroup(gda::from_mask_t, uint64_t group_mask)
      : group_mask{group_mask} {}

 public:
  __device__ __forceinline__ explicit PostGroup() : PostGroup{gda::from_mask, __ballot(1)} {}
  template <typename K = uint32_t>
  __device__ __forceinline__ explicit PostGroup([[maybe_unused]] K key) : PostGroup{} {
    assert(__match_any(key) == mask());
  }

  __device__ __forceinline__ PostGroup reconverge() const {
    return PostGroup{gda::from_mask, __ballot(1)};
  }
  // group_mask is wave-uniform, by construction; but the compiler has difficulty inferring that
  __device__ __forceinline__ uint64_t mask() const { return __hip_readfirstlane(group_mask); }
  __device__ __forceinline__ int size() const { return get_active_lane_count(mask()); }
  __device__ __forceinline__ int thread_id() const { return get_active_lane_num(mask()); }
  __device__ __forceinline__ int first_lane_id() const { return get_first_active_lane_id(mask()); }
  __device__ __forceinline__ int last_lane_id() const { return get_last_active_lane_id(mask()); }
  __device__ __forceinline__ bool is_first() const { return thread_id() == 0; }
  __device__ __forceinline__ bool is_last() const { return thread_id() == size() - 1; }

  template <typename F, typename... Args>
  __device__ __forceinline__ decltype(auto) invoke_from_first(F&& f, Args&&... args) const {
    return gda::invoke_from_lane(is_first(), std::forward<F>(f), std::forward<Args>(args)...);
  }
  template <typename F, typename... Args>
  __device__ __forceinline__ decltype(auto) invoke_from_last(F&& f, Args&&... args) const {
    return gda::invoke_from_lane(is_last(), std::forward<F>(f), std::forward<Args>(args)...);
  }
  template <typename T>
  __device__ __forceinline__ T broadcast_first(T val) const {
    return __hip_readfirstlane(val);
  }
  template <typename T>
  __device__ __forceinline__ T broadcast_last(T val) const {
    return __shfl(val, last_lane_id());
  }
};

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
