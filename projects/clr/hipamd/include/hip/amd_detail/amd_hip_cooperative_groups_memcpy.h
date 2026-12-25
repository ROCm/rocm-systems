#pragma once

#include <type_traits>

#include "amd_hip_cooperative_groups.h"

namespace cooperative_groups {
namespace details {
template <typename TyGroup> struct can_group_do_async_copy : public std::false_type {};
template <unsigned int size, typename TyPar>
struct can_group_do_async_copy<cooperative_groups::thread_block_tile<size, TyPar>>
    : public std::true_type {};
template <> struct can_group_do_async_copy<cooperative_groups::coalesced_group>
    : public std::true_type {};
template <> struct can_group_do_async_copy<cooperative_groups::thread_block>
    : public std::true_type {};

#if __has_builtin(__builtin_amdgcn_global_store_async_from_lds_b128) and                           \
    __has_builtin(__builtin_amdgcn_global_load_async_to_lds_b128)
template <bool ToLds, size_t Width>
__CG_STATIC_QUALIFIER__ void async_copy_unit(char* glob, char* lds) {
  typedef int __attribute__((ext_vector_type(4))) vint4;
  static_assert(Width == 1 || Width == 16, "only byte and 16-byte units are used");
  if constexpr (ToLds) {
    if constexpr (Width == 16) {
      if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_global_load_async_to_lds_b128))
        __builtin_amdgcn_global_load_async_to_lds_b128(
            (__attribute__((address_space(1))) vint4*)glob,
            (__attribute__((address_space(3))) vint4*)lds, 0 /* offset */, 0 /* cache policy */);
    } else {
      if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_global_load_async_to_lds_b8))
        __builtin_amdgcn_global_load_async_to_lds_b8((__attribute__((address_space(1))) char*)glob,
                                                     (__attribute__((address_space(3))) char*)lds,
                                                     0 /* offset */, 0 /* cache policy */);
    }
  } else {
    if constexpr (Width == 16) {
      if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_global_store_async_from_lds_b128))
        __builtin_amdgcn_global_store_async_from_lds_b128(
            (__attribute__((address_space(1))) vint4*)glob,
            (__attribute__((address_space(3))) vint4*)lds, 0 /* offset */, 0 /* cache policy */);
    } else {
      if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_global_store_async_from_lds_b8))
        __builtin_amdgcn_global_store_async_from_lds_b8(
            (__attribute__((address_space(1))) char*)glob,
            (__attribute__((address_space(3))) char*)lds, 0 /* offset */, 0 /* cache policy */);
    }
  }
}

template <bool ToLds> __CG_STATIC_QUALIFIER__ void async_copy_clamped_unit(char* glob, char* lds,
                                                                           unsigned unit, int head,
                                                                           int last_off) {
  // Some calculations here, they are there to make sure we dont read out of bounds.
  // These might result in copy at same address in two different units but thats harmless
  int off = static_cast<int>(16 * unit) - head;  // offset relative to global memory address
  off = off < 0 ? 0 : off;                       // For underflow, to clamp it to 0
  off = off > last_off ? last_off : off;  // For past the last offset, clamp it to last offset
  async_copy_unit<ToLds, 16>(glob + off, lds + off);
}

template <bool ToLds, class TyGroup> __CG_STATIC_QUALIFIER__ void interleaved_async_copy(
    const TyGroup& group, char* glob /* read this name as global memory */, char* lds,
    size_t bytes) {
  const unsigned group_size = group.size();
  const unsigned rank = group.thread_rank();
  const unsigned nbytes = static_cast<unsigned>(bytes);  // reduce nbytes to unsigned since one side
                                                         // will be lds and it will not overflow it

  if (nbytes < 16) {
    for (unsigned i = rank; i < nbytes; i += group_size)
      async_copy_unit<ToLds, 1>(glob + i, lds + i);
    return;
  }

  // The fundamental idea here is we want to do 16B copies from address at 256B boundary
  // but our address might not be at boundary. We create partition in such a way that from first
  // address we do a 16B copy and 2nd copy is adjusted to be at 16B boundary. There might be some
  // overlap in some cases for first copy or last copy but thats ok.
  // So `head` will tell us how far away are we from the boundary.
  // `last_off` will help us clamp the upper address i.e. the last slot to copy.
  // `units` will give us the total count of the 16B copy we need to do.
  const int head = static_cast<int>(reinterpret_cast<__UINTPTR_TYPE__>(glob) & 0xFFu);
  const int last_off = static_cast<int>(nbytes) - 16;
  const unsigned units = (static_cast<unsigned>(head) + nbytes + 15) / 16;
  unsigned unit = rank;

  // If the copy size is large enough use unrolled version
  for (; unit + 3 * group_size < units; unit += 4 * group_size) {
    async_copy_clamped_unit<ToLds>(glob, lds, unit, head, last_off);
    async_copy_clamped_unit<ToLds>(glob, lds, unit + group_size, head, last_off);
    async_copy_clamped_unit<ToLds>(glob, lds, unit + 2 * group_size, head, last_off);
    async_copy_clamped_unit<ToLds>(glob, lds, unit + 3 * group_size, head, last_off);
  }
  // Copy rest of it via traditional loop
  for (; unit < units; unit += group_size) {
    async_copy_clamped_unit<ToLds>(glob, lds, unit, head, last_off);
  }
}

template <class TyGroup, typename TyElem,
          typename std::enable_if<details::can_group_do_async_copy<TyGroup>{}, bool>::type = true>
__CG_STATIC_QUALIFIER__ void dispatch_async_memcpy(const TyGroup& group, TyElem* __restrict__ dst,
                                                   const TyElem* __restrict__ src,
                                                   const size_t count) {
  if (count == 0) {
    return;
  }

  const bool src_is_shared =
      __builtin_amdgcn_is_shared((const __attribute__((address_space(0))) void*)src);
  const bool dst_is_shared =
      __builtin_amdgcn_is_shared((const __attribute__((address_space(0))) void*)dst);

  if (src_is_shared && !dst_is_shared) {
    interleaved_async_copy</*ToLds=*/false>(group, (char*)dst, (char*)src, count);
  } else if (!src_is_shared && dst_is_shared) {
    interleaved_async_copy</*ToLds=*/true>(group, (char*)src, (char*)dst, count);
  }

  // Deliberately no wait here: the copies above are tracked by ASYNCcnt and the caller's group
  // sync drains it before releasing the barrier, which is what keeps the copy overlappable.
}
#endif

// Traditional Copy used when memcpy_async builtins are unavailable or not invocable on the target.
// Partition the memory into one contiguous segment per thread, which that thread copies.
template <class TyGroup, typename TyElem, typename TySize>
__CG_STATIC_QUALIFIER__ void traditional_memcpy_bytes(const TyGroup& group,
                                                      TyElem* __restrict__ dst,
                                                      const TyElem* __restrict__ src,
                                                      const TySize& count) {
  size_t group_size = group.size();
  size_t bytes_per_thread = count / group_size; /* each thread will copy this much */
  unsigned char *c_src = ((unsigned char*)src) + (group.thread_rank() * bytes_per_thread),
                *c_dst = ((unsigned char*)dst) + (group.thread_rank() * bytes_per_thread);
  for (size_t i = 0; i < bytes_per_thread; i++) {
    c_dst[i] = c_src[i];
  }

  // copy remaining with 1 thread
  size_t bytes_copied = bytes_per_thread * group_size;
  if (group.thread_rank() == 0 && count > bytes_copied) {
    for (size_t i = bytes_copied; i < count; i++) {
      ((unsigned char*)dst)[i] = ((unsigned char*)src)[i];
    }
  }
}

template <class TyGroup, typename TyElem, typename TySize, size_t Hint = alignof(TyElem)>
__CG_STATIC_QUALIFIER__ void memcpy_async_bytes(const TyGroup& group, TyElem* __restrict__ dst,
                                                const TyElem* __restrict__ src,
                                                const TySize& count) {
#if __has_builtin(__builtin_amdgcn_global_store_async_from_lds_b128) &&                            \
    __has_builtin(__builtin_amdgcn_global_load_async_to_lds_b128)
  // Use the async path only when the builtins are actually invocable on the target.
  // It also only implements global<->LDS, so anything else (global->global,
  // LDS->LDS) has to take the traditional copy or no data would be moved at all.
  const bool src_is_shared =
      __builtin_amdgcn_is_shared((const __attribute__((address_space(0))) void*)src);
  const bool dst_is_shared =
      __builtin_amdgcn_is_shared((const __attribute__((address_space(0))) void*)dst);
  if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_global_store_async_from_lds_b128) &&
      __builtin_amdgcn_is_invocable(__builtin_amdgcn_global_load_async_to_lds_b128) &&
      src_is_shared != dst_is_shared) {
    details::dispatch_async_memcpy(group, dst, src, count);
  } else {
    traditional_memcpy_bytes(group, dst, src, count);
  }
#else
  traditional_memcpy_bytes(group, dst, src, count);
#endif
}

// Groups whose threads can span several workgroups, so they do not share one LDS.
template <typename TyGroup> struct is_multi_workgroup_group
    : public std::integral_constant<
          bool, std::is_base_of<cooperative_groups::grid_group, TyGroup>::value ||
                    std::is_base_of<cooperative_groups::multi_grid_group, TyGroup>::value ||
                    std::is_base_of<cooperative_groups::cluster_group, TyGroup>::value> {};

// Groups the async path supports go through memcpy_async_bytes. Any other group, such as a
// type-erased thread_group, uses the plain copy on every target.
template <class TyGroup, typename TyElem, typename TySize>
__CG_STATIC_QUALIFIER__ void memcpy_async_any_group(const TyGroup& group, TyElem* __restrict__ dst,
                                                    const TyElem* __restrict__ src,
                                                    const TySize& count) {
  static_assert(!is_multi_workgroup_group<TyGroup>::value,
                "memcpy_async does not support grid_group, multi_grid_group or cluster_group: "
                "their threads do not share one LDS. Use thread_block, thread_block_tile or "
                "coalesced_group.");
  if constexpr (can_group_do_async_copy<TyGroup>::value) {
    memcpy_async_bytes(group, dst, src, count);
  } else {
    if constexpr (std::is_base_of<cooperative_groups::thread_group, TyGroup>::value) {
      // A thread_group can hold a grid at run time, which the static_assert above cannot see. Only
      // a copy that touches LDS is wrong then. cluster_group does not convert to thread_group.
      const unsigned int type = group.cg_type();
      if ((type == internal::cg_grid || type == internal::cg_multi_grid) &&
          (__builtin_amdgcn_is_shared((const __attribute__((address_space(0))) void*)src) ||
           __builtin_amdgcn_is_shared((const __attribute__((address_space(0))) void*)dst))) {
        __builtin_trap();
      }
    }
    traditional_memcpy_bytes(group, dst, src, count);
  }
}
}  // namespace details

/*
 * Enqueue memcpy async of `count` bytes.
 *
 * The copy is not complete when this returns. Call `group.sync()` before reading `dst`; the sync
 * both waits for the copy and makes it visible to the rest of the group.
 */
template <class TyGroup, typename TyElem, typename TySizeT>
__CG_STATIC_QUALIFIER__ void memcpy_async(const TyGroup& group, TyElem* __restrict__ dst,
                                          const TyElem* __restrict__ src, const TySizeT& count) {
  details::memcpy_async_any_group(group, dst, src, count);
}

/*
 * Enqueue memcpy async of min(dstLayout, srcLayout) elements.
 *
 * As above, the caller must `group.sync()` before reading `dst`.
 */
template <class TyGroup, class TyElem, typename DstLayout, typename SrcLayout>
__CG_STATIC_QUALIFIER__ void memcpy_async(const TyGroup& group, TyElem* __restrict__ dst,
                                          const DstLayout& dstLayout,
                                          const TyElem* __restrict__ src,
                                          const SrcLayout& srcLayout) {
  auto l_min = [](DstLayout d, SrcLayout s) { return d > s ? s : d; };
  auto count = l_min(dstLayout, srcLayout);
  details::memcpy_async_any_group(group, dst, src, count * sizeof(TyElem));
}
}  // namespace cooperative_groups