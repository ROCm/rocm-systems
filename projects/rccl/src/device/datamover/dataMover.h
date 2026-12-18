/*************************************************************************
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

/// \file dataMover.h
/// \brief Backend-agnostic device data mover.
///
/// A DataMover is an ordered chain of backends. Each move goes to the FIRST
/// backend that
///   1. is compiled for the current target (kSupported),
///   2. can move between the two endpoint spaces (handles<S, D>(), compile time),
///   3. accepts this particular move (accepts<S, D>(team, src, dst, bytes),
///      runtime; e.g. SDMA only above a size threshold, LDS DMA only with
///      staging space, async-to-LDS only when the pointers' alignments allow).
/// Steps 1-2 prune the chain at compile time, so a chain written once compiles
/// for every target in a multi-arch build: on gfx950 the TDM and async-LDS
/// links simply vanish. The last eligible backend must accept; if it does not,
/// the move traps.
///
/// Backends (see their headers for details):
///   SdmaMover        Global->Global via device-initiated SDMA        (sdmaMover.h)
///   TdmMover<>       Global<->Lds, Global->Global staged, via TDM     (ldsDmaMover.h)
///   AsyncLdsMover<>  same, via global_{load,store}_async_*_lds        (ldsDmaMover.h)
///   VectorMover<>    any pair, through VGPRs with global_* / ds_*     (vectorMover.h)
///
/// \par Example
/// \code
///   using namespace rccl::dm;
///   __shared__ uint8_t staging[16384];
///   DataMover<SdmaMover, TdmMover<>, VectorMover<>> mover(
///       SdmaMover(peerQueue, 1 << 20), TdmMover<>(staging, sizeof(staging)), VectorMover<>());
///   Team team = Team::block();
///
///   // Broadcast a local buffer to two buffers on the peer peerQueue targets. A
///   // move the SDMA link may take must keep every destination on that device.
///   mover.move(team, global(myBuf), global(peerBufA, peerBufB), bytes);
///
///   // Two independent pairs into LDS (TDM on gfx1250, vector+ds elsewhere).
///   mover.move(team, global(a, b), lds(ldsA, ldsB), bytes);
///   __syncthreads();
///
///   // Into registers and back out (always the vector backend).
///   RegTile<4> tile;
///   mover.move(team, lds(ldsA), tile, RegTile<4>::capacity(team));
///   mover.move(team, tile, global(out), RegTile<4>::capacity(team));
/// \endcode
///
/// \par Completion and visibility
/// issue() starts a move; wait() completes every move this thread (or, for the
/// per-wave DMA engines, this wave) issued through the mover, on all backends;
/// move() is issue() + wait(). Neither synchronizes the team: other threads see
/// the results after the caller's barrier. The mover object carries per-thread
/// completion state, so issue and wait through the same object.
///
///   Backend        who issues           what wait() does
///   VectorMover    every team thread    nothing: the thread's own loads/stores are ordered by the compiler
///   TdmMover       every team wave      the calling wave drains TENSORcnt (per-wave counter)
///   AsyncLdsMover  every team wave      the calling wave drains ASYNCcnt (per-wave counter)
///   SdmaMover      team rank 0          rank 0 polls its completion ticket, then a system-scope acquire
///
/// Sources: an engine other than the issuing lanes' own loads (TDM, async-LDS,
/// SDMA) reads Global sources from memory. Global data written by CUs, including
/// by an earlier VectorMover move or by the calling wave itself, must be
/// complete and released before issue(): the writers execute __threadfence()
/// and then the team synchronizes. The mover does not do this, to avoid a cache
/// writeback on every call. Lds sources written by the calling wave are ordered
/// by issue(); Lds data written by other waves needs the team barrier.
///
/// wait() is local completion: the data is in place for this GPU. Publishing it
/// to another agent (a peer GPU, a NIC, another kernel polling a flag) needs a
/// release by the publisher after wait() and the team barrier, and an acquire by
/// the consumer; the mover does not do that.
#pragma once

#include "dmCore.h"
#include "vectorMover.h"
#include "ldsDmaMover.h"
#include "sdmaMover.h"

namespace rccl {
namespace dm {

template <class... Backends>
struct DataMover;

template <>
struct DataMover<> {
  __host__ __device__ DataMover() {}
  DM_INLINE void wait(const Team&) {}

  template <Space S, Space D>
  static constexpr bool anyEligible() {
    return false;
  }
};

template <class B, class... Rest>
struct DataMover<B, Rest...> {
  B head;
  DataMover<Rest...> tail;

  __host__ __device__ DataMover() {}
  __host__ __device__ DataMover(B b, Rest... rest) : head(b), tail(rest...) {}

  template <class Src, class Dst>
  DM_INLINE void issue(const Team& t, Src&& src, Dst&& dst, size_t bytes) {
    constexpr Space S = Endpoint<Src>::space;
    constexpr Space D = Endpoint<Dst>::space;
    if constexpr (eligible<S, D>()) {
      if constexpr (!DataMover<Rest...>::template anyEligible<S, D>()) {
        if (!head.template accepts<S, D>(t, src, dst, bytes)) __builtin_trap();
        head.issue(t, src, dst, bytes);
      } else {
        if (head.template accepts<S, D>(t, src, dst, bytes)) head.issue(t, src, dst, bytes);
        else tail.issue(t, src, dst, bytes);
      }
    } else if constexpr (DataMover<Rest...>::template anyEligible<S, D>()) {
      tail.issue(t, src, dst, bytes);
    } else {
      static_assert(detail::kAlwaysFalse<Src>,
                    "no backend in this DataMover can move between these spaces on this target");
    }
  }

  DM_INLINE void wait(const Team& t) {
    if constexpr (B::kSupported) head.wait(t);
    tail.wait(t);
  }

  template <class Src, class Dst>
  DM_INLINE void move(const Team& t, Src&& src, Dst&& dst, size_t bytes) {
    issue(t, src, dst, bytes);
    wait(t);
  }

  template <Space S, Space D>
  static constexpr bool eligible() {
    if constexpr (B::kSupported) return B::template handles<S, D>();
    else return false;
  }
  template <Space S, Space D>
  static constexpr bool anyEligible() {
    return eligible<S, D>() || DataMover<Rest...>::template anyEligible<S, D>();
  }
};

/// Preferred chain for gfx1250: SDMA for large Global->Global (when given a
/// queue), TDM for Global<->Lds and for Global->Global when given staging LDS,
/// async-to-LDS where the toolchain lacks TDM, VGPRs for everything else.
using DefaultMover = DataMover<SdmaMover, TdmMover<>, AsyncLdsMover<>, VectorMover<>>;

DM_INLINE DefaultMover makeDefaultMover(SdmaMover::Queue* sdmaQueue = nullptr, size_t sdmaMinBytes = 0,
                                        void* stagingLds = nullptr, uint32_t stagingLdsBytes = 0) {
  return DefaultMover(SdmaMover(sdmaQueue, sdmaMinBytes), TdmMover<>(stagingLds, stagingLdsBytes),
                      AsyncLdsMover<>(stagingLds, stagingLdsBytes), VectorMover<>());
}

}  // namespace dm
}  // namespace rccl
