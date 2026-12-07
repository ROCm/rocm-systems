// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/// @file dispatch_observer.h
/// @brief Per-dispatch admission and retirement notifications from a command processor.

#include "rocjitsu/vm/plugins/kernel_dispatch_info.h"
#include "simdojo/sim/sim_types.h"

#include <cstdint>

namespace rocjitsu::amdgpu {

/// @brief Hears of each kernel dispatch's admission and retirement, at the
/// simulated time the command processor handles them.
///
/// @details A timing model attaches one to every command processor of a
/// topology (CommandProcessor::add_dispatch_observer()) to relate what its
/// compute units did to the dispatch they did it for: the dispatch id here is
/// Wavefront::dispatch_id() of every wave the dispatch launches.
///
/// @code
///   AQL or PM4 packet
///         |
///         v
///   CP admits the dispatch --------> dispatch_admitted(info, tick)
///         |
///         v
///   workgroups run on the CUs of one or more XCDs
///         |
///         v
///   the whole grid retires --------> dispatch_retired(dispatch_id, tick)
///   (on the CP that read the packet)
/// @endcode
///
/// Both calls come from the simulation thread of the command processor that
/// read the packet, with @p tick its partition's current tick. Different
/// command processors call from different threads, so an observer shared by
/// several must synchronize itself. A dispatch whose queue fails may be
/// admitted and never retired.
class DispatchObserver {
public:
  virtual ~DispatchObserver() = default;

  /// @brief A kernel dispatch was admitted.
  /// @param info The dispatch's kernel and launch shape, as plugins receive it.
  /// @param tick The command processor's simulated time.
  virtual void dispatch_admitted(const KernelDispatchInfo &info, simdojo::Tick tick) = 0;

  /// @brief Every workgroup of the dispatch has completed, on every XCD.
  /// @param dispatch_id The id dispatch_admitted() reported.
  /// @param tick The command processor's simulated time.
  virtual void dispatch_retired(uint32_t dispatch_id, simdojo::Tick tick) = 0;
};

} // namespace rocjitsu::amdgpu
