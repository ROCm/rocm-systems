// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file wave_launch_timing.h
/// @brief Extension point through which a timing model decides when the waves
/// of each workgroup a command processor places may start issuing.

#pragma once

#include "simdojo/sim/sim_types.h"

#include <cstdint>
#include <span>

namespace rocjitsu::amdgpu {

class ComputeUnitCore;

/// @brief A workgroup the command processor has just placed on a compute unit.
struct WorkgroupLaunch {
  uint32_t dispatch_id = 0;  ///< Wavefront::dispatch_id() of its waves.
  uint32_t workgroup_id = 0; ///< Its flat workgroup id in the grid.
  /// The packet's AQL barrier bit: the dispatch started only after every packet
  /// ahead of it on its queue completed.
  bool wait_for_predecessors = false;
  /// XCDs the dispatch's grid is split over: 1 unless its queue fans out.
  uint32_t xcds = 1;
  /// Workgroups of the dispatch this command processor launches: its XCD's
  /// share of the grid, or the whole grid when it does not fan out. A timing
  /// model knows from it when an XCD has finished its part of a dispatch.
  uint32_t shard_workgroups = 0;
  const ComputeUnitCore *cu = nullptr; ///< The compute unit it was placed on.
  simdojo::Tick tick = 0;              ///< Simulated time of the placement.
};

/// @brief Decides when the waves of each placed workgroup may start, for a
/// timing model.
///
/// @details The command processor places a workgroup as soon as a compute unit
/// has room for it: its resources are reserved and its waves initialised, all at
/// the placement's tick. Hardware takes time between placing a wave and its
/// first issue. This interface is an extension point through which an
/// out-of-tree timing model attached to the command processor
/// (CommandProcessor::set_wave_launch_timing()) accounts for that time by
/// holding each wave through a later tick, which the waves carry:
///
/// @code
///   CP places a workgroup on a CU (resources reserved, waves initialised,
///   Wavefront::launch_tick() = placement tick)
///         |
///         v
///   launch_workgroup(launch, ready)       ready[w] = placement tick on entry;
///         |                               the model may move it later
///         v
///   Wavefront::launch_tick() = ready[w]   the wave may issue only after it
///                                         (functional execution ignores it)
///         :
///   the workgroup's last wave halts -----> workgroup_completed(dispatch, wg, tick)
///   or the CP rolls the workgroup back ---> workgroup_aborted(dispatch, wg, tick)
/// @endcode
///
/// Only a timing model's compute units honour the hold. Functional compute
/// units run the waves at once, so the completion ticks they report do not
/// reflect it.
///
/// A command processor calls launch_workgroup() from its simulation thread,
/// and workgroup_completed() under its queue lock, from its simulation thread
/// or, when it runs more than one dispatch thread, from a worker. An object
/// shared by several command processors must synchronise itself.
///
/// A workgroup reported to launch_workgroup() is later reported once to either
/// workgroup_completed() or workgroup_aborted(). The command processor places
/// the workgroups of a cluster one after another; when a later peer cannot be
/// placed, it rolls back the peers already placed, which then never complete.
/// The one exception is a queue whose dispatches are cancelled after a fault:
/// their workgroups are torn down without either report.
///
/// When a queue fans a dispatch out over several XCDs and the grid has fewer
/// workgroups than there are XCDs, some XCDs' shares are empty. Their command
/// processors place no workgroup of the dispatch and never call
/// launch_workgroup() for it, so a model must not wait for a launch from each
/// of WorkgroupLaunch::xcds command processors.
class WaveLaunchTiming {
public:
  virtual ~WaveLaunchTiming() = default;

  /// @brief A workgroup was placed.
  /// @param launch The workgroup, where it went and when.
  /// @param[in,out] ready One tick per wave, in wave order, set to
  /// @p launch.tick on entry: the tick through which each wave is held. A wave
  /// may issue only at a later tick.
  virtual void launch_workgroup(const WorkgroupLaunch &launch, std::span<simdojo::Tick> ready) = 0;

  /// @brief The last wave of a workgroup halted.
  /// @param tick The partition's current tick when the command processor heard of it.
  virtual void workgroup_completed(uint32_t dispatch_id, uint32_t workgroup_id,
                                   simdojo::Tick tick) = 0;

  /// @brief A workgroup reported to launch_workgroup() was rolled back and will
  /// not complete; it is reported to launch_workgroup() again if placed again.
  /// @param tick The partition's current tick at the rollback.
  virtual void workgroup_aborted(uint32_t dispatch_id, uint32_t workgroup_id,
                                 simdojo::Tick tick) = 0;
};

} // namespace rocjitsu::amdgpu
