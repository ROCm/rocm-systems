// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file instrumentor_test_access.h
/// @brief Test-only access to the Instrumentor's patch-gate and PC-rebase skips.

#pragma once

#include "rocjitsu/code/patch/instrumentor.h"

namespace rocjitsu {

// Both patch entry points require an explicit runtime binding for entry storage.
// skip_patch_gates() lets a test exercise that path without declaring a binding.
// A simulator test may supply its own wrapper directly to the CP; a unit test may
// only inspect the planned prologue. Skipping does not construct a wrapper, and
// the planner's own fail-closed checks still run afterward.
//
// Must live in namespace rocjitsu (not an anonymous namespace) so it names the
// same type as the friend declaration in Instrumentor.
struct InstrumentorTestAccess {
  static void skip_patch_gates(Instrumentor &instr) { instr.skip_patch_gates_ = true; }
  // Leaves PC-relative data literals as the source wrote them, so a test can observe the
  // stale read that rebasing them prevents.
  static void skip_pc_relative_rebase(Instrumentor &instr) {
    instr.skip_pc_relative_rebase_ = true;
  }
  static const PcDataReferences &pc_data_references(Instrumentor &instr) {
    return instr.ensure_pc_data_references();
  }
  static const void *callable_state_analysis(const Instrumentor &instr) {
    return instr.callable_state_analysis_.get();
  }
};

} // namespace rocjitsu
