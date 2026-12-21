// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

/// @brief Counter snapshot exposed only by libhsa_consan_testable.so.
/// @details Production uses the same counter storage internally but does not
/// export the inspection function. This interface is not a production ABI.
struct rj_consan_statistics {
  uint64_t submitted;
  uint64_t forwarded;
  uint64_t copied;
  uint64_t written;
  uint64_t reused;
  uint64_t native_submitted;
  uint64_t native_completed;
  uint64_t max_application_callback_packets;
  uint64_t max_native_enumerated_kernels;
};
using rj_consan_statistics_fn = rj_consan_statistics (*)();

/// @brief Run a test callback once immediately before copying a completed report.
using rj_consan_before_snapshot_fn = void (*)(void *);
using rj_consan_set_before_snapshot_fn = void (*)(rj_consan_before_snapshot_fn, void *);
