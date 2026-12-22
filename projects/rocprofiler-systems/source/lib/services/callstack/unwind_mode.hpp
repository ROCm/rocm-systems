// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

namespace rocprofsys::services::callstack
{
/// Experiment: where the call stacks are unwound.
enum class unwind_mode : std::uint8_t
{
    /// By the sampler's worker while the application runs.
    runtime,
    /// In post-processing: the worker writes raw snapshots (snapshot_codec.hpp).
    snapshot,
    /// Both for every sample, so that the decoder can compare the two stacks.
    both,
};
}  // namespace rocprofsys::services::callstack
