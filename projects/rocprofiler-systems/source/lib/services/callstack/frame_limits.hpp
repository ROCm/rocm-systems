// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file frame_limits.hpp
 * @brief Leaf header with the depth of a call stack.
 */

#include <cstdint>

namespace rocprofsys::services::callstack
{

/** @brief Largest number of frames unwound from one stack sample. */
inline constexpr std::uint32_t k_max_stack_frames = 256;

}  // namespace rocprofsys::services::callstack
