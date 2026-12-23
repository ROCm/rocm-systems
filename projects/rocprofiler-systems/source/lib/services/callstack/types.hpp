// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file types.hpp
 * @brief The sink that takes the sampler's byte stream, and the default chunk size.
 */

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>

namespace rocprofsys::services::callstack
{

/**
 * @brief Default target chunk size (1 MiB) used by chunk_framer.
 *
 * It is here, so that a user of the constant does not have to include
 * chunk_framer.hpp.
 */
inline constexpr std::uint32_t k_default_chunk_bytes = 1U << 20;

/**
 * Sink for the encoded byte stream that the streaming pipeline produces.
 *
 * @note Invoked from the sampler's worker thread, and from the thread that stops the
 *       sampler. Calls are serialized (never reentrant). The callback MUST NOT block;
 *       the span is valid only inside the call - copy out what is needed longer.
 */
using sink_fn = std::function<void(std::span<const std::byte>)>;

}  // namespace rocprofsys::services::callstack
