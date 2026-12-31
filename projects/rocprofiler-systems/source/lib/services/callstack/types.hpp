// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

/**
 * @file types.hpp
 * @brief The callbacks through which the sampler hands out its data.
 */

#include "services/threads/types.hpp"

#include <cstddef>
#include <functional>
#include <span>

namespace rocprofsys::services::callstack
{

/**
 * Sink for the encoded byte stream that the streaming pipeline produces.
 *
 * @note Invoked from the sampler's worker thread, and from the thread that stops the
 *       sampler. Calls are serialized (never reentrant). The callback MUST NOT block;
 *       the span is valid only inside the call - copy out what is needed longer.
 */
using sink_fn = std::function<void(std::span<const std::byte>)>;

/**
 * Told about a thread that the sampler is about to sample, before the thread's first
 * sample: the reader of the stream has to know the thread.
 *
 * @note Invoked from the sampler's worker thread only. May throw std::runtime_error or
 *       std::bad_alloc: the thread then runs unsampled.
 */
using on_attach_fn = std::function<void(threads::pid_type tid)>;

}  // namespace rocprofsys::services::callstack
