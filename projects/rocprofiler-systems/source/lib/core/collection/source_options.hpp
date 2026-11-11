// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>
#include <functional>
#include <string_view>

namespace rocprofsys::collection
{
/** What the owner of the sources gives each source at construction. A source reads the
 * members it needs. */
struct source_options
{
    /** Time between two samples. */
    std::chrono::nanoseconds interval{};
    /** How long the source delivers samples, counted from its start(); max: no limit. */
    std::chrono::nanoseconds duration = std::chrono::nanoseconds::max();
    /** A source calls it once on every thread it creates, before any other work there.
     * Called from several threads concurrently: it must be thread-safe. May be empty. */
    std::function<void(std::string_view source)> on_thread_start;
};
}  // namespace rocprofsys::collection
