// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "policies/thread_id_policy.hpp"

#include <sys/types.h>

namespace rocprofsys::backends::papi::testing
{
struct fake_posix
{
    static constexpr pid_t k_thread_id = 4321;

    static pid_t current_tid() noexcept { return k_thread_id; }
};

static_assert(policies::thread_id_policy<fake_posix>);
}  // namespace rocprofsys::backends::papi::testing
