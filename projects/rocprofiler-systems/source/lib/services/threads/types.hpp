// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/posix/backend.hpp"

namespace rocprofsys::services::threads
{
/// System thread id.
using pid_type = backends::posix::backend::pid_type;

/// Which of the two thread sets a thread belongs to.
enum class thread_kind
{
    application,
    internal,
};
}  // namespace rocprofsys::services::threads
