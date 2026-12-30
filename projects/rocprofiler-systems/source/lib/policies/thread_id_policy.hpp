// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <concepts>

namespace rocprofsys::policies
{

/**
 * @brief Source of the calling thread's kernel id: @c backends::posix::backend, or a
 * fake in tests.
 */
template <typename T>
concept thread_id_policy = requires {
    { T::current_tid() } -> std::integral;
};

}  // namespace rocprofsys::policies
