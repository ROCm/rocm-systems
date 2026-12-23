// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <string_view>

namespace rocprofsys::services::callstack
{
/// How logs and messages name the call-stack sampler to users, who select it with
/// ROCPROFSYS_USE_EXPERIMENTAL_CALLSTACK_SAMPLER.
inline constexpr std::string_view k_display_name = "experimental call-stack sampler";
}  // namespace rocprofsys::services::callstack
