// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// The call stack and source line types now live in api::common (api_common.hpp). This
// header keeps the old include path and the old namespace name working.
#pragma once

#include <profiler-hub/cpp/writer/api_common.hpp>

namespace profiler_hub
{

namespace shared_types = api::common;

}  // namespace profiler_hub
