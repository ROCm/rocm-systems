// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Old path of the writer structs, kept for code written before the API versions.
// profiler_hub::writer_types is the namespace of API v1. New code includes
// <profiler-hub/cpp/writer/api_v1.hpp> and writes api::v1:: instead.
#pragma once

#include <profiler-hub/cpp/writer/api_v1.hpp>

namespace profiler_hub
{
namespace writer_types = api::v1;
}  // namespace profiler_hub
