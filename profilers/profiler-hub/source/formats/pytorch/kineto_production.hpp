// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "gzip_codec.hpp"
#include "input_file.hpp"

namespace profiler_hub::pytorch
{
/** @brief stdio-backed file system. */
const file_system&
production_file_system();

/** @brief zlib-backed gzip codec. */
const gzip_codec&
production_gzip_codec();
}  // namespace profiler_hub::pytorch
