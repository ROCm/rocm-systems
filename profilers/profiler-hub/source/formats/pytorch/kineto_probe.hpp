// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "gzip_codec.hpp"
#include "input_file.hpp"
#include "profiler-hub/cpp/reader_types.hpp"

#include <string>

namespace profiler_hub::pytorch
{
bool
kineto_prefix_matches(const std::string& path,
                      const file_system& fs,
                      const gzip_codec&  codec);

reader_types::file_probe_result_t
probe_kineto(const std::string& path, const file_system& fs, const gzip_codec& codec);
}  // namespace profiler_hub::pytorch
