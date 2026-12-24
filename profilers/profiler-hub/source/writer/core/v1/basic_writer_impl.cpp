// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "writer/core/basic_writer_impl.hpp"
#include "writer/core/v1/records.hpp"

namespace profiler_hub::writer
{

template class basic_writer<api_version::v1>;

}  // namespace profiler_hub::writer
