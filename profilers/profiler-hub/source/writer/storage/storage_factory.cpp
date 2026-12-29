// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <profiler-hub/cpp/writer/storage_factory.hpp>

#include "writer/interfaces/storage.hpp"

namespace profiler_hub::writer
{

// Not in default_storage_factory.cpp: a program with its own factory, such as the writer
// tests, then links the static library without SQLite.
storage_factory_t::~storage_factory_t() = default;

}  // namespace profiler_hub::writer
