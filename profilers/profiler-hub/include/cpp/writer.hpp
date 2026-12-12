// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Old path of the writer, kept for code written before the API versions. It includes the
// writer and the structs of API v1 under their old names (profiler_hub::writer_types).
//
// The writer is made from a storage pointer. A storage pointer gives the writer of API
// v1:
//
//   auto storage = std::make_unique<profiler_hub::storage_t>(path, uuid);
//   profiler_hub::writer_t writer{ std::move(storage) };
//
// New code includes <profiler-hub/cpp/writer/writer_v1.hpp> or writer_v2.hpp.
#pragma once

#include <profiler-hub/cpp/writer/writer_v1.hpp>
#include <profiler-hub/cpp/writer_types.hpp>
