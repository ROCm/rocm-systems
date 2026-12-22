// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

// The contract between the application and the tools: what range the application opens, and what
// its own execution of that range produces. Shared so a client's expectations cannot drift from
// what main.cpp actually does.
//
// Included by main.cpp, which is compiled as HIP and does not link the SDK, so this header must
// stay free of both HIP and rocprofiler dependencies.

#pragma once

#include <cstdint>

// The id main.cpp passes to rocprofiler_range_replay_begin. Echoed back in every callback for the
// range, so a client can tell its own range from anyone else's.
constexpr uint64_t kRangeId = 0xABCD01;

// Dispatches main.cpp submits inside the range.
constexpr uint64_t kRangeDispatches = 3;

// Workgroup size (x) of those dispatches. A tool that collects per-dispatch data uses it to tell
// the range's dispatches from any the runtime submits for itself.
constexpr uint32_t kRangeBlockX = 1;

// What main.cpp's chain of dispatches produces from a zeroed buffer, under acc = acc*3 + add for
// add = 1, 2, 3: 0 -> 1 -> 5 -> 18. Each dispatch reads what its predecessor wrote, so this pins
// the order of the dispatches as well as their contents.
constexpr int kExpectedResult = 18;
