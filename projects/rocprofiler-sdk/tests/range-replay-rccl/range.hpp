// MIT License
//
// Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.

#pragma once

#include <cstdint>

namespace
{
constexpr const char* kRcclRoctxRangeName = "rccl_roctx_allreduce";
constexpr uint64_t    kRcclMacroRangeId   = 0x5243434CULL;
constexpr int         kRcclElems          = 4096;
constexpr int         kRcclMaxPasses      = 8;
constexpr int         kRcclMaxDevs        = 4;
}  // namespace
