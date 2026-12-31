// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/gfx12/mes_v12.h"
#include "rocjitsu/vm/amdgpu/gfx12/mqd_v12.h"

namespace rocjitsu::amdgpu {

inline constexpr MesProtocol kMesV12{
    .frame_dwords = kMesV12FrameDwords,
    .read_frame = read_mes_frame<kMesV12FrameDwords, decode_mes_v12_frame>,
    .read_compute = read_v12_compute_mqd,
    .read_sdma = read_v12_sdma_mqd,
    .sdma_cursor_offset = kV12SdmaCursor * sizeof(uint32_t),
    .sdma_status_offset = kV12SdmaContextSwitchStatus * sizeof(uint32_t),
    .sdma_terminal_mask = kV12SdmaQueueHangException,
    .compute_error_offset = (kV12HqdStart + kV12HqdError) * sizeof(uint32_t),
    .compute_aql_error_mask = kV12HqdAqlError};

} // namespace rocjitsu::amdgpu
