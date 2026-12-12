// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/vm/amdgpu/cu/wavefront.h"

#include <cstdint>
#include <format>
#include <string>

namespace rocjitsu::plugins {

struct TraceWorkgroup {
  uint32_t dispatch;
  uint32_t workgroup;

  bool matches(const amdgpu::Wavefront &wave) const {
    return matches(wave.dispatch_id(), wave.wg_id());
  }

  bool matches(uint32_t dispatch_id, uint32_t workgroup_id) const {
    return dispatch_id == dispatch && workgroup_id == workgroup;
  }
};

inline std::string trace_wave(const amdgpu::Wavefront &wave, uint32_t wave_index) {
  return std::format("TRACE dispatch={} wg={} wave={}", wave.dispatch_id(), wave.wg_id(),
                     wave_index);
}

inline std::string trace_instruction(const amdgpu::Wavefront &wave, uint32_t wave_index,
                                     uint64_t pc) {
  return std::format("{} pc={:#x} exec={:#018x}", trace_wave(wave, wave_index), pc, wave.exec());
}

inline void append_trace_range(std::string &output, uint64_t start, uint64_t end) {
  if (!output.empty()) {
    output += ',';
  }
  output += std::format("[{},{})", start, end);
}

} // namespace rocjitsu::plugins
