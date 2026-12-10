// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/analysis/waitcheck/target.h"
#include "rocjitsu/isa/isa_family.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace rocjitsu::waitcheck_detail {

// Keep the runtime facade's event mapping aligned with the checker enum.
static_assert(static_cast<unsigned>(WaitEventKind::ExportDualSourceBlend) == 25);
static_assert(static_cast<unsigned>(WaitEventKind::Count) == 31);
inline constexpr auto kGfx10ScalarSource = WaitEventKind::Gfx10ScalarSource;
inline constexpr auto kValuCore = WaitEventKind::ValuCore;
inline constexpr auto kValuDp = WaitEventKind::ValuDp;
inline constexpr auto kValuMatrix = WaitEventKind::ValuMatrix;
inline constexpr auto kValuTrans = WaitEventKind::ValuTrans;

// Runtime completion tracking extends the develop ISA classifier. Keep its
// base classification for ordinary instructions and override only the cache,
// async, and scalar-prefetch cases that require separate issue bookkeeping.
struct RuntimeWaitTarget : WaitcheckTarget {
  [[nodiscard]] static util::FailureOr<std::vector<ClassifiedEvent>>
  classify_events(const Instruction &inst, rocjitsu::IsaFamily arch);
  [[nodiscard]] static util::Result classify_events_into(const Instruction &inst,
                                                         rocjitsu::IsaFamily arch,
                                                         std::vector<ClassifiedEvent> &events);
  [[nodiscard]] static std::optional<ClassifiedEvent> gfx10_scalar_source(const Instruction &inst,
                                                                          rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool releases_gfx10_scalar_sources(const Instruction &inst,
                                                          rocjitsu::IsaFamily arch);
  [[nodiscard]] static std::optional<WaitEventKind> expert_valu_kind(const Instruction &inst,
                                                                     rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool expert_valu_issues_without_active_lanes(const Instruction &inst,
                                                                    rocjitsu::IsaFamily arch,
                                                                    unsigned wave_size);
  [[nodiscard]] static uint8_t
  wmma_valu_wait_states(const Instruction &inst, rocjitsu::IsaFamily arch,
                        rj_code_target_id_t target = ROCJITSU_CODE_TARGET_INVALID);
  [[nodiscard]] static std::optional<WaitEventKind>
  normalized_hardware_event_kind(WaitCounterKind counter, WaitEventKind kind, WaitcntModel model);
  [[nodiscard]] static std::optional<uint32_t>
  completion_order_kind(WaitCounterKind counter, WaitEventKind kind, rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool flat_issues_both_counters(rocjitsu::IsaFamily arch);
  [[nodiscard]] static uint32_t issue_units(const Instruction &inst, const ClassifiedEvent &event,
                                            rocjitsu::IsaFamily arch);
  [[nodiscard]] static bool is_async_transfer_kind(WaitEventKind kind);
  [[nodiscard]] static bool is_scalar_prefetch(std::string_view mnemonic) {
    return mnemonic.starts_with("s_prefetch_") || mnemonic.starts_with("s_buffer_prefetch_");
  }
};

} // namespace rocjitsu::waitcheck_detail
