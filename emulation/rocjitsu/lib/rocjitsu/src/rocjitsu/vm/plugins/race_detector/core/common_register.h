// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once
#include "rocjitsu/isa/arch/amdgpu/shared/memory_issue.h"
#include "rocjitsu/isa/arch/amdgpu/shared/wait_counter_policy.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <optional>
#include <ostream>
#include <span>

namespace rocjitsu::plugins::race_detector {

/// Categorizes in-flight memory operations for race detection.
enum class MemoryEventType {
  GLOBAL_TO_VGPR = 0, ///< Load from global memory to VGPR.
  VGPR_TO_GLOBAL,     ///< Store from VGPR to global memory.
  LDS_TO_VGPR,        ///< Load from LDS to VGPR.
  VGPR_TO_LDS,        ///< Store from VGPR to LDS.

  /// Direct-to-LDS (DTL) loads, including `buffer_load ... lds` and
  /// `scratch_load_lds_dword`, bypass VGPRs and write directly to LDS.
  /// The source memory space is not recorded.
  ///
  /// The event records the target-specific VMEM/async counter family separately.
  /// The corresponding zero wait must complete before the owning wave can read
  /// the LDS bytes. Cross-wave access additionally requires a barrier, like a
  /// DS write followed by a barrier.
  GLOBAL_TO_LDS,

  GLOBAL_TO_SGPR,   ///< Scalar load to an SGPR; the event stores its counter family separately.
  GLOBAL_TO_TTMP,   ///< Scalar load to a TTMP; the event stores its counter family separately.
  SCALAR_TO_GLOBAL, ///< Scalar store; retained to preserve partial-wait ordering.

  /// LDS-to-global transfer, such as a tensor DMA store or a gfx1250 async
  /// store: reads LDS and writes global memory, with no VGPR registers -- only
  /// LDS intervals. The reverse direction is GLOBAL_TO_LDS.
  ///
  /// The event records its counter family and completion order separately: an
  /// async store carries ASYNCCNT and ASYNC_STORE. defaultWaitCounterType and
  /// defaultMemoryOrder return those of a tensor DMA store (TENSORCNT, TENSOR).
  LDS_TO_GLOBAL,

  /// A completed GFX10 VALU operand read, visible to peer writes until a barrier.
  LDS_OPERAND_READ,

};

/// Race-detector name for the decoded hardware completion-order classification.
using MemoryOrderClass = amdgpu::MemoryCompletionClass;

/// Effects on ordinary LDS bytes, independent of the instruction's registers.
class LdsAccess {
public:
  // A routed FLAT operation publishes its LDS bytes when the LDS counter retires.
  bool uses_flat_lds = false;
  bool read_modify_write = false;
  // A nonzero width proves all atomic elements have this width and natural alignment.
  uint8_t aligned_atomic_bytes = 0;
  /// The access is an arrival at an LDS barrier cell (CDNA5 ISA 11.2.2). It
  /// updates the cell atomically, so it conflicts only with non-atomic writes
  /// of the cell, never with reads of it.
  bool barrier_arrive = false;
  /// The access is a multicast cluster load's write. Such a load is "kept in
  /// order with other loads which use the same memory-dependency counter ...
  /// but [is] not ordered with other types of instructions" (CDNA5 ISA 10.7),
  /// so its LDS write is in order with no other LDS access of its wave: an
  /// async barrier arrive, an LDS instruction, does not hand it off.
  bool cluster_multicast = false;

  MemoryOrderClass order(MemoryOrderClass wholeEventOrder) const {
    if (cluster_multicast) {
      return MemoryOrderClass::UNORDERED;
    }
    return uses_flat_lds ? MemoryOrderClass::LDS : wholeEventOrder;
  }
};

/// Derive the order shared by all obligations on an event. Partial waits also
/// use the completion order of each individual obligation.
inline MemoryOrderClass
memoryOrderForObligations(std::span<const amdgpu::MemoryCounterObligation> obligations) {
  if (obligations.empty()) {
    return MemoryOrderClass::UNORDERED;
  }

  const MemoryOrderClass order = obligations.front().completion_class();
  for (const auto obligation : obligations) {
    if (obligation.completion_class() != order) {
      return MemoryOrderClass::UNORDERED;
    }
  }
  return order;
}

inline bool isToLds(MemoryEventType t) {
  return t == MemoryEventType::VGPR_TO_LDS || t == MemoryEventType::GLOBAL_TO_LDS;
}

inline bool isFromLds(MemoryEventType t) {
  return t == MemoryEventType::LDS_TO_VGPR || t == MemoryEventType::LDS_TO_GLOBAL ||
         t == MemoryEventType::LDS_OPERAND_READ;
}

/// True if the event touches LDS (read or write).
inline bool isLdsInvolved(MemoryEventType t) { return isToLds(t) || isFromLds(t); }

/// Default combined-counter assignment for core callers without dynamic
/// instruction state. Runtime integration passes the exact counter explicitly.
inline amdgpu::WaitCounterType defaultWaitCounterType(MemoryEventType t) {
  switch (t) {
  case MemoryEventType::GLOBAL_TO_VGPR:
  case MemoryEventType::VGPR_TO_GLOBAL:
  case MemoryEventType::GLOBAL_TO_LDS:
    return amdgpu::WaitCounterType::VMCNT;
  case MemoryEventType::LDS_TO_VGPR:
  case MemoryEventType::VGPR_TO_LDS:
  case MemoryEventType::GLOBAL_TO_SGPR:
  case MemoryEventType::GLOBAL_TO_TTMP:
  case MemoryEventType::SCALAR_TO_GLOBAL:
    return amdgpu::WaitCounterType::LGKMCNT;
  case MemoryEventType::LDS_TO_GLOBAL:
    return amdgpu::WaitCounterType::TENSORCNT;
  case MemoryEventType::LDS_OPERAND_READ:
    break;
  }
  assert(false && "invalid memory event type");
  return amdgpu::WaitCounterType::VMCNT;
}

/// Ordering used by architecture-neutral unit-test helpers. Runtime callers
/// pass instruction-specific ordering explicitly.
inline MemoryOrderClass defaultMemoryOrder(MemoryEventType t) {
  switch (t) {
  case MemoryEventType::GLOBAL_TO_VGPR:
  case MemoryEventType::VGPR_TO_GLOBAL:
  case MemoryEventType::GLOBAL_TO_LDS:
    return MemoryOrderClass::VMEM;
  case MemoryEventType::LDS_TO_VGPR:
  case MemoryEventType::VGPR_TO_LDS:
    return MemoryOrderClass::LDS;
  case MemoryEventType::GLOBAL_TO_SGPR:
  case MemoryEventType::GLOBAL_TO_TTMP:
  case MemoryEventType::SCALAR_TO_GLOBAL:
    return MemoryOrderClass::UNORDERED;
  case MemoryEventType::LDS_TO_GLOBAL:
    return MemoryOrderClass::TENSOR;
  case MemoryEventType::LDS_OPERAND_READ:
    break;
  }
  assert(false && "invalid memory event type");
  return MemoryOrderClass::UNORDERED;
}

/// @brief Owns one or two unit counter increments with the same completion order.
/// @details The converted span borrows this object's storage. Event registration
/// consumes it before returning, so passing a temporary directly is safe. Keep
/// the owner alive when storing a span for later use. Use an explicit obligation
/// array for different completion orders or non-unit counter increments.
class CounterObligations {
public:
  CounterObligations(
      amdgpu::WaitCounterType wait_counter_type, MemoryOrderClass memory_order,
      std::optional<amdgpu::WaitCounterType> additional_wait_counter_type = std::nullopt)
      : obligations_{amdgpu::MemoryCounterObligation{wait_counter_type, memory_order}, {}} {
    if (additional_wait_counter_type) {
      obligations_[count_++] = {*additional_wait_counter_type, memory_order};
    }
  }

  /// @brief The default counter and order for an event type.
  explicit CounterObligations(MemoryEventType type)
      : CounterObligations(defaultWaitCounterType(type), defaultMemoryOrder(type)) {}

  operator std::span<const amdgpu::MemoryCounterObligation>() const {
    return {obligations_.data(), count_};
  }

private:
  std::array<amdgpu::MemoryCounterObligation, 2> obligations_;
  std::size_t count_ = 1;
};

} // namespace rocjitsu::plugins::race_detector
