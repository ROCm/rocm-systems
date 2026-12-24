// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <variant>

namespace rocjitsu::amdgpu {

enum class MesQueueKind : uint8_t { Mes, Compute, Sdma };

struct MesAddQueue {
  MesQueueKind kind;
  uint32_t process_id;
  uint64_t page_table_base;
  uint64_t process_context_address;
  uint64_t mqd_address;
  uint64_t doorbell_offset; ///< Byte offset in the frontend's doorbell aperture.
  uint64_t write_pointer_mc;
  uint32_t ring_dwords;
};

struct MesRemoveQueue {
  uint64_t doorbell_offset; ///< Byte offset in the frontend's doorbell aperture.
};

struct MesUpdateRoot {
  uint64_t page_table_base;
  uint64_t process_context_address;
};

struct MesInvalidateTlbs {
  uint16_t pasid;
};

/// @brief A monostate operation needs only its completion fence and ring retirement.
using MesOperation =
    std::variant<std::monostate, MesAddQueue, MesRemoveQueue, MesUpdateRoot, MesInvalidateTlbs>;

/// @brief Decoded scheduler operands in the units consumed by the MES engine.
struct MesCommand {
  uint64_t completion_address;
  uint64_t completion_value;
  MesOperation operation;
};

} // namespace rocjitsu::amdgpu
