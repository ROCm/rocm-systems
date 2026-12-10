// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
#pragma once

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace rocjitsu {
class SoC;
namespace kmd {
/// Which engines the device may select for an SDMA queue.
enum class SdmaEngineSelection : uint8_t { DefaultPool, XgmiPool, Explicit };

/// Driver-supplied properties supplement the registry's queue type and packet
/// format. Addresses are GPU virtual addresses in the request's address space.
struct KmdQueueProperties {
  /// Absent for compute queues. For Explicit, request.engine_id is required.
  std::optional<SdmaEngineSelection> sdma_engine_selection;
  uint32_t priority = 0;
  uint32_t percentage = 100;
  uint64_t eop_buffer_address = 0;
  uint64_t eop_buffer_size = 0;
  uint64_t context_save_address = 0;
  uint64_t context_save_size = 0;
  uint32_t control_stack_size = 0;
};

/// The factory receives the validated doorbell and SDMA engine ID after the
/// registry retains the VM. For compute, prepare_queue must capture the command
/// processor for xcc_id in the factory. The driver records xcc_id for debugging,
/// but create_binding receives no XCC ID and its engine_id is zero.
struct KmdQueuePlan {
  std::shared_ptr<amdgpu::QueueBindingFactory> binding_factory;
  /// Byte offset in the process/GPU doorbell slice. Absent requests any free slot.
  std::optional<uint32_t> doorbell_offset;
  uint32_t xcc_id = 0;
  uint32_t sdma_engine_id = 0;
  bool xcd_fanout = false;
};

/// Device features fixed at installation. The driver owns runtime and process checks.
struct KmdDeviceCapabilities {
  bool debugging = false;
};

/// Frontends translate planning failures to their native error codes.
enum class KmdQueuePrepareStatus : uint8_t {
  Ready,
  Invalid,
  Unsupported,
  NoDevice,
  NoSpace,
  OutOfMemory,
  Busy,
  Failed,
};

/// The driver owns process bookkeeping and user handles. The device selects
/// the binding that controls the queue until it releases all borrowed memory.
class KmdDeviceOps {
public:
  explicit KmdDeviceOps(KmdDeviceCapabilities features = {}) : capabilities(features) {}
  const KmdDeviceCapabilities capabilities;

  virtual ~KmdDeviceOps() = default;
  /// Plan a queue without attaching it or accessing queue memory. Inputs are
  /// borrowed for this call. The doorbell is unassigned. SDMA requests offer
  /// a default factory with the driver's memory and cache services.
  /// engine_id is the first eligible SDMA engine or the required explicit engine.
  /// ordinal is a placement hint for AQL and the required XCC for native PM4.
  /// Only Ready yields a usable plan. The registry owns admission and rollback.
  [[nodiscard]] virtual KmdQueuePrepareStatus
  prepare_queue(const amdgpu::QueueRegistrationRequest &request,
                const KmdQueueProperties &properties, uint32_t ordinal, KmdQueuePlan &plan) = 0;
};
std::shared_ptr<KmdDeviceOps> make_functional_kmd_device_ops(SoC &soc);
} // namespace kmd
} // namespace rocjitsu
