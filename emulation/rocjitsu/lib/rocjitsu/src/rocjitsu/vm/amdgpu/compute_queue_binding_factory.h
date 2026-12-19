// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file compute_queue_binding_factory.h
/// @brief Queue binding factory for the compute command processor.

#pragma once

#include "rocjitsu/vm/amdgpu/gpu_queue_registry.h"
#include "rocjitsu/vm/amdgpu/pm4/pm4_packet_types.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace rocjitsu::amdgpu {

class CommandProcessor;
class Xcd;

/// @brief Processor binding and topology policy selected for one compute queue.
class ComputeQueueBindingPlan {
public:
  std::shared_ptr<QueueBindingFactory> factory;
  bool xcd_fanout = false;
};

/// @brief Device placement for firmware and register-programmed compute queues.
class ComputeQueueBindingProvider {
public:
  virtual ~ComputeQueueBindingProvider() = default;

  /// @brief Prepare the CP binding and ABI. The caller supplies its process
  /// identity and doorbell before publishing the request to the queue registry.
  [[nodiscard]] std::optional<QueueRegistrationRequest>
  make_compute_request(uint32_t ordinal, QueuePacketFormat format, QueueRingLayout ring,
                       Pm4PacketCallbacks callbacks);

private:
  [[nodiscard]] virtual std::optional<ComputeQueueBindingPlan>
  make_compute_plan(uint32_t ordinal, QueuePacketFormat format, Pm4PacketCallbacks callbacks) = 0;
};

/// @brief Create a reusable binding factory for compute queues owned by @p command_processor.
/// @details The factory and bindings borrow the command processor. Its owner must
/// outlive the factory and every queue binding created from it. Packet callbacks
/// are copied into each CP-owned PM4 queue and must obey their own captured
/// lifetime contracts. The factory is a lifetime/notification adapter; CP owns
/// ring, packet, retry, and cursor-publication state so semantics do not migrate
/// into MES or a PCI/VFIO transport adapter.
/// KFD supplies the fixed XCD list in logical mask order for the same lifetime.
[[nodiscard]] std::shared_ptr<QueueBindingFactory>
make_compute_queue_binding_factory(CommandProcessor &command_processor,
                                   Pm4PacketCallbacks callbacks = {},
                                   std::span<Xcd *const> xcds = {});

} // namespace rocjitsu::amdgpu
