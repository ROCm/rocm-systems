// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>

namespace rocjitsu::amdgpu {

struct Pm4RingCheckpoint;

/// @brief Outcome of a write through the owning user-config register model.
enum class Pm4RegisterWriteStatus : uint8_t {
  Complete, ///< The register effect occurred; packet processing may continue.
  Blocked,  ///< No effect occurred; retry the same packet later.
  Faulted,  ///< No effect occurred; cancel the queue after a register-access failure.
  Rejected, ///< No effect occurred; cancel the queue for an unsupported write.
};

/// @brief Payload decoders supplied by the device that owns a privileged queue.
struct Pm4KernelPacketFormat {
  std::optional<uint16_t> (*invalidate_pasid)(std::span<const uint32_t>);
  bool (*accepts_resources)(std::span<const uint32_t>);
};

/// @brief Register accesses restricted to the kernel interface queue.
/// @details The device must authorize the addressed register and the direction.
class Pm4KernelInterface {
public:
  explicit Pm4KernelInterface(const Pm4KernelPacketFormat &format) : packets(format) {}
  const Pm4KernelPacketFormat &packets;

  virtual ~Pm4KernelInterface() = default;
  [[nodiscard]] virtual bool invalidate_tlbs(uint16_t pasid) = 0;
  [[nodiscard]] virtual bool write_register(uint32_t dword, uint32_t value) = 0;
  [[nodiscard]] virtual bool read_register(uint32_t dword, uint32_t &value) = 0;
};

/// @brief Optional register-model services copied into each CP-owned PM4 queue.
/// @details Captured objects must outlive every queue that holds these callbacks.
class Pm4PacketCallbacks {
public:
  /// @brief Apply one SET_UCONFIG_REG write through the owning register model.
  /// @details Non-complete outcomes must mean that no register effect occurred.
  /// register_dword is an absolute register dword index (0xc000 plus the packet
  /// offset); value is the 32-bit register value. A native ring requires this
  /// callback for SET_UCONFIG_REG. A submission queue may omit it and use its
  /// local user-config register state.
  std::function<Pm4RegisterWriteStatus(uint64_t register_dword, uint32_t value)>
      write_uconfig_register;
  /// Mirror a successful native ring cursor writeback into its HQD bank.
  std::function<void(uint32_t)> publish_read_pointer{};
  /// @brief Privileged packets are only available on the register-programmed KIQ.
  Pm4KernelInterface *kernel_interface = nullptr;
  /// Direct KFD queue context shared with the next binding of the same MQD.
  std::shared_ptr<Pm4RingCheckpoint> ring_checkpoint{};
};

} // namespace rocjitsu::amdgpu
