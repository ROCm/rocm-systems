// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/// @file memory_interface.h
/// @brief Abstract byte-addressed memory controller interface.

#ifndef SIMDOJO_COMPONENTS_MEMORY_INTERFACE_H_
#define SIMDOJO_COMPONENTS_MEMORY_INTERFACE_H_

#include <cstdint>

namespace simdojo {

/// @brief Byte-addressed memory controller interface.
///
/// Implemented by memory controllers, scratchpads, and directly accessible
/// backing stores such as SparseMemory.
class MemoryInterface {
public:
  virtual ~MemoryInterface() = default;

  /// @brief Read bytes from the given address into a destination buffer.
  /// @param addr Start address to read from.
  /// @param dst Destination buffer for the read data.
  /// @param size Number of bytes to read.
  virtual void read(uint64_t addr, uint8_t *dst, uint32_t size) = 0;

  /// @brief Write bytes from a source buffer to the given address.
  /// @param addr Start address to write to.
  /// @param src Source buffer containing data to write.
  /// @param size Number of bytes to write.
  virtual void write(uint64_t addr, const uint8_t *src, uint32_t size) = 0;

  uint8_t read8(uint64_t addr) { return read_scalar<uint8_t>(addr); }
  uint16_t read16(uint64_t addr) { return read_scalar<uint16_t>(addr); }
  uint32_t read32(uint64_t addr) { return read_scalar<uint32_t>(addr); }
  uint64_t read64(uint64_t addr) { return read_scalar<uint64_t>(addr); }

  void write8(uint64_t addr, uint8_t value) { write_scalar(addr, value); }
  void write16(uint64_t addr, uint16_t value) { write_scalar(addr, value); }
  void write32(uint64_t addr, uint32_t value) { write_scalar(addr, value); }
  void write64(uint64_t addr, uint64_t value) { write_scalar(addr, value); }

private:
  template <typename Value> Value read_scalar(uint64_t addr) {
    Value value{};
    read(addr, reinterpret_cast<uint8_t *>(&value), sizeof(value));
    return value;
  }

  template <typename Value> void write_scalar(uint64_t addr, Value value) {
    write(addr, reinterpret_cast<const uint8_t *>(&value), sizeof(value));
  }
};

} // namespace simdojo

#endif // SIMDOJO_COMPONENTS_MEMORY_INTERFACE_H_
