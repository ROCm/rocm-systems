// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace rocjitsu::test {

/// @brief A client connection to a vfio-user server.
class VfioUserClient {
public:
  VfioUserClient() = default;
  VfioUserClient(const VfioUserClient &) = delete;
  VfioUserClient &operator=(const VfioUserClient &) = delete;
  /// @brief Close the connection, if one is open.
  ~VfioUserClient();

  /// @brief Connect to @p socket_path and negotiate a protocol version.
  /// @param[in] socket_path Filesystem path of the server's AF_UNIX socket.
  /// @retval true The server accepted the connection and the version handshake.
  [[nodiscard]] bool connect(const std::string &socket_path);
  /// @brief Bound a pending protocol request on this connected test socket.
  /// @details Set before launching a request on another thread. The socket's
  /// send and receive calls return failure if the server does not make progress.
  [[nodiscard]] bool set_io_timeout(std::chrono::seconds timeout);

  /// @brief Read the number of regions and interrupts the device advertises.
  /// @param[out] region_count Regions reported.
  /// @param[out] irq_count Interrupt types reported.
  [[nodiscard]] bool device_info(uint32_t &region_count, uint32_t &irq_count);

  /// @brief Arm one vector of @p index to signal @p fd.
  /// @details The descriptor travels with the message, which is the only way
  /// the server can signal a client it shares no memory with.
  /// @param[in] index VFIO interrupt index, e.g. VFIO_PCI_MSIX_IRQ_INDEX.
  /// @param[in] fd Eventfd to signal, or -1 to disconnect this vector.
  /// @retval false The server refused the request.
  [[nodiscard]] bool arm_irq(uint32_t index, int fd);

  /// @brief Read from a device region.
  /// @param[in] region Region index; the configuration space has its own index.
  /// @param[in] offset Byte offset within the region.
  /// @param[out] into Buffer to fill; its size is the access width.
  /// @retval false The server refused the access.
  [[nodiscard]] bool region_read(uint32_t region, uint64_t offset, std::span<std::byte> into);

  /// @brief Write to a device region.
  /// @param[in] region Region index.
  /// @param[in] offset Byte offset within the region.
  /// @param[in] from Bytes to write; their size is the access width.
  /// @retval false The server refused the access.
  [[nodiscard]] bool region_write(uint32_t region, uint64_t offset,
                                  std::span<const std::byte> from);

  /// @brief Share a memory window with the device.
  /// @param[in] iova Guest-physical base address to advertise.
  /// @param[in] size Window length in bytes.
  /// @param[in] fd Descriptor backing the window, or negative to share it
  ///               without one. The request still succeeds -- the protocol has
  ///               no way to refuse it -- but the transport keeps such a window
  ///               away from the device, so a true return does not mean the
  ///               device can reach it.
  /// @param[in] fd_offset Offset into @p fd of the window base.
  [[nodiscard]] bool dma_map(uint64_t iova, uint64_t size, int fd, uint64_t fd_offset,
                             bool writable = true);

  /// @brief Withdraw a previously shared window.
  /// @param[in] iova Guest-physical base address of the window.
  /// @param[in] size Window length in bytes.
  [[nodiscard]] bool dma_unmap(uint64_t iova, uint64_t size);

  [[nodiscard]] bool device_reset();

private:
  [[nodiscard]] bool set_irqs(uint32_t index, uint32_t flags, uint32_t count, int fd);
  [[nodiscard]] bool send(uint16_t command, std::span<const std::byte> payload, int fd);
  [[nodiscard]] bool receive(std::vector<std::byte> &payload);
  [[nodiscard]] bool request(uint16_t command, std::span<const std::byte> payload, int fd,
                             std::vector<std::byte> &reply);

  /// @brief Close the socket if open and mark it closed. Idempotent.
  /// @details Failure paths call this so a retried connect does not leak one
  /// descriptor per attempt.
  void close_socket();

  int socket_ = -1;
  uint16_t next_message_id_ = 1;
};

} // namespace rocjitsu::test
