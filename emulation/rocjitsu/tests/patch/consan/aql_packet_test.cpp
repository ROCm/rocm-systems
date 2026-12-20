// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "aql_packet.h"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <span>

namespace rocjitsu::consan::test {
namespace {

constexpr uint16_t kInvalid = HSA_PACKET_TYPE_INVALID << HSA_PACKET_HEADER_TYPE;

// Inspect the live slot before publication, rather than racing a polling thread.
template <typename Packet> void expect_zero_body(const Packet &packet) {
  const std::span<const uint8_t> body(reinterpret_cast<const uint8_t *>(&packet) +
                                          sizeof(packet.header),
                                      sizeof(packet) - sizeof(packet.header));
  EXPECT_TRUE(std::ranges::all_of(body, [](uint8_t byte) { return byte == 0; }));
}

TEST(ConSanAqlPacket, DispatchBodyStaysInvalidUntilFinalPublication) {
  hsa_kernel_dispatch_packet_t packet;
  std::memset(&packet, 0xa5, sizeof(packet));
  packet.header = kInvalid;
  ASSERT_EQ(packet.header, kInvalid);
  clear_packet_body(packet);
  EXPECT_EQ(packet.header, kInvalid);
  expect_zero_body(packet);
  packet.setup = 1;
  packet.workgroup_size_x = 129;
  packet.kernel_object = 0x123400;
  EXPECT_EQ(packet.header, kInvalid);
  const uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                          (1u << HSA_PACKET_HEADER_BARRIER);
  publish_packet_header(packet.header, header);
  EXPECT_EQ(packet.header, header);
  EXPECT_EQ(packet.setup, 1u);
  EXPECT_EQ(packet.workgroup_size_x, 129u);
  EXPECT_EQ(packet.kernel_object, 0x123400u);
}

TEST(ConSanAqlPacket, DelayedBarrierBodyStaysInvalidUntilExplicitPublication) {
  hsa_barrier_and_packet_t packet;
  std::memset(&packet, 0xa5, sizeof(packet));
  packet.header = kInvalid;
  ASSERT_EQ(packet.header, kInvalid);
  clear_packet_body(packet);
  EXPECT_EQ(packet.header, kInvalid);
  expect_zero_body(packet);
  packet.dep_signal[0].handle = 0x1234;
  packet.completion_signal.handle = 0x5678;
  // The separate-callback control must be able to delay publication here.
  EXPECT_EQ(packet.header, kInvalid);
  const uint16_t header = HSA_PACKET_TYPE_BARRIER_AND << HSA_PACKET_HEADER_TYPE;
  publish_packet_header(packet.header, header);
  EXPECT_EQ(packet.header, header);
  EXPECT_EQ(packet.dep_signal[0].handle, 0x1234u);
  EXPECT_EQ(packet.completion_signal.handle, 0x5678u);
}

TEST(ConSanAqlPacket, ExtendedBodyCopyDoesNotPublishItsVendorSpecificZeroHeader) {
  hsa_kernel_dispatch_packet_t live;
  std::memset(&live, 0xa5, sizeof(live));
  live.header = kInvalid;
  hsa_amd_ext_kernel_dispatch_packet_t prepared = {};
  prepared.header = HSA_PACKET_TYPE_VENDOR_SPECIFIC << HSA_PACKET_HEADER_TYPE;
  prepared.amd_format = HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH;
  prepared.setup = 1;
  prepared.cluster_count_x = 4;
  prepared.cluster_size_x = 2;
  prepared.kernel_object = 0x123400;
  ASSERT_EQ(prepared.header, 0u);
  ASSERT_EQ(live.header, kInvalid);
  copy_packet_body(live, prepared);
  EXPECT_EQ(live.header, kInvalid);
  const size_t header_bytes = sizeof(live.header);
  EXPECT_EQ(std::memcmp(reinterpret_cast<const uint8_t *>(&live) + header_bytes,
                        reinterpret_cast<const uint8_t *>(&prepared) + header_bytes,
                        sizeof(live) - header_bytes),
            0);
  publish_packet_header(live.header, prepared.header);
  EXPECT_EQ(live.header, prepared.header);
}

} // namespace
} // namespace rocjitsu::consan::test
