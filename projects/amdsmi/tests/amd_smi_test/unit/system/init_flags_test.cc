// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <ios>

#include "amd_smi/amdsmi.h"
#include "amd_smi/impl/amd_smi_test_flags.h"
#include "amd_smi/impl/amd_smi_utils.h"

namespace {

bool LibraryInitialized() {
  uint32_t count = 0;
  return amdsmi_get_socket_handles(&count, nullptr) != AMDSMI_STATUS_NOT_INIT;
}

// Leaves no reference for later tests in this process, even when an expectation failed.
void ShutDownFully() {
  while (LibraryInitialized()) {
    amdsmi_shut_down();
  }
}

TEST(SystemUnit, InitRejectsZeroAndUndefinedFlags) {
  ASSERT_FALSE(LibraryInitialized());
  for (const uint64_t flags :
       {uint64_t{0}, uint64_t{1} << 5, uint64_t{1} << 31, uint64_t{1} << 32, uint64_t{1} << 63,
        uint64_t{0xFFFFFFFE}, static_cast<uint64_t>(AMDSMI_INIT_AMD_GPUS) | uint64_t{1} << 5,
        uint64_t{0xFFFFFFFF} | AMD_SMI_INIT_FLAG_RESRV_TEST1}) {
    EXPECT_EQ(amdsmi_init(flags), AMDSMI_STATUS_INVAL) << "flags 0x" << std::hex << flags;
    EXPECT_FALSE(LibraryInitialized()) << "flags 0x" << std::hex << flags;
    ShutDownFully();
  }
}

TEST(SystemUnit, InitRejectedWhileInitializedTakesNoReference) {
  ASSERT_FALSE(LibraryInitialized());
  ASSERT_EQ(amdsmi_init(AMD_SMI_INIT_FLAG_NO_DISCOVERY), AMDSMI_STATUS_SUCCESS);

  EXPECT_EQ(amdsmi_init(0), AMDSMI_STATUS_INVAL);
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  EXPECT_FALSE(LibraryInitialized());
  ShutDownFully();
}

TEST(SystemUnit, InitAcceptsBothAllProcessorsEncodingsWhenInitialized) {
  ASSERT_FALSE(LibraryInitialized());
  ASSERT_EQ(amdsmi_init(AMD_SMI_INIT_FLAG_NO_DISCOVERY), AMDSMI_STATUS_SUCCESS);

  // Already initialized, so these take a reference without discovering hardware.
  EXPECT_EQ(amdsmi_init(AMDSMI_INIT_ALL_PROCESSORS), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(amdsmi_init(~uint64_t{0}), AMDSMI_STATUS_SUCCESS);

  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  EXPECT_TRUE(LibraryInitialized());
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  EXPECT_FALSE(LibraryInitialized());
  ShutDownFully();
}

TEST(SystemUnit, InitAcceptsEachDefinedFlagWhenInitialized) {
  ASSERT_FALSE(LibraryInitialized());
  ASSERT_EQ(amdsmi_init(AMD_SMI_INIT_FLAG_NO_DISCOVERY), AMDSMI_STATUS_SUCCESS);

  // Already initialized, so these take a reference without discovering hardware.
  const std::initializer_list<uint64_t> accepted = {
      AMDSMI_INIT_AMD_CPUS,
      AMDSMI_INIT_AMD_GPUS,
      AMDSMI_INIT_NON_AMD_CPUS,
      AMDSMI_INIT_NON_AMD_GPUS,
      AMDSMI_INIT_AMD_NICS,
      AMD_SMI_INIT_FLAG_RESRV_TEST1,
      static_cast<uint64_t>(AMDSMI_INIT_AMD_GPUS | AMDSMI_INIT_AMD_CPUS | AMDSMI_INIT_AMD_NICS)};
  for (const uint64_t flags : accepted) {
    EXPECT_EQ(amdsmi_init(flags), AMDSMI_STATUS_SUCCESS) << "flags 0x" << std::hex << flags;
  }

  for (size_t i = 0; i < accepted.size(); ++i) {
    EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  }
  EXPECT_TRUE(LibraryInitialized());
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  EXPECT_FALSE(LibraryInitialized());
  ShutDownFully();
}

TEST(SystemUnit, InitFlagsValidAcceptsOnlyDefinedBits) {
  const uint64_t defined_bits =
      static_cast<uint64_t>(AMDSMI_INIT_AMD_CPUS | AMDSMI_INIT_AMD_GPUS | AMDSMI_INIT_NON_AMD_CPUS |
                            AMDSMI_INIT_NON_AMD_GPUS | AMDSMI_INIT_AMD_NICS) |
      AMD_SMI_INIT_FLAG_RESRV_TEST1 | AMD_SMI_INIT_FLAG_NO_DISCOVERY;
  for (unsigned bit = 0; bit < 64; ++bit) {
    const uint64_t flags = uint64_t{1} << bit;
    EXPECT_EQ(smi_init_flags_are_valid(flags), (flags & defined_bits) != 0)
        << "flags 0x" << std::hex << flags;
  }
  for (const uint64_t flags : {uint64_t{0xFFFFFFFF}, ~uint64_t{0}, defined_bits,
                               static_cast<uint64_t>(AMDSMI_INIT_AMD_APUS)}) {
    EXPECT_TRUE(smi_init_flags_are_valid(flags)) << "flags 0x" << std::hex << flags;
  }
  for (const uint64_t flags : {uint64_t{0}, uint64_t{0xFFFFFFFE}, uint64_t{0x1FFFFFFFF},
                               defined_bits | uint64_t{1} << 5}) {
    EXPECT_FALSE(smi_init_flags_are_valid(flags)) << "flags 0x" << std::hex << flags;
  }
}

TEST(SystemUnit, InitNoDiscoveryFlagSucceedsWithNoSockets) {
  ASSERT_FALSE(LibraryInitialized());
  ASSERT_EQ(amdsmi_init(AMD_SMI_INIT_FLAG_NO_DISCOVERY), AMDSMI_STATUS_SUCCESS);

  uint32_t sockets = 99;
  EXPECT_EQ(amdsmi_get_socket_handles(&sockets, nullptr), AMDSMI_STATUS_SUCCESS);
  EXPECT_EQ(sockets, 0u);
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  ShutDownFully();
}

}  // namespace
