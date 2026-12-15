// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "amd_smi/amdsmi.h"

namespace {

// The status name, so a failed expectation reads "got AMDSMI_STATUS_SUCCESS", not "got 0".
std::string Name(amdsmi_status_t status) {
  const char* text = nullptr;
  amdsmi_status_code_to_string(status, &text);
  return text != nullptr ? std::string(text).substr(0, std::string(text).find(':'))
                         : std::to_string(status);
}

struct SessionHandles {
  std::vector<amdsmi_socket_handle> sockets;
  std::vector<amdsmi_processor_handle> processors;
};

SessionHandles ListHandles() {
  SessionHandles handles;
  uint32_t socket_count = 0;
  EXPECT_EQ(amdsmi_get_socket_handles(&socket_count, nullptr), AMDSMI_STATUS_SUCCESS);
  handles.sockets.resize(socket_count);
  EXPECT_EQ(amdsmi_get_socket_handles(&socket_count, handles.sockets.data()),
            AMDSMI_STATUS_SUCCESS);
  handles.sockets.resize(socket_count);
  for (auto socket : handles.sockets) {
    uint32_t processor_count = 0;
    EXPECT_EQ(amdsmi_get_processor_handles(socket, &processor_count, nullptr),
              AMDSMI_STATUS_SUCCESS);
    std::vector<amdsmi_processor_handle> processors(processor_count);
    EXPECT_EQ(amdsmi_get_processor_handles(socket, &processor_count, processors.data()),
              AMDSMI_STATUS_SUCCESS);
    processors.resize(processor_count);
    handles.processors.insert(handles.processors.end(), processors.begin(), processors.end());
  }
  return handles;
}

template <typename Handle>
bool Contains(const std::vector<Handle>& handles, Handle handle) {
  return std::find(handles.begin(), handles.end(), handle) != handles.end();
}

TEST(SystemFunctionalReadOnly, HandlesFromEarlierSessionAreRejected) {
  if (amdsmi_init(AMDSMI_INIT_AMD_GPUS) != AMDSMI_STATUS_SUCCESS) {
    GTEST_SKIP() << "needs a host with a GPU";
  }
  const SessionHandles old_session = ListHandles();
  ASSERT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
  if (old_session.processors.empty()) {
    GTEST_SKIP() << "no GPU found";
  }

  uint32_t socket_count = 0;
  ASSERT_EQ(amdsmi_get_socket_handles(&socket_count, nullptr), AMDSMI_STATUS_NOT_INIT)
      << "another amdsmi_init() reference is open, so the shutdown above was not the final one";

  ASSERT_EQ(amdsmi_init(AMDSMI_INIT_AMD_GPUS), AMDSMI_STATUS_SUCCESS);
  const SessionHandles new_session = ListHandles();

  amdsmi_asic_info_t asic_info = {};
  amdsmi_topology_nearest_t nearest = {};
  for (auto handle : old_session.processors) {
    EXPECT_FALSE(Contains(new_session.processors, handle))
        << "old processor handle " << handle << " was issued again";
    amdsmi_status_t status = amdsmi_get_gpu_asic_info(handle, &asic_info);
    EXPECT_EQ(status, AMDSMI_STATUS_NOT_FOUND)
        << "amdsmi_get_gpu_asic_info(old " << handle << "): expected AMDSMI_STATUS_NOT_FOUND, got "
        << Name(status);
    status = amdsmi_get_link_topology_nearest(handle, AMDSMI_LINK_TYPE_PCIE, &nearest);
    EXPECT_EQ(status, AMDSMI_STATUS_NOT_FOUND)
        << "amdsmi_get_link_topology_nearest(old " << handle
        << "): expected AMDSMI_STATUS_NOT_FOUND, got " << Name(status);
  }
  char name[AMDSMI_MAX_STRING_LENGTH] = {};
  for (auto handle : old_session.sockets) {
    EXPECT_FALSE(Contains(new_session.sockets, handle))
        << "old socket handle " << handle << " was issued again";
    const amdsmi_status_t status = amdsmi_get_socket_info(handle, sizeof(name), name);
    EXPECT_EQ(status, AMDSMI_STATUS_INVAL)
        << "amdsmi_get_socket_info(old " << handle << "): expected AMDSMI_STATUS_INVAL, got "
        << Name(status);
  }
  amdsmi_processor_type_t type = AMDSMI_PROCESSOR_TYPE_UNKNOWN;
  for (auto handle : new_session.processors) {
    amdsmi_status_t status = amdsmi_get_socket_info(handle, sizeof(name), name);
    EXPECT_EQ(status, AMDSMI_STATUS_INVAL)
        << "amdsmi_get_socket_info(processor " << handle << "): expected AMDSMI_STATUS_INVAL, got "
        << Name(status);
    status = amdsmi_get_processor_type(handle, &type);
    EXPECT_EQ(status, AMDSMI_STATUS_SUCCESS)
        << "amdsmi_get_processor_type(new " << handle << "): expected AMDSMI_STATUS_SUCCESS, got "
        << Name(status);
  }
  EXPECT_EQ(amdsmi_shut_down(), AMDSMI_STATUS_SUCCESS);
}

}  // namespace
