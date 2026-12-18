// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "hw_topology_read.h"

#include <gtest/gtest.h>

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "amd_smi/amdsmi.h"
#include "test_common.h"

// Match the published host ABI.
static_assert(sizeof(amdsmi_link_topology_t) == 64,
              "amdsmi_link_topology_t must remain 64 bytes to match the published ABI");
static_assert(offsetof(amdsmi_link_topology_t, weight) == 0,
              "amdsmi_link_topology_t: weight offset mismatch");
static_assert(offsetof(amdsmi_link_topology_t, link_status) == 8,
              "amdsmi_link_topology_t: link_status offset mismatch");
static_assert(offsetof(amdsmi_link_topology_t, link_type) == 12,
              "amdsmi_link_topology_t: link_type offset mismatch");
static_assert(offsetof(amdsmi_link_topology_t, num_hops) == 16,
              "amdsmi_link_topology_t: num_hops offset mismatch");
static_assert(offsetof(amdsmi_link_topology_t, fb_sharing) == 17,
              "amdsmi_link_topology_t: fb_sharing offset mismatch");
static_assert(offsetof(amdsmi_link_topology_t, reserved) == 20,
              "amdsmi_link_topology_t: reserved offset mismatch");

typedef struct {
  std::string type;
  amdsmi_link_type_t link_type;
  uint64_t hops;
  uint64_t weight;
  bool accessible;
  amdsmi_p2p_capability_t cap;
} gpu_link_t;

TestHWTopologyRead::TestHWTopologyRead() : TestBase() {
  set_title("AMDSMI Hardware Topology Read Test");
  set_description("This test verifies that Hardware Topology can be read properly.");
}

TestHWTopologyRead::~TestHWTopologyRead(void) {}

void TestHWTopologyRead::SetUp(void) {
  TestBase::SetUp();

  return;
}

void TestHWTopologyRead::DisplayTestInfo(void) { TestBase::DisplayTestInfo(); }

void TestHWTopologyRead::DisplayResults(void) const {
  TestBase::DisplayResults();
  return;
}

void TestHWTopologyRead::Close() {
  // This will close handles opened within amdsmitst utility calls and call
  // amdsmi_shut_down(), so it should be done after other cleanup
  TestBase::Close();
}

void TestHWTopologyRead::Run(void) {
  amdsmi_status_t err;
  uint32_t i, j;

  TestBase::Run();
  PRINT_VERBOSITY();
  if (setup_failed_) {
    IF_VERB(STANDARD) { std::cout << "** SetUp Failed for this test. Skipping.**" << std::endl; }
    return;
  }

  uint32_t num_devices = num_monitor_devs();

  // Null output pointers must be rejected regardless of topology, except the optional hop count.
  if (num_devices > 0) {
    EXPECT_EQ(amdsmi_get_link_topology(processor_handles_[0], processor_handles_[0], nullptr),
              AMDSMI_STATUS_INVAL);
    amdsmi_link_type_t null_type;
    amdsmi_p2p_capability_t null_cap;
    uint64_t null_hops;
    // The hop count is optional: leaving it out must change neither the status nor the type.
    amdsmi_link_type_t type_with_hops;
    uint64_t hops_with_type;
    const auto with_hops_status = amdsmi_topo_get_link_type(
        processor_handles_[0], processor_handles_[0], &hops_with_type, &type_with_hops);
    const auto null_hops_status = amdsmi_topo_get_link_type(
        processor_handles_[0], processor_handles_[0], nullptr, &null_type);
    EXPECT_EQ(null_hops_status, with_hops_status);
    if (null_hops_status == AMDSMI_STATUS_SUCCESS) {
      EXPECT_EQ(null_type, type_with_hops);
    }
    // A GPU to itself is INTERNAL with no hops and no weight.
    EXPECT_EQ(with_hops_status, AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(type_with_hops, AMDSMI_LINK_TYPE_INTERNAL);
    EXPECT_EQ(hops_with_type, 0u);
    uint64_t self_weight = UINT64_MAX;
    const auto self_weight_status =
        amdsmi_topo_get_link_weight(processor_handles_[0], processor_handles_[0], &self_weight);
    EXPECT_EQ(self_weight_status, AMDSMI_STATUS_SUCCESS);
    EXPECT_EQ(self_weight, 0u);
    ASSERT_EQ(amdsmi_topo_get_link_type(processor_handles_[0], processor_handles_[0], &null_hops,
                                        nullptr),
              AMDSMI_STATUS_INVAL);
    ASSERT_EQ(amdsmi_topo_get_p2p_status(processor_handles_[0], processor_handles_[0], nullptr,
                                         &null_cap),
              AMDSMI_STATUS_INVAL);
    ASSERT_EQ(amdsmi_topo_get_p2p_status(processor_handles_[0], processor_handles_[0], &null_type,
                                         nullptr),
              AMDSMI_STATUS_INVAL);
  }

  for (uint32_t src = 0; src < num_devices; ++src) {
    for (uint32_t type = AMDSMI_LINK_TYPE_INTERNAL; type <= AMDSMI_LINK_TYPE_UNKNOWN; ++type) {
      amdsmi_topology_nearest_t nearest{};
      const auto link_type = static_cast<amdsmi_link_type_t>(type);
      err = amdsmi_get_link_topology_nearest(processor_handles_[src], link_type, &nearest);
      if (err == AMDSMI_STATUS_NOT_SUPPORTED) continue;
      ASSERT_EQ(err, AMDSMI_STATUS_SUCCESS);
      ASSERT_LE(nearest.count, AMDSMI_MAX_DEVICES * AMDSMI_MAX_NUM_XCP);

      std::pair<uint64_t, uint64_t> previous{0, 0};
      for (uint32_t peer = 0; peer < nearest.count; ++peer) {
        SCOPED_TRACE(::testing::Message() << src << ":" << type << ":" << peer);
        uint64_t hops = 0, weight = 0;
        amdsmi_link_type_t actual_type = AMDSMI_LINK_TYPE_UNKNOWN;
        ASSERT_EQ(amdsmi_topo_get_link_type(processor_handles_[src], nearest.processor_list[peer],
                                            &hops, &actual_type),
                  AMDSMI_STATUS_SUCCESS);
        EXPECT_EQ(actual_type, link_type);
        ASSERT_EQ(amdsmi_topo_get_link_weight(processor_handles_[src], nearest.processor_list[peer],
                                              &weight),
                  AMDSMI_STATUS_SUCCESS);
        const auto current = std::make_pair(hops, weight);
        EXPECT_LE(previous, current);
        previous = current;
      }
    }
  }

  // gpu_link_t gpu_links[num_devices][num_devices];
  std::vector<std::vector<gpu_link_t>> gpu_links(num_devices, std::vector<gpu_link_t>(num_devices));
  // uint32_t numa_numbers[num_devices];
  std::vector<uint32_t> numa_numbers(num_devices);

  for (uint32_t dv_ind = 0; dv_ind < num_devices; ++dv_ind) {
    amdsmi_processor_handle dev_handle = processor_handles_[dv_ind];
    DISPLAY_AMDSMI_API("amdsmi_topo_get_numa_node_number", "gpu=" + std::to_string(dv_ind),
                       VERB(STANDARD));
    err = amdsmi_topo_get_numa_node_number(dev_handle, &numa_numbers[dv_ind]);
    DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
    if (err != AMDSMI_STATUS_SUCCESS) {
      if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
        return;
      } else {
        CHK_ERR_ASRT(err)
      }
    }
  }

  for (uint32_t dv_ind_src = 0; dv_ind_src < num_devices; dv_ind_src++) {
    for (uint32_t dv_ind_dst = 0; dv_ind_dst < num_devices; dv_ind_dst++) {
      if (dv_ind_src == dv_ind_dst) {
        gpu_links[dv_ind_src][dv_ind_dst].type = "X";
        gpu_links[dv_ind_src][dv_ind_dst].link_type = AMDSMI_LINK_TYPE_INTERNAL;
        gpu_links[dv_ind_src][dv_ind_dst].hops = 0;
        gpu_links[dv_ind_src][dv_ind_dst].weight = 0;
        gpu_links[dv_ind_src][dv_ind_dst].accessible = true;
        gpu_links[dv_ind_src][dv_ind_dst].cap = {UINT8_MAX, UINT8_MAX, UINT8_MAX, UINT8_MAX,
                                                 UINT8_MAX};

        amdsmi_link_topology_t self_topology = {};
        DISPLAY_AMDSMI_API("amdsmi_get_link_topology",
                           "gpu=" + std::to_string(dv_ind_src) + "," + std::to_string(dv_ind_dst),
                           VERB(STANDARD));
        err = amdsmi_get_link_topology(processor_handles_[dv_ind_src],
                                       processor_handles_[dv_ind_dst], &self_topology);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        if (err != AMDSMI_STATUS_SUCCESS) {
          if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
            // Keep the existing component topology coverage running.
            continue;
          } else {
            CHK_ERR_ASRT(err)
          }
        } else {
          EXPECT_EQ(self_topology.link_type, AMDSMI_LINK_TYPE_INTERNAL);
          EXPECT_EQ(self_topology.link_status, AMDSMI_LINK_STATUS_ENABLED);
          EXPECT_EQ(self_topology.num_hops, 0);
          EXPECT_EQ(self_topology.weight, static_cast<uint64_t>(0));
          EXPECT_EQ(self_topology.fb_sharing, 1);
        }
      } else {
        amdsmi_link_type_t type;
        DISPLAY_AMDSMI_API("amdsmi_topo_get_link_type",
                           "gpu=" + std::to_string(dv_ind_src) + "," + std::to_string(dv_ind_dst),
                           VERB(STANDARD));
        err = amdsmi_topo_get_link_type(processor_handles_[dv_ind_src],
                                        processor_handles_[dv_ind_dst],
                                        &gpu_links[dv_ind_src][dv_ind_dst].hops, &type);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        if (err != AMDSMI_STATUS_SUCCESS) {
          if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
            return;
          } else {
            CHK_ERR_ASRT(err)
          }
        } else {
          gpu_links[dv_ind_src][dv_ind_dst].link_type = type;
          switch (type) {
            case AMDSMI_LINK_TYPE_PCIE:
              gpu_links[dv_ind_src][dv_ind_dst].type = "PCIE";
              break;

            case AMDSMI_LINK_TYPE_XGMI:
              gpu_links[dv_ind_src][dv_ind_dst].type = "XGMI";
              break;

            default:
              gpu_links[dv_ind_src][dv_ind_dst].type = "XXXX";
              IF_VERB(STANDARD) {
                std::cout << "\t**Invalid LINK type. type=" << type << std::endl;
              }
          }
        }
        DISPLAY_AMDSMI_API("amdsmi_topo_get_p2p_status",
                           "gpu=" + std::to_string(dv_ind_src) + "," + std::to_string(dv_ind_dst),
                           VERB(STANDARD));
        err = amdsmi_topo_get_p2p_status(processor_handles_[dv_ind_src],
                                         processor_handles_[dv_ind_dst], &type,
                                         &gpu_links[dv_ind_src][dv_ind_dst].cap);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        if (err != AMDSMI_STATUS_SUCCESS) {
          if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
            return;
          } else {
            CHK_ERR_ASRT(err)
          }
        } else {
          switch (type) {
            case AMDSMI_LINK_TYPE_PCIE:
            case AMDSMI_LINK_TYPE_XGMI:
              // Do nothing, the type is printed by the previous test for amdsmi_topo_get_link_type
              break;
            default:
              gpu_links[dv_ind_src][dv_ind_dst].type = "XXXX";
              IF_VERB(STANDARD) {
                std::cout << "\t**Invalid LINK type. type=" << type << std::endl;
              }
          }
        }
        DISPLAY_AMDSMI_API("amdsmi_topo_get_link_weight",
                           "gpu=" + std::to_string(dv_ind_src) + "," + std::to_string(dv_ind_dst),
                           VERB(STANDARD));
        err = amdsmi_topo_get_link_weight(processor_handles_[dv_ind_src],
                                          processor_handles_[dv_ind_dst],
                                          &gpu_links[dv_ind_src][dv_ind_dst].weight);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        if (err != AMDSMI_STATUS_SUCCESS) {
          if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
            return;
          } else {
            CHK_ERR_ASRT(err)
          }
        }
        DISPLAY_AMDSMI_API("amdsmi_is_P2P_accessible",
                           "gpu=" + std::to_string(dv_ind_src) + "," + std::to_string(dv_ind_dst),
                           VERB(STANDARD));
        err =
            amdsmi_is_P2P_accessible(processor_handles_[dv_ind_src], processor_handles_[dv_ind_dst],
                                     &gpu_links[dv_ind_src][dv_ind_dst].accessible);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        if (err != AMDSMI_STATUS_SUCCESS) {
          if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
            return;
          } else {
            CHK_ERR_ASRT(err)
          }
        }

        // Compare the unified result with the component queries.
        amdsmi_link_topology_t topology = {};
        DISPLAY_AMDSMI_API("amdsmi_get_link_topology",
                           "gpu=" + std::to_string(dv_ind_src) + "," + std::to_string(dv_ind_dst),
                           VERB(STANDARD));
        err = amdsmi_get_link_topology(processor_handles_[dv_ind_src],
                                       processor_handles_[dv_ind_dst], &topology);
        DISPLAY_AMDSMI_STATUS(VERB(STANDARD), __FILE__, __LINE__, err, AMDSMI_STATUS_SUCCESS);
        if (err != AMDSMI_STATUS_SUCCESS) {
          if (err == AMDSMI_STATUS_NOT_SUPPORTED) {
            // Skip only this unified query, not the remaining topology tests.
            continue;
          } else {
            CHK_ERR_ASRT(err)
          }
        } else {
          const gpu_link_t& link = gpu_links[dv_ind_src][dv_ind_dst];
          EXPECT_EQ(topology.weight, link.weight);
          EXPECT_EQ(topology.link_type, link.link_type);
          EXPECT_EQ(topology.num_hops, link.hops > 255 ? 255 : static_cast<uint8_t>(link.hops));
          EXPECT_EQ(topology.fb_sharing, link.accessible ? 1 : 0);
          // Current peer queries resolve only PCIe or xGMI.
          EXPECT_TRUE(topology.link_type == AMDSMI_LINK_TYPE_PCIE ||
                      topology.link_type == AMDSMI_LINK_TYPE_XGMI);
          EXPECT_EQ(topology.link_status, AMDSMI_LINK_STATUS_ENABLED);
        }
      }
    }
  }

  IF_NVERB(STANDARD) { return; }

  std::cout << "**NUMA node number of GPUs**" << std::endl;
  std::cout << std::setw(12) << std::left << "GPU#";
  std::cout << "NUMA node number";
  std::cout << std::endl;
  for (i = 0; i < num_devices; ++i) {
    std::cout << std::setw(12) << std::left << i;
    std::cout << numa_numbers[i];
    std::cout << std::endl;
  }
  std::cout << std::endl;
  std::cout << std::endl;

  std::string tmp;
  std::cout << "**Type between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;

  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
      } else {
        std::cout << std::setw(12) << std::left << gpu_links[i][j].type;
      }
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**Hops between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;

  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
      } else {
        std::cout << std::setw(12) << std::left << gpu_links[i][j].hops;
      }
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**Weight between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;

  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
      } else {
        std::cout << std::setw(12) << std::left << gpu_links[i][j].weight;
      }
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**Access between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;
  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      std::cout << std::boolalpha;
      std::cout << std::setw(12) << std::left << gpu_links[i][j].accessible;
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**Cache coherency between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;
  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
        continue;
      }

      if (gpu_links[i][j].cap.is_iolink_coherent == UINT8_MAX) {
        std::cout << std::setw(12) << std::left << "N/A";
        continue;
      }

      std::cout << std::setw(12) << std::left
                << (gpu_links[i][j].cap.is_iolink_coherent ? "C" : "NC");
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**Atomics between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;
  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
        continue;
      }

      if (gpu_links[i][j].cap.is_iolink_atomics_64bit == UINT8_MAX ||
          gpu_links[i][j].cap.is_iolink_atomics_32bit == UINT8_MAX) {
        std::cout << std::setw(12) << std::left << "N/A";
        continue;
      }

      tmp = gpu_links[i][j].cap.is_iolink_atomics_64bit ? "64" : "";
      if (gpu_links[i][j].cap.is_iolink_atomics_32bit) {
        if (!tmp.empty()) {
          tmp += ",";
        }
        tmp += "32";
      }
      std::cout << std::setw(12) << std::left << (tmp.empty() ? "N/A" : tmp);
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**DMA between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;
  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
        continue;
      }

      if (gpu_links[i][j].cap.is_iolink_dma == UINT8_MAX) {
        std::cout << std::setw(12) << std::left << "N/A";
        continue;
      }

      std::cout << std::boolalpha;
      std::cout << std::setw(12) << std::left
                << static_cast<bool>(gpu_links[i][j].cap.is_iolink_dma);
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::cout << "**BI-Directional between two GPUs**" << std::endl;
  std::cout << "      ";
  for (i = 0; i < num_devices; ++i) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(12) << std::left << tmp;
  }
  std::cout << std::endl;
  for (i = 0; i < num_devices; i++) {
    tmp = "GPU" + std::to_string(i);
    std::cout << std::setw(6) << std::left << tmp;
    for (j = 0; j < num_devices; j++) {
      if (i == j) {
        std::cout << std::setw(12) << std::left << "X";
        continue;
      }

      if (gpu_links[i][j].cap.is_iolink_dma == UINT8_MAX) {
        std::cout << std::setw(12) << std::left << "N/A";
        continue;
      }

      std::cout << std::boolalpha;
      std::cout << std::setw(12) << std::left
                << static_cast<bool>(gpu_links[i][j].cap.is_iolink_bi_directional);
    }
    std::cout << std::endl;
  }
  std::cout << std::endl;

  std::string topology_link_type_str[] = {
      "AMDSMI_LINK_TYPE_INTERNAL",       "AMDSMI_LINK_TYPE_XGMI",    "AMDSMI_LINK_TYPE_PCIE",
      "AMDSMI_LINK_TYPE_NOT_APPLICABLE", "AMDSMI_LINK_TYPE_UNKNOWN",
  };

  auto ret(amdsmi_status_t::AMDSMI_STATUS_SUCCESS);
  for (uint32_t dv_ind_src = 0; dv_ind_src < num_devices; dv_ind_src++) {
    std::cout << "** Nearest GPUs for GPU" << dv_ind_src << " **"
              << "\n";
    for (uint32_t topo_link_type = AMDSMI_LINK_TYPE_INTERNAL;
         topo_link_type <= AMDSMI_LINK_TYPE_UNKNOWN; topo_link_type++) {
      /*
       *  Note:   We should get AMDSMI_STATUS_INVAL for the first call with
       * amdsmi_topology_nearest_t = nullptr
       */
      DISPLAY_AMDSMI_API("amdsmi_get_link_topology_nearest", "", VERB(STANDARD));
      ret = amdsmi_get_link_topology_nearest(
          processor_handles_[dv_ind_src], static_cast<amdsmi_link_type_t>(topo_link_type), nullptr);
      ASSERT_EQ(ret, amdsmi_status_t::AMDSMI_STATUS_INVAL);

      /*
       *
       */
      auto topology_nearest_info = amdsmi_topology_nearest_t();
      DISPLAY_AMDSMI_API("amdsmi_get_link_topology_nearest", "", VERB(STANDARD));
      ret = amdsmi_get_link_topology_nearest(processor_handles_[dv_ind_src],
                                             static_cast<amdsmi_link_type_t>(topo_link_type),
                                             &topology_nearest_info);
      if (ret != amdsmi_status_t::AMDSMI_STATUS_SUCCESS) {
        continue;
      }

      std::cout << "Nearest GPUs found for Link Type: " << topology_link_type_str[topo_link_type]
                << "\n";
      if (topology_nearest_info.count > 0) {
        for (uint32_t k = 0; k < topology_nearest_info.count; k++) {
          amdsmi_bdf_t bdf = {};
          DISPLAY_AMDSMI_API("amdsmi_get_gpu_device_bdf", "", VERB(STANDARD));
          ret = amdsmi_get_gpu_device_bdf(topology_nearest_info.processor_list[k], &bdf);
          if (ret != AMDSMI_STATUS_SUCCESS) {
            continue;
          }

          printf("\tGPU BDF %04" PRIx64 ":%02" PRIx32 ":%02" PRIx32 ".%" PRIu32 "\n",
                 static_cast<uint64_t>(bdf.domain_number), static_cast<uint32_t>(bdf.bus_number),
                 static_cast<uint32_t>(bdf.device_number),
                 static_cast<uint32_t>(bdf.function_number));
        }
      } else {
        std::cout << "\tNot found"
                  << "\n";
      }
    }
    std::cout << "\n";
  }
}
