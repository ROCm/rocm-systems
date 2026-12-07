// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace rocprofsys::backends::amd_smi::nic
{

/**
 * @brief NIC ASIC identification info.
 *
 * Holds only what AMD SMI reports without root. The product name, part number and
 * serial number of amdsmi_nic_asic_info_t come from the PCI VPD node, which is
 * readable by root alone, so a profiled run would read "N/A" for all three.
 */
struct asic_info
{
    std::string   vendor_name;
    std::uint16_t device_id = 0;  ///< PCI device id, as GPU and CPU agents report
};

/**
 * @brief NIC port identification info.
 */
struct port_info
{
    std::string device_name;
};

/**
 * @brief PCI address of a NIC, encoded as agent::domain and agent::location_id are.
 */
struct pci_address
{
    std::uint32_t domain      = 0;
    std::uint32_t location_id = 0;  ///< common::pci_location_id(bus, device, function)
};

/**
 * @brief One RDMA port of a NIC, addressed by AMD SMI's flat RDMA port index.
 */
struct rdma_port
{
    std::uint32_t index = 0;        ///< flat index for read_nic_rdma_port_statistics()
    std::string   rdma_device;      ///< e.g. "rocep86s0"; can change across reboots
    std::uint8_t  port_number = 0;  ///< driver port number (sysfs ports/<n>)
    std::string   netdev;
};

/**
 * @brief RDMA ports of a NIC, in AMD SMI's flat RDMA port order.
 */
struct rdma_info
{
    std::vector<rdma_port> ports;
};

/**
 * @brief One counter of an RDMA port read.
 *
 * @c name points into the buffer of the device that made the read and is valid until
 * that device reads again.
 */
struct stat_view
{
    std::string_view name;
    std::uint64_t    value = 0;
};

}  // namespace rocprofsys::backends::amd_smi::nic
