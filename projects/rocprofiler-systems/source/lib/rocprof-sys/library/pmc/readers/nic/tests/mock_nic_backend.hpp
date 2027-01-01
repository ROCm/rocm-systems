// Copyright (c) Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "backends/amd_smi/backend.hpp"
#include "backends/amd_smi/nic_types.hpp"

#include <gmock/gmock.h>

#include <cstdint>
#include <vector>

namespace rocprofsys::backends::amd_smi::testing
{

/**
 * @brief Mock NIC backend for unit testing device.hpp without AMD SMI.
 *
 * Provides the same interface as nic_backend but with zero AMD SMI dependency.
 * Methods throw std::runtime_error to simulate AMD SMI failures.
 */
struct mock_nic_backend
{
    MOCK_METHOD(nic::asic_info, get_nic_asic_info, (), (const));
    MOCK_METHOD(nic::pci_address, get_nic_pci_address, (), (const));
    MOCK_METHOD(nic::port_info, get_nic_port_info, (), (const));
    MOCK_METHOD(nic::rdma_info, get_nic_rdma_info, (), (const));
    MOCK_METHOD(std::vector<nic::stat_entry>, get_nic_rdma_port_statistics,
                (std::uint8_t rdma_port_idx), (const));
};

/**
 * @brief A PCI address no other test NIC in this binary has.
 *
 * The agent manager is process-wide, and a NIC keeps an existing agent when its PCI
 * address matches one. Every test NIC of every test file must therefore draw from this
 * one counter: counters of their own would hand out the same addresses and let one
 * file's NICs adopt another file's agents.
 */
[[nodiscard]] inline nic::pci_address
unique_pci_address()
{
    static std::uint32_t s_location_id = 0;
    return nic::pci_address{ .domain = 0, .location_id = ++s_location_id };
}

}  // namespace rocprofsys::backends::amd_smi::testing
