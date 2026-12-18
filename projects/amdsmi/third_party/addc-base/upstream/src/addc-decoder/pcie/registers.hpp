// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Register-by-register decode of the capabilities that the UEFI PCI Express
// Error Section carries: the PCI Express Capability Structure (PCIe Base Spec
// 7.5.3), the DPC Extended Capability (7.9.14) and the Flit Logging Extended
// Capability (7.7.8).
//
// Every decoder returns an object with a "registers" array. Each register is
//   {"register", "value", "fields": [{"field", "bits", "value", "decode"?,
//    "valid"?}], "note"?}
// "decode" is present when the field value has a meaning to print, and
// "valid": false marks a field that the spec says is not valid in this state.
#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <span>

namespace addc::decoder::pcie
{

// PCI Express Capability Structure (60 bytes). Adds "link" (speed, width,
// presence, Flit Mode) unless the port is an RCiEP or RCEC.
[[nodiscard]] nlohmann::ordered_json decode_capability(
    std::span<const uint8_t> cap);

// DPC Extended Capability (92 bytes). cap is the Capability Structure, or
// empty when its validation bit is clear; the Link Flit Mode it gives selects
// the layout from 0x34. Adds "dpc_error" and the "error_severity" list.
[[nodiscard]] nlohmann::ordered_json decode_dpc(std::span<const uint8_t> dpc,
                                                std::span<const uint8_t> cap);

// Flit Logging Extended Capability, 60 bytes per entry. Adds per-entry
// "interpretation" (Table 7-92), "flit_error" and the "error_severity" list.
[[nodiscard]] nlohmann::ordered_json decode_flit_logging(
    uint32_t depth, std::span<const uint8_t> flit);

} // namespace addc::decoder::pcie
