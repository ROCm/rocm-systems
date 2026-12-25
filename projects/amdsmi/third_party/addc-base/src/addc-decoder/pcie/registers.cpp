// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "registers.hpp"

#include "addc/detail/format.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace addc::decoder::pcie
{

namespace
{

using Json = nlohmann::ordered_json;
using Decode = std::function<std::string(uint32_t)>;

struct Field
{
    std::string_view name;
    unsigned hi;
    unsigned lo;
    Decode decode{};
};

struct Name
{
    uint32_t value;
    std::string_view name;
};

// Reads size (1-4) little-endian bytes at off; bytes past the end read as 0.
[[nodiscard]] uint32_t readLe(std::span<const uint8_t> d, std::size_t off,
                              std::size_t size)
{
    uint32_t v = 0U;
    for (std::size_t i = 0U; i < size; ++i)
    {
        if (off + i < d.size())
        {
            v |= static_cast<uint32_t>(d[off + i]) << (8U * i);
        }
    }
    return v;
}

[[nodiscard]] std::string hexValue(uint32_t v, unsigned digits)
{
    static constexpr std::string_view kHex = "0123456789abcdef";
    std::string s(digits, '0');
    for (unsigned i = 0U; i < digits && i < 8U; ++i)
    {
        s[digits - 1U - i] = kHex[(v >> (4U * i)) & 0xFU];
    }
    return "0x" + s;
}

[[nodiscard]] std::string bitsText(unsigned hi, unsigned lo)
{
    return hi == lo ? addc::format("[{}]", hi)
                    : addc::format("[{}:{}]", hi, lo);
}

[[nodiscard]] Decode names(std::initializer_list<Name> table)
{
    return [t = std::vector<Name>{table}](uint32_t v) -> std::string {
        for (const auto& n : t)
        {
            if (n.value == v)
            {
                return std::string{n.name};
            }
        }
        return "reserved";
    };
}

[[nodiscard]] Decode decimal()
{
    return [](uint32_t v) { return std::to_string(v); };
}

// One register: the whole value, then one entry per field.
[[nodiscard]] Json reg(std::string_view name, uint32_t value, unsigned width,
                       std::initializer_list<Field> fields = {})
{
    Json r;
    r["register"] = std::string{name};
    r["value"] = hexValue(value, width / 4U);
    Json arr = Json::array();
    for (const auto& f : fields)
    {
        const unsigned n = f.hi - f.lo + 1U;
        const uint32_t v =
            n >= 32U ? value >> f.lo : (value >> f.lo) & ((1U << n) - 1U);
        Json fj;
        fj["field"] = std::string{f.name};
        fj["bits"] = bitsText(f.hi, f.lo);
        fj["value"] = hexValue(v, (n + 3U) / 4U);
        if (f.decode)
        {
            if (auto text = f.decode(v); !text.empty())
            {
                fj["decode"] = std::move(text);
            }
        }
        arr.push_back(std::move(fj));
    }
    r["fields"] = std::move(arr);
    return r;
}

// Marks a field as not valid in this state, with the reason as its decode.
void markInvalid(Json& r, std::string_view field, std::string_view reason)
{
    for (auto& f : r["fields"])
    {
        if (f["field"] == field)
        {
            f["decode"] = std::string{reason};
            f["valid"] = false;
        }
    }
}

[[nodiscard]] Json extCapHeader(std::string_view name, uint32_t value)
{
    return reg(name, value, 32U,
               {{"Capability ID", 15U, 0U},
                {"Capability Version", 19U, 16U},
                {"Next Capability Offset", 31U, 20U}});
}

// --- PCI Express Capability Structure ---------------------------------------

constexpr std::array<Name, 6> kLinkSpeeds{{
    {0x1U, "2.5 GT/s"},
    {0x2U, "5.0 GT/s"},
    {0x3U, "8.0 GT/s"},
    {0x4U, "16.0 GT/s"},
    {0x5U, "32.0 GT/s"},
    {0x6U, "64.0 GT/s"},
}};

[[nodiscard]] std::string linkSpeedName(uint32_t v)
{
    for (const auto& s : kLinkSpeeds)
    {
        if (s.value == v)
        {
            return std::string{s.name};
        }
    }
    return "reserved";
}

[[nodiscard]] Decode linkSpeed()
{
    return linkSpeedName;
}

[[nodiscard]] Decode linkWidth()
{
    return names({{0x01U, "x1"},
                  {0x02U, "x2"},
                  {0x04U, "x4"},
                  {0x08U, "x8"},
                  {0x0CU, "x12"},
                  {0x10U, "x16"},
                  {0x20U, "x32"}});
}

[[nodiscard]] Decode payloadSize()
{
    return names({{0U, "128 bytes"},
                  {1U, "256 bytes"},
                  {2U, "512 bytes"},
                  {3U, "1024 bytes"},
                  {4U, "2048 bytes"},
                  {5U, "4096 bytes"}});
}

[[nodiscard]] Decode aspm()
{
    return names({{0U, "No ASPM"}, {1U, "L0s"}, {2U, "L1"}, {3U, "L0s and L1"}});
}

// Supported Link Speeds Vector: bit 0 is 2.5 GT/s, bit 1 is 5.0 GT/s, ...
[[nodiscard]] Decode speedsVector()
{
    return [](uint32_t v) -> std::string {
        std::string out;
        for (std::size_t bit = 0U; bit < kLinkSpeeds.size(); ++bit)
        {
            if (((v >> bit) & 1U) != 0U)
            {
                out += (out.empty() ? "" : ", ");
                out += kLinkSpeeds[bit].name;
            }
        }
        return out.empty() ? "none" : out;
    };
}

[[nodiscard]] Decode portTypeName()
{
    return names({{0x0U, "PCI Express Endpoint"},
                  {0x1U, "Legacy PCI Express Endpoint"},
                  {0x4U, "Root Port of PCI Express Root Complex"},
                  {0x5U, "Upstream Port of PCI Express Switch"},
                  {0x6U, "Downstream Port of PCI Express Switch"},
                  {0x7U, "PCI Express to PCI/PCI-X Bridge"},
                  {0x8U, "PCI/PCI-X to PCI Express Bridge"},
                  {0x9U, "Root Complex Integrated Endpoint"},
                  {0xAU, "Root Complex Event Collector"}});
}

[[nodiscard]] Decode componentPresence()
{
    return names({{0U, "Link Down - Presence Not Determined"},
                  {1U, "Link Down - Component Not Present"},
                  {2U, "Link Down - Component Present"},
                  {3U, "Link Down - Flit Mode Negotiation Completed"},
                  {4U, "Link Up - Component Present"},
                  {5U, "Link Up - Component Present and DRS Received"}});
}

constexpr uint32_t kPortTypeRootPort = 0x4U;
constexpr uint32_t kPortTypeDownstream = 0x6U;
constexpr uint32_t kPortTypeRciep = 0x9U;
constexpr uint32_t kPortTypeRcec = 0xAU;

struct FlitMode
{
    std::optional<bool> mode;
    std::string text;
};

// Flit Mode of the Link and how it was determined. Flit Mode Status (Link
// Status 2 [10]) is meaningful only when Downstream Component Presence [14:12]
// is 011b, 100b or 101b, and must be Zero otherwise. When it cannot tell,
// Flit Mode Supported (PCI Express Capabilities [15]) Clear or Flit Mode
// Disable (Link Control [13]) Set still rule Flit Mode out.
[[nodiscard]] FlitMode flitMode(std::span<const uint8_t> cap)
{
    if (cap.empty())
    {
        return {std::nullopt, "unknown - capability_struct not valid"};
    }
    const uint32_t link_sts2 = readLe(cap, 0x32U, 2U);
    const bool flit_status = ((link_sts2 >> 10U) & 1U) != 0U;
    const uint32_t presence = (link_sts2 >> 12U) & 0x7U;
    if (presence == 0x3U || presence == 0x4U || presence == 0x5U)
    {
        return {flit_status, flit_status ? "Flit Mode" : "Non-Flit Mode"};
    }
    if (flit_status)
    {
        // A Set bit in the other presence states (e.g. Link Down after DPC)
        // still means Flit Mode.
        return {true, "Flit Mode (Flit Mode Status Set while Link Down)"};
    }
    if (((readLe(cap, 0x02U, 2U) >> 15U) & 1U) == 0U)
    {
        return {false, "Non-Flit Mode (Flit Mode Supported is Clear)"};
    }
    if (((readLe(cap, 0x10U, 2U) >> 13U) & 1U) != 0U)
    {
        return {false, "Non-Flit Mode (Flit Mode Disable is Set)"};
    }
    return {std::nullopt, "unknown - Flit Mode Status not meaningful for this "
                          "Downstream Component Presence"};
}

// --- DPC Extended Capability ------------------------------------------------

// RP PIO Status/Mask/Severity/SysError/Exception bits (7.9.14.6-7.9.14.10).
constexpr std::array<Name, 9> kRpPioBits{{
    {0U, "Cfg UR Cpl"},
    {1U, "Cfg CA Cpl"},
    {2U, "Cfg CTO"},
    {8U, "I/O UR Cpl"},
    {9U, "I/O CA Cpl"},
    {10U, "I/O CTO"},
    {16U, "Mem UR Cpl"},
    {17U, "Mem CA Cpl"},
    {18U, "Mem CTO"},
}};

[[nodiscard]] Json rpPioReg(std::string_view name, uint32_t value)
{
    Json r = reg(name, value, 32U);
    for (const auto& [bit, field] : kRpPioBits)
    {
        r["fields"].push_back(Json{{"field", std::string{field}},
                                   {"bits", bitsText(bit, bit)},
                                   {"value", hexValue((value >> bit) & 1U, 1U)}});
    }
    return r;
}

[[nodiscard]] Decode rpPioFirstErrorPointer()
{
    return [](uint32_t v) -> std::string {
        if (v == 0x1FU)
        {
            return "none, no unmasked RP PIO error";
        }
        for (const auto& [bit, name] : kRpPioBits)
        {
            if (bit == v)
            {
                return std::string{name};
            }
        }
        return "reserved";
    };
}

} // namespace

Json decode_capability(std::span<const uint8_t> cap)
{
    const auto rd = [cap](std::size_t off, std::size_t size) {
        return readLe(cap, off, size);
    };
    const uint32_t pcie_caps = rd(0x02U, 2U);
    const uint32_t port_type = (pcie_caps >> 4U) & 0xFU;
    const bool slot_implemented = ((pcie_caps >> 8U) & 1U) != 0U;
    const bool has_link = port_type != kPortTypeRciep && port_type != kPortTypeRcec;

    Json regs = Json::array();
    regs.push_back(reg("PCI Express Capability List", rd(0x00U, 2U), 16U,
                       {{"Capability ID", 7U, 0U},
                        {"Next Capability Pointer", 15U, 8U}}));
    regs.push_back(reg("PCI Express Capabilities", pcie_caps, 16U,
                       {{"Capability Version", 3U, 0U},
                        {"Device/Port Type", 7U, 4U, portTypeName()},
                        {"Slot Implemented", 8U, 8U},
                        {"Interrupt Message Number", 13U, 9U},
                        {"Flit Mode Supported", 15U, 15U}}));
    regs.push_back(reg("Device Capabilities", rd(0x04U, 4U), 32U,
                       {{"Max_Payload_Size Supported", 2U, 0U, payloadSize()},
                        {"Phantom Functions Supported", 4U, 3U},
                        {"Extended Tag Field Supported", 5U, 5U},
                        {"Endpoint L0s Acceptable Latency", 8U, 6U},
                        {"Endpoint L1 Acceptable Latency", 11U, 9U},
                        {"Role-Based Error Reporting", 15U, 15U},
                        {"ERR_COR Subclass Capable", 16U, 16U},
                        {"Rx_MPS_Fixed", 17U, 17U},
                        {"Captured Slot Power Limit Value", 25U, 18U},
                        {"Captured Slot Power Limit Scale", 27U, 26U},
                        {"Function Level Reset Capability", 28U, 28U}}));
    regs.push_back(reg(
        "Device Control", rd(0x08U, 2U), 16U,
        {{"Correctable Error Reporting Enable", 0U, 0U},
         {"Non-Fatal Error Reporting Enable", 1U, 1U},
         {"Fatal Error Reporting Enable", 2U, 2U},
         {"Unsupported Request Reporting Enable", 3U, 3U},
         {"Enable Relaxed Ordering", 4U, 4U},
         {"Max_Payload_Size", 7U, 5U, payloadSize()},
         {"Extended Tag Field Enable", 8U, 8U},
         {"Phantom Functions Enable", 9U, 9U},
         {"Aux Power PM Enable", 10U, 10U},
         {"Enable No Snoop", 11U, 11U},
         {"Max_Read_Request_Size", 14U, 12U, payloadSize()},
         {"Bridge Configuration Retry Enable / Initiate Function Level Reset",
          15U, 15U}}));
    regs.push_back(reg("Device Status", rd(0x0AU, 2U), 16U,
                       {{"Correctable Error Detected", 0U, 0U},
                        {"Non-Fatal Error Detected", 1U, 1U},
                        {"Fatal Error Detected", 2U, 2U},
                        {"Unsupported Request Detected", 3U, 3U},
                        {"AUX Power Detected", 4U, 4U},
                        {"Transactions Pending", 5U, 5U},
                        {"Emergency Power Reduction Detected", 6U, 6U}}));

    if (has_link)
    {
        regs.push_back(reg(
            "Link Capabilities", rd(0x0CU, 4U), 32U,
            {{"Max Link Speed", 3U, 0U, linkSpeed()},
             {"Maximum Link Width", 9U, 4U, linkWidth()},
             {"ASPM Support", 11U, 10U, aspm()},
             {"L0s Exit Latency", 14U, 12U},
             {"L1 Exit Latency", 17U, 15U},
             {"Clock Power Management", 18U, 18U},
             {"Surprise Down Error Reporting Capable", 19U, 19U},
             {"Data Link Layer Link Active Reporting Capable", 20U, 20U},
             {"Link Bandwidth Notification Capability", 21U, 21U},
             {"ASPM Optionality Compliance", 22U, 22U},
             {"Port Number", 31U, 24U}}));
        regs.push_back(reg(
            "Link Control", rd(0x10U, 2U), 16U,
            {{"ASPM Control", 1U, 0U, aspm()},
             {"PTM Propagation Delay Adaptation Interpretation B", 2U, 2U},
             {"Read Completion Boundary (RCB)", 3U, 3U,
              names({{0U, "64 bytes"}, {1U, "128 bytes"}})},
             {"Link Disable", 4U, 4U},
             {"Retrain Link", 5U, 5U},
             {"Common Clock Configuration", 6U, 6U},
             {"Extended Synch", 7U, 7U},
             {"Enable Clock Power Management", 8U, 8U},
             {"Hardware Autonomous Width Disable", 9U, 9U},
             {"Link Bandwidth Management Interrupt Enable", 10U, 10U},
             {"Link Autonomous Bandwidth Interrupt Enable", 11U, 11U},
             {"SRIS Clocking", 12U, 12U},
             {"Flit Mode Disable", 13U, 13U},
             {"DRS Signaling Control", 15U, 14U}}));
        regs.push_back(reg("Link Status", rd(0x12U, 2U), 16U,
                           {{"Current Link Speed", 3U, 0U, linkSpeed()},
                            {"Negotiated Link Width", 9U, 4U, linkWidth()},
                            {"Link Training", 11U, 11U},
                            {"Slot Clock Configuration", 12U, 12U},
                            {"Data Link Layer Link Active", 13U, 13U},
                            {"Link Bandwidth Management Status", 14U, 14U},
                            {"Link Autonomous Bandwidth Status", 15U, 15U}}));
    }

    // Slot registers stay raw: only Root and Downstream Ports have a slot.
    if (slot_implemented &&
        (port_type == kPortTypeRootPort || port_type == kPortTypeDownstream))
    {
        regs.push_back(reg("Slot Capabilities", rd(0x14U, 4U), 32U));
        regs.push_back(reg("Slot Control", rd(0x18U, 2U), 16U));
        regs.push_back(reg("Slot Status", rd(0x1AU, 2U), 16U));
    }

    if (port_type == kPortTypeRootPort)
    {
        regs.push_back(
            reg("Root Control", rd(0x1CU, 2U), 16U,
                {{"System Error on Correctable Error Enable", 0U, 0U},
                 {"System Error on Non-Fatal Error Enable", 1U, 1U},
                 {"System Error on Fatal Error Enable", 2U, 2U},
                 {"PME Interrupt Enable", 3U, 3U},
                 {"Configuration RRS Software Visibility Enable", 4U, 4U},
                 {"No NFM Subtree Below This Root Port", 5U, 5U}}));
        regs.push_back(reg("Root Capabilities", rd(0x1EU, 2U), 16U,
                           {{"Configuration RRS Software Visibility", 0U, 0U}}));
        regs.push_back(reg("Root Status", rd(0x20U, 4U), 32U,
                           {{"PME Requester ID", 15U, 0U},
                            {"PME Status", 16U, 16U},
                            {"PME Pending", 17U, 17U}}));
    }

    regs.push_back(reg(
        "Device Capabilities 2", rd(0x24U, 4U), 32U,
        {{"Completion Timeout Ranges Supported", 3U, 0U},
         {"Completion Timeout Disable Supported", 4U, 4U},
         {"ARI Forwarding Supported", 5U, 5U},
         {"AtomicOp Routing Supported", 6U, 6U},
         {"32-bit AtomicOp Completer Supported", 7U, 7U},
         {"64-bit AtomicOp Completer Supported", 8U, 8U},
         {"128-bit CAS Completer Supported", 9U, 9U},
         {"No RO-enabled PR-PR Passing", 10U, 10U},
         {"LTR Mechanism Supported", 11U, 11U},
         {"TPH Completer Supported", 13U, 12U},
         {"Extended Fmt Field Supported", 20U, 20U},
         {"Emergency Power Reduction Initialization Required", 26U, 26U},
         {"DMWr Completer Supported", 28U, 28U},
         {"FRS Supported", 31U, 31U}}));
    regs.push_back(reg("Device Control 2", rd(0x28U, 2U), 16U,
                       {{"Completion Timeout Value", 3U, 0U},
                        {"Completion Timeout Disable", 4U, 4U},
                        {"ARI Forwarding Enable", 5U, 5U},
                        {"AtomicOp Requester Enable", 6U, 6U},
                        {"AtomicOp Egress Blocking", 7U, 7U},
                        {"IDO Request Enable", 8U, 8U},
                        {"IDO Completion Enable", 9U, 9U},
                        {"LTR Mechanism Enable", 10U, 10U},
                        {"Emergency Power Reduction Request", 11U, 11U},
                        {"10-Bit Tag Requester Enable", 12U, 12U},
                        {"OBFF Enable", 14U, 13U},
                        {"End-End TLP Prefix Blocking", 15U, 15U}}));

    Json result;
    if (has_link)
    {
        regs.push_back(reg(
            "Link Capabilities 2", rd(0x2CU, 4U), 32U,
            {{"Supported Link Speeds Vector", 7U, 1U, speedsVector()},
             {"Crosslink Supported", 8U, 8U},
             {"Lower SKP OS Generation Supported Speeds Vector", 15U, 9U,
              speedsVector()},
             {"Lower SKP OS Reception Supported Speeds Vector", 22U, 16U,
              speedsVector()},
             {"Optical Retimer Presence Detect Supported", 25U, 25U},
             {"DRS Supported", 31U, 31U}}));
        regs.push_back(reg("Link Control 2", rd(0x30U, 2U), 16U,
                           {{"Target Link Speed", 3U, 0U, linkSpeed()},
                            {"Enter Compliance", 4U, 4U},
                            {"Hardware Autonomous Speed Disable", 5U, 5U},
                            {"Selectable De-emphasis", 6U, 6U},
                            {"Transmit Margin", 9U, 7U},
                            {"Enter Modified Compliance", 10U, 10U},
                            {"Compliance SOS", 11U, 11U},
                            {"Compliance Preset/De-emphasis", 15U, 12U}}));
        regs.push_back(reg(
            "Link Status 2", rd(0x32U, 2U), 16U,
            {{"Current De-emphasis Level", 0U, 0U},
             {"Equalization 8.0 GT/s Complete", 1U, 1U},
             {"Equalization 8.0 GT/s Phase 1 Successful", 2U, 2U},
             {"Equalization 8.0 GT/s Phase 2 Successful", 3U, 3U},
             {"Equalization 8.0 GT/s Phase 3 Successful", 4U, 4U},
             {"Link Equalization Request 8.0 GT/s", 5U, 5U},
             {"Retimer Presence Detected", 6U, 6U},
             {"Two Retimers Presence Detected", 7U, 7U},
             {"Crosslink Resolution", 9U, 8U,
              names({{0U, "not supported"},
                     {1U, "Upstream Port"},
                     {2U, "Downstream Port"},
                     {3U, "not completed"}})},
             {"Flit Mode Status", 10U, 10U},
             {"Optical Retimer Presence Detected", 11U, 11U},
             {"Downstream Component Presence", 14U, 12U, componentPresence()},
             {"DRS Message Received", 15U, 15U}}));

        const uint32_t link_sts = rd(0x12U, 2U);
        const auto width = linkWidth()((link_sts >> 4U) & 0x3FU);
        result["link"] = Json{
            {"current_link_speed", linkSpeedName(link_sts & 0xFU)},
            {"negotiated_link_width", width},
            {"data_link_layer_link_active", ((link_sts >> 13U) & 1U) != 0U},
            {"downstream_component_presence",
             componentPresence()((rd(0x32U, 2U) >> 12U) & 0x7U)},
            {"flit_mode", flitMode(cap).text},
        };
    }
    result["registers"] = std::move(regs);
    return result;
}

Json decode_dpc(std::span<const uint8_t> dpc, std::span<const uint8_t> cap)
{
    const auto dw = [dpc](std::size_t n) { return readLe(dpc, 4U * n, 4U); };
    const auto flit_mode = flitMode(cap);

    Json regs = Json::array();
    regs.push_back(extCapHeader("DPC Extended Capability Header", dw(0U)));

    const uint32_t dpc_cap = dw(1U) & 0xFFFFU;
    Json cap_reg = reg("DPC Capability", dpc_cap, 16U,
                       {{"DPC Interrupt Message Number", 4U, 0U},
                        {"RP Extensions for DPC", 5U, 5U},
                        {"Poisoned TLP Egress Blocking Supported", 6U, 6U},
                        {"DPC Software Triggering Supported", 7U, 7U},
                        {"DL_Active ERR_COR Signaling Supported", 12U, 12U}});
    // RP PIO Log Size: bits[11:8] plus bit 13 as its bit 4.
    const uint32_t log_size =
        (((dpc_cap >> 13U) & 1U) << 4U) | ((dpc_cap >> 8U) & 0xFU);
    cap_reg["fields"].push_back(Json{{"field", "RP PIO Log Size"},
                                     {"bits", "[13],[11:8]"},
                                     {"value", hexValue(log_size, 2U)},
                                     {"decode", addc::format("{} DWORDs", log_size)}});
    regs.push_back(std::move(cap_reg));

    regs.push_back(reg(
        "DPC Control", (dw(1U) >> 16U) & 0xFFFFU, 16U,
        {{"DPC Trigger Enable", 1U, 0U,
          names({{0U, "disabled"},
                 {1U, "ERR_FATAL"},
                 {2U, "ERR_NONFATAL or ERR_FATAL"}})},
         {"DPC Completion Control", 2U, 2U,
          names({{0U, "Completer Abort"}, {1U, "Unsupported Request"}})},
         {"DPC Interrupt Enable", 3U, 3U},
         {"DPC ERR_COR Enable", 4U, 4U},
         {"Poisoned TLP Egress Blocking Enable", 5U, 5U},
         {"DPC Software Trigger", 6U, 6U},
         {"DL_Active ERR_COR Enable", 7U, 7U},
         {"DPC SIG_SFW Enable", 8U, 8U}}));

    const uint32_t status = dw(2U) & 0xFFFFU;
    const bool triggered = (status & 1U) != 0U;
    const uint32_t reason = (status >> 1U) & 0x3U;
    const uint32_t reason_ext = (status >> 5U) & 0x3U;
    Json status_reg = reg(
        "DPC Status", status, 16U,
        {{"DPC Trigger Status", 0U, 0U,
          names({{0U, "not triggered"}, {1U, "DPC triggered, port contained"}})},
         {"DPC Trigger Reason", 2U, 1U,
          names({{0U, "unmasked uncorrectable error"},
                 {1U, "ERR_NONFATAL received"},
                 {2U, "ERR_FATAL received"},
                 {3U, "see DPC Trigger Reason Extension"}})},
         {"DPC Interrupt Status", 3U, 3U},
         {"DPC RP Busy", 4U, 4U},
         {"DPC Trigger Reason Extension", 6U, 5U,
          names({{0U, "RP PIO error"}, {1U, "DPC Software Trigger"}})},
         {"RP PIO First Error Pointer", 12U, 8U, rpPioFirstErrorPointer()},
         {"DPC SIG_SFW Status", 13U, 13U}});
    // DPC Trigger Reason is valid only when DPC Trigger Status is Set, and
    // DPC Trigger Reason Extension only when DPC Trigger Reason is 11b.
    if (!triggered)
    {
        markInvalid(status_reg, "DPC Trigger Reason",
                    "not valid, DPC not triggered");
    }
    if (!triggered || reason != 0x3U)
    {
        markInvalid(status_reg, "DPC Trigger Reason Extension",
                    "not valid, DPC Trigger Reason is not 11b");
    }
    regs.push_back(std::move(status_reg));

    // DPC Error Source ID is valid only when DPC was triggered by a received
    // ERR_NONFATAL or ERR_FATAL.
    const uint32_t source = (dw(2U) >> 16U) & 0xFFFFU;
    const bool source_valid = triggered && (reason == 0x1U || reason == 0x2U);
    Json source_reg = reg("DPC Error Source ID", source, 16U,
                          {{"Bus Number", 15U, 8U},
                           {"Device Number", 7U, 3U},
                           {"Function Number", 2U, 0U}});
    if (!source_valid)
    {
        for (auto& f : source_reg["fields"])
        {
            f["valid"] = false;
        }
        source_reg["note"] =
            "not valid, DPC Trigger Reason is not ERR_NONFATAL or ERR_FATAL "
            "received";
    }
    regs.push_back(std::move(source_reg));

    regs.push_back(rpPioReg("RP PIO Status", dw(3U)));
    regs.push_back(rpPioReg("RP PIO Mask", dw(4U)));
    regs.push_back(rpPioReg("RP PIO Severity", dw(5U)));
    regs.push_back(rpPioReg("RP PIO SysError", dw(6U)));
    regs.push_back(rpPioReg("RP PIO Exception", dw(7U)));
    for (std::size_t n = 0U; n < 4U; ++n)
    {
        regs.push_back(reg(addc::format("RP PIO Header Log DW{}", n + 1U),
                           dw(8U + n), 32U));
    }
    regs.push_back(reg("RP PIO ImpSpec Log", dw(12U), 32U));
    // From 0x34: Figure 7-303 (Flit Mode, RP PIO Header Log DW5-14) or
    // Figure 7-302 (Non-Flit Mode, RP PIO TLP Prefix Log DW1-4).
    if (flit_mode.mode == true)
    {
        for (std::size_t n = 0U; n < 10U; ++n)
        {
            regs.push_back(reg(addc::format("RP PIO Header Log DW{}", n + 5U),
                               dw(13U + n), 32U));
        }
    }
    else if (flit_mode.mode == false)
    {
        for (std::size_t n = 0U; n < 4U; ++n)
        {
            regs.push_back(reg(addc::format("RP PIO TLP Prefix Log DW{}", n + 1U),
                               dw(13U + n), 32U));
        }
    }
    else
    {
        for (std::size_t n = 0U; n < 4U; ++n)
        {
            regs.push_back(reg(
                addc::format("RP PIO Header Log DW{} (Flit) / TLP Prefix Log "
                             "DW{} (Non-Flit)",
                             n + 5U, n + 1U),
                dw(13U + n), 32U));
        }
        for (std::size_t n = 4U; n < 10U; ++n)
        {
            regs.push_back(reg(
                addc::format("RP PIO Header Log DW{} (Flit only)", n + 5U),
                dw(13U + n), 32U));
        }
    }

    // DPC errors and their severity (PCIe Base Spec 6.2.11):
    //   triggered by ERR_FATAL received    -> fatal
    //   triggered by ERR_NONFATAL received -> non-fatal
    //   triggered by an unmasked uncorrectable error the Port detected ->
    //     at least non-fatal (the AER Uncorrectable Error Severity decides
    //     fatal when AER Info is valid)
    //   unmasked RP PIO error, RP PIO Severity Set   -> non-fatal
    //   unmasked RP PIO error, RP PIO Severity Clear -> corrected (advisory,
    //     signaled with ERR_COR)
    //   DPC Software Trigger is not an error and adds no severity.
    std::vector<std::string> errors;
    std::vector<std::string> severity;
    if (triggered)
    {
        if (reason == 0x2U)
        {
            errors.emplace_back("DPC triggered due to ERR_FATAL received");
            severity.emplace_back("fatal");
        }
        else if (reason == 0x1U)
        {
            errors.emplace_back("DPC triggered due to ERR_NONFATAL received");
            severity.emplace_back("non-fatal");
        }
        else if (reason == 0x0U)
        {
            errors.emplace_back(
                "DPC triggered due to unmasked uncorrectable error");
            severity.emplace_back("non-fatal");
        }
        else if (reason_ext == 0x0U)
        {
            errors.emplace_back("DPC triggered due to RP PIO error");
        }
        else if (reason_ext == 0x1U)
        {
            errors.emplace_back("DPC triggered due to DPC Software Trigger");
        }
    }
    const uint32_t rp_pio_unmasked = dw(3U) & ~dw(4U);
    const uint32_t rp_pio_severity = dw(5U);
    for (const auto& [bit, name] : kRpPioBits)
    {
        if (((rp_pio_unmasked >> bit) & 1U) == 0U)
        {
            continue;
        }
        if (((rp_pio_severity >> bit) & 1U) != 0U)
        {
            errors.push_back(addc::format("RP PIO {} (uncorrectable)", name));
            severity.emplace_back("non-fatal");
        }
        else
        {
            errors.push_back(addc::format("RP PIO {} (advisory)", name));
            severity.emplace_back("corrected");
        }
    }
    if (severity.empty())
    {
        severity.emplace_back("informational");
    }

    Json result;
    result["flit_mode"] = flit_mode.text;
    if (source_valid)
    {
        result["error_source"] = addc::format(
            "{:02x}:{:02x}.{:x}", (source >> 8U) & 0xFFU, (source >> 3U) & 0x1FU,
            source & 0x7U);
    }
    result["dpc_error"] = std::move(errors);
    result["error_severity"] = std::move(severity);
    result["registers"] = std::move(regs);
    return result;
}

Json decode_flit_logging(uint32_t depth, std::span<const uint8_t> flit)
{
    constexpr std::size_t kEntrySize = 60U;
    const auto width = [] {
        return names({{0U, "x1"}, {1U, "x2"}, {2U, "x4"}, {3U, "x8"}, {4U, "x16"}});
    };

    Json entries = Json::array();
    std::vector<std::string> errors;
    for (std::size_t k = 0U; k < depth && (k + 1U) * kEntrySize <= flit.size();
         ++k)
    {
        const auto entry = flit.subspan(k * kEntrySize, kEntrySize);
        const auto dw = [entry](std::size_t n) {
            return readLe(entry, 4U * n, 4U);
        };
        const uint32_t log1 = dw(1U);
        const uint32_t log2 = dw(2U);

        Json regs = Json::array();
        regs.push_back(
            extCapHeader("Flit Logging Extended Capability Header", dw(0U)));
        regs.push_back(reg(
            "Flit Error Log 1", log1, 32U,
            {{"Flit Error Log Valid", 0U, 0U},
             {"Flit Error Link Width", 3U, 1U, width()},
             {"Flit Offset from the Last Logged Flit in Error", 7U, 4U},
             {"Consecutive Flit Error after the Last Flit Error", 12U, 8U},
             {"More Entries for Flit Error Log Register are Valid", 13U, 13U},
             {"Unrecognized Flit", 14U, 14U},
             {"FEC Uncorrectable Error in Flit", 15U, 15U},
             {"Syndrome Parity for ECC Group 0", 23U, 16U},
             {"Syndrome Check for ECC Group 0", 31U, 24U}}));
        regs.push_back(reg("Flit Error Log 2", log2, 32U,
                           {{"Syndrome Parity for ECC Group 1", 7U, 0U},
                            {"Syndrome Check for ECC Group 1", 15U, 8U},
                            {"Syndrome Parity for ECC Group 2", 23U, 16U},
                            {"Syndrome Check for ECC Group 2", 31U, 24U}}));
        regs.push_back(reg(
            "Flit Error Counter Control", dw(3U) & 0xFFFFU, 16U,
            {{"Flit Error Counter Enable", 0U, 0U},
             {"Flit Error Counter Interrupt Enable", 1U, 1U},
             {"Events to count", 3U, 2U,
              names({{0U, "FEC-correctable Flit, Invalid Flit or Framing Error"},
                     {1U, "FEC-correctable Flit"},
                     {2U, "Invalid Flit"},
                     {3U, "all events in 00b plus invalid/1b1b TS Ordered "
                          "Sets"}})},
             {"Trigger Event on Error Count", 11U, 4U, decimal()}}));
        regs.push_back(
            reg("Flit Error Counter Status", (dw(3U) >> 16U) & 0xFFFFU, 16U,
                {{"Link Width when Error Counter Started", 2U, 0U, width()},
                 {"Interrupt Generated based on Trigger Event Count", 3U, 3U},
                 {"Flit Error Counter", 15U, 8U, decimal()}}));
        regs.push_back(reg(
            "FBER Measurement Control", dw(4U), 32U,
            {{"FBER Measurement Enable", 0U, 0U},
             {"Clear FBER Counters", 1U, 1U},
             {"Granularity of per-Lane Error reported", 3U, 2U,
              names({{0U, "all bit errors corrected by FEC"},
                     {1U, "even bit errors corrected by FEC"},
                     {2U, "odd bit errors corrected by FEC"},
                     {3U, "Control SKP OS mismatches only"}})},
             {"Report Longest Burst vs First Burst", 4U, 4U}}));
        regs.push_back(reg("FBER Measurement Status 1", dw(5U), 32U,
                           {{"Flit Counter", 31U, 0U, decimal()}}));
        regs.push_back(reg("FBER Measurement Status 2", dw(6U), 32U,
                           {{"Invalid Flit Counter", 15U, 0U, decimal()}}));
        for (std::size_t n = 0U; n < 8U; ++n)
        {
            const auto lane0 = addc::format("Lane #{} Correctable Counter", 2U * n);
            const auto lane1 =
                addc::format("Lane #{} Correctable Counter", 2U * n + 1U);
            regs.push_back(reg(addc::format("FBER Measurement Status {}", n + 3U),
                               dw(7U + n), 32U,
                               {{lane0, 15U, 0U, decimal()},
                                {lane1, 31U, 16U, decimal()}}));
        }

        // Table 7-92 Flit Error Log Interpretation.
        const bool syndrome_nonzero = ((log1 >> 16U) != 0U) || log2 != 0U;
        const bool logged = (log1 & 1U) != 0U;
        std::string interpretation;
        bool reserved = false;
        if (!logged)
        {
            interpretation = "No Log Entry Present";
        }
        else if (((log1 >> 15U) & 1U) != 0U)
        {
            interpretation = syndrome_nonzero
                                 ? "Uncorrectable error due to FEC, CRC, or both"
                                 : "Uncorrectable error due to CRC, FEC OK";
        }
        else if (((log1 >> 14U) & 1U) != 0U)
        {
            interpretation = syndrome_nonzero
                                 ? "Unrecognized Flit with accompanying FEC "
                                   "correctable error"
                                 : "Unrecognized Flit with no accompanying FEC "
                                   "correctable error";
        }
        else if (syndrome_nonzero)
        {
            interpretation = "Good Flit, correctable error";
        }
        else
        {
            interpretation = "Reserved, software should discard";
            reserved = true;
        }
        if (logged && !reserved)
        {
            errors.push_back(
                addc::format("Flit Log Entry {}: {}", k, interpretation));
        }

        entries.push_back(Json{{"entry", k},
                               {"interpretation", interpretation},
                               {"registers", std::move(regs)}});
    }

    // Each logged flit error was recovered by NAK and replay at the Link
    // level, so it is correctable (PCIe Base Spec 4.2.3, 6.2.2.1).
    Json result;
    result["depth"] = depth;
    result["flit_error"] = errors;
    result["error_severity"] = std::vector<std::string>{
        errors.empty() ? "informational" : "corrected"};
    result["entries"] = std::move(entries);
    return result;
}

} // namespace addc::decoder::pcie
