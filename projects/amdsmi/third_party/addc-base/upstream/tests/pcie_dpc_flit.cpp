// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "../src/addc-cper-parser/sections/cper-section-pcie.hpp"
#include "addc/cper/record.hpp"
#include "addc/decoder/pcie/decoder.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string_view>
#include <vector>

namespace
{

constexpr std::size_t kCapStruct = 52U;
constexpr std::size_t kAer = 112U;
constexpr std::size_t kDpc = 208U;
constexpr std::size_t kFlitDepth = 300U;
constexpr std::size_t kFlit = 302U;

void putU16(std::vector<uint8_t>& b, std::size_t off, uint16_t v)
{
    b[off] = static_cast<uint8_t>(v);
    b[off + 1U] = static_cast<uint8_t>(v >> 8U);
}

void putU32(std::vector<uint8_t>& b, std::size_t off, uint32_t v)
{
    putU16(b, off, static_cast<uint16_t>(v));
    putU16(b, off + 2U, static_cast<uint16_t>(v >> 16U));
}

addc::decoder::DecodedPcie decode(const std::vector<uint8_t>& body)
{
    return addc::decoder::decode_pcie(
        addc::cper::sections::parse_pcie(body, addc::cper::SectionDescriptor{}),
        0U);
}

// Root Port capability with the Link up in the given mode (Link Status 2
// Downstream Component Presence 101b).
void putRootPortCapability(std::vector<uint8_t>& b, bool flit_mode)
{
    putU16(b, kCapStruct + 0x02U, 0x8042U); // Root Port, Flit Mode Supported
    putU16(b, kCapStruct + 0x12U, 0x2106U); // 64.0 GT/s x16, DLL Link Active
    putU16(b, kCapStruct + 0x32U,
           static_cast<uint16_t>((0x5U << 12U) | (flit_mode ? 0x400U : 0U)));
}

bool hasRegister(const nlohmann::ordered_json& regs, std::string_view name)
{
    for (const auto& r : regs)
    {
        if (r["register"] == name)
        {
            return true;
        }
    }
    return false;
}

const nlohmann::ordered_json& field(const nlohmann::ordered_json& regs,
                                    std::string_view reg, std::string_view name)
{
    static const nlohmann::ordered_json kNone;
    for (const auto& r : regs)
    {
        if (r["register"] != reg)
        {
            continue;
        }
        for (const auto& f : r["fields"])
        {
            if (f["field"] == name)
            {
                return f;
            }
        }
    }
    return kNone;
}

} // namespace

int main()
{
    // DPC triggered by ERR_FATAL received from 0x23:04.1, AER Info not valid:
    // the DPC trigger alone makes the event fatal.
    {
        std::vector<uint8_t> b(362U, 0U);
        putU32(b, 0U, (1U << 6U) | (1U << 10U));
        putRootPortCapability(b, true);
        const uint32_t source = (0x23U << 8U) | (0x4U << 3U) | 0x1U;
        putU32(b, kDpc + 8U, (source << 16U) | (0x2U << 1U) | 0x1U);
        const auto r = decode(b);
        const auto& er = r.event_report;
        if (er["error_severity"] != "fatal" || er.contains("aer_info") ||
            er["dpc"]["error_severity"] != nlohmann::json{"fatal"} ||
            er["dpc"]["dpc_error"] !=
                nlohmann::json{"DPC triggered due to ERR_FATAL received"} ||
            er["dpc"]["error_source"] != "23:04.1" ||
            er["dpc"]["flit_mode"] != "Flit Mode")
        {
            return 1;
        }
        // Flit Mode layout: RP PIO Header Log DW5-14 from 0x34.
        const auto& regs = er["dpc"]["registers"];
        if (!hasRegister(regs, "RP PIO Header Log DW14") ||
            hasRegister(regs, "RP PIO TLP Prefix Log DW1"))
        {
            return 2;
        }
        if (er["pcie_capability"]["link"]["current_link_speed"] != "64.0 GT/s" ||
            er["pcie_capability"]["link"]["negotiated_link_width"] != "x16")
        {
            return 3;
        }
    }

    // DPC not triggered, one unmasked RP PIO error with RP PIO Severity
    // Clear: advisory, so corrected. Non-Flit Mode selects the TLP Prefix Log.
    {
        std::vector<uint8_t> b(362U, 0U);
        putU32(b, 0U, (1U << 6U) | (1U << 10U));
        putRootPortCapability(b, false);
        putU32(b, kDpc + 12U, (1U << 18U) | (1U << 2U)); // Mem CTO, Cfg CTO
        putU32(b, kDpc + 16U, 1U << 2U);                 // Cfg CTO masked
        const auto r = decode(b);
        const auto& dpc = r.event_report["dpc"];
        if (r.event_report["error_severity"] != "corrected" ||
            dpc["dpc_error"] != nlohmann::json{"RP PIO Mem CTO (advisory)"} ||
            dpc.contains("error_source"))
        {
            return 4;
        }
        const auto& regs = dpc["registers"];
        if (!hasRegister(regs, "RP PIO TLP Prefix Log DW4") ||
            hasRegister(regs, "RP PIO Header Log DW5"))
        {
            return 5;
        }
        const auto& reason = field(regs, "DPC Status", "DPC Trigger Reason");
        if (reason["valid"] != false ||
            reason["decode"] != "not valid, DPC not triggered")
        {
            return 6;
        }
    }

    // Capability Structure not valid: the DPC layout from 0x34 is unknown.
    {
        std::vector<uint8_t> b(362U, 0U);
        putU32(b, 0U, 1U << 10U);
        const auto r = decode(b);
        const auto& dpc = r.event_report["dpc"];
        if (r.event_report.contains("pcie_capability") ||
            dpc["flit_mode"] != "unknown - capability_struct not valid" ||
            !hasRegister(dpc["registers"], "RP PIO Header Log DW9 (Flit only)") ||
            r.event_report["error_severity"] != "informational")
        {
            return 7;
        }
    }

    // Two flit log entries: an FEC uncorrectable flit with a zero syndrome,
    // and an entry with no syndrome and no error bit (Reserved, discarded).
    {
        std::vector<uint8_t> b(kFlit + 120U, 0U);
        putU32(b, 0U, 1U << 11U);
        putU16(b, kFlitDepth, 2U);
        putU32(b, kFlit + 4U, (1U << 15U) | (0x4U << 1U) | 1U);
        putU32(b, kFlit + 60U + 4U, 1U);
        const auto r = decode(b);
        const auto& flit = r.event_report["flit_logging"];
        if (r.event_report["error_severity"] != "corrected" ||
            flit["flit_error"] !=
                nlohmann::json{"Flit Log Entry 0: Uncorrectable error due to "
                               "CRC, FEC OK"} ||
            flit["entries"].size() != 2U ||
            flit["entries"][1]["interpretation"] !=
                "Reserved, software should discard")
        {
            return 8;
        }
        if (field(flit["entries"][0]["registers"], "Flit Error Log 1",
                  "Flit Error Link Width")["decode"] != "x16")
        {
            return 9;
        }
    }

    // AER keeps its severity list; the event takes the highest of AER (fatal)
    // and DPC (non-fatal).
    {
        std::vector<uint8_t> b(362U, 0U);
        putU32(b, 0U, (1U << 7U) | (1U << 10U));
        putU32(b, kAer + 4U, 1U << 14U);   // Completion Timeout
        putU32(b, kAer + 12U, 1U << 14U);  // ... with severity Fatal
        putU32(b, kAer + 16U, 1U << 12U);  // Replay Timer Timeout
        putU32(b, kDpc + 8U, 0x1U);        // DPC triggered, reason 00b
        const auto r = decode(b);
        const auto& er = r.event_report;
        if (er["error_severity"] != "fatal" ||
            er["aer_info"]["error_severity"] !=
                (nlohmann::json{"corrected", "fatal"}) ||
            er["dpc"]["error_severity"] != nlohmann::json{"non-fatal"})
        {
            return 10;
        }
    }

    // Nothing valid beyond the header fields: informational.
    {
        std::vector<uint8_t> b(362U, 0U);
        putU32(b, 0U, 0x1U);
        if (decode(b).event_report["error_severity"] != "informational")
        {
            return 11;
        }
    }

    return 0;
}
