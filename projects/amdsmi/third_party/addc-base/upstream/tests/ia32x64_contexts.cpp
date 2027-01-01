// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "../src/addc-cper-parser/sections/cper-section-ia32x64.hpp"
#include "addc/cper/record.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace
{

constexpr uint32_t kMcgCap = 0x179U;
constexpr uint32_t kBank0Status = 0xC0002001U;
constexpr uint64_t kStatus = 0xBC00000000010015ULL;
constexpr uint32_t kBank1Status = 0xC0002011U;
constexpr uint64_t kStatus1 = 0xB6A00000003E0400ULL;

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

void putU64(std::vector<uint8_t>& b, std::size_t off, uint64_t v)
{
    putU32(b, off, static_cast<uint32_t>(v));
    putU32(b, off + 4U, static_cast<uint32_t>(v >> 32U));
}

uint64_t validBits(bool cpuid, unsigned errs, unsigned ctxs)
{
    return 0x1U | (cpuid ? 0x2U : 0x0U) | (uint64_t{errs} << 2U) |
           (uint64_t{ctxs} << 8U);
}

// MS Check error info (GUID 48ab7f57-dc34-4f6c-a7d3-b0b5b0a74314).
void putMsCheck(std::vector<uint8_t>& b, std::size_t off)
{
    putU32(b, off, 0x48ab7f57U);
    putU16(b, off + 4U, 0xdc34U);
    putU16(b, off + 6U, 0x4f6cU);
    const uint8_t tail[8] = {0xa7, 0xd3, 0xb0, 0xb5, 0xb0, 0xa7, 0x43, 0x14};
    for (std::size_t i = 0U; i < 8U; ++i)
    {
        b[off + 8U + i] = tail[i];
    }
}

void putContext(std::vector<uint8_t>& b, std::size_t off, uint16_t size,
                uint32_t msr)
{
    putU16(b, off, 1U); // MSR registers
    putU16(b, off + 2U, size);
    putU32(b, off + 4U, msr);
}

// One MS Check error info, then an MCG_CAP-style context with a 24-byte array
// and a 128-byte MCA context that starts at STATUS. `padded` adds the 8 bytes
// that align the first context to 48 bytes (UEFI, Linux, coreboot).
std::vector<uint8_t> mcgCapThenBank(bool padded, unsigned errs = 1U,
                                    unsigned ctxs = 2U)
{
    const std::size_t ctx0 = 128U;
    const std::size_t ctx1 = ctx0 + (padded ? 48U : 40U);
    std::vector<uint8_t> b(ctx1 + 16U + 128U, 0U);
    putU64(b, 0U, validBits(true, errs, ctxs));
    putMsCheck(b, 64U);
    putContext(b, ctx0, 24U, kMcgCap);
    putU64(b, ctx0 + 16U, 0x0000000000000117ULL);
    putContext(b, ctx1, 128U, kBank0Status);
    putU64(b, ctx1 + 16U, kStatus);
    return b;
}

// `errs` MS Check error infos, then two 120-byte STATUS-start MCA contexts
// (AGESA layout: 15 registers), aligned or packed, then `tail` bytes of
// `tail_byte`. The ValidBits counts are `count_errs` and `count_ctxs`.
std::vector<uint8_t> twoBanks(unsigned errs, bool packed, std::size_t tail,
                              unsigned count_errs, unsigned count_ctxs,
                              uint8_t tail_byte = 0U)
{
    const std::size_t step = packed ? 136U : 144U;
    const std::size_t ctx0 = 64U + 64U * errs;
    std::vector<uint8_t> b(ctx0 + step + 136U + tail, tail_byte);
    std::fill(b.begin(), b.end() - static_cast<std::ptrdiff_t>(tail), 0U);
    putU64(b, 0U, validBits(true, count_errs, count_ctxs));
    for (unsigned e = 0U; e < errs; ++e)
    {
        putMsCheck(b, 64U + 64U * e);
    }
    putContext(b, ctx0, 120U, kBank0Status);
    putContext(b, ctx0 + step, 120U, kBank1Status);
    for (const std::size_t ctx : {ctx0, ctx0 + step})
    {
        putU64(b, ctx + 16U + 8U, 0x1234U);               // ADDR
        putU64(b, ctx + 16U + 32U, 0x0000009600050f00ULL); // IPID
    }
    putU64(b, ctx0 + 16U, kStatus);
    putU64(b, ctx0 + step + 16U, kStatus1);
    return b;
}

struct Result
{
    nlohmann::json json;
    std::vector<addc::cper::ParseRepair> repairs;
};

Result parseTolerant(const std::vector<uint8_t>& body)
{
    Result r;
    addc::cper::ParseContext context{
        .binary_representation = addc::cper::BinaryRepresentation::Native,
        .repairs = &r.repairs,
    };
    r.json = addc::cper::sections::parse_ia32x64(
        body, addc::cper::SectionDescriptor{}, context);
    return r;
}

bool parsesStrict(const std::vector<uint8_t>& body)
{
    addc::cper::ParseContext strict{.mode = addc::ParseMode::Strict};
    return !addc::cper::sections::parse_ia32x64(
                body, addc::cper::SectionDescriptor{}, strict)
                .is_null();
}

bool hasRepair(const Result& r, const std::string& code)
{
    for (const auto& repair : r.repairs)
    {
        if (repair.code == code)
        {
            return true;
        }
    }
    return false;
}

// Context 0 is the 24-byte MCG_CAP array; context 1 is the 128-byte bank whose
// first register is the STATUS value.
bool mcgCapThenBankDecoded(const nlohmann::json& j)
{
    if (j.is_null() || j["processorErrorInfo"].size() != 1U ||
        j["processorContextInfo"].size() != 2U)
    {
        return false;
    }
    const auto& c0 = j["processorContextInfo"][0];
    const auto& c1 = j["processorContextInfo"][1];
    if (c0["registerArraySize"] != 24U || c0["msrAddress"] != kMcgCap ||
        c1["registerArraySize"] != 128U || c1["msrAddress"] != kBank0Status)
    {
        return false;
    }
    const auto& data = c1["registerArray"]["data"].get_binary();
    uint64_t status = 0U;
    for (std::size_t i = 0U; i < 8U; ++i)
    {
        status |= uint64_t{data[i]} << (8U * i);
    }
    return status == kStatus;
}

uint64_t firstRegister(const nlohmann::json& ctx)
{
    const auto& data = ctx["registerArray"]["data"].get_binary();
    uint64_t value = 0U;
    for (std::size_t i = 0U; i < 8U && i < data.size(); ++i)
    {
        value |= uint64_t{data[i]} << (8U * i);
    }
    return value;
}

// `errs` error infos and the two 120-byte banks of twoBanks().
bool twoBanksDecoded(const nlohmann::json& j, std::size_t errs)
{
    if (j.is_null() || j["processorErrorInfo"].size() != errs ||
        j["processorContextInfo"].size() != 2U)
    {
        return false;
    }
    const auto& c0 = j["processorContextInfo"][0];
    const auto& c1 = j["processorContextInfo"][1];
    return c0["registerArraySize"] == 120U && c0["msrAddress"] == kBank0Status &&
           firstRegister(c0) == kStatus && c1["registerArraySize"] == 120U &&
           c1["msrAddress"] == kBank1Status && firstRegister(c1) == kStatus1;
}

// Section bodies of the Venice validation corpus CPERs (ValidBits 0x47 or
// 0x8b: error count 17 or 34, context count 0, one error info, one context).
const char* const kVeniceBodies[] = {
    // mca-mp5-mp5highsramerror--b21d3a93cede section 0
    "47000000000000000000000000000000000000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000050000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000ffffff0f000000801b0100000040309c"
    "470100000000000000000000000000d0eb070000210100000004433601000200"
    "4701040a00000000000000000000000000000000000000000000000000000000"
    "506572723a204350553020000000000000000000000000004701040a00000000"
    "47010000000000001b0100000000309c",
    // mca-mp5-mp5highsramerror--6a93d15ad817 section 0
    "47000000000000008000000000000000000000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a74314010000000000000000001d0000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000ffffff0f000000801b0100000020a0b2"
    "000000000000000000000000000000d0eb010000030000000004433601000200"
    "9b24040d00000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000",
    // mca-umc-ecserr--d9950d4186d7 section 0
    "47000000000000000000000000000000000000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000050000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000ffff0f00000000801b0109000040209c"
    "ab9aab9aefbeadde00000000000000d0ef03000027000000000f250096000000"
    "5555000a000000000000000000000000000000000000000000000001ff0f0bd0"
    "0000000000000000000000000000000000000000000000000000000a00000000"
    "00000000000000000b010a0000003098",
    // mca-umc-drameccerr--f5eca51b1eef section 0
    "47000000000000000000000000000000000000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000850000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000ffff0f00000000801b010004003120d4"
    "80ee0cd30b00000000000000000000d0ef05000025000000000f550096000000"
    "0080800b55aad8561b0100040010208480ee0cd30b00000000000001f50f0cd0"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000",
    // mca-ls-dcdataerr1--af4f68a03924 section 0
    "47000000000000008000000000000000000000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000150000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000ffffffff1f00008035010c00000840bc"
    "001000000000000000000000fe0f0ad0ef0f00002500000000a22e23b0100000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "506572723a204350553020000000000000060062000000000000000000000000"
    "00000000000000000000000000000000",
    // mca-mpasp-unknown-0x3d-2-events--f9b0c25cbaca section 0
    "8b000000000000000000000000000000100000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000150000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000000000000000000000083d00002000a0"
    "000000000000000000000000000000d0eb0100008000000000000000fd000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000",
    // mca-mpasp-unknown-0x3d-2-events--f9b0c25cbaca section 1
    "8b000000000000000000000000000000100000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000150000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "01002000000000000000000000000000000000000000000000083d00002000a0"
    "000000000000000000000000000000d0eb0100008000000000000000fd000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "00000000000000000000000000000000",
    // no-events--406cb7fda213 section 0
    "47000000000000000000000000000000000000000b00ff000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "577fab4834dc6c4fa7d3b0b5b0a7431401000000000000000000050000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "010020000000000000000000000000007f000000000000800000000000000000"
    "000000000000000000000000fc0f0ad0ed050000270100000070b11318000000"
    "a500004a00000000000000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000026000000000000000000000000000000"
    "00000000000000000000000000000000",
};

std::vector<uint8_t> fromHex(const char* hex)
{
    std::vector<uint8_t> out;
    const auto nibble = [](char c) {
        return static_cast<uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    };
    for (; hex[0] != '\0' && hex[1] != '\0'; hex += 2)
    {
        out.push_back(static_cast<uint8_t>(nibble(hex[0]) << 4U |
                                           nibble(hex[1])));
    }
    return out;
}

} // namespace

int main()
{
    // C4: a padded 24-byte context, then a 128-byte context. The aligned walk
    // finds both, with no repair.
    {
        const auto body = mcgCapThenBank(true);
        const auto r = parseTolerant(body);
        if (!mcgCapThenBankDecoded(r.json) || !r.repairs.empty() ||
            !parsesStrict(body))
        {
            return 1;
        }
    }

    // C4: the same contexts packed with no padding. The aligned walk crosses
    // the body end and the packed walk fills it exactly: use the packed walk
    // and record a repair.
    {
        const auto body = mcgCapThenBank(false);
        const auto r = parseTolerant(body);
        if (!mcgCapThenBankDecoded(r.json) || r.repairs.size() != 1U ||
            !hasRepair(r, "processor_context_alignment_substituted") ||
            parsesStrict(body))
        {
            return 2;
        }
    }

    // The alignment padding after the last context is not register data.
    {
        std::vector<uint8_t> body(128U + 48U, 0U);
        putU64(body, 0U, validBits(true, 1U, 1U));
        putMsCheck(body, 64U);
        putContext(body, 128U, 24U, kMcgCap);
        const auto r = parseTolerant(body);
        if (r.json.is_null() || !r.repairs.empty() ||
            r.json["processorContextInfo"][0]["registerArraySize"] != 24U)
        {
            return 3;
        }
    }

    // C1: CPUID Info always takes 48 bytes. The error info stays at offset 64
    // when the CPUID valid bit is clear.
    {
        auto body = mcgCapThenBank(true);
        putU64(body, 0U, validBits(false, 1U, 2U));
        const auto r = parseTolerant(body);
        if (!mcgCapThenBankDecoded(r.json) || !r.repairs.empty() ||
            r.json["processorErrorInfo"][0]["type"]["name"] != "MS Check Error")
        {
            return 4;
        }
    }

    // C5: both counts zero and a zero payload: no structure is made up.
    {
        std::vector<uint8_t> body(64U + 64U + 16U + 128U, 0U);
        putU64(body, 0U, validBits(true, 0U, 0U));
        const auto r = parseTolerant(body);
        if (r.json.is_null() || !r.repairs.empty() ||
            !r.json["processorErrorInfo"].empty() ||
            !r.json["processorContextInfo"].empty())
        {
            return 5;
        }
    }

    // C5: a zero error count is recovered without a change to the declared
    // context count.
    {
        const auto r = parseTolerant(mcgCapThenBank(true, 0U, 2U));
        if (!mcgCapThenBankDecoded(r.json) || r.repairs.size() != 1U ||
            !hasRepair(r, "processor_error_count_substituted"))
        {
            return 6;
        }
    }

    // C5: a zero context count recovers every context, not only one.
    {
        const auto r = parseTolerant(mcgCapThenBank(true, 1U, 0U));
        if (!mcgCapThenBankDecoded(r.json) || r.repairs.size() != 1U ||
            r.repairs[0].code != "processor_context_count_substituted" ||
            r.repairs[0].substituted_value != 2U)
        {
            return 7;
        }
    }

    // Error count 0 and context count 1, with the context at offset 64: the
    // context is not read as an error info.
    {
        std::vector<uint8_t> body(64U + 16U + 120U, 0U);
        putU64(body, 0U, validBits(true, 0U, 1U));
        putContext(body, 64U, 120U, kBank0Status);
        putU64(body, 80U, kStatus);
        const auto r = parseTolerant(body);
        const auto& ctxs = r.json["processorContextInfo"];
        if (r.json.is_null() || !r.json["processorErrorInfo"].empty() ||
            ctxs.size() != 1U || ctxs[0]["msrAddress"] != kBank0Status ||
            ctxs[0]["registerArraySize"] != 120U ||
            firstRegister(ctxs[0]) != kStatus || !r.repairs.empty())
        {
            return 8;
        }
    }

    // Packed contexts followed by zero padding: use the packed walk.
    {
        const auto r = parseTolerant(twoBanks(1U, true, 16U, 1U, 2U));
        if (!twoBanksDecoded(r.json, 1U) || r.repairs.size() != 1U ||
            r.repairs[0].code != "processor_context_alignment_substituted")
        {
            return 9;
        }
    }

    // Context count 0 with packed contexts: recover the two packed contexts.
    {
        const auto r = parseTolerant(twoBanks(1U, true, 0U, 1U, 0U));
        if (!twoBanksDecoded(r.json, 1U) || r.repairs.size() != 2U ||
            !hasRepair(r, "processor_context_count_substituted") ||
            !hasRepair(r, "processor_context_alignment_substituted"))
        {
            return 10;
        }
    }

    // Aligned contexts followed by zero bytes: the last array does not grow
    // over the zero bytes, and strict mode accepts the section.
    {
        const auto body = twoBanks(1U, false, 32U, 1U, 2U);
        const auto r = parseTolerant(body);
        if (!twoBanksDecoded(r.json, 1U) || !r.repairs.empty() ||
            !parsesStrict(body))
        {
            return 11;
        }
    }

    // An empty (all-zero) error-info slot before a 128-byte MCA context, with
    // both counts 0 (case 12) or with error count 0 and context count 1
    // (case 13): the context is found and the counts are repaired.
    for (const unsigned ctxs : {0U, 1U})
    {
        std::vector<uint8_t> body(128U + 16U + 128U, 0U);
        putU64(body, 0U, validBits(true, 0U, ctxs));
        putContext(body, 128U, 128U, kBank0Status);
        putU64(body, 144U, kStatus);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || r.json["processorErrorInfo"].size() != 1U ||
            c.size() != 1U || c[0]["msrAddress"] != kBank0Status ||
            c[0]["registerArraySize"] != 128U ||
            firstRegister(c[0]) != kStatus ||
            !hasRepair(r, "processor_error_count_substituted") ||
            r.repairs.size() != (ctxs == 0U ? 2U : 1U) || parsesStrict(body))
        {
            return ctxs == 0U ? 12 : 13;
        }
    }

    // Packed contexts followed by non-zero bytes, with context count 0 (case
    // 14) or 2 (case 15): the packed walk decodes both banks and makes up no
    // context.
    for (const unsigned ctxs : {0U, 2U})
    {
        const auto r = parseTolerant(twoBanks(1U, true, 16U, 1U, ctxs, 0xFFU));
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 2U ||
            c[0]["msrAddress"] != kBank0Status ||
            c[0]["registerArraySize"] != 120U ||
            firstRegister(c[0]) != kStatus ||
            c[1]["msrAddress"] != kBank1Status ||
            firstRegister(c[1]) != kStatus1 ||
            !hasRepair(r, "processor_context_alignment_substituted"))
        {
            return ctxs == 0U ? 14 : 15;
        }
    }

    // Venice corpus: a zero context count with a wrong error count (17 or
    // 34). Use the recovered error count of 1, so that the MCA context after
    // the error info is decoded, as origin/main did.
    for (const char* const hex : kVeniceBodies)
    {
        const auto body = fromHex(hex);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || r.json["processorErrorInfo"].size() != 1U ||
            r.json["processorErrorInfo"][0]["type"]["name"] !=
                "MS Check Error" ||
            c.size() != 1U || c[0]["registerContextType"]["value"] != 1 ||
            c[0]["registerArraySize"] != 128U ||
            !std::equal(body.begin() + 144, body.end(),
                        c[0]["registerArray"]["data"].get_binary().begin(),
                        c[0]["registerArray"]["data"].get_binary().end()) ||
            !hasRepair(r, "processor_error_count_substituted") ||
            !hasRepair(r, "processor_context_count_substituted") ||
            hasRepair(r, "processor_error_count_truncated"))
        {
            return 16;
        }
    }

    // A recovered context run must not start a context inside the register
    // data that the last context absorbs: a CONFIG low dword of 0x00100001
    // looks like a context header 32 bytes into the 128-byte array. Keep one
    // context, with ValidBits 0x47 and with both counts zero.
    for (const uint8_t vb : {uint8_t{0x47U}, uint8_t{0x03U}})
    {
        auto body = fromHex(kVeniceBodies[0]);
        body[0] = vb;
        putU32(body, 176U, 0x00100001U);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || r.json["processorErrorInfo"].size() != 1U ||
            c.size() != 1U || c[0]["registerArraySize"] != 128U ||
            c[0]["msrAddress"] != 0U ||
            !std::equal(body.begin() + 144, body.end(),
                        c[0]["registerArray"]["data"].get_binary().begin(),
                        c[0]["registerArray"]["data"].get_binary().end()))
        {
            return vb == 0x47U ? 17 : 18;
        }
    }

    // A zero context count with a context array cut at the body end, with
    // ValidBits 0x07 (case 19) and 0x47 (case 20): keep the cut context and
    // record the repairs, as origin/main did.
    for (const uint8_t vb : {uint8_t{0x07U}, uint8_t{0x47U}})
    {
        auto body = fromHex(kVeniceBodies[2]);
        body[0] = vb;
        body.resize(144U + 20U);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 1U ||
            c[0]["registerContextType"]["value"] != 1 ||
            c[0]["registerArraySize"] != 20U ||
            !std::equal(body.begin() + 144, body.end(),
                        c[0]["registerArray"]["data"].get_binary().begin(),
                        c[0]["registerArray"]["data"].get_binary().end()) ||
            !hasRepair(r, "processor_context_count_substituted") ||
            !hasRepair(r, "register_array_size_substituted") ||
            parsesStrict(body))
        {
            return vb == 0x07U ? 19 : 20;
        }
    }

    // A zero context count with non-zero bytes after the error info that do
    // not start with a context header: keep them as one context, so that the
    // data is not dropped silently.
    {
        std::vector<uint8_t> body(128U + 16U + 32U, 0U);
        putU64(body, 0U, validBits(true, 1U, 0U));
        putMsCheck(body, 64U);
        putU64(body, 128U, 0x00000000FFFF0009ULL); // type 9: not a context
        putU64(body, 144U, kStatus);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 1U ||
            c[0]["registerArraySize"] != 32U ||
            firstRegister(c[0]) != kStatus ||
            !hasRepair(r, "processor_context_count_substituted") ||
            parsesStrict(body))
        {
            return 21;
        }
    }

    // A declared count of two packed contexts with the second array cut at the
    // body end: neither walk is plausible, but only the packed walk passes with
    // a cut last context. Use the packed walk, so that the second context keeps
    // its type, MSR address and data.
    {
        std::vector<uint8_t> body(128U + 24U + 16U + 64U, 0U);
        putU64(body, 0U, validBits(true, 1U, 2U));
        putMsCheck(body, 64U);
        putContext(body, 128U, 8U, 0x2000U);
        putU64(body, 144U, 0xAAAAAAAAAAAAAAAAULL);
        putContext(body, 152U, 0x80U, kBank0Status);
        putU64(body, 168U, kStatus);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 2U ||
            c[0]["registerArraySize"] != 8U ||
            c[1]["registerContextType"]["value"] != 1 ||
            c[1]["msrAddress"] != kBank0Status ||
            c[1]["registerArraySize"] != 64U ||
            firstRegister(c[1]) != kStatus ||
            !hasRepair(r, "register_array_size_substituted") ||
            parsesStrict(body))
        {
            return 22;
        }
    }

    // A zero context count with two aligned contexts and the second array cut
    // at the body end. The run ends at the cut header: count it as the last
    // context, so that the first context does not absorb it.
    {
        std::vector<uint8_t> body(128U + 32U + 16U + 22U, 0U);
        putU64(body, 0U, validBits(true, 1U, 0U));
        putMsCheck(body, 64U);
        putContext(body, 128U, 8U, kBank0Status);
        putU64(body, 144U, kStatus);
        putContext(body, 160U, 0x80U, kBank1Status);
        putU16(body, 160U, 2U);
        putU64(body, 176U, kStatus1);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 2U ||
            c[0]["registerArraySize"] != 8U ||
            c[0]["msrAddress"] != kBank0Status ||
            c[1]["registerContextType"]["value"] != 2 ||
            c[1]["msrAddress"] != kBank1Status ||
            c[1]["registerArraySize"] != 22U ||
            firstRegister(c[1]) != kStatus1 ||
            !hasRepair(r, "processor_context_count_substituted") ||
            !hasRepair(r, "register_array_size_substituted"))
        {
            return 23;
        }
    }

    // Two packed contexts, the second cut at the body end, with a 64 KiB
    // aligned MM address. The aligned walk reads that MM address as a header
    // with type 0 and a very large array, so both cut walks pass. Use the walk
    // whose cut array has fewer bytes outside the body (packed), for a
    // declared and for a zero context count.
    for (const unsigned ctxs : {2U, 0U})
    {
        std::vector<uint8_t> body(128U + 136U + 16U + 11U, 0U);
        putU64(body, 0U, validBits(true, 1U, ctxs));
        putMsCheck(body, 64U);
        putContext(body, 128U, 120U, kBank0Status);
        putU64(body, 144U, kStatus);
        putContext(body, 264U, 19U, kBank1Status);
        putU16(body, 264U, 0U);
        putU64(body, 272U, 0xFED80000ULL);
        putU64(body, 280U, kStatus1);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 2U ||
            c[0]["registerArraySize"] != 120U ||
            c[0]["msrAddress"] != kBank0Status ||
            c[1]["registerContextType"]["value"] != 0 ||
            c[1]["msrAddress"] != kBank1Status ||
            c[1]["mmRegisterAddress"] != 0xFED80000ULL ||
            c[1]["registerArraySize"] != 11U ||
            firstRegister(c[1]) != kStatus1 ||
            !hasRepair(r, "processor_context_alignment_substituted"))
        {
            return ctxs == 0U ? 25 : 24;
        }
    }

    // A declared count of two aligned contexts, the second with an empty
    // register array (UEFI does not forbid it). The aligned walk is plausible:
    // keep it, so that the packed walk does not read the padding as a header.
    {
        std::vector<uint8_t> body(256U, 0U);
        putU64(body, 0U, validBits(true, 1U, 2U));
        putMsCheck(body, 64U);
        putU16(body, 128U, 3U);
        putU16(body, 130U, 94U);
        for (std::size_t i = 0U; i < 94U; ++i)
        {
            body[144U + i] = static_cast<uint8_t>(i + 1U);
        }
        putU16(body, 240U, 2U);
        putU32(body, 244U, 0x11223344U);
        putU64(body, 248U, 0x5566778899AABBCCULL);
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 2U ||
            c[0]["registerContextType"]["value"] != 3 ||
            c[0]["registerArraySize"] != 94U ||
            c[1]["registerContextType"]["value"] != 2 ||
            c[1]["registerArraySize"] != 0U ||
            c[1]["msrAddress"] != 0x11223344U ||
            c[1]["mmRegisterAddress"] != 0x5566778899AABBCCULL ||
            !r.repairs.empty() || !parsesStrict(body))
        {
            return 26;
        }
    }

    // A declared count of three packed contexts, the second with an empty
    // register array. Use the packed walk, so that the third context keeps its
    // header and data.
    {
        std::vector<uint8_t> body(128U + 136U + 16U + 136U, 0U);
        putU64(body, 0U, validBits(true, 1U, 3U));
        putMsCheck(body, 64U);
        putContext(body, 128U, 120U, 0x10U);
        std::fill(body.begin() + 144, body.begin() + 264, uint8_t{0xA1});
        putContext(body, 264U, 0U, 0x20U);
        putContext(body, 280U, 120U, 0x30U);
        std::fill(body.begin() + 296, body.end(), uint8_t{0xC3});
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 3U ||
            c[0]["registerArraySize"] != 120U ||
            c[0]["msrAddress"] != 0x10U ||
            c[1]["registerContextType"]["value"] != 1 ||
            c[1]["registerArraySize"] != 0U ||
            c[1]["msrAddress"] != 0x20U ||
            c[2]["registerContextType"]["value"] != 1 ||
            c[2]["registerArraySize"] != 120U ||
            c[2]["msrAddress"] != 0x30U ||
            firstRegister(c[2]) != 0xC3C3C3C3C3C3C3C3ULL ||
            r.repairs.size() != 1U ||
            !hasRepair(r, "processor_context_alignment_substituted"))
        {
            return 27;
        }
    }

    // A zero context count with two packed contexts: a 120-byte MCA context,
    // then a memory-mapped context with a non-zero MM address. The aligned walk
    // reads that MM address as a cut header (type 0, a very large array). The
    // packed walk ends with no cut context: keep the packed walk.
    {
        std::vector<uint8_t> body(128U + 136U + 16U + 128U, 0U);
        putU64(body, 0U, validBits(true, 1U, 0U));
        putMsCheck(body, 64U);
        putContext(body, 128U, 120U, kBank0Status);
        putU64(body, 144U, kStatus);
        putU16(body, 264U, 7U);
        putU16(body, 266U, 128U);
        putU64(body, 272U, 0xFEE00000ULL);
        for (std::size_t i = 0; i < 128U; ++i)
        {
            body[280U + i] = static_cast<uint8_t>(i);
        }
        const auto r = parseTolerant(body);
        const auto& c = r.json["processorContextInfo"];
        if (r.json.is_null() || c.size() != 2U ||
            c[0]["registerArraySize"] != 120U ||
            c[0]["msrAddress"] != kBank0Status ||
            c[1]["registerContextType"]["value"] != 7 ||
            c[1]["registerArraySize"] != 128U ||
            c[1]["mmRegisterAddress"] != 0xFEE00000ULL ||
            firstRegister(c[1]) != 0x0706050403020100ULL ||
            hasRepair(r, "register_array_size_substituted") ||
            !hasRepair(r, "processor_context_alignment_substituted"))
        {
            return 28;
        }
    }

    return 0;
}
