// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "cper-section-ia32x64.hpp"

#include "../base64.hpp"
#include "../endian.hpp"
#include "addc/detail/format.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

namespace addc::cper::sections
{

using addc::cper::read_u16_le;
using addc::cper::read_u32_le;
using addc::cper::read_u64_le;

namespace
{

// --- IA32/x64 Processor section GUID -----------------------------------------
//   dc3ea0b0-a144-4797-b95b-53fa242b6e1d
inline constexpr Guid kIa32X64Guid{
    0xdc3ea0b0U,
    0xa144U,
    0x4797U,
    {0xb9U, 0x5bU, 0x53U, 0xfaU, 0x24U, 0x2bU, 0x6eU, 0x1dU}};

// --- Error type GUIDs --------------------------------------------------------
inline constexpr Guid kCacheCheckGuid{
    0xa55701f5U,
    0xe3efU,
    0x43deU,
    {0xacU, 0x72U, 0x24U, 0x9bU, 0x57U, 0x3fU, 0xadU, 0x2cU}};
inline constexpr Guid kTlbCheckGuid{
    0xfc06b535U,
    0x5e1fU,
    0x4562U,
    {0x9fU, 0x25U, 0x0aU, 0x3bU, 0x9aU, 0xdbU, 0x63U, 0xc3U}};
inline constexpr Guid kBusCheckGuid{
    0x1cf3f8b3U,
    0xc5b1U,
    0x49a2U,
    {0xaaU, 0x59U, 0x5eU, 0xefU, 0x92U, 0xffU, 0xa6U, 0x3cU}};
inline constexpr Guid kMsCheckGuid{
    0x48ab7f57U,
    0xdc34U,
    0x4f6cU,
    {0xa7U, 0xd3U, 0xb0U, 0xb5U, 0xb0U, 0xa7U, 0x43U, 0x14U}};

// --- Context type names
// -------------------------------------------------------
constexpr std::string_view ia32x64ContextTypeName(uint16_t t) noexcept
{
    switch (t)
    {
        case 0:
            return "Unclassified Data";
        case 1:
            return "MSR Registers";
        case 2:
            return "32-bit Mode Execution Context";
        case 3:
            return "64-bit Mode Execution Context";
        case 4:
            return "FXSave Context";
        case 5:
            return "32-bit Mode Debug Registers";
        case 6:
            return "64-bit Mode Debug Registers";
        case 7:
            return "Memory Mapper Registers";
        default:
            return "Unknown (Reserved)";
    }
}

// --- MS Check error type names
// ------------------------------------------------
constexpr std::string_view msCheckErrorTypeName(uint32_t v) noexcept
{
    switch (v)
    {
        case 0:
            return "No Error";
        case 1:
            return "Unclassified";
        case 2:
            return "Microcode ROM Parity Error";
        case 3:
            return "External Error";
        case 4:
            return "FRC Error";
        case 5:
            return "Internal Unclassified";
        default:
            return "Unknown (Processor Specific)";
    }
}

// --- Portable LE readers
// ------------------------------------------------------

// --- Parse a 16-byte GUID from body at position pos
// ---------------------------
Guid readGuid(std::span<const uint8_t> d, std::size_t pos) noexcept
{
    if (pos + 16U > d.size())
    {
        return Guid{};
    }
    std::span<const uint8_t, 16> bytes{d.data() + pos, 16U};
    return Guid::parse(bytes);
}

// --- Determine error type name from GUID
// --------------------------------------
std::string ia32x64ErrorTypeName(const Guid& g)
{
    if (g == kCacheCheckGuid)
    {
        return "Cache Check Error";
    }
    if (g == kTlbCheckGuid)
    {
        return "TLB Check Error";
    }
    if (g == kBusCheckGuid)
    {
        return "Bus Check Error";
    }
    if (g == kMsCheckGuid)
    {
        return "MS Check Error";
    }
    return "Unknown";
}

// --- Build ProcessorErrorInfo JSON entry -------------------------------------
// Each entry is 64 bytes starting at body[offset].
// Layout:
//   offset+ 0: 16-byte type GUID
//   offset+16: 8-byte validation bits
//   offset+24: 8-byte check info
//   offset+32: 8-byte target identifier
//   offset+40: 8-byte requestor identifier
//   offset+48: 8-byte responder identifier
//   offset+56: 8-byte instruction pointer
nlohmann::json parseProcErrorInfo(std::span<const uint8_t> body,
                                  std::size_t offset,
                                  const ParseContext& context)
{
    if (offset + 64U > body.size())
    {
        return nullptr;
    }

    const Guid type_guid = readGuid(body, offset);
    const std::string type_name = ia32x64ErrorTypeName(type_guid);
    const uint64_t validation_bits = read_u64_le(body, offset + 16U);
    const uint64_t check_info = read_u64_le(body, offset + 24U);
    const uint64_t target_id = read_u64_le(body, offset + 32U);
    const uint64_t requestor_id = read_u64_le(body, offset + 40U);
    const uint64_t responder_id = read_u64_le(body, offset + 48U);
    const uint64_t instr_ptr = read_u64_le(body, offset + 56U);

    nlohmann::json entry;
    entry["type"] = {{"guid", type_guid.to_string()}, {"name", type_name}};
    entry["validationBits"] = validation_bits;

    // Build checkInfo: MS Check gets structured expansion, others get base64
    if (type_name == "MS Check Error")
    {
        const uint32_t error_type_val = (check_info >> 16U) & 0x7U;
        nlohmann::json ci;
        ci["data"] = check_info;
        ci["errorType"] = {
            {"value", error_type_val},
            {"name", std::string{msCheckErrorTypeName(error_type_val)}},
        };
        if (((check_info >> 1U) & 0x1U) != 0U)
        {
            ci["processorContextCorrupt"] = bool((check_info >> 19U) & 0x1U);
        }
        if (((check_info >> 2U) & 0x1U) != 0U)
        {
            ci["uncorrected"] = bool((check_info >> 20U) & 0x1U);
        }
        if (((check_info >> 3U) & 0x1U) != 0U)
        {
            ci["preciseIP"] = bool((check_info >> 21U) & 0x1U);
        }
        if (((check_info >> 4U) & 0x1U) != 0U)
        {
            ci["restartableIP"] = bool((check_info >> 22U) & 0x1U);
        }
        if (((check_info >> 5U) & 0x1U) != 0U)
        {
            ci["overflow"] = bool((check_info >> 23U) & 0x1U);
        }
        entry["checkInfo"] = std::move(ci);
    }
    else
    {
        // For Cache/TLB/Bus check errors, encode check_info as 8-byte LE
        // base-64
        std::array<uint8_t, 8> ci_bytes{};
        for (std::size_t i = 0U; i < 8U; ++i)
        {
            ci_bytes[i] =
                static_cast<uint8_t>((check_info >> (8U * i)) & 0xFFU);
        }
        entry["checkInfo"] =
            detail::encode_binary(std::span<const uint8_t>{ci_bytes}, context);
    }

    // Conditional fields driven by validation bits
    if (((validation_bits >> 1U) & 0x1U) != 0U)
    {
        entry["targetAddressID"] = target_id;
    }
    if (((validation_bits >> 2U) & 0x1U) != 0U)
    {
        entry["requestorID"] = requestor_id;
    }
    if (((validation_bits >> 3U) & 0x1U) != 0U)
    {
        entry["responderID"] = responder_id;
    }
    if (((validation_bits >> 4U) & 0x1U) != 0U)
    {
        entry["instructionPointer"] = instr_ptr;
    }

    return entry;
}

// --- Context walk helpers ----------------------------------------------------
// UEFI and Linux cper-x86.c step each context by ALIGN(16 + size, 16); coreboot
// pads each context to 16 bytes and keeps the unpadded array size.
constexpr std::size_t align16(std::size_t n) noexcept
{
    return (n + 15U) & ~std::size_t{15U};
}

std::size_t contextStep(std::size_t arr_size, bool aligned) noexcept
{
    return aligned ? align16(16U + arr_size) : 16U + arr_size;
}

bool allZero(std::span<const uint8_t> body, std::size_t from,
             std::size_t to) noexcept
{
    to = std::min(to, body.size());
    return from >= to ||
           std::all_of(body.begin() + static_cast<std::ptrdiff_t>(from),
                       body.begin() + static_cast<std::ptrdiff_t>(to),
                       [](uint8_t b) { return b == 0U; });
}

// A context header with a known type and a non-empty array that fits in the
// body (UEFI Table N-8 defines types 0-7). With `allow_empty`, the array can be
// empty (UEFI does not forbid it) when the type or the MSR address is not
// zero, so that zero bytes (padding or a zero register) do not pass as an
// empty context. The zero-count recovery cannot tell an empty context from
// padding, so it does not allow empty contexts.
bool plausibleContext(std::span<const uint8_t> body, std::size_t offset,
                      bool allow_empty = false)
{
    if (offset + 16U > body.size())
    {
        return false;
    }
    const uint16_t type = read_u16_le(body, offset);
    const std::size_t arr_size = read_u16_le(body, offset + 2U);
    const bool empty_ok =
        allow_empty && (type != 0U || read_u32_le(body, offset + 4U) != 0U);
    return type <= 7U && (arr_size != 0U || empty_ok) &&
           arr_size <= body.size() - offset - 16U;
}

// The end of `count` plausible contexts from `start`, or std::nullopt when one
// of them is not plausible. An empty context with a non-zero type or MSR
// address is plausible here. The end can pass the body end by the padding of
// the last aligned context. With `cut_last`, the last context can also be cut:
// its header fits, its type is known and its array is not empty, but the array
// crosses the body end. The end of a cut last context has no padding, so that
// the end minus the body size is the number of declared bytes that are not in
// the body.
std::optional<std::size_t> plausibleContextWalkEnd(
    std::span<const uint8_t> body, std::size_t start, int count, bool aligned,
    bool cut_last = false)
{
    std::size_t offset = start;
    for (int n = 0; n < count; ++n)
    {
        const bool cut = cut_last && n + 1 == count &&
                         offset + 16U <= body.size() &&
                         read_u16_le(body, offset) <= 7U &&
                         read_u16_le(body, offset + 2U) != 0U;
        const bool fits = plausibleContext(body, offset, true);
        if (!cut && !fits)
        {
            return std::nullopt;
        }
        offset += contextStep(read_u16_le(body, offset + 2U), aligned && fits);
    }
    return offset;
}

// Recovery for a zero ProcessorErrorInfo count: the run of 64-byte entries with
// a known error type GUID. One entry when the first is not known but has data;
// none when the first is zero padding or a plausible context header. Empty
// (all-zero) error-info slots before a plausible context are counted, so that
// the context is found.
int recoverErrorInfoCount(std::span<const uint8_t> body)
{
    int count = 0;
    for (std::size_t offset = 64U; count < 63 && offset + 64U <= body.size();
         offset += 64U, ++count)
    {
        if (ia32x64ErrorTypeName(readGuid(body, offset)) == "Unknown")
        {
            break;
        }
    }
    if (count == 0 && body.size() >= 128U && !allZero(body, 64U, 128U) &&
        !plausibleContext(body, 64U))
    {
        count = 1;
    }
    const auto ctx_at = [](int k) { return 64U + 64U * std::size_t(k); };
    if (plausibleContext(body, ctx_at(count)))
    {
        return count;
    }
    for (int k = count; k < 63 && allZero(body, ctx_at(k), ctx_at(k + 1)) &&
                        ctx_at(k + 1) + 16U <= body.size();
         ++k)
    {
        if (plausibleContext(body, ctx_at(k + 1)))
        {
            return k + 1;
        }
    }
    return count;
}

struct ContextRun
{
    int count = 0;
    bool aligned = true;
};

// Recovery for a zero ProcessorContextInfo count: the run of plausible
// contexts, which ends at a zero header (padding). Walk both the aligned and
// the packed layout and keep the longer run; a tie keeps the aligned run. The
// caller uses the walk that gave the count.
// The last context absorbs the bytes after its declared array, so a context
// found in those bytes can be register data. After a run of more than one
// context, the bytes from the first non-zero byte to the body end must be
// fewer than a context needs (a 16-byte header and a non-empty array).
// Otherwise the walk is out of step: use the longest shorter run that ends
// this way, or one context.
// A header with a known type and a non-empty array that crosses the body end
// (a cut payload) is one context, also when it ends a run; the parser cuts its
// array. When both runs have the same count and the aligned run ends with a
// cut context, keep the packed run when it ends with no cut context, or when
// its cut array has fewer declared bytes outside the body (a walk out of step
// reads register data as the header).
ContextRun recoverContextCount(std::span<const uint8_t> body,
                               std::size_t start)
{
    if (start + 16U <= body.size() && !plausibleContext(body, start) &&
        read_u16_le(body, start) <= 7U && read_u16_le(body, start + 2U) != 0U)
    {
        return ContextRun{1, true};
    }
    // The clean count, and the end of the declared array of a cut last
    // context (zero when the run does not end with a cut context).
    const auto run = [&](bool aligned) {
        int count = 0;
        std::size_t offset = start;
        int clean_count = 0;
        for (; count < 63 && plausibleContext(body, offset);)
        {
            offset += contextStep(read_u16_le(body, offset + 2U), aligned);
            ++count;
            std::size_t tail = std::min(offset, body.size());
            while (tail < body.size() && body[tail] == 0U)
            {
                ++tail;
            }
            if (count == 1 || tail + 17U > body.size())
            {
                clean_count = count;
            }
        }
        if (count < 63 && offset + 16U <= body.size() &&
            read_u16_le(body, offset) <= 7U &&
            read_u16_le(body, offset + 2U) != 0U)
        {
            return std::pair{count + 1,
                             offset + 16U + read_u16_le(body, offset + 2U)};
        }
        return std::pair{clean_count, std::size_t{0}};
    };
    const auto [aligned_count, aligned_cut_end] = run(true);
    const auto [packed_count, packed_cut_end] = run(false);
    const bool packed_cut_shorter = packed_count == aligned_count &&
                                    aligned_cut_end != 0U &&
                                    (packed_cut_end == 0U ||
                                     packed_cut_end < aligned_cut_end);
    return packed_count > aligned_count || packed_cut_shorter
               ? ContextRun{packed_count, false}
               : ContextRun{aligned_count, true};
}

// Choose the walk for a declared context count. The aligned walk is the
// default. Use the packed walk when its contexts are all plausible and either
// the aligned contexts are not, or only the packed walk is followed by zero
// bytes. Non-zero bytes after the chosen walk do not change the walk.
// When neither walk is plausible, a cut payload can end the walk inside the
// last context: use the packed walk when only the packed walk passes with a
// cut last context, or when both pass and the packed cut array has fewer
// declared bytes outside the body. A walk out of step reads register data as
// the last header, which usually declares a much larger array.
bool alignedWalkForCount(std::span<const uint8_t> body, std::size_t start,
                         int count)
{
    const auto aligned_end = plausibleContextWalkEnd(body, start, count, true);
    if (aligned_end && allZero(body, *aligned_end, body.size()))
    {
        return true;
    }
    const auto packed_end = plausibleContextWalkEnd(body, start, count, false);
    if (!aligned_end && !packed_end)
    {
        const auto packed_cut =
            plausibleContextWalkEnd(body, start, count, false, true);
        const auto aligned_cut =
            plausibleContextWalkEnd(body, start, count, true, true);
        return !(packed_cut && (!aligned_cut || *packed_cut < *aligned_cut));
    }
    return !(packed_end && (!aligned_end ||
                            allZero(body, *packed_end, body.size())));
}

// --- Build ProcessorContextInfo JSON entry
// ------------------------------------ Variable-size: 16-byte header +
// register_array_size bytes. Layout:
//   offset+ 0: 2-byte context type
//   offset+ 2: 2-byte register array size
//   offset+ 4: 4-byte MSR address
//   offset+ 8: 8-byte MM register address
//   offset+16: register_array_size bytes of register array data
// A declared array that crosses the body end is cut at the body end. Only the
// last context absorbs trailing bytes; its alignment padding and trailing zero
// bytes are not data.
nlohmann::json parseProcContextInfo(std::span<const uint8_t> body,
                                    std::size_t offset, ParseContext& context,
                                    bool last, bool aligned)
{
    if (offset + 16U > body.size())
    {
        return nullptr;
    }

    const uint16_t ctx_type = read_u16_le(body, offset + 0U);
    uint16_t arr_size = read_u16_le(body, offset + 2U);
    const uint32_t msr_addr = read_u32_le(body, offset + 4U);
    const uint64_t mm_addr = read_u64_le(body, offset + 8U);

    // Compute bytes available for register array data from this context's
    // header to end of body.
    const std::size_t body_remaining =
        (body.size() > offset + 16U) ? (body.size() - offset - 16U) : 0U;

    const uint16_t declared_arr_size = arr_size;
    const bool padded_last =
        aligned && contextStep(declared_arr_size, true) == 16U + body_remaining;
    const bool zero_tail =
        allZero(body, offset + 16U + declared_arr_size, body.size());
    const auto effective_arr_size =
        (declared_arr_size > body_remaining ||
         (last && !padded_last && !zero_tail))
            ? static_cast<uint16_t>(std::min(
                  body_remaining, static_cast<std::size_t>(UINT16_MAX)))
            : declared_arr_size;
    if (declared_arr_size != effective_arr_size)
    {
        if (!context.repair(
                "register_array_size_substituted", "register_array_size",
                declared_arr_size, effective_arr_size,
                declared_arr_size > effective_arr_size
                    ? "declared register array exceeds the section body"
                    : "declared register array omits bounded trailing "
                      "register data"))
        {
            return nullptr;
        }
        arr_size = effective_arr_size;
    }

    const auto reg_span = body.subspan(offset + 16U, arr_size);

    nlohmann::json entry;
    entry["registerContextType"] = {
        {"value", static_cast<int64_t>(ctx_type)},
        {"name", std::string{ia32x64ContextTypeName(ctx_type)}},
    };
    entry["registerArraySize"] = static_cast<uint64_t>(arr_size);
    entry["msrAddress"] = static_cast<uint64_t>(msr_addr);
    entry["mmRegisterAddress"] = mm_addr;
    entry["registerArray"] =
        nlohmann::json{{"data", detail::encode_binary(reg_span, context)}};

    return entry;
}

} // anonymous namespace

// --- IA32/x64 classification ------------------------------------------------

bool matches_ia32x64(const RecordHeader& /*header*/,
                     const SectionDescriptor& desc) noexcept
{
    return desc.section_type == kIa32X64Guid;
}

// --- IA32/x64 parsing -------------------------------------------------------
// Body layout:
//   0:  8-byte ValidBits
//   8:  8-byte APIC ID
//   16: 48-byte CPUID info (eax, ebx, ecx, edx each 8-bytes, 16-byte reserved)
//   64: N Ã— 64-byte ProcessorErrorInfo  (N = bits[7:2] of ValidBits)
//   64+N*64: M Ã— variable ProcessorContextInfo (M = bits[13:8] of ValidBits)

nlohmann::json parse_ia32x64(std::span<const uint8_t> body,
                             const SectionDescriptor& desc)
{
    ParseContext context;
    return parse_ia32x64(body, desc, context);
}

nlohmann::json parse_ia32x64(
    std::span<const uint8_t> body, const SectionDescriptor& /*desc*/,
    ParseContext& context)
{
    if (body.size() < 64U)
    {
        return nullptr;
    }

    const uint64_t valid_bits = read_u64_le(body, 0U);
    const uint64_t apic_id = read_u64_le(body, 8U);

    const bool apic_id_valid = (valid_bits & 0x1U) != 0U;
    const bool cpuid_valid = (valid_bits & 0x2U) != 0U;
    const int err_info_num = static_cast<int>((valid_bits >> 2U) & 0x3FU);
    const int ctx_info_num = static_cast<int>((valid_bits >> 8U) & 0x3FU);

    // CPUID: eax@16, ebx@24, ecx@32, edx@40 (each 8 bytes LE)
    nlohmann::json cpuid_info;
    if (cpuid_valid)
    {
        cpuid_info = {
            {"eax", read_u64_le(body, 16U)},
            {"ebx", read_u64_le(body, 24U)},
            {"ecx", read_u64_le(body, 32U)},
            {"edx", read_u64_le(body, 40U)},
        };
    }
    else
    {
        cpuid_info = {{"eax", 0U}, {"ebx", 0U}, {"ecx", 0U}, {"edx", 0U}};
    }

    // Some records encode zero in a ValidBits count field. Recover only the
    // zero count, from the structures present in the body. Zero padding
    // recovers no structure.
    int eff_err_num =
        err_info_num < 1 ? recoverErrorInfoCount(body) : err_info_num;
    // A zero context count can come with a wrong error count (Venice ValidBits
    // 0x47 and 0x8b give 17 and 34 for one error info). Use the recovered
    // error count when the declared count hides the contexts that the
    // recovered count finds.
    if (ctx_info_num < 1 && err_info_num >= 1)
    {
        const auto ctx_at = [](int n) {
            return 64U + 64U * static_cast<std::size_t>(n);
        };
        const int recovered = recoverErrorInfoCount(body);
        if (recovered < err_info_num &&
            recoverContextCount(body, ctx_at(err_info_num)).count == 0 &&
            recoverContextCount(body, ctx_at(recovered)).count > 0)
        {
            eff_err_num = recovered;
        }
    }
    const std::size_t ctx_start =
        64U + static_cast<std::size_t>(eff_err_num) * 64U;
    ContextRun ctx_run =
        ctx_info_num < 1
            ? recoverContextCount(body, ctx_start)
            : ContextRun{ctx_info_num,
                         alignedWalkForCount(body, ctx_start, ctx_info_num)};
    // Non-zero bytes after the error infos with no recovered context are one
    // context, as origin/main read them, so that the data loss is not silent.
    if (ctx_run.count == 0 && ctx_start < body.size() &&
        !allZero(body, ctx_start, body.size()))
    {
        ctx_run = ContextRun{1, true};
    }
    const int eff_ctx_num = ctx_run.count;
    if (err_info_num != eff_err_num &&
        !context.repair(
            "processor_error_count_substituted",
            "processor_error_info_count",
            static_cast<uint64_t>(err_info_num),
            static_cast<uint64_t>(eff_err_num),
            err_info_num < 1
                ? "zero count conflicts with the bounded processor payload"
                : "declared count hides the processor contexts"))
    {
        return nullptr;
    }
    if (ctx_info_num != eff_ctx_num &&
        !context.repair(
            "processor_context_count_substituted",
            "processor_context_info_count",
            static_cast<uint64_t>(ctx_info_num),
            static_cast<uint64_t>(eff_ctx_num),
            "zero count conflicts with the bounded processor payload"))
    {
        return nullptr;
    }

    nlohmann::json proc_err_array = nlohmann::json::array();
    for (int n = 1; n <= eff_err_num; ++n)
    {
        const std::size_t offset = static_cast<std::size_t>(n) * 64U;
        if (auto entry = parseProcErrorInfo(body, offset, context);
            !entry.is_null())
        {
            proc_err_array.push_back(std::move(entry));
        }
    }
    if (proc_err_array.size() != static_cast<std::size_t>(eff_err_num) &&
        !context.repair(
            "processor_error_count_truncated", "processor_error_info_count",
            static_cast<uint64_t>(eff_err_num), proc_err_array.size(),
            "declared processor error entries do not fit in the section "
            "body"))
    {
        return nullptr;
    }

    std::size_t ctx_offset = ctx_start;

    // Contexts are 16-byte aligned. Some producers pack them instead; the
    // context run above selects the walk.
    const bool aligned = ctx_run.aligned;
    if (!aligned &&
        !context.repair("processor_context_alignment_substituted",
                        "processor_context_alignment", 16U, 1U,
                        "contexts are packed without the 16-byte alignment"))
    {
        return nullptr;
    }

    nlohmann::json proc_ctx_array = nlohmann::json::array();
    for (int n = 0; n < eff_ctx_num; ++n)
    {
        auto entry = parseProcContextInfo(body, ctx_offset, context,
                                          n + 1 == eff_ctx_num, aligned);
        if (entry.is_null())
        {
            break;
        }

        // Advance by this context's size (16 header + arr_size, aligned).
        const uint16_t arr_sz = entry["registerArraySize"].get<uint16_t>();
        ctx_offset += contextStep(arr_sz, aligned);

        proc_ctx_array.push_back(std::move(entry));
    }
    if (proc_ctx_array.size() != static_cast<std::size_t>(eff_ctx_num) &&
        !context.repair(
            "processor_context_count_truncated", "processor_context_info_count",
            static_cast<uint64_t>(eff_ctx_num), proc_ctx_array.size(),
            "declared processor context entries do not fit in the section "
            "body"))
    {
        return nullptr;
    }

    nlohmann::json j;
    j["sectionValidBits"] = addc::format("0x{:x}", valid_bits);
    j["apicIdValid"] = apic_id_valid;
    j["cpuidValid"] = cpuid_valid;
    j["processorErrorInfoNum"] = err_info_num;
    j["processorContextInfoNum"] = ctx_info_num;
    j["localAPICID"] = apic_id;
    j["cpuidInfo"] = std::move(cpuid_info);
    j["processorErrorInfo"] = std::move(proc_err_array);
    j["processorContextInfo"] = std::move(proc_ctx_array);

    return j;
}

} // namespace addc::cper::sections
