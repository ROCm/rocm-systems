// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#include "section_helpers.hpp"

namespace addc::pipeline
{

using namespace detail;

namespace
{

// AMD Crashdump section layouts. Blob offsets are relative to the
// ProcessorContext (section body offset 128); the MCA banks start right after
// its 16-byte header (section body offset 144).
//
// Legacy, sectionLength 65536 or 65680 and registerArraySize <= 32 x 128:
//   +16     MCA banks, one 128-byte bank per 512-byte slot (32 slots)
//   +16400  OrigWdt, 512 bytes (DF::OrigWdt[0..7] 8 x 16 bytes + reserved)
//   +16912  DBG_LOG (48496 bytes) until the section end
// Older firmware (Program 1 Gen1 minor 0-1, MI300A/C Gen1 minor 2) declares
// 65680 bytes: the same layout followed by 144 zero bytes.
//
// Dynamic (packed), any other sectionLength / registerArraySize:
//   +16             registerArraySize / 128 MCA banks, 128 bytes each
//   +16 + ras       OrigWdt, 512 bytes
//   +528 + ras      DBG_LOG until the section end
//
// Only fatal MCA (context type 1/2) and non-MCA fatal (context type 0 with no
// register array) sections can be packed.
//
// Assumption: the DBG_LOG of a packed section never exceeds the legacy
// DBG_LOG area (48496 bytes). A packed section with <= 32 banks is then at
// most 144 + 32 x 128 + 512 + 48496 = 53248 bytes and never has a legacy
// sectionLength. A packed section with <= 32 banks and 60784 bytes of DBG_LOG
// or more can reach 65536 or 65680 bytes; it would be decoded with the legacy
// layout.
constexpr std::size_t kContextOffset = 128U;
constexpr std::size_t kLegacySectionLength = 65536U;
constexpr std::size_t kOldLegacySectionLength = 65680U;
constexpr std::size_t kMcaBankSize = 128U;
constexpr std::size_t kLegacyMaxArraySize =
    CrashdumpData::kNumBanks * kMcaBankSize;
constexpr std::size_t kOrigWdtSize = 512U;
constexpr std::size_t kLegacyWdtOffset = 16400U;
constexpr std::size_t kLegacyDbgLogOffset = 16912U;

struct CrashdumpLayout
{
    bool dynamic{};
    std::size_t bank_count{};
    std::size_t bank_stride{};
    std::size_t wdt_offset{};
    std::size_t dbg_log_offset{};
};

[[nodiscard]] CrashdumpLayout crashdumpLayout(uint16_t context_type,
                                              uint16_t array_size,
                                              uint64_t section_length) noexcept
{
    const bool packable = context_type == 1U || context_type == 2U ||
                          (context_type == 0U && array_size == 0U);
    const bool legacy = (section_length == kLegacySectionLength ||
                         section_length == kOldLegacySectionLength) &&
                        array_size <= kLegacyMaxArraySize;
    // A register array that is not whole banks or does not fit the section
    // is not a valid packed layout; fall back to the legacy offsets.
    const bool fits = array_size % kMcaBankSize == 0U &&
                      kContextOffset + kContextHeaderSize + array_size +
                              kOrigWdtSize <=
                          section_length;
    if (packable && !legacy && fits)
    {
        return CrashdumpLayout{
            .dynamic = true,
            .bank_count = array_size / kMcaBankSize,
            .bank_stride = kMcaBankSize,
            .wdt_offset = kContextHeaderSize + array_size,
            .dbg_log_offset = kContextHeaderSize + array_size + kOrigWdtSize,
        };
    }
    return CrashdumpLayout{
        .dynamic = false,
        .bank_count = CrashdumpData::kNumBanks,
        .bank_stride = CrashdumpData::kBankStride,
        .wdt_offset = kLegacyWdtOffset,
        .dbg_log_offset = kLegacyDbgLogOffset,
    };
}

} // namespace

std::optional<AmdEpycCrashdumpSection> parseEpycCrashdumpSection(
    const nlohmann::json& descriptor, const nlohmann::json& section,
    [[maybe_unused]] std::string* error_out)
{
    const nlohmann::json* body = json_obj(section, "AmdEpyc");
    if (body == nullptr)
    {
        return std::nullopt;
    }

    AmdEpycCrashdumpSection sec;
    fill_common_metadata(sec, descriptor, "venice");
    sec.descriptor_flags = parse_descriptor_flags(descriptor);

    sec.apic_id_valid = json_bool(*body, "apicIdValid").value_or(false);
    sec.apic_id = json_u64(*body, "apicId").value_or(0U);
    sec.cpuid_valid = json_bool(*body, "cpuidValid").value_or(false);
    if (sec.cpuid_valid)
    {
        if (const nlohmann::json* cpuid = json_obj(*body, "cpuidInfo"))
        {
            sec.cpuid = parse_cpuid(*cpuid);
        }
    }

    const nlohmann::json* contexts = json_arr(*body, "processorContextInfo");
    if (contexts == nullptr)
    {
        return sec;
    }

    sec.contexts.reserve(contexts->size());

    for (const auto& ctx : *contexts)
    {
        EpycProcessorContext ectx;

        const auto blob_opt = json_bytes(ctx, "data");

        if (blob_opt && blob_opt->size() >= kContextHeaderSize)
        {
            const auto& blob = *blob_opt;
            const std::span<const uint8_t> sp{blob};

            ectx.context_type = read_u16_le(sp, 0U);
            ectx.array_size = read_u16_le(sp, 2U);
            ectx.ucode = read_u32_le(sp, 4U);
            ectx.ppin = read_u64_le(sp, 8U);

            const CrashdumpLayout layout = crashdumpLayout(
                ectx.context_type, ectx.array_size,
                json_u64(descriptor, "sectionLength")
                    .value_or(kContextOffset + blob.size()));

            if (ectx.context_type == 1U || ectx.context_type == 2U)
            {
                // MCA banks: blob offset 16, legacy 32 x 512B slots or
                // registerArraySize / 128 packed banks.
                if (blob.size() > kContextHeaderSize)
                {
                    CrashdumpData cd;
                    cd.banks.reserve(layout.bank_count);
                    for (std::size_t b = 0U; b < layout.bank_count; ++b)
                    {
                        cd.banks.push_back(parse_mca_bank(
                            sp, kContextHeaderSize + b * layout.bank_stride));
                    }
                    ectx.crashdump = std::move(cd);
                }
            }
            else if (ectx.context_type == 3U)
            {
                // Break event: 8 Ã— u32-LE outbound message registers at blob
                // offset 16.
                constexpr std::size_t kOutboundOffset = kContextHeaderSize;
                constexpr std::size_t kOutboundSize = 8U * sizeof(uint32_t);
                if (blob.size() >= kOutboundOffset + kOutboundSize)
                {
                    std::array<uint32_t, 8> regs{};
                    for (std::size_t r = 0U; r < 8U; ++r)
                    {
                        regs[r] = read_u32_le(sp, kOutboundOffset +
                                                      r * sizeof(uint32_t));
                    }
                    ectx.outbound_msg = regs;
                }
            }

            // DfOrigWdtAddr: 128B at the layout's OrigWdt offset (all context
            // types).
            constexpr std::size_t kWdtSize = 128U;
            if (blob.size() >= layout.wdt_offset + kWdtSize)
            {
                std::array<uint8_t, kWdtSize> wdt{};
                std::copy_n(blob.data() + layout.wdt_offset, kWdtSize,
                            wdt.data());
                ectx.df_wdt_addr = wdt;
            }

            // DBG_LOG frames from the layout's DBG_LOG offset to the section
            // end (all context types). Uncore Trace DRB (block 25) reports no
            // instances in its header but is padded to 2048 records when the
            // CPER is generated. A packed section ends right after its last
            // frame, and bytes a frame needs past the end read as zero, like
            // the zero padding of a legacy section.
            constexpr uint16_t kUncoreTraceDrbInstances = 2048U;
            for (auto& grp : parse_dbg_log_frames(sp, layout.dbg_log_offset,
                                                  kUncoreTraceDrbInstances,
                                                  layout.dynamic))
            {
                ectx.dbg_logs.push_back(std::move(grp));
            }
        }

        sec.contexts.push_back(std::move(ectx));
    }

    return sec;
}

} // namespace addc::pipeline
