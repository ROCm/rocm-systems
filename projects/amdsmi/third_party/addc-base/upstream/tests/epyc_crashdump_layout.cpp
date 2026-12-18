// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// AMD Crashdump section layouts: legacy fixed 65536 / 65680-byte sections (MCA
// banks in 512-byte slots, OrigWdt at body offset 16528, DBG_LOG at 17040) and
// packed sections sized by registerArraySize (banks of 128 bytes, OrigWdt and
// DBG_LOG right after the banks).
#include "addc/cper/parser.hpp"
#include "addc/cper/structural.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <variant>
#include <vector>

namespace
{

int failures = 0;

void check(bool condition, const char* message)
{
    if (condition)
    {
        return;
    }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

using Bytes = std::vector<uint8_t>;
using addc::pipeline::AmdEpycCrashdumpSection;
using addc::pipeline::EpycProcessorContext;

void putU16(Bytes& b, std::size_t off, uint16_t v)
{
    b[off] = static_cast<uint8_t>(v);
    b[off + 1U] = static_cast<uint8_t>(v >> 8U);
}

void putU32(Bytes& b, std::size_t off, uint32_t v)
{
    for (std::size_t i = 0U; i < 4U; ++i)
    {
        b[off + i] = static_cast<uint8_t>(v >> (8U * i));
    }
}

void putU64(Bytes& b, std::size_t off, uint64_t v)
{
    for (std::size_t i = 0U; i < 8U; ++i)
    {
        b[off + i] = static_cast<uint8_t>(v >> (8U * i));
    }
}

// DBG_LOG frame header: block ID, instance count, LE block size.
void putFrame(Bytes& b, std::size_t off, uint8_t id, uint8_t num,
              uint16_t size)
{
    b[off] = id;
    b[off + 1U] = num;
    putU16(b, off + 2U, size);
}

// Section body offsets.
constexpr std::size_t kCtx = 128U;
constexpr std::size_t kBanks = 144U;
constexpr std::size_t kLegacyWdt = 16528U;
constexpr std::size_t kLegacyDbgLog = 17040U;

constexpr uint64_t kStatus0 = UINT64_C(0xBEA0000000000108);
constexpr uint64_t kStatus1 = UINT64_C(0xBEA0000000000109);
constexpr uint64_t kStatusLast = UINT64_C(0xBEA000000000010A);
constexpr uint32_t kWdtCcmId = 0x0000002AU;

Bytes body(std::size_t length, uint16_t context_type, uint16_t array_size)
{
    Bytes b(length, 0U);
    putU64(b, 0U, 0x03U | (1U << 8U)); // APIC ID, CPUID, one context
    putU16(b, kCtx, context_type);
    putU16(b, kCtx + 2U, array_size);
    return b;
}

// One-section CPER record holding an EPYC (program 1, RAS gen 3) crashdump.
Bytes record(const Bytes& section)
{
    constexpr std::size_t kHeader = 128U;
    constexpr std::size_t kDescriptor = 72U;
    constexpr std::size_t kBodyOffset = kHeader + kDescriptor;
    Bytes b(kBodyOffset + section.size(), 0U);
    std::memcpy(b.data(), "CPER", 4U);
    putU16(b, 4U, 0x0100U);
    putU32(b, 6U, 0xFFFFFFFFU);
    putU16(b, 10U, 1U);
    putU32(b, 12U, 1U);
    putU32(b, 20U, static_cast<uint32_t>(b.size()));

    putU32(b, kHeader, static_cast<uint32_t>(kBodyOffset));
    putU32(b, kHeader + 4U, static_cast<uint32_t>(section.size()));
    putU16(b, kHeader + 8U, 0x3100U);
    // AMD Crashdump GUID 32ac0c78-2623-48f6-b0d0-7365725fd6ae.
    putU32(b, kHeader + 16U, 0x32AC0C78U);
    putU16(b, kHeader + 20U, 0x2623U);
    putU16(b, kHeader + 22U, 0x48F6U);
    const uint8_t tail[8] = {0xB0, 0xD0, 0x73, 0x65, 0x72, 0x5F, 0xD6, 0xAE};
    std::memcpy(b.data() + kHeader + 24U, tail, sizeof(tail));
    putU32(b, kHeader + 48U, 1U);
    std::memcpy(b.data() + kBodyOffset, section.data(), section.size());
    return b;
}

// Parses the record and returns its only processor context, kept in `out`.
const EpycProcessorContext* context(const Bytes& section,
                                    AmdEpycCrashdumpSection& out)
{
    const Bytes bytes = record(section);
    const auto ir = addc::cper::cper_to_ir(bytes);
    const auto typed = addc::cper::to_typed_record(ir, bytes);
    if (!typed || typed->sections.size() != 1U)
    {
        return nullptr;
    }
    const auto* crashdump =
        std::get_if<AmdEpycCrashdumpSection>(&typed->sections[0].payload);
    if (crashdump == nullptr || crashdump->contexts.size() != 1U)
    {
        return nullptr;
    }
    out = *crashdump;
    return &out.contexts[0];
}

// First byte of DBG_LOG instance `inst` of group `group`, or -1 if absent.
int dbgLogByte(const EpycProcessorContext& ctx, std::size_t group,
               std::size_t inst)
{
    if (group >= ctx.dbg_logs.size() ||
        inst >= ctx.dbg_logs[group].instances.size() ||
        ctx.dbg_logs[group].instances[inst].data.empty())
    {
        return -1;
    }
    return ctx.dbg_logs[group].instances[inst].data[0];
}

uint32_t wdtCcmId(const EpycProcessorContext& ctx)
{
    const auto& w = *ctx.df_wdt_addr;
    return static_cast<uint32_t>(w[0]) | (static_cast<uint32_t>(w[1]) << 8U) |
           (static_cast<uint32_t>(w[2]) << 16U) |
           (static_cast<uint32_t>(w[3]) << 24U);
}

void checkLegacy()
{
    Bytes b = body(65536U, 1U, 0x80U);
    putU64(b, kBanks + 0x08U, kStatus0);
    putU64(b, kBanks + 512U + 0x08U, kStatus1);
    putU32(b, kLegacyWdt, kWdtCcmId);
    putFrame(b, kLegacyDbgLog, 3U, 2U, 40U);
    b[kLegacyDbgLog + 4U] = 0x11U;
    b[kLegacyDbgLog + 44U] = 0x22U;

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr, "legacy: crashdump section parsed");
    if (ctx == nullptr)
    {
        return;
    }
    check(ctx->crashdump && ctx->crashdump->banks.size() == 32U,
          "legacy: 32 bank slots");
    check(ctx->crashdump && ctx->crashdump->banks[0].status == kStatus0 &&
              ctx->crashdump->banks[1].status == kStatus1,
          "legacy: banks in 512-byte slots");
    check(ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          "legacy: OrigWdt at body offset 16528");
    check(ctx->dbg_logs.size() == 1U && ctx->dbg_logs[0].block_id == 3U &&
              ctx->dbg_logs[0].instances.size() == 2U &&
              dbgLogByte(*ctx, 0U, 0U) == 0x11 &&
              dbgLogByte(*ctx, 0U, 1U) == 0x22,
          "legacy: DBG_LOG at body offset 17040");
}

void checkPacked()
{
    // 3 banks: banks 144..527, OrigWdt 528..1039, DBG_LOG from 1040. The
    // section ends right after an FCH (block 40) header with no instances.
    constexpr uint16_t kArray = 3U * 128U;
    constexpr std::size_t kWdt = kBanks + kArray;
    constexpr std::size_t kDbgLog = kWdt + 512U;
    Bytes b = body(kDbgLog + 4U + 2U * 40U + 4U, 2U, kArray);
    putU64(b, kBanks + 0x08U, kStatus0);
    putU64(b, kBanks + 128U + 0x08U, kStatus1);
    putU64(b, kBanks + 256U + 0x08U, kStatusLast);
    putU32(b, kWdt, kWdtCcmId);
    putFrame(b, kDbgLog, 3U, 2U, 40U);
    b[kDbgLog + 4U] = 0x11U;
    b[kDbgLog + 44U] = 0x22U;
    putFrame(b, kDbgLog + 84U, 40U, 0U, 0U);

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr, "packed: crashdump section parsed");
    if (ctx == nullptr)
    {
        return;
    }
    check(ctx->crashdump && ctx->crashdump->banks.size() == 3U,
          "packed: registerArraySize / 128 banks");
    check(ctx->crashdump && ctx->crashdump->banks.size() == 3U &&
              ctx->crashdump->banks[0].status == kStatus0 &&
              ctx->crashdump->banks[1].status == kStatus1 &&
              ctx->crashdump->banks[2].status == kStatusLast,
          "packed: banks 128 bytes apart");
    check(ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          "packed: OrigWdt after the banks");
    check(ctx->dbg_logs.size() == 2U && ctx->dbg_logs[0].block_id == 3U &&
              ctx->dbg_logs[0].instances.size() == 2U &&
              dbgLogByte(*ctx, 0U, 0U) == 0x11 &&
              dbgLogByte(*ctx, 0U, 1U) == 0x22,
          "packed: DBG_LOG after OrigWdt");
    check(ctx->dbg_logs.size() == 2U && ctx->dbg_logs[1].block_id == 40U &&
              ctx->dbg_logs[1].instances.size() == 1U &&
              ctx->dbg_logs[1].instances[0].data.size() == 256U &&
              dbgLogByte(*ctx, 1U, 0U) == 0,
          "packed: FCH frame at the section end reads zeros");
}

void checkNonMcaFatal()
{
    // Context type 0, no register array: OrigWdt at 144, DBG_LOG at 656.
    Bytes b = body(144U + 512U + 4U + 16U, 0U, 0U);
    putU32(b, kBanks, kWdtCcmId);
    putFrame(b, 656U, 33U, 1U, 16U);
    b[660U] = 0x33U;

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr, "non-MCA: crashdump section parsed");
    if (ctx == nullptr)
    {
        return;
    }
    check(!ctx->crashdump, "non-MCA: no MCA banks");
    check(ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          "non-MCA: OrigWdt at body offset 144");
    check(ctx->dbg_logs.size() == 1U && ctx->dbg_logs[0].block_id == 33U &&
              dbgLogByte(*ctx, 0U, 0U) == 0x33,
          "non-MCA: DBG_LOG at body offset 656");
}

// Checks a 32-bank section: bank 0, bank 31 and OrigWdt.
void check32Banks(const Bytes& b, const char* banks_msg, const char* wdt_msg)
{
    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr && ctx->crashdump &&
              ctx->crashdump->banks.size() == 32U &&
              ctx->crashdump->banks[0].status == kStatus0 &&
              ctx->crashdump->banks[31].status == kStatusLast,
          banks_msg);
    check(ctx != nullptr && ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          wdt_msg);
}

void checkLegacy32Banks()
{
    // A legacy section can fill all 32 slots (registerArraySize 0x1000).
    Bytes b = body(65536U, 1U, 32U * 128U);
    putU64(b, kBanks + 0x08U, kStatus0);
    putU64(b, kBanks + 31U * 512U + 0x08U, kStatusLast);
    putU32(b, kLegacyWdt, kWdtCcmId);
    check32Banks(b, "legacy 32 banks: 512-byte slots",
                 "legacy 32 banks: OrigWdt at body offset 16528");
}

void checkPacked32Banks()
{
    // 32 packed banks with the full legacy DBG_LOG area:
    // 144 + 32 x 128 + 512 + 48496 = 53248 bytes.
    constexpr uint16_t kArray = 32U * 128U;
    Bytes b = body(144U + kArray + 512U + 48496U, 1U, kArray);
    putU64(b, kBanks + 0x08U, kStatus0);
    putU64(b, kBanks + 31U * 128U + 0x08U, kStatusLast);
    putU32(b, kBanks + kArray, kWdtCcmId);
    check32Banks(b, "packed 32 banks: 128 bytes apart",
                 "packed 32 banks: OrigWdt after the banks");
}

void checkOldLegacy65680()
{
    // Older firmware declares 65680 bytes: the legacy layout followed by 144
    // zero bytes.
    Bytes b = body(65680U, 1U, 2U * 128U);
    putU64(b, kBanks + 0x08U, kStatus0);
    putU64(b, kBanks + 512U + 0x08U, kStatus1);
    putU32(b, kLegacyWdt, kWdtCcmId);
    putFrame(b, kLegacyDbgLog, 3U, 1U, 40U);
    b[kLegacyDbgLog + 4U] = 0x55U;

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr && ctx->crashdump &&
              ctx->crashdump->banks.size() == 32U &&
              ctx->crashdump->banks[1].status == kStatus1,
          "65680-byte legacy: 512-byte slots");
    check(ctx != nullptr && ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          "65680-byte legacy: OrigWdt at body offset 16528");
    check(ctx != nullptr && dbgLogByte(*ctx, 0U, 0U) == 0x55,
          "65680-byte legacy: DBG_LOG at body offset 17040");
}

void checkPacked128BanksIn65536()
{
    // 128 packed banks with the full legacy DBG_LOG area make exactly 65536
    // bytes; registerArraySize 0x4000 is more than 32 slots, so packed.
    constexpr uint16_t kArray = 128U * 128U;
    Bytes b = body(65536U, 1U, kArray);
    putU64(b, kBanks + 127U * 128U + 0x08U, kStatusLast);
    putU32(b, kBanks + kArray, kWdtCcmId);

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr && ctx->crashdump &&
              ctx->crashdump->banks.size() == 128U &&
              ctx->crashdump->banks[127].status == kStatusLast,
          "128 packed banks in a 65536-byte section");
    check(ctx != nullptr && ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          "128 packed banks: OrigWdt after the banks");
}

void checkPackedLongerThan65536()
{
    // 511 banks (registerArraySize 0xFF80): the section is longer than a
    // legacy one and the last bank, OrigWdt and DBG_LOG lie past 65536.
    constexpr uint16_t kArray = 511U * 128U;
    constexpr std::size_t kWdt = kBanks + kArray;
    constexpr std::size_t kDbgLog = kWdt + 512U;
    Bytes b = body(kDbgLog + 4U + 8U, 1U, kArray);
    putU64(b, kBanks + 510U * 128U + 0x08U, kStatusLast);
    putU32(b, kWdt, kWdtCcmId);
    putFrame(b, kDbgLog, 1U, 1U, 8U);
    b[kDbgLog + 4U] = 0x44U;

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr && ctx->crashdump &&
              ctx->crashdump->banks.size() == 511U &&
              ctx->crashdump->banks[510].status == kStatusLast,
          "511 packed banks: last bank decoded");
    check(ctx != nullptr && ctx->df_wdt_addr && wdtCcmId(*ctx) == kWdtCcmId,
          "511 packed banks: OrigWdt decoded");
    check(ctx != nullptr && ctx->dbg_logs.size() == 1U &&
              dbgLogByte(*ctx, 0U, 0U) == 0x44,
          "511 packed banks: DBG_LOG decoded");
}

void checkInconsistentArraySizeKeepsLegacyOffsets()
{
    // registerArraySize is not a multiple of 128: not a valid packed layout,
    // so the legacy offsets apply (and OrigWdt is beyond the section).
    Bytes b = body(2048U, 1U, 0x90U);
    putU64(b, kBanks + 0x08U, kStatus0);
    putU64(b, kBanks + 512U + 0x08U, kStatus1);

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr && ctx->crashdump &&
              ctx->crashdump->banks.size() == 32U &&
              ctx->crashdump->banks[1].status == kStatus1,
          "inconsistent registerArraySize: legacy bank slots");
    check(ctx != nullptr && !ctx->df_wdt_addr,
          "inconsistent registerArraySize: no OrigWdt");
}

void checkBreakEventKeepsLegacyOffsets()
{
    // Context type 3 (outbound message) is not packed: OrigWdt stays at the
    // legacy offset, which this short section does not reach.
    Bytes b = body(144U + 32U + 512U, 3U, 32U);
    putU32(b, kBanks, 0xA1U);
    putU32(b, kBanks + 32U, kWdtCcmId);

    AmdEpycCrashdumpSection sec;
    const auto* ctx = context(b, sec);
    check(ctx != nullptr && ctx->outbound_msg &&
              (*ctx->outbound_msg)[0] == 0xA1U,
          "break event: outbound message at body offset 144");
    check(ctx != nullptr && !ctx->df_wdt_addr,
          "break event: no packed OrigWdt");
}

} // namespace

int main()
{
    checkLegacy();
    checkPacked();
    checkNonMcaFatal();
    checkLegacy32Banks();
    checkPacked32Banks();
    checkOldLegacy65680();
    checkPacked128BanksIn65536();
    checkPackedLongerThan65536();
    checkInconsistentArraySizeKeepsLegacyOffsets();
    checkBreakEventKeepsLegacyOffsets();
    return failures == 0 ? 0 : 1;
}
