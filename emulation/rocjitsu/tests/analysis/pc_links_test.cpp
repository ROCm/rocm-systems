// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "dbi/global_memory_builders.h"
#include "rocjitsu/code/amdgpu_elf.h"
#include "rocjitsu/code/analysis/indirect_branch_discovery.h"
#include "rocjitsu/code/analysis/pc_links.h"
#include "rocjitsu/code/builders/instruction_builder.h"
#include "rocjitsu/code/builders/smem_builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/cdna3/opcodes.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/builders.h"
#include "rocjitsu/isa/arch/amdgpu/generated/rdna4/opcodes.h"
#include "rocjitsu/isa/decoder.h"
#include "rocjitsu/isa/instruction.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

namespace rocjitsu {
namespace {

[[nodiscard]] PcLiteralOperands split_add(uint64_t low, std::optional<uint64_t> high) {
  PcLiteralOperands literals;
  literals.form = PcLiteralForm::SplitAdd;
  literals.low_offset = low;
  literals.high_offset = high;
  return literals;
}

[[nodiscard]] PcLink link_at(uint64_t getpc, int64_t target, bool resolved = true) {
  return {.getpc_offset = getpc,
          .target_text_offset = target,
          .resolved = resolved,
          .literals = split_add(getpc + 8, getpc + 16)};
}

TEST(PcLinkTable, OrdersByGetpcAndDropsDuplicates) {
  const PcLink later = link_at(0x40, 0x80);
  const PcLink earlier = link_at(0x10, 0x80);
  const PcLink partial = link_at(0x40, 0x80, /*resolved=*/false);
  const PcLinkTable table({later, earlier, later, partial});
  const std::vector<PcLink> expected = {earlier, partial, later};
  ASSERT_EQ(table.links().size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(table.links()[i], expected[i]) << "link " << i;
  }
}

TEST(PcLinkTable, LinksForNamesOneGetpc) {
  const PcLinkTable table({link_at(0x10, 0x80), link_at(0x40, 0x80), link_at(0x40, 0x90)});
  const std::span<const PcLink> links = table.links_for(0x40);
  ASSERT_EQ(links.size(), 2u);
  EXPECT_EQ(links[0].target_text_offset, 0x80);
  EXPECT_EQ(links[1].target_text_offset, 0x90);
  EXPECT_TRUE(table.links_for(0x20).empty());
  EXPECT_TRUE(PcLinkTable().links_for(0x40).empty());
}

// .rodata [0x800, 0x840), .text [0x1000, 0x1100), .data [0x2000, 0x2020),
// a non-allocated section and a second executable section.
class ClassifyPcLinkTarget : public ::testing::Test {
protected:
  static constexpr size_t kText = 1;
  static constexpr size_t kRodata = 2;
  static constexpr size_t kData = 3;

  void SetUp() override {
    place(kText, SHF_ALLOC | SHF_EXECINSTR, 0x1000, 0x100);
    place(kRodata, SHF_ALLOC, 0x800, 0x40);
    place(kData, SHF_ALLOC | SHF_WRITE, 0x2000, 0x20);
    place(4, 0, 0x3000, 0x10);
    place(5, SHF_ALLOC | SHF_EXECINSTR, 0x4000, 0x10);
  }

  void place(size_t index, uint64_t flags, uint64_t addr, uint64_t size) {
    sections_[index].sh_flags = flags;
    sections_[index].sh_addr = addr;
    sections_[index].sh_size = size;
  }

  [[nodiscard]] PcLinkTarget classify(int64_t target_text_offset, bool resolved = true) const {
    return classify_pc_link_target(link_at(0, target_text_offset, resolved), sections_, kText);
  }

  [[nodiscard]] PcLinkTargetKind classify_getpc(const std::vector<PcLink> &links) const {
    return classify_pc_getpc(links, sections_, kText).kind;
  }

  std::array<Elf64_Shdr, 6> sections_{};
};

TEST_F(ClassifyPcLinkTarget, TextOffsetsAreCode) {
  for (const int64_t offset : {int64_t{0}, int64_t{0x84}, int64_t{0xfc}}) {
    const PcLinkTarget target = classify(offset);
    EXPECT_EQ(target.kind, PcLinkTargetKind::Code) << offset;
    EXPECT_EQ(target.section_index, kText);
    EXPECT_EQ(target.section_offset, static_cast<uint64_t>(offset));
  }
}

TEST_F(ClassifyPcLinkTarget, AllocatedDataBeforeOrAfterTextIsData) {
  struct Case {
    int64_t text_offset;
    size_t section;
    uint64_t section_offset;
  };
  // Negative offsets reach .rodata below .text; one past a section's end still names it.
  for (const Case &test : {Case{-0x800, kRodata, 0}, Case{-0x7c0, kRodata, 0x40},
                           Case{0x1000, kData, 0}, Case{0x1020, kData, 0x20}}) {
    const PcLinkTarget target = classify(test.text_offset);
    EXPECT_EQ(target.kind, PcLinkTargetKind::Data) << test.text_offset;
    EXPECT_EQ(target.section_index, test.section);
    EXPECT_EQ(target.section_offset, test.section_offset);
  }
}

TEST_F(ClassifyPcLinkTarget, EverythingElseIsUnknown) {
  // Unresolved, past the end of .text with nothing there, between sections, in a
  // non-allocated or another executable section, and below address zero.
  EXPECT_EQ(classify(0x10, /*resolved=*/false).kind, PcLinkTargetKind::Unknown);
  for (const int64_t offset : {int64_t{0x100}, int64_t{0x800}, int64_t{0x1021}, int64_t{0x2000},
                               int64_t{0x3008}, int64_t{-0x1001}}) {
    EXPECT_EQ(classify(offset).kind, PcLinkTargetKind::Unknown) << offset;
  }
  EXPECT_EQ(classify_pc_link_target(link_at(0, 0), sections_, sections_.size()).kind,
            PcLinkTargetKind::Unknown);
}

TEST_F(ClassifyPcLinkTarget, AGetpcIsCodeOnlyDataOrUnknown) {
  EXPECT_EQ(classify_getpc({link_at(0, 0x10)}), PcLinkTargetKind::Code);
  EXPECT_EQ(classify_getpc({link_at(0, 0x4), link_at(0, 0x40)}), PcLinkTargetKind::Code);
  const std::vector<PcLink> data = {link_at(0, 0x1008)};
  const PcLinkTarget target = classify_pc_getpc(data, sections_, kText);
  EXPECT_EQ(target.kind, PcLinkTargetKind::Data);
  EXPECT_EQ(target.section_index, kData);
  EXPECT_EQ(target.section_offset, 0x8u);
  // A value seen both before and after its data delta, two data values, a partly built value,
  // and a getpc discovery never observed.
  EXPECT_EQ(classify_getpc({link_at(0, 0x4), link_at(0, 0x1008)}), PcLinkTargetKind::Unknown);
  EXPECT_EQ(classify_getpc({link_at(0, 0x1000), link_at(0, 0x1008)}), PcLinkTargetKind::Unknown);
  EXPECT_EQ(classify_getpc({link_at(0, 0x10, /*resolved=*/false)}), PcLinkTargetKind::Unknown);
  EXPECT_EQ(classify_getpc({}), PcLinkTargetKind::Unknown);
}

// Scalar encodings shared by gfx9 targets. The fixtures decode them as CDNA4.
constexpr rocjitsu::IsaFamily kGfx9 = rocjitsu::IsaFamily::Cdna4;
constexpr uint16_t kLiteral = 255;
constexpr uint16_t kInline0 = 128;
constexpr uint16_t kInline4 = 132;
constexpr uint16_t kInlineMinus1 = 193;
constexpr uint16_t kM0 = 124;

[[nodiscard]] uint32_t sop1(uint16_t op, uint16_t sdst, uint16_t ssrc0) {
  return cdna3::build_sop1(
      op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .sdst = static_cast<uint8_t>(sdst)})[0];
}

[[nodiscard]] uint32_t sop2(uint16_t op, uint16_t sdst, uint16_t ssrc0, uint16_t ssrc1) {
  return cdna3::build_sop2(op, {.ssrc0 = static_cast<uint8_t>(ssrc0),
                                .ssrc1 = static_cast<uint8_t>(ssrc1),
                                .sdst = static_cast<uint8_t>(sdst)})[0];
}

[[nodiscard]] uint32_t sopc(uint16_t op, uint16_t ssrc0, uint16_t ssrc1) {
  return cdna3::build_sopc(
      op, {.ssrc0 = static_cast<uint8_t>(ssrc0), .ssrc1 = static_cast<uint8_t>(ssrc1)})[0];
}

[[nodiscard]] uint32_t sopp(uint16_t op, uint16_t simm16) {
  return cdna3::build_sopp(op, {.simm16 = simm16})[0];
}

[[nodiscard]] uint32_t getpc(uint16_t pair) { return sop1(0x1c, pair, 0); }
[[nodiscard]] uint32_t setpc(uint16_t pair) { return sop1(0x1d, 0, pair); }
[[nodiscard]] uint32_t add_u32(uint16_t sreg, uint16_t src) { return sop2(0, sreg, sreg, src); }
[[nodiscard]] uint32_t sub_u32(uint16_t sreg, uint16_t src) { return sop2(1, sreg, sreg, src); }
[[nodiscard]] uint32_t addc_u32(uint16_t sreg, uint16_t src) { return sop2(4, sreg, sreg, src); }
[[nodiscard]] uint32_t subb_u32(uint16_t sreg, uint16_t src) { return sop2(5, sreg, sreg, src); }
[[nodiscard]] uint32_t endpgm() { return sopp(1, 0); }
[[nodiscard]] uint32_t nop() { return sopp(0, 0); }

struct DiscoveryRun {
  std::vector<IndirectCallFixup> fixups;
  PcLinkTable links;
};

[[nodiscard]] auto fixup_key(const IndirectCallFixup &fixup) {
  return std::tuple(fixup.source_call_offset, fixup.source_target_offset, fixup.source_getpc_offset,
                    fixup.source_recovery_begin_offset, fixup.source_recovery_end_offset,
                    fixup.source_call_sreg, fixup.source_builder_sreg, fixup.source_is_call,
                    fixup.source_incomplete, fixup.source_recovery_contiguous,
                    fixup.source_requires_xcnt_drain);
}

/// @brief Decode @p words as one `.text` and run discovery with and without a link table.
///
/// @details Links are a side record: both runs must produce the same fixups and builders.
[[nodiscard]] DiscoveryRun discover(rocjitsu::IsaFamily arch, std::vector<uint32_t> words) {
  const size_t text_words = words.size();
  // Zero words past the end cover the decoder's lookahead.
  words.resize(text_words + 4, 0);
  std::unique_ptr<Decoder> decoder = Decoder::create(arch);
  EXPECT_NE(decoder, nullptr);
  if (decoder == nullptr) {
    return {};
  }
  std::vector<std::unique_ptr<Instruction>> owned;
  std::vector<const Instruction *> insts;
  for (size_t word = 0; word < text_words;) {
    DecodeResult result = decoder->decode(&words[word], word * sizeof(uint32_t));
    EXPECT_TRUE(result.succeeded()) << "word " << word;
    if (result.failed()) {
      return {};
    }
    owned.push_back(std::move(result).value());
    insts.push_back(owned.back().get());
    word += owned.back()->size() / sizeof(uint32_t);
  }
  const std::span<const uint8_t> text(reinterpret_cast<const uint8_t *>(words.data()),
                                      text_words * sizeof(uint32_t));

  DiscoveryRun run;
  std::vector<PcAddressBuilder> builders;
  run.fixups = discover_indirect_branch_edges(insts, text, arch, {},
                                              ExternalEntryPolicy::InferPredecessorless, &builders,
                                              {}, {}, ROCJITSU_CODE_TARGET_INVALID, &run.links);
  std::vector<PcAddressBuilder> plain_builders;
  const std::vector<IndirectCallFixup> plain = discover_indirect_branch_edges(
      insts, text, arch, {}, ExternalEntryPolicy::InferPredecessorless, &plain_builders);
  EXPECT_EQ(builders, plain_builders);
  EXPECT_EQ(run.fixups.size(), plain.size());
  for (size_t i = 0; i < std::min(run.fixups.size(), plain.size()); ++i) {
    EXPECT_EQ(fixup_key(run.fixups[i]), fixup_key(plain[i])) << "fixup " << i;
  }
  return run;
}

[[nodiscard]] std::optional<PcLink> find_link(const PcLinkTable &table, uint64_t getpc,
                                              int64_t target) {
  for (const PcLink &link : table.links_for(getpc)) {
    if (link.target_text_offset == target) {
      return link;
    }
  }
  return std::nullopt;
}

TEST(PcLinkDiscovery, RecordsBranchAndCallConsumers) {
  for (const bool call : {false, true}) {
    SCOPED_TRACE(call);
    // The consumer at 0x14 reaches the s_endpgm at 0x1c.
    const std::vector<uint32_t> words = {getpc(4), add_u32(4, kLiteral),
                                         0x18,     addc_u32(5, kLiteral),
                                         0,        call ? sop1(0x1e, 30, 4) : setpc(4),
                                         endpgm(), endpgm()};
    const DiscoveryRun run = discover(kGfx9, words);
    ASSERT_EQ(run.fixups.size(), 1u);
    const std::span<const PcLink> links = run.links.links_for(0);
    ASSERT_EQ(links.size(), 1u);
    EXPECT_TRUE(links[0].resolved);
    EXPECT_EQ(links[0].target_text_offset, 0x1c);
    EXPECT_EQ(links[0].literals, split_add(0x08, 0x10));
  }
}

TEST(PcLinkDiscovery, RecordsACrossBlockConsumer) {
  // The builder leaves its block at the conditional branch; dataflow resolves the setpc at 0x18.
  const DiscoveryRun crossing =
      discover(kGfx9, {getpc(4), add_u32(4, kLiteral), 0x1c, addc_u32(5, kLiteral), 0, sopp(4, 0),
                       setpc(4), endpgm(), endpgm()});
  const std::optional<PcLink> branch = find_link(crossing.links, 0, 0x20);
  ASSERT_TRUE(branch.has_value());
  EXPECT_TRUE(branch->resolved);
}

TEST(PcLinkDiscovery, RecordsSignedDeltaTemplateConsumers) {
  constexpr uint16_t kPc = 8;
  constexpr uint16_t kTmp = 12;
  const std::vector<uint32_t> words = {
      getpc(kPc),                        // 0x00
      sop2(2, kTmp, kLiteral, kInline4), // 0x04: s_add_i32 tmp, 44, 4
      44,                                // 0x08
      sopc(3, kTmp, kInline0),           // 0x0c: s_cmp_ge_i32
      sopp(5, 4),                        // 0x10: s_cbranch_scc1 -> 0x24
      sop1(0x30, kTmp, kTmp),            // 0x14: s_abs_i32
      sub_u32(kPc, kTmp),                // 0x18
      subb_u32(kPc + 1, kInline0),       // 0x1c
      setpc(kPc),                        // 0x20
      add_u32(kPc, kTmp),                // 0x24
      addc_u32(kPc + 1, kInline0),       // 0x28
      setpc(kPc),                        // 0x2c
      nop(),                             // 0x30
      endpgm(),                          // 0x34
  };
  // Only the template recovery sees the delta added in the two arms.
  const DiscoveryRun run = discover(kGfx9, words);
  const std::optional<PcLink> target = find_link(run.links, 0, 0x34);
  ASSERT_TRUE(target.has_value());
  EXPECT_TRUE(target->resolved);
  EXPECT_EQ(target->literals.form, PcLiteralForm::TempRegister);
}

TEST(PcLinkDiscovery, RecordsGfx1250Lit64ChainThroughALaneStash) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna5;
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(end.succeeded());
  const std::vector<uint32_t> words = {
      0xBE804700u,                  // 0x00: s_get_pc_i64 s[0:1]
      0xA980FE00u, 52u,         0u, // 0x04: s_add_nc_u64 s[0:1], s[0:1], lit64(52)
      0xD761002Cu, 0x02010000u,     // 0x10: v_writelane_b32 v44, s0, 0
      0xD761002Cu, 0x02010201u,     // 0x18: v_writelane_b32 v44, s1, 1
      0xD7600000u, 0x0201012Cu,     // 0x20: v_readlane_b32 s0, v44, 0
      0xD7600001u, 0x0201032Cu,     // 0x28: v_readlane_b32 s1, v44, 1
      0xBE9E4900u,                  // 0x30: s_swap_pc_i64 s[30:31], s[0:1]
      end.value(),                  // 0x34
      end.value(),                  // 0x38: target
  };
  const DiscoveryRun run = discover(kArch, words);
  const std::span<const PcLink> links = run.links.links_for(0);
  // The restored jump is recorded, and the stash itself leaves the getpc unresolved, since a lane
  // restore could also be offset into data.
  ASSERT_EQ(links.size(), 2u);
  for (const PcLink &link : links) {
    EXPECT_EQ(link.target_text_offset, 0x38);
    EXPECT_EQ(link.literals.form, PcLiteralForm::Lit64);
    EXPECT_EQ(link.literals.low_offset, 0x08u);
    EXPECT_FALSE(link.literals.high_offset.has_value());
  }
  EXPECT_NE(links[0].resolved, links[1].resolved);
}

TEST(PcLinkDiscovery, RecordsAGfx1250ChainToDataBeforeText) {
  // __constant__ data in .rodata sits below .text, so the lit64 delta is negative.
  const util::FailureOr<uint32_t> end = build_s_endpgm(rocjitsu::IsaFamily::Cdna5);
  ASSERT_TRUE(end.succeeded());
  const DiscoveryRun run = discover(rocjitsu::IsaFamily::Cdna5,
                                    {0xBE804700u,                           // s_get_pc_i64 s[0:1]
                                     0xA980FE00u, 0xffffff00u, 0xffffffffu, // s_add_nc_u64 -0x100
                                     0xBE840000u,                           // s_mov_b32 s4, s0
                                     end.value()});
  const std::span<const PcLink> links = run.links.links_for(0);
  ASSERT_EQ(links.size(), 1u);
  EXPECT_TRUE(links[0].resolved);
  EXPECT_EQ(links[0].target_text_offset, 4 - 0x100);
  EXPECT_EQ(links[0].literals.form, PcLiteralForm::Lit64);
  EXPECT_EQ(links[0].literals.low_offset, 0x08u);
}

TEST(PcLinkDiscovery, RecordsEachLiteralForm) {
  struct Case {
    const char *name;
    std::vector<uint32_t> words;
    PcLiteralForm form;
    int64_t target;
  };
  // Each chain starts at the getpc at 0x08 and ends at a setpc.
  const std::array<Case, 3> cases = {{
      {.name = "sub",
       .words = {nop(), nop(), getpc(4), sub_u32(4, kLiteral), 0x0c, subb_u32(5, kLiteral), 0,
                 setpc(4)},
       .form = PcLiteralForm::SplitSub,
       .target = 0},
      {.name = "two adds",
       .words = {nop(), nop(), getpc(4), add_u32(4, kLiteral), 0xfffffff0, addc_u32(5, kLiteral),
                 0xffffffff, add_u32(4, kLiteral), 4, addc_u32(5, kLiteral), 0, setpc(4)},
       .form = PcLiteralForm::Unrecorded,
       .target = 0},
      // s_add_i32 s12, 0x10, 4 builds the delta to the s_endpgm at 0x20.
      {.name = "temporary",
       .words = {nop(), nop(), getpc(4), sop2(2, 12, kLiteral, kInline4), 0x10, add_u32(4, 12),
                 addc_u32(5, kInline0), setpc(4), endpgm()},
       .form = PcLiteralForm::TempRegister,
       .target = 0x20},
  }};
  for (const Case &test_case : cases) {
    SCOPED_TRACE(test_case.name);
    const DiscoveryRun run = discover(kGfx9, test_case.words);
    const std::optional<PcLink> link = find_link(run.links, 0x08, test_case.target);
    ASSERT_TRUE(link.has_value());
    EXPECT_TRUE(link->resolved);
    EXPECT_EQ(link->literals.form, test_case.form);
  }
}

TEST(PcLinkDiscovery, RecordsADataChainLoadedThroughItsOwnPair) {
  // LLVM's GOT and global loads overwrite the pair they read from; the chain has no other use.
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(4, 4, 0, kGfx9);
  ASSERT_TRUE(load.succeeded());
  const DiscoveryRun run =
      discover(kGfx9, {getpc(4), add_u32(4, kLiteral), 0x0ffc, addc_u32(5, kLiteral), 0,
                       load.value()[0], load.value()[1], endpgm()});
  EXPECT_TRUE(run.fixups.empty());
  const std::span<const PcLink> links = run.links.links_for(0);
  ASSERT_EQ(links.size(), 1u);
  EXPECT_TRUE(links[0].resolved);
  EXPECT_EQ(links[0].target_text_offset, 0x1000);
  EXPECT_EQ(links[0].literals, split_add(0x08, 0x10));
}

TEST(PcLinkDiscovery, RecordsASextChainThroughAnAluWaitAndGlobalSaddr) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Rdna4;
  const util::FailureOr<uint32_t> get = build_s_getpc_b64(4, kArch);
  const util::FailureOr<uint32_t> low = build_s_add_u32(4, 4, kLiteral, kArch);
  const util::FailureOr<uint32_t> high = build_s_addc_u32(5, 5, kLiteral, kArch);
  const util::FailureOr<std::vector<uint32_t>> load =
      test::build_global_load_dword(0, 1, 4, 0, kArch);
  const util::FailureOr<uint32_t> end = build_s_endpgm(kArch);
  ASSERT_TRUE(get.succeeded() && low.succeeded() && high.succeeded() && load.succeeded() &&
              end.succeeded());
  std::vector<uint32_t> words = {
      get.value(),                                                            // 0x00
      rdna4::build_sop1(rdna4::kSSextI32I16Sop1, {.ssrc0 = 5, .sdst = 5})[0], // 0x04
      low.value(),                                                            // 0x08
      0x0ffc,                                                                 // 0x0c
      rdna4::build_sopp(rdna4::kSWaitAluSopp, {.simm16 = 0xfffe})[0],         // 0x10
      high.value(),                                                           // 0x14
      0,                                                                      // 0x18
  };
  words.insert(words.end(), load.value().begin(), load.value().end()); // 0x1c
  words.push_back(end.value());
  const DiscoveryRun run = discover(kArch, words);
  const std::span<const PcLink> links = run.links.links_for(0);
  ASSERT_EQ(links.size(), 1u);
  EXPECT_TRUE(links[0].resolved);
  EXPECT_EQ(links[0].target_text_offset, 0x1000);
  EXPECT_EQ(links[0].literals, split_add(0x0c, 0x18));
}

TEST(PcLinkDiscovery, RecordsTheValueAtADirectCall) {
  const util::FailureOr<uint32_t> call = build_s_call_b64(30, 1, kGfx9);
  ASSERT_TRUE(call.succeeded());
  const DiscoveryRun run = discover(kGfx9, {getpc(4), call.value(), endpgm(), setpc(30)});
  const std::span<const PcLink> links = run.links.links_for(0);
  ASSERT_EQ(links.size(), 1u);
  EXPECT_EQ(links[0].target_text_offset, 0x4);
  EXPECT_EQ(links[0].literals.form, PcLiteralForm::None);
  // The callee may compute a data address from the raw PC.
  EXPECT_FALSE(links[0].resolved);
}

TEST(PcLinkDiscovery, RecordsPairsThatModeledChainStepsKill) {
  // The temporary delta for s[4:5] is built in s12, the low half of the other tracked pair.
  const DiscoveryRun temporary =
      discover(kGfx9, {getpc(12), getpc(4), sop2(2, 12, kLiteral, kInline4), 0x10, add_u32(4, 12),
                       addc_u32(5, kInline0), endpgm()});
  const std::span<const PcLink> overwritten = temporary.links.links_for(0);
  ASSERT_EQ(overwritten.size(), 1u);
  EXPECT_TRUE(overwritten[0].resolved);
  EXPECT_EQ(overwritten[0].target_text_offset, 0x4);

  // The low add on s[8:9] writes SCC before s[4:5] takes its carry.
  const DiscoveryRun carry =
      discover(kGfx9, {getpc(4), getpc(8), add_u32(4, kLiteral), 0x10, add_u32(8, kLiteral), 0x20,
                       addc_u32(9, kLiteral), 0, endpgm()});
  const std::span<const PcLink> partial = carry.links.links_for(0);
  ASSERT_EQ(partial.size(), 1u);
  EXPECT_FALSE(partial[0].resolved);
}

TEST(PcLinkDiscovery, RecordsAnM0RelativeReadOfAPair) {
  // s_movrels_b64 s[8:9], s[0:1] with M0 = 4 copies the raw PC before the delta is added.
  const DiscoveryRun run =
      discover(kGfx9, {sop1(cdna3::kSMovB32Sop1, kM0, kInline4), getpc(4),
                       sop1(cdna3::kSMovrelsB64Sop1, 8, 0), add_u32(4, kLiteral), 0x10,
                       addc_u32(5, kLiteral), 0, endpgm()});
  const std::optional<PcLink> copied = find_link(run.links, 4, 0x8);
  ASSERT_TRUE(copied.has_value());
  EXPECT_FALSE(copied->resolved);
  EXPECT_TRUE(find_link(run.links, 4, 0x18).has_value());
}

TEST(PcLinkDiscovery, ACodeAddressAnUnmodeledInstructionReadsIsUnresolved) {
  // s_add_u32 s4, s4, s8 adds a delta discovery does not know, and a load's displacement can reach
  // data from the raw PC. A copy of an address past .text is a data address already.
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0x1010, kGfx9);
  ASSERT_TRUE(load.succeeded());
  for (const std::vector<uint32_t> &words :
       {std::vector<uint32_t>{getpc(4), add_u32(4, 8), endpgm()},
        std::vector<uint32_t>{getpc(4), load.value()[0], load.value()[1], endpgm()}}) {
    const DiscoveryRun run = discover(kGfx9, words);
    EXPECT_TRUE(std::ranges::any_of(run.links.links_for(0),
                                    [](const PcLink &link) { return !link.resolved; }));
  }
  const DiscoveryRun copied =
      discover(kGfx9, {getpc(4), add_u32(4, kLiteral), 0x0ffc, addc_u32(5, kLiteral), 0,
                       sop1(cdna3::kSMovB32Sop1, 6, 4), endpgm()});
  EXPECT_TRUE(std::ranges::all_of(copied.links.links_for(0),
                                  [](const PcLink &link) { return link.resolved; }));
  EXPECT_TRUE(find_link(copied.links, 0, 0x1000).has_value());
}

TEST(PcLinkDiscovery, ACodeAddressLeavesItsBlockOnlyIntoAJump) {
  const util::FailureOr<std::array<uint32_t, 2>> load = build_s_load_dwordx2(6, 4, 0, kGfx9);
  ASSERT_TRUE(load.succeeded());
  const uint32_t branch = sopp(2, 0); // s_branch to the next instruction
  const auto all_resolved = [](const DiscoveryRun &run) {
    return std::ranges::all_of(run.links.links_for(0),
                               [](const PcLink &link) { return link.resolved; });
  };
  // The raw PC leaves the block, and the next block adds the delta.
  const DiscoveryRun finished_later =
      discover(kGfx9, {getpc(4), branch, add_u32(4, kLiteral), 0x0ff4, addc_u32(5, kLiteral), 0,
                       load.value()[0], load.value()[1], endpgm()});
  EXPECT_FALSE(all_resolved(finished_later));
  // A finished data address may go anywhere.
  const DiscoveryRun data =
      discover(kGfx9, {getpc(4), add_u32(4, kLiteral), 0x0ffc, addc_u32(5, kLiteral), 0, branch,
                       load.value()[0], load.value()[1], endpgm()});
  EXPECT_TRUE(all_resolved(data));
  EXPECT_TRUE(find_link(data.links, 0, 0x1000).has_value());
  // A code address that a later block jumps through is resolved.
  const DiscoveryRun jumped =
      discover(kGfx9, {getpc(4), add_u32(4, kLiteral), 0x10, addc_u32(5, kLiteral), 0, branch,
                       setpc(4), endpgm()});
  EXPECT_TRUE(all_resolved(jumped));
  EXPECT_TRUE(find_link(jumped.links, 0, 0x14).has_value());
}

TEST(PcLinkDiscovery, ChainsTheLatticeCannotFinishAreUnresolved) {
  // An inline -1 high half, and a +2 GiB delta whose high literal is not the low half's sign.
  for (const bool inline_high : {true, false}) {
    SCOPED_TRACE(inline_high);
    const std::vector<uint32_t> words =
        inline_high ? std::vector<uint32_t>{nop(),      nop(),
                                            getpc(4),   add_u32(4, kLiteral),
                                            0xfffffff4, addc_u32(5, kInlineMinus1),
                                            setpc(4)}
                    : std::vector<uint32_t>{nop(),      nop(),
                                            getpc(4),   add_u32(4, kLiteral),
                                            0x80000000, addc_u32(5, kLiteral),
                                            0,          setpc(4)};
    const DiscoveryRun run = discover(kGfx9, words);
    EXPECT_TRUE(run.fixups.empty());
    const std::span<const PcLink> links = run.links.links_for(0x08);
    ASSERT_EQ(links.size(), 1u);
    EXPECT_FALSE(links[0].resolved);
  }
}

} // namespace
} // namespace rocjitsu
