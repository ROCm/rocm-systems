// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "waitcheck_test_helpers.h"

#include <thread>

namespace {
using namespace waitcheck_helpers;

TEST(WaitcheckTest, ByteIntervalsRequireACommonBoundedBase) {
  using namespace waitcheck_detail;
  constexpr auto a = ByteInterval::within(4, 8, 16);
  EXPECT_EQ(compare_intervals(a, ByteInterval::within(4, 8, 16)), IntervalRelation::Identical);
  EXPECT_EQ(compare_intervals(a, ByteInterval::within(8, 4, 16)), IntervalRelation::Overlap);
  EXPECT_EQ(compare_intervals(a, ByteInterval::within(0, 8, 16)), IntervalRelation::Overlap);
  EXPECT_EQ(compare_intervals(a, ByteInterval::within(12, 4, 16)), IntervalRelation::Disjoint);
  EXPECT_EQ(compare_intervals(a, ByteInterval::within(0, 4, 16)), IntervalRelation::Disjoint);
  EXPECT_EQ(compare_intervals(a, std::nullopt), IntervalRelation::Unknown);
  EXPECT_EQ(compare_intervals(a, ByteInterval::within(UINT32_MAX - 3, 4, UINT32_MAX)),
            IntervalRelation::Unknown);
}

TEST(WaitcheckTest, Gfx942KernargMetadataUsesTheUniqueDescriptorSymbol) {
  constexpr uint32_t load = 0xc0020100; // s_load_dword s4, s[0:1], imm
  const test::MetadataKernel first{"source", 16, 16, 4, 0, "waitcheck.kd"};
  const test::MetadataKernel other{"alias", 64, 16, 4, 0, "waitcheck.kd"};
  const test::MetadataKernel unrelated{"waitcheck", 64, 16, 4, 0, "other.kd"};
  const auto check = [&](std::initializer_list<test::MetadataKernel> entries, size_t expected) {
    const auto report = check_gfx942_kernarg({load, 4, load, 4}, 0, 8, entries);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), expected);
  };
  check({first}, 0);
  check({first, unrelated}, 0);
  check({first, other}, 1);
  check({unrelated}, 1);
  const auto bounded = check_gfx942_kernarg({load, 12, load, 12}, 8, 8, {first});
  ASSERT_TRUE(bounded.complete && bounded.supported) << bounded.analysis_error;
  EXPECT_EQ(bounded.diagnostics.size(), 1u);
}

TEST(WaitcheckTest, ConcurrentBatchesUseTheirOwnKernelArgumentBounds) {
  // Both entries reload s4. Only the first has metadata bounding the read.
  const std::vector<uint32_t> words{0xc0020100, 4, 0xc0020100, 4, 0xbf8cc07f, 0xbf810000};
  auto bytes = waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", words}, {"second", words}}, EF_AMDGPU_MACH_AMDGCN_GFX942);
  auto *header = reinterpret_cast<const Elf64_Ehdr *>(bytes.data());
  auto *sections = reinterpret_cast<const Elf64_Shdr *>(bytes.data() + header->e_shoff);
  using KD = amdhsa::kernel_descriptor_t;
  const uint16_t properties = amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR;
  for (size_t i = 0; i < 2; ++i) {
    std::memcpy(bytes.data() + sections[2].sh_offset + i * sizeof(KD) +
                    offsetof(KD, kernel_code_properties),
                &properties, sizeof(properties));
  }
  bytes = test::with_resource_metadata(bytes, {{"first", 16, 16, 4, 0, "first.kd"}});
  const AmdGpuCodeObject object(bytes.data(), bytes.size());
  const WaitcheckImage image(object, IsaFamily::Cdna3);
  ASSERT_EQ(image.kernels().size(), 2u);
  WaitcheckReport first;
  std::thread worker([&] { first = image.analyze_batch(0, 1, {}); });
  const auto second = image.analyze_batch(1, 1, {});
  worker.join();
  EXPECT_TRUE(first.passed()) << first.analysis_error;
  EXPECT_TRUE(second.complete && second.supported) << second.analysis_error;
  ASSERT_EQ(second.diagnostics.size(), 1u);
  EXPECT_EQ(second.diagnostics.front().kernel_name, "second");
}

TEST(WaitcheckTest, Gfx942IdenticalKernargLoadsOnlyExemptTheirResultOverwrite) {
  constexpr uint32_t load_s4 = 0xc0020100; // s_load_dword s4, s[0:1], imm
  auto report = check_gfx942_kernarg({0x8601ff01, 0xffff, load_s4, 4, load_s4, 4});
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  report = check_gfx942_kernarg({load_s4, 4, load_s4, 4, 0xbe880004}); // read s4 before wait
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  for (const auto &d : report.diagnostics) {
    EXPECT_EQ(d.access, WaitcheckAccessKind::Use);
    EXPECT_EQ(d.section_offset, 16u);
  }
}

TEST(WaitcheckTest, Gfx942IdenticalKernargBytesMustMapToTheSameSgprs) {
  // The two x8 loads map different argument dwords into the shared s[8:11] lanes.
  const auto report = check_gfx942_kernarg({0xc00e0100, 0, 0xc00e0200, 0}, 32);
  ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u);
  const auto &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Def);
  EXPECT_EQ(diagnostic.reg.index, 8u);
  EXPECT_EQ(diagnostic.section_offset, 8u);
}

TEST(WaitcheckTest, Gfx942KernargProofRejectsABackedgeThatCanClobberTheBase) {
  constexpr uint32_t load = 0xc0020100;
  const auto report = check_gfx942_kernarg({load, 0, load, 0, 0xbf8cc07f, 0xbe800002, 0xbf84fff9});
  ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 8u);
}

TEST(WaitcheckTest, CdnaMemoryResultsRespectBothDescriptorBanksAndAliasLimits) {
  constexpr uint32_t load = 0xe0501000, load_x4 = 0xe05c1000;
  constexpr uint32_t dst_v224 = 0x2304e008, read_v224 = 0x7e0003e0;
  const auto check = [&](std::vector<uint32_t> words, unsigned first, unsigned second) {
    words.push_back(0xbf8c0f70); // s_waitcnt vmcnt(0)
    words.push_back(0xbf810000); // s_endpgm
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"first", words}, {"alias", words}}, EF_AMDGPU_MACH_AMDGCN_GFX942);
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    Elf64_Shdr rodata{};
    std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
    for (size_t i = 0; i < 2; ++i) {
      const auto offset = rodata.sh_offset + i * sizeof(amdhsa::kernel_descriptor_t);
      amdhsa::kernel_descriptor_t kd{};
      std::memcpy(&kd, image.data() + offset, sizeof(kd));
      kd.compute_pgm_rsrc1 = 31; // 256 total VGPRs
      kd.compute_pgm_rsrc3 = (i ? second : first) / 4 - 1;
      if (i) {
        kd.kernel_code_entry_byte_offset -= words.size() * sizeof(uint32_t);
      }
      std::memcpy(image.data() + offset, &kd, sizeof(kd));
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    if (first == 160 && second == 256) {
      const auto &text = *object.text_sections().front();
      const auto descriptors = scan_kernel_descriptors(image, text.sectionOffset(), text.size(),
                                                       text.sectionHeaderIndex());
      EXPECT_EQ(descriptors.size(), 2u);
      std::vector<size_t> exact_counts;
      for (const auto &descriptor : descriptors) {
        const auto exact = waitcheck_kernel_from_descriptor(
            descriptor.kernel_name, descriptor.descriptor_vaddr, descriptor.entry_text_offset, 0,
            rocjitsu::IsaFamily::Cdna3, descriptor.descriptor);
        const auto exact_report =
            analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, exact);
        EXPECT_TRUE(exact_report.supported && exact_report.complete) << exact_report.analysis_error;
        exact_counts.push_back(exact_report.diagnostics.size());
      }
      EXPECT_EQ(exact_counts, (std::vector<size_t>{0, 1}));
    }
    return report.diagnostics.size();
  };
  // A November AITER load into v224 needs 225 ordinary VGPRs. Either
  // descriptor can select the same code, so the larger bank remains possible.
  EXPECT_EQ(check({load, dst_v224, read_v224}, 160, 160), 0u);
  EXPECT_EQ(check({load, dst_v224, read_v224}, 160, 256), 1u);
  EXPECT_EQ(check({load_x4, 0x23049c08, 0x7e00039c}, 160, 160), 1u);          // v[156:159]
  EXPECT_EQ(check({load_x4, 0x23049e08, 0x7e00039e}, 160, 160), 0u);          // v[158:161]
  EXPECT_EQ(check({load, 0x23845f08, 0xd3d84000, 0x1800015f}, 160, 160), 1u); // acc95
  EXPECT_EQ(check({load, 0x23846008, 0xd3d84000, 0x18000160}, 160, 160), 0u); // acc96
  // Loading v0 makes an out-of-range ordinary source hazardous. Both
  // descriptors allocate 256 total registers, but either can select v0.
  constexpr uint32_t dst_v0 = 0x23040008, copy_to_v1 = 0x7e0203e0; // v_mov_b32 v1, v224
  EXPECT_EQ(check({load, dst_v0, copy_to_v1}, 160, 160), 1u);
  EXPECT_EQ(check({load, dst_v0, copy_to_v1}, 256, 160), 1u);
  EXPECT_EQ(check({load, dst_v0, copy_to_v1}, 256, 256), 0u);
  EXPECT_EQ(check({load, dst_v0, 0xbf8c0f70, copy_to_v1}, 256, 160), 0u);
  // A nullified load still occupies an ordered VM counter slot for the
  // preceding load into v156. A partial wait retires that older result.
  EXPECT_EQ(check({load, 0x23049c08, load, dst_v224, 0xbf8c0f71, 0x7e00039c}, 160, 160), 0u);
  const std::array<uint32_t, 5> raw{load, dst_v224, read_v224, 0xbf8c0f70, 0xbf810000};
  EXPECT_EQ(analyze_waitcnts(raw, rocjitsu::IsaFamily::Cdna3).diagnostics.size(), 1u);
}

TEST(WaitcheckTest, IndexedValuSourceCanRequireTheYoungestLoad) {
  for (const auto &[arch, mach] :
       {std::pair{rocjitsu::IsaFamily::Cdna3, EF_AMDGPU_MACH_AMDGCN_GFX942},
        std::pair{rocjitsu::IsaFamily::Cdna4, EF_AMDGPU_MACH_AMDGCN_GFX950}}) {
    for (uint32_t count : {0u, 1u}) {
      SCOPED_TRACE(testing::Message() << "machine=" << mach << " count=" << count);
      const std::vector<uint32_t> words{
          0xdc508000,         0x007f0002, // global_load_dword v0, v[2:3], off
          0xdc508000,         0x017f0002, // global_load_dword v1, v[2:3], off
          0xbf8c0f70 | count,             // s_waitcnt vmcnt(count)
          0xbf110181,                     // s_set_gpr_idx_on 1, gpr_idx(SRC0)
          0x7e040300,                     // v_mov_b32 v2, v0 reads v1
          0xbf9c0000,                     // s_set_gpr_idx_off
          0xbf810000};                    // s_endpgm
      auto image = waitcheck_test::make_gfx_multi_kernel_code_object({{"indexed", words}}, mach);
      AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions opts;
      opts.check_counter_parity = true;
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0, opts);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), count) << diagnostic_summary(report);
      EXPECT_EQ(report.counter_underaccounting_observed, 0u);
      if (count == 0) {
        EXPECT_EQ(report.counter_parity_exact, 1u);
      } else {
        const auto &d = report.diagnostics.front();
        EXPECT_EQ(d.reg, (RegisterRef{RegClass::VGPR, 1, 1}));
        EXPECT_EQ(d.producer_section_offset, 8u);
        EXPECT_EQ(d.section_offset, 24u);
        EXPECT_EQ(d.required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, IndexedMoveRespectsOffsetEnableAndOperandRoles) {
  const auto check = [](std::vector<uint32_t> mode, uint32_t copy, bool hazard,
                        WaitcheckAccessKind access = WaitcheckAccessKind::Use) {
    constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
    std::vector<uint32_t> words{0xdc508000, 0x017f0002}; // load v1
    words.insert(words.end(), mode.begin(), mode.end());
    words.insert(words.end(), {copy, 0xbf9c0000, 0xbf810000});
    const auto report = analyze_waitcnts(words, arch);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
    if (hazard) {
      EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 1, 1}));
      EXPECT_EQ(report.diagnostics.front().access, access);
    }
  };
  constexpr uint32_t use = 0x7e040300, def = 0x7e000302; // v2 <- v0, v0 <- v2
  constexpr uint32_t src = 0xbf110181, dst = 0xbf110881; // offset 1
  check({src}, use, true);
  constexpr uint32_t add = 0x02040000; // v_add_f32 v2, s0, v0
  check({0xbf110281}, add, true);      // SRC1 selects v1
  check({src}, add, false);            // SRC0 is an SGPR
  check({dst}, use, false);
  check({dst}, def, true, WaitcheckAccessKind::Def);
  check({src}, def, false);
  check({src, 0xbf9c0000}, use, false);                  // off
  check({src, 0xbe803282}, use, false);                  // offset 2
  check({dst, 0xbf9d0001}, use, true);                   // select SRC0
  check({0xbe800081, 0xbf110100}, use, true);            // known s0 = 1
  check({0xbe800082, 0xbf110100}, use, false);           // known s0 = 2
  check({0xbf110100}, use, true);                        // unknown s0
  check({0xbefc00ff, 0x1001, 0xba0006c1, 1}, use, true); // M0, MODE[27]
  check({0xbefc00ff, 0x1001, 0xba0006c1, 0}, use, false);
  check({src, 0xbefc0080}, use, false); // clear M0 while enabled
}

TEST(WaitcheckTest, IndexedMoveRequiresOrdinaryReadyScalarSources) {
  const auto check = [](std::vector<uint32_t> prefix, bool possible) {
    std::vector<uint32_t> words{
        0xdc508000, 0x017f0002, // global_load_dword v1, v[2:3], off
        0xb1000000,             // s_cmpk_eq_i32 s0, 0 enables bounded scalar analysis
    };
    words.insert(words.end(), prefix.begin(), prefix.end());
    const auto consumer = words.size() * sizeof(uint32_t);
    words.insert(words.end(), {0x7e040300, 0xbf9c0000, 0xbf810000}); // v2 <- v0, off, end
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object({{"indexed_scalar", words}},
                                                                   EF_AMDGPU_MACH_AMDGCN_GFX942);
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    Elf64_Shdr rodata{};
    std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
    amdhsa::kernel_descriptor_t kd{};
    std::memcpy(&kd, image.data() + rodata.sh_offset, sizeof(kd));
    kd.compute_pgm_rsrc1 = (kd.compute_pgm_rsrc1 & ~(15u << 6)) | (5u << 6); // 48 SGPRs
    std::memcpy(image.data() + rodata.sh_offset, &kd, sizeof(kd));
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    const auto overlap = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.section_offset == consumer && d.producer_section_offset == 0 &&
             d.reg == RegisterRef{RegClass::VGPR, 1, 1};
    });
    EXPECT_EQ(overlap, possible) << diagnostic_summary(report);
  };
  // Write zero, then clobber through a named selector. s40 is ordinary,
  // s42 aliases FLAT_SCRATCH and s46 aliases VCC on this allocation.
  check({0xbea80080, 0xbeea0081, 0xbf110128}, false);
  check({0xbeaa0080, 0xbee60081, 0xbf11012a}, true);
  check({0xbeae0080, 0xbeea0081, 0xbf11012e}, true);
  check({0xbeae0080, 0xbeea0081, 0xbe84002e, 0xbf110104}, true); // copy through s4
  check({0xbe800081, 0xbed00080, 0xbf110150}, true); // s80 write suppressed, read aliases s0
  // An older scalar load can overwrite s4 after a younger constant move.
  check({0xc0020100, 0, 0xbf8cc17f, 0xbe840080, 0xbf110104}, true);  // lgkmcnt(1)
  check({0xc0020100, 0, 0xbf8cc07f, 0xbe840080, 0xbf110104}, false); // lgkmcnt(0)
  // Changing M0's index invalidates the preceding s_set_gpr_idx_on bound.
  check({0xbe840080, 0xbf110104, 0xbe803206}, true); // s_set_gpr_idx_idx s6
}

TEST(WaitcheckTest, IndexedMoveUsesIndependentBoundedLoopCounter) {
  for (bool literal : {false, true}) {
    for (uint32_t iterations : {2u, 4u}) {
      SCOPED_TRACE(testing::Message() << "literal=" << literal << " iterations=" << iterations);
      std::vector<uint32_t> words{
          0xbe830080,             // s_mov_b32 s3, 0
          0xbe840080,             // s_mov_b32 s4, 0
          0xdc508000, 0x037f0000, // loop: global_load_dword v3, v[0:1], off
          0xbf110104,             // s_set_gpr_idx_on s4, gpr_idx(SRC0)
          0x7e040300,             // v_mov_b32 v2, v0 reads v[s4]
          0xbf9c0000,             // s_set_gpr_idx_off
          0xbf8c0f70,             // s_waitcnt vmcnt(0)
          0xb703ffff,             // s_addk_i32 s3, -1
          0x81048104,             // s_add_i32 s4, s4, 1
      };
      if (literal) {
        words[8] = 0xb7030000 | static_cast<uint16_t>(-(65536u / iterations));
        words.insert(words.end(), {
                                      0xbf06ff03, 0xffff0000, // s_cmp_eq_u32 s3, 0xffff0000
                                      0xbf84fff5,             // s_cbranch_scc0 loop
                                  });
      } else {
        words.insert(
            words.end(),
            {
                0xb1830000u | static_cast<uint16_t>(-iterations), // s_cmpk_lg_i32 s3, -iterations
                0xbf85fff6,                                       // s_cbranch_scc1 loop
            });
      }
      words.push_back(0xbf810000);
      auto image = waitcheck_test::make_gfx_multi_kernel_code_object({{"indexed_loop", words}},
                                                                     EF_AMDGPU_MACH_AMDGCN_GFX942);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), iterations == 4 ? 1u : 0u) << diagnostic_summary(report);
      if (iterations == 4) {
        EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 3, 1}));
        EXPECT_EQ(report.diagnostics.front().section_offset, 20u);
      } else {
        // An unknown initial count invalidates the two-iteration bound.
        words[0] = 0xbe830006; // s_mov_b32 s3, s6
        const auto unknown_image = waitcheck_test::make_gfx_multi_kernel_code_object(
            {{"unknown_trip_count", words}}, EF_AMDGPU_MACH_AMDGCN_GFX942);
        AmdGpuCodeObject unknown(unknown_image.data(), unknown_image.size());
        const auto possible = analyze_waitcnts_for_kernel(unknown, rocjitsu::IsaFamily::Cdna3, 0);
        ASSERT_TRUE(possible.complete) << possible.analysis_error;
        ASSERT_EQ(possible.diagnostics.size(), 1u) << diagnostic_summary(possible);
        EXPECT_EQ(possible.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 3, 1}));
      }
    }
  }
}

TEST(WaitcheckTest, UnknownGprIndexCannotProveAnExactOrStrongerWait) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  const std::vector<uint32_t> words{0xdc508000, 0x007f0002, // global_load_dword v0, v[2:3], off
                                    0xdc508000, 0x017f0002, // global_load_dword v1, v[2:3], off
                                    0xbf8c0f70,             // s_waitcnt vmcnt(0)
                                    0xbf110100,             // s_set_gpr_idx_on s0, gpr_idx(SRC0)
                                    0x7e040300,             // v_mov_b32 v2, v0 may read either load
                                    0xbf9c0000, 0xbf810000};
  auto image = waitcheck_test::make_gfx_multi_kernel_code_object({{"indexed", words}},
                                                                 EF_AMDGPU_MACH_AMDGCN_GFX942);
  AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions opts;
  opts.check_counter_parity = true;
  const auto report = analyze_waitcnts_for_kernel(object, arch, 0, opts);
  ASSERT_TRUE(report.complete) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty());
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_parity_indeterminate_groups, 1u);
}

TEST(WaitcheckTest, IndexedControlFlowJoinRetainsBothRegisterAliases) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  for (uint32_t dst : {0u, 1u}) {
    const std::vector<uint32_t> words{0xdc508000, 0x007f0002 | (dst << 24), // load v0 or v1
                                      0xbf110181, // s_set_gpr_idx_on 1, gpr_idx(SRC0)
                                      0xbf850001, // s_cbranch_scc1 +1
                                      0xbf9c0000, // s_set_gpr_idx_off
                                      0x7e040300, // v_mov_b32 v2, v0
                                      0xbf9c0000, 0xbf810000};
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object({{"indexed", words}},
                                                                   EF_AMDGPU_MACH_AMDGCN_GFX942);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics.front().reg.index, dst);
    EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
  }
}

TEST(WaitcheckTest, Gfx942KernargProofRequiresAnUnambiguousEntryAbi) {
  const std::vector<uint32_t> words{0xc0020100, 0x38, 0xc0020100, 0x38, 0xbf8cc07f, 0xbf810000};
  auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", words}, {"alias", words}}, EF_AMDGPU_MACH_AMDGCN_GFX942);
  Elf64_Ehdr header{};
  std::memcpy(&header, image.data(), sizeof(header));
  Elf64_Shdr rodata{};
  std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
  for (size_t i = 0; i < 2; ++i) {
    const auto offset = rodata.sh_offset + i * sizeof(amdhsa::kernel_descriptor_t);
    amdhsa::kernel_descriptor_t descriptor{};
    std::memcpy(&descriptor, image.data() + offset, sizeof(descriptor));
    descriptor.kernarg_size = 64;
    descriptor.kernel_code_properties =
        amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_KERNARG_SEGMENT_PTR;
    if (i == 1) {
      // This descriptor puts the queue pointer in s[0:1] and moves kernarg to s[2:3].
      descriptor.kernel_code_properties |= amdhsa::KERNEL_CODE_PROPERTY_ENABLE_SGPR_QUEUE_PTR;
      descriptor.kernel_code_entry_byte_offset -= words.size() * sizeof(uint32_t);
    }
    std::memcpy(image.data() + offset, &descriptor, sizeof(descriptor));
  }
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto kernels = waitcheck_kernels(object);
  ASSERT_EQ(kernels.size(), 1u);
  ASSERT_EQ(kernels.front().alias_descriptor_vaddrs.size(), 1u);
  for (const auto &report :
       {analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3),
        analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, kernels.front())}) {
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u);
    EXPECT_EQ(report.diagnostics[0].section_offset, 8u);
    EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  }
}

TEST(WaitcheckTest, PreloadFirmwareEntryCanReachCodeSkippedByTheCompatibilityPrologue) {
  // The ordinary entry branches to s_endpgm. Compatible firmware enters
  // at byte 256 and encounters a scalar read before LGKM completion.
  std::vector<uint32_t> words(64, 0xbf800000); // s_nop 0
  words[0] = 0xbf820043;                       // s_branch to byte 272
  words.insert(words.end(), {0xc0020100, 8, 0xbf800000, 0xbe880004, 0xbf810000});
  const auto check = [&](bool preload) {
    amdhsa::kernel_descriptor_t kd{};
    kd.kernarg_preload = preload ? 2 : 0;
    const auto kernel = waitcheck_kernel_from_descriptor("probe", 0, 0, 0, IsaFamily::Cdna3, kd);
    return analyze_waitcnts_for_kernel(TestCodeObject(words), IsaFamily::Cdna3, kernel);
  };
  EXPECT_TRUE(check(false).passed());
  const auto report = check(true);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_EQ(report.kernels_analyzed, 1u);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].kernel_entry_offset, 0u);
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 256u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 268u);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  words[66] = 0xbf8cc07f; // s_waitcnt lgkmcnt(0)
  EXPECT_TRUE(check(true).passed());
  words.assign(1, 0xbf810000);
  EXPECT_FALSE(check(true).supported);
}

TEST(WaitcheckTest, SharedFirmwareEntryDoesNotInheritCompatibilityPrologueFacts) {
  for (bool skip_vectors : {false, true}) {
    SCOPED_TRACE(skip_vectors);
    std::vector<uint32_t> words;
    if (skip_vectors) {
      words = {0xbf108081, 0xbf82003e}; // s_setvskip 1, 0; s_branch firmware
    } else {
      words = {0xc0060080, 0, // s_load_dwordx2 s[2:3], s[0:1], 0
               0xbf8cc07f,    // s_waitcnt lgkmcnt(0)
               0xbf068002,    // s_cmp_eq_u32 s2, 0
               0xbf850041,    // s_cbranch_scc1 end
               0xbf82003a};   // s_branch firmware
    }
    words.resize(64, 0xbf800000);
    words.insert(words.end(), {0xdc508000, 0x08000000}); // global_load_dword v8, v0, s[0:1]
    if (!skip_vectors) {
      // A fresh dispatch can have s2 == 0 and skip the wait.
      words.insert(words.end(), {0xbf068002, 0xbf850001, 0xbf8c0f70});
    }
    words.insert(words.end(), {0x7e0e0308, 0xbf810000}); // v_mov_b32 v7, v8; s_endpgm
    const auto check = [&](bool preload) {
      amdhsa::kernel_descriptor_t kd{};
      kd.compute_pgm_rsrc1 = 7; // 64 VGPRs
      kd.compute_pgm_rsrc3 = 15;
      kd.kernarg_preload = preload ? 2 : 0;
      const auto kernel = waitcheck_kernel_from_descriptor("probe", 0, 0, 0, IsaFamily::Cdna3, kd);
      return analyze_waitcnts_for_kernel(TestCodeObject(words), IsaFamily::Cdna3, kernel);
    };
    EXPECT_TRUE(check(false).passed());
    const auto report = check(true);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics[0].producer_section_offset, 256u);
    EXPECT_EQ(report.diagnostics[0].section_offset, skip_vectors ? 264u : 276u);
    EXPECT_EQ(report.diagnostics[0].reg.index, 8u);
  }
}

TEST(WaitcheckTest, Gfx942KernargProofStopsAtTheBackwardSearchLimit) {
  constexpr uint32_t load = 0xc0020100;
  for (const unsigned padding : {31u, 32u}) {
    std::vector<uint32_t> words(padding, 0xbf800000u); // s_nop 0
    words.insert(words.end(), {load, 4, load, 4});
    const auto report = check_gfx942_kernarg(words);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), padding == 31 ? 0u : 1u);
  }
}

TEST(WaitcheckTest, Gfx942DistinctOrUnknownKernargLoadsKeepOverwriteWaits) {
  constexpr uint32_t load = 0xc0020100; // s_load_dword s4, s[0:1], imm
  const std::vector<std::vector<uint32_t>> programs{
      {load, 4, load, 8},                               // disjoint byte interval, same SGPR
      {0xc0060100, 4, load, 8},                         // partially overlapping input/destination
      {load, 0, load + 1, 0},                           // second SMEM base is s[2:3]
      {load, 0, 0xbe800002, load, 0},                   // overwrite the low kernarg SGPR
      {0x8601ff01, 0xfffe, load, 0, load, 0},           // mask changes a translated address bit
      {0x8601ff02, 0xffff, load, 0, load, 0},           // mask source is a different SGPR
      {load, 16, load, 16},                             // first byte beyond the argument segment
      {0xc0060100, 12, 0xc0060100, 12},                 // last dword falls outside
      {load, 0x1ffffc, load, 0x1ffffc},                 // signed offset -4
      {0xc0024100, 0x04000000, 0xc0024100, 0x04000000}, // s2 + immediate offset
      {0xbf840001, 0xbe800002, load, 0, load, 0},       // changed and unchanged bases join
      {load, 0, load, 0, 0xbe800002, 0xbf84fffa},       // backedge with a changed base
  };
  for (const auto &words : programs) {
    const auto report = check_gfx942_kernarg(words);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_FALSE(report.diagnostics.empty()) << std::hex << words.front();
  }
  for (const auto &[size, properties] :
       std::array<std::pair<uint32_t, uint16_t>, 2>{{{0, 8}, {16, 0}}}) {
    const auto report = check_gfx942_kernarg({load, 4, load, 4}, size, properties);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), 1u);
  }
}

TEST(WaitcheckTest, ReportsUnsupportedArchitectures) {
  auto program = words({sopp(0)});

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rv32i);

  EXPECT_FALSE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, Gfx90aPublicTargetIdIsNotWaitcheckAdmission) {
  // The code API knows this target, but the public waitcheck frontend has not
  // qualified it; the explicit-architecture qualification adapter is separate.
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX90A), rocjitsu::IsaFamily::Invalid);
}

TEST(WaitcheckTest, MapsGfx942TargetToCdna3) {
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX942), rocjitsu::IsaFamily::Cdna3);
}

TEST(WaitcheckTest, MapsGfx950TargetToCdna4) {
  EXPECT_EQ(waitcheck_arch_for_target(ROCJITSU_CODE_TARGET_GFX950), rocjitsu::IsaFamily::Cdna4);
}

TEST(WaitcheckTest, DecodesCombinedStoreDsWaitSequenceAtExpectedOffset) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(10));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(73, 0));
  append_inst(program, v_mov_b32(2, 0));
  append_inst(program, s_endpgm());

  auto decoder = Decoder::create(rocjitsu::IsaFamily::Rdna4);
  ASSERT_NE(decoder, nullptr);

  struct ExpectedInst {
    const char *mnemonic;
    int size;
  };
  const ExpectedInst expected[] = {
      {"global_store_b32", 12}, {"ds_load_b32", 8}, {"s_wait_storecnt_dscnt", 4},
      {"v_mov_b32_e32", 4},     {"s_endpgm", 4},
  };

  size_t word_index = 0;
  for (const auto &tc : expected) {
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, &program[word_index]));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(std::string(inst->mnemonic()), tc.mnemonic);
    EXPECT_EQ(inst->size(), tc.size) << inst->mnemonic();
    word_index += static_cast<size_t>(inst->size() / sizeof(uint32_t));
  }
  EXPECT_EQ(word_index, program.size());
}

TEST(WaitcheckTest, ReportsMissingLoadcntBeforeUse) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::WaitCounter);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsLoadcntZeroBeforeUse) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942ReportsMissingVmcntBeforeBufferLoadUse) {
  std::vector<uint32_t> program;
  append_gfx942_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx942_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt vmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx942AcceptsSWaitcntVmcntZeroBeforeBufferLoadUse) {
  std::vector<uint32_t> program;
  append_gfx942_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx942_s_waitcnt_vmcnt_0(program);
  append_gfx942_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942OffenBufferAddressDoesNotUseAdjacentVgpr) {
  // Reduced from PyTorch's CK kernel at code object 202, .text+0x43500.
  // An offen-only MUBUF address is one VGPR wide: the final load uses v67,
  // not v[67:68], so the earlier asynchronous definition of v68 is unrelated.
  std::vector<uint32_t> program;
  append_gfx942_buffer_load_dword(program, 68, 63);
  append_gfx942_buffer_load_dword(program, 69, 64);
  append_gfx942_buffer_load_dword(program, 70, 65);
  append_gfx942_buffer_load_dword(program, 71, 67);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942BufferDescriptorUsesEncodedSgprQuad) {
  // SRSRC=1 names s[4:7], not the unscaled register range s[1:4].
  std::vector<uint32_t> program;
  append_gfx942_s_load_dword_s4_s0(program);
  append_gfx942_buffer_load_dword(program, 0, 8);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::SGPR, 4, 1}));
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt lgkmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx942ReportsMissingVmcntBeforeGlobalLoadUse) {
  std::vector<uint32_t> program;
  append_gfx942_global_load_dword_v4_v2(program);
  append_gfx942_v_mov_b32_v5_v4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
}

TEST(WaitcheckTest, Gfx942ReportsMissingLgkmcntBeforeDsReadUse) {
  std::vector<uint32_t> program;
  append_gfx942_ds_read_b32_v4_v0(program);
  append_gfx942_v_mov_b32_v5_v4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
}

TEST(WaitcheckTest, Gfx942IndexedDsReadsWriteTheirDestinationInOrder) {
  std::vector<uint32_t> program;
  append_gfx942_ds_read_b32_v4_v0(program);
  append_gfx942_ds_read_b32_v4_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, RelativeMovesUseM0ForEachPhysicalOperand) {
  for (const bool scalar : {false, true}) {
    const auto arch = scalar ? rocjitsu::IsaFamily::Cdna3 : rocjitsu::IsaFamily::Rdna3;
    for (const bool write : {false, true}) {
      for (const auto &[m0_selector, producer, expected] :
           {std::tuple{129u, 0u, false}, // A valid relative register never falls back to R0.
            std::tuple{129u, 4u, false}, // M0 = 1, encoded base is independent.
            std::tuple{129u, 5u, true},  // M0 = 1, accessed register is pending.
            std::tuple{8u, 5u, true}}) { // Unknown M0 can select register 5.
        SCOPED_TRACE(::testing::Message()
                     << scalar << '/' << write << '/' << m0_selector << '/' << producer);
        const uint32_t set_m0 = (scalar ? 0xbefc0000u : 0xbefd0000u) | m0_selector;
        // S_LOAD_DWORD sN, s[0:1], 0 or DS_LOAD_B32 vN, v1.
        const uint32_t load = scalar ? 0xc0020000u | (producer << 6) : 0xd8d80000u;
        const uint32_t operands = scalar ? 0u : (producer << 24) | 1u;
        // MOVRELD writes R[4+M0] from R7. MOVRELS reads R[4+M0] into R7.
        const uint32_t move =
            scalar ? (write ? 0xbe842c07u : 0xbe872a04u) : (write ? 0x7e088507u : 0x7e0e8704u);
        std::vector<uint32_t> program{set_m0, load, operands, move,
                                      scalar ? 0xbf810000u : 0xbfb00000u};
        WaitcheckOptions options;
        options.fallback_wavefront_size = scalar ? 64 : 32;
        const auto report = analyze_waitcnts(TestCodeObject(program), arch, options);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), expected ? 1u : 0u) << diagnostic_summary(report);
        if (expected) {
          EXPECT_EQ(report.diagnostics[0].reg,
                    (RegisterRef{scalar ? RegClass::SGPR : RegClass::VGPR, 5, 1}));
          EXPECT_EQ(report.diagnostics[0].access,
                    write ? WaitcheckAccessKind::Def : WaitcheckAccessKind::Use);
        }
      }
    }
  }
}

TEST(WaitcheckTest, RelativeMoveUsesEveryScalarCopyValueAcrossTheLoopBackedge) {
  for (uint32_t producer : {4u, 10u}) {
    for (bool write : {false, true}) {
      for (bool unknown_backedge : {false, true}) {
        SCOPED_TRACE(::testing::Message() << producer << '/' << write << '/' << unknown_backedge);
        // s3 starts at 0. On the next iteration it is 4 (or unknown). Copy
        // through s4 into M0 before accessing v[0+M0] on each iteration.
        const std::vector<uint32_t> words{0xbe830080,
                                          0xd8d80000,
                                          (producer << 24) | 1u,
                                          0xbe840003,
                                          0xbefd0004,
                                          write ? 0x7e00852du : 0x7e5a8700u,
                                          unknown_backedge ? 0xbe830009u : 0xbe830084u,
                                          0xbfa2fffb,
                                          0xbfb00000};
        const auto report = analyze_waitcnts(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(report.diagnostics.size(), producer == 4 || unknown_backedge)
            << diagnostic_summary(report);
        for (const auto &diag : report.diagnostics) {
          EXPECT_EQ(diag.reg, (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(producer), 1}));
          EXPECT_EQ(diag.access, write ? WaitcheckAccessKind::Def : WaitcheckAccessKind::Use);
        }
      }
    }
  }
}

TEST(WaitcheckTest, RelativeMoveUsesMaskedAndScaledScalarIndices) {
  for (const auto &[mask, operation, producer, hazard] : {
           // s3 = unknown & 7. The scaled offset is even and at most 14.
           std::tuple{0x8b038710u, 0x84038103u, 14u, true},
           std::tuple{0x8b038710u, 0x84038103u, 13u, false},
           std::tuple{0x8b038f10u, 0x84038103u, 30u, true}, // Sixteen peers.
           std::tuple{0x8b038f10u, 0x84038103u, 31u, false},
           std::tuple{0x8b038710u, 0x8403a103u, 16u, false}, // Shift amount modulo 32.
           std::tuple{0x8b031087u, 0x8d030384u, 7u, true},   // Commuted AND/XOR.
           std::tuple{0x8b038a10u, 0x8d038403u, 6u, true},   // (unknown & 10) XOR 4.
           std::tuple{0x8b038a10u, 0x8d038403u, 3u, false},
           std::tuple{0x8b038a10u, 0x8c038403u, 14u, true}, // (unknown & 10) OR 4.
           std::tuple{0x8b038a10u, 0x8c030384u, 10u, false},
           std::tuple{0x8b039f10u, 0x84038103u, 31u, true}, // Mask exceeds finite set.
           std::tuple{0x8b030510u, 0x84038103u, 31u, true}, // Runtime mask.
       }) {
    SCOPED_TRACE(::testing::Message() << mask << '/' << operation << '/' << producer);
    const std::vector<uint32_t> words{
        mask, operation, 0xbefd0003u, 0xd8d80000u, (producer << 24) | 1u, 0x7e00852du, 0xbfb00000u};
    const auto result = analyze_waitcnts(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3);
    ASSERT_TRUE(result.supported && result.complete) << result.analysis_error;
    EXPECT_EQ(result.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(result);
  }
}

TEST(WaitcheckTest, RelativeMoveWidensWhenTooManyScalarValuesReachTheJoin) {
  for (uint32_t paths : {4u, 5u}) {
    std::vector<uint32_t> words{0xd8d80000, 0x0a000001}; // DS_LOAD_B32 v10, v1.
    for (uint32_t path = 0; path < paths; ++path) {
      words.push_back(0xbe830080u + path); // S_MOV_B32 s3, path.
      if (path + 1 < paths) {
        words.push_back(0xbf068010u + path);                   // S_CMP_EQ_U32 s[16+path], 0.
        words.push_back(0xbfa20000u + 3 * (paths - path) - 5); // S_CBRANCH_SCC1 join.
      }
    }
    words.insert(words.end(), {0xbefd0003, 0x7e5a8700, 0xbfb00000}); // M0=s3; read v[0+M0].
    const auto report = analyze_waitcnts(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), paths == 5u) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, PendingScalarLoadsInvalidateRelativeOffsetCopies) {
  for (const bool overwrite : {false, true}) {
    // s_load_b64 clobbers s[2:3]. Even a later synchronous write to s3 cannot
    // establish its value while the asynchronous replacement remains pending.
    std::vector<uint32_t> words{0xbe830080, 0xf4040080, 0xf8000000};
    if (overwrite) {
      words.push_back(0xbe830080);
    }
    words.insert(words.end(),
                 {0xbe840003, 0xbefd0004, 0xd8d80000, 0x0a000001, 0x7e5a8700, 0xbfb00000});
    const auto report = analyze_waitcnts(TestCodeObject(words), rocjitsu::IsaFamily::Rdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const WaitcheckDiagnostic &diag) {
      return diag.reg == RegisterRef{RegClass::SGPR, 3, 1} &&
             diag.access == WaitcheckAccessKind::Use;
    })) << diagnostic_summary(report);
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const WaitcheckDiagnostic &diag) {
      return diag.reg == RegisterRef{RegClass::VGPR, 10, 1} &&
             diag.access == WaitcheckAccessKind::Use;
    })) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, RelativeVectorSourcesFallBackOnlyOutsideTheDescriptorAllocation) {
  for (uint32_t vgpr_field : {0u, 1u}) {
    for (uint32_t producer : {0u, 9u}) {
      SCOPED_TRACE(::testing::Message() << vgpr_field << '/' << producer);
      // Wave32 allocates 8 or 16 VGPRs. With M0 = 5, MOVRELS reads v[4+5].
      std::vector<uint32_t> words{0xbefd0085, 0xd8d80000, (producer << 24) | 1, 0x7e0e8704,
                                  0xbfb00000};
      auto image = waitcheck_test::make_gfx_code_object(
          words, EF_AMDGPU_MACH_AMDGCN_GFX1100, /*wave32=*/true, /*allocation_alias=*/false);
      // The fixture places its descriptor directly after .text.
      const size_t rsrc1_offset = 0x100 + words.size() * sizeof(uint32_t) + 48;
      std::memcpy(image.data() + rsrc1_offset, &vgpr_field, sizeof(vgpr_field));
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), producer == (vgpr_field ? 9u : 0u))
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx942ReportsMissingLgkmcntBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_gfx942_s_load_dword_s4_s0(program);
  append_gfx942_s_mov_b32_s8_s4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt lgkmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx942AcceptsSWaitcntLgkmcntZeroBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_gfx942_s_load_dword_s4_s0(program);
  append_gfx942_s_waitcnt_lgkmcnt_0(program);
  append_gfx942_s_mov_b32_s8_s4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942ReportsReadAndWriteWhileDsReplacementIsPending) {
  std::vector<uint32_t> program;
  append_gfx942_v_mov_b32_v4_v2(program);   // Initialize v4.
  append_gfx942_ds_read_b32_v4_v0(program); // Start an asynchronous replacement.
  append_gfx942_v_mov_b32_v5_v4(program);   // Cannot assume the old v4 value.
  append_gfx942_v_mov_b32_v4_v2(program);   // Cannot overwrite a pending physical destination.
  append_gfx942_s_waitcnt_lgkmcnt_0(program);
  append_gfx942_v_mov_b32_v5_v4(program); // The load has completed.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 4u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 12u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
  EXPECT_EQ(report.diagnostics[1].producer_section_offset, 4u);
  EXPECT_EQ(report.diagnostics[1].section_offset, 16u);
  EXPECT_EQ(report.diagnostics[1].required_count, 0u);
}

TEST(WaitcheckTest, Gfx942ReportsLiveInVgprUseWhileReplacementIsPending) {
  std::vector<uint32_t> program;
  append_gfx942_v_mov_b32_v5_v4(program);   // Read the ABI/live-in v4 value.
  append_gfx942_ds_read_b32_v4_v0(program); // Start an asynchronous replacement.
  append_gfx942_v_mov_b32_v5_v4(program);   // Cannot assume the old v4 value.
  append_gfx942_s_waitcnt_lgkmcnt_0(program);
  append_gfx942_v_mov_b32_v5_v4(program); // The load has completed.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 4u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 12u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx942ReportsSynchronousOverwriteAndReadAfterDsRead) {
  std::vector<uint32_t> program;
  append_gfx942_ds_read_b32_v4_v0(program); // Issue an asynchronous load.
  append_gfx942_v_mov_b32_v4_v2(program);   // Overwrite its pending destination.
  append_gfx942_v_mov_b32_v5_v4(program);   // The overwrite does not retire the load.
  append_gfx942_s_waitcnt_lgkmcnt_0(program);
  append_gfx942_v_mov_b32_v5_v4(program); // The load has completed.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 8u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
  EXPECT_EQ(report.diagnostics[1].producer_section_offset, 0u);
  EXPECT_EQ(report.diagnostics[1].section_offset, 12u);
  EXPECT_EQ(report.diagnostics[1].required_count, 0u);
}

TEST(WaitcheckTest, CdnaPartialWaitDoesNotMakeNewerPhysicalDestinationReady) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool wait_for_newer : {false, true}) {
      SCOPED_TRACE(wait_for_newer);
      std::vector<uint32_t> program;
      // Same-class VMEM writes are ordered, but waiting for the older one
      // does not make the destination readable while the newer one is pending.
      append_gfx942_buffer_load_dword(program, 0, 8);
      append_gfx942_buffer_load_dword(program, 0, 8);
      append_gfx942_s_waitcnt_vmcnt_1(program);
      if (wait_for_newer) {
        append_gfx942_s_waitcnt_vmcnt_0(program);
      }
      append_gfx942_v_mov_b32_v1_v0(program);

      auto report = analyze_waitcnts(program, arch);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      if (wait_for_newer) {
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      } else {
        ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
        EXPECT_EQ(report.diagnostics[0].producer_section_offset, 8u);
        EXPECT_EQ(report.diagnostics[0].section_offset, 20u);
        EXPECT_EQ(report.diagnostics[0].required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, CdnaMaskedOverwriteDoesNotHidePendingResultAfterExecRestore) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool wait_before_overwrite : {false, true}) {
      SCOPED_TRACE(wait_before_overwrite);
      std::vector<uint32_t> program;
      append_gfx942_ds_read_b32_v4_v0(program);
      if (wait_before_overwrite) {
        append_gfx942_s_waitcnt_lgkmcnt_0(program);
      }
      program.push_back(0xbe842000u); // s_and_saveexec_b64 s[4:5], s[0:1]
      append_gfx942_v_mov_b32_v4_v2(program);
      program.push_back(0xbefe0104u); // s_mov_b64 exec, s[4:5]
      append_gfx942_v_mov_b32_v5_v4(program);
      append_gfx942_s_waitcnt_lgkmcnt_0(program);
      append_gfx942_v_mov_b32_v5_v4(program);

      auto report = analyze_waitcnts(program, arch);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      if (wait_before_overwrite) {
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      } else {
        ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
        EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
        EXPECT_EQ(report.diagnostics[0].section_offset, 12u);
        EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
        EXPECT_EQ(report.diagnostics[1].section_offset, 20u);
        for (const auto &diagnostic : report.diagnostics) {
          EXPECT_EQ(diagnostic.counter, WaitCounterKind::Ds);
          EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 4, 1}));
          EXPECT_EQ(diagnostic.producer_section_offset, 0u);
          EXPECT_EQ(diagnostic.required_count, 0u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx942ReportsPendingVgprUseWithOtherInitializedRegisters) {
  std::vector<uint32_t> program;
  append_gfx942_v_mov_b32_v4_v2(program); // An unrelated initialized register.
  append_gfx942_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx942_v_mov_b32_v4_v2(program); // Another unrelated definition.
  append_gfx942_v_mov_b32_v1_v0(program); // Consume the pending load result.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
}

TEST(WaitcheckTest, Gfx942ReportsPendingCrossCounterAsyncReplacement) {
  std::vector<uint32_t> program;
  append_gfx942_ds_read_b32_v4_v0(program);
  append_gfx942_global_load_dword_v4_v2(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 4, 1}));
}

TEST(WaitcheckTest, ScratchStoreReadsAllDataWordsAndOnlyTheSelectedHalf) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
    for (uint32_t address : {0x00020000u, 0x007c0000u, 0x00820000u, 0x00fc0000u}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(address);
      // Toggling SVE and SADDR must not change the width of the b64 payload v[4:5].
      const std::vector<uint32_t> wide{
          0xdc520000,
          0x057c0000, // global_load_b32 v5, v[0:1], off
          0xdc6d0000,
          address | 0x00000400u, // scratch_store_b64 off/v0, v[4:5], off/s2
      };
      const auto full = analyze_waitcnts(wide, arch);
      ASSERT_EQ(full.diagnostics.size(), 1u) << diagnostic_summary(full);
      EXPECT_EQ(full.diagnostics.front().reg.index, 5u);
      const std::vector<uint32_t> half{
          0xda980000,
          0x04000000, // ds_load_u16_d16 v4, v0
          0xdc950000,
          address | 0x00000400u, // scratch_store_d16_hi_b16 off/v0, v4, off/s2
      };
      const auto partial = analyze_waitcnts(half, arch);
      EXPECT_TRUE(partial.diagnostics.empty()) << diagnostic_summary(partial);
    }
  }
  const std::vector<uint32_t> cdna3{
      0xdc508000,
      0x057f0000, // global_load_dword v5, v[0:1], off
      0xdc744000,
      0x00020400, // scratch_store_dwordx2 off, v[4:5], s2
  };
  const auto full = analyze_waitcnts(cdna3, rocjitsu::IsaFamily::Cdna3);
  ASSERT_EQ(full.diagnostics.size(), 1u) << diagnostic_summary(full);
  EXPECT_EQ(full.diagnostics.front().reg.index, 5u);
}

TEST(WaitcheckTest, Gfx950ReportsMissingVmcntBeforeBufferLoadUse) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt vmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx950AcceptsSWaitcntVmcntZeroBeforeBufferLoadUse) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_s_waitcnt_vmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950ScalarExecTestGuardsGlobalLoadDrain) {
  enum class GuardShape { MoveExec, Split, SplitWait, ScalarExec, ScalarExecWithUnrelatedLoad };
  const auto check = [](bool branch_on_nonempty, uint32_t mask, bool guarded_wait, bool later_wait,
                        bool expect_missing, GuardShape shape = GuardShape::MoveExec) {
    const bool scalar_exec =
        shape == GuardShape::ScalarExec || shape == GuardShape::ScalarExecWithUnrelatedLoad;
    std::vector<uint32_t> words{
        0xbf068104,             // s_cmp_eq_u32 s4, 1
        0xbf850001,             // s_cbranch_scc1 .Lload
        0xbefe0180,             // s_mov_b64 exec, 0
        0xdc548000, 0x007f0004, // .Lload: global_load_dwordx2 v[0:1], v[4:5], off
        mask,                   // s_mov_b64 s[6:7], -1 or 0
        0x86827e06              // s_and_b64 s[2:3], s[6:7], exec
    };
    size_t producer = 12;
    if (scalar_exec) {
      words[2] = 0x86fe807e; // s_and_b64 exec, exec, 0
    }
    if (shape == GuardShape::Split) {
      // A second incoming edge targets S_AND without executing the producer.
      words.insert(words.begin(), {0xbf068205, 0xbf850006});
      producer += 8;
    }
    if (shape == GuardShape::SplitWait) {
      // An independent edge enters the guarded wait after the scalar prefix.
      words.insert(words.begin(), {0xbf068205, 0xbf850000});
      producer += 8;
    }
    if (branch_on_nonempty) {
      words.insert(words.end(),
                   {0xbf850001, shape == GuardShape::SplitWait ? 0xbf820002 : 0xbf820001});
    } else {
      words.push_back(shape == GuardShape::SplitWait ? 0xbf840002 : 0xbf840001);
    }
    if (shape == GuardShape::SplitWait) {
      words.push_back(0xbe8a0080); // s_mov_b32 s10, 0
      words[1] |= words.size() - 2;
    }
    words.push_back(guarded_wait ? 0xbf8c0f70 : 0xbf8ccf7f);
    if (scalar_exec) {
      words.push_back(0x87fe817e); // s_or_b64 exec, exec, 1
    } else {
      words.push_back(0xbefe0181); // s_mov_b64 exec, 1
    }
    if (shape == GuardShape::ScalarExecWithUnrelatedLoad) {
      producer = words.size() * sizeof(uint32_t);
      words.insert(words.end(),
                   {0xdc548000, 0x007f0006}); // global_load_dwordx2 v[0:1], v[6:7], off
    }
    words.push_back(later_wait ? 0xbf8c0070 : 0xbf8c0071);
    const size_t consumer = 4 * words.size();
    words.insert(words.end(), {0x7e120300, 0xbf810000}); // v_mov_b32 v9, v0, end
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX950);
    AmdGpuCodeObject obj(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Cdna4, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool missing = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::Load && d.producer_section_offset == producer &&
             d.section_offset == consumer && d.access == WaitcheckAccessKind::Use;
    });
    EXPECT_EQ(missing, expect_missing) << diagnostic_summary(report);
  };

  constexpr uint32_t all_lanes = 0xbe8601c1;
  check(false, all_lanes, true, true, false);
  check(false, all_lanes, true, false, false);
  check(true, all_lanes, true, false, false);
  check(false, all_lanes, true, false, false, GuardShape::Split);
  check(false, all_lanes, true, false, false, GuardShape::SplitWait);
  check(true, all_lanes, true, false, false, GuardShape::SplitWait);
  check(false, all_lanes, false, false, true, GuardShape::SplitWait);
  check(false, all_lanes, false, false, true);
  check(false, 0xbe860180, true, false, true);
  check(false, all_lanes, true, false, false, GuardShape::ScalarExec);
  check(false, all_lanes, false, false, true, GuardShape::ScalarExec);
  check(false, all_lanes, true, false, true, GuardShape::ScalarExecWithUnrelatedLoad);
}

TEST(WaitcheckTest, Gfx950ScratchStoreOnlyReadsLanesActiveAtTheStore) {
  const auto check = [](std::vector<uint32_t> after_save, std::vector<uint32_t> after_load,
                        uint32_t select, bool expect_missing) {
    std::vector<uint32_t> words{0xbe88206a}; // s_and_saveexec_b64 s[8:9], vcc
    words.insert(words.end(), after_save.begin(), after_save.end());
    const auto producer = 4 * words.size();
    words.insert(words.end(), {0xdc500000, 0x04000002, // flat_load_dword v4, v[2:3]
                               0xbf8c0f70,             // s_waitcnt vmcnt(0)
                               0x7e0e0304});           // v_mov_b32_e32 v7, v4
    words.insert(words.end(), after_load.begin(), after_load.end());
    words.insert(words.end(), {0x87fe087e,   // s_or_b64 exec, exec, s[8:9]
                               0xbe88017e,   // s_mov_b64 s[8:9], exec
                               0x888ac108,   // s_xor_b64 s[10:11], s[8:9], -1
                               0x87fe0c7e,   // s_or_b64 exec, exec, s[12:13]
                               select,       // s_orn2_b64 s[8:9], s[10:11], exec
                               0x87fe0e7e,   // s_or_b64 exec, exec, s[14:15]
                               0xbe8c2008}); // s_and_saveexec_b64 s[12:13], s[8:9]
    const auto consumer = 4 * words.size();
    words.insert(words.end(), {0xdc784024, 0x00210200,   // scratch_store_dwordx3 v[2:4]
                               0xbf8cc07f, 0xbf810000}); // LGKM0, end
    const auto elf = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX950);
    AmdGpuCodeObject obj(elf.data(), elf.size());
    const auto report = analyze_waitcnts_for_kernel(obj, rocjitsu::IsaFamily::Cdna4, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto missing = [&](size_t pc) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Ds && d.producer_section_offset == producer &&
               d.section_offset == pc;
      });
    };
    EXPECT_TRUE(missing(producer + 12)) << diagnostic_summary(report);
    EXPECT_EQ(missing(consumer), expect_missing) << diagnostic_summary(report);
  };

  constexpr uint32_t complement = 0x8a887e0a;
  check({}, {}, complement, false);
  check({0xbe880000}, {}, complement, true);  // s_mov_b32 s8, s0 can clobber lanes 0–31
  check({0xbe890000}, {}, complement, true);  // s_mov_b32 s9, s0 can clobber lanes 32–63
  check({}, {0xbe880180}, complement, false); // Subsequent MOV EXEC captures the issuing lanes
  check({0x87fe0c7e}, {}, complement, true);  // Widen EXEC before the load
  check({}, {}, 0xbe8801c1, true);            // Select every lane instead of the complement
  check({0xbf850001, 0xbe890000}, {}, complement, true); // One incoming path clobbers the high half
  check({}, {0xbf85fffb}, complement, true);             // The producer can be reissued
  check({}, {0xbf850001, 0xbf800000}, complement, false); // Both paths retain the same facts
}

TEST(WaitcheckTest, SharedApertureComparisonCanExcludeLdsForEveryFlatLane) {
  // Two nested partitions from a GFX9 rocPRIM lookback scan. The remainder
  // after the inner global load is still a subset of the non-LDS lanes.
  const std::vector<uint32_t> setup{
      0xbe8601eb,             // s_mov_b64 s[6:7], src_shared_base
      0xd0cd0004, 0x00021007, // v_cmp_ne_u32 s[4:5], s7, v8
      0xbe862004,             // s_and_saveexec_b64 s[6:7], s[4:5]
      0xbe8601ed,             // s_mov_b64 s[6:7], src_private_base
      0xd0cd0006, 0x00021007, // v_cmp_ne_u32 s[6:7], s7, v8
      0xbe8a2006,             // s_and_saveexec_b64 s[10:11], s[6:7]
      0x88860a7e,             // s_xor_b64 s[6:7], exec, s[10:11]
      0xbf880003,             // s_cbranch_execz +3
      0xdc5d8000, 0x027f0007, // global_load_dwordx4 v[2:5], v[7:8], off glc
      0xbf8c0f70,             // s_waitcnt vmcnt(0)
      0xbe862306,             // s_andn2_saveexec_b64 s[6:7], s[6:7]
  };
  const auto check = [](std::vector<uint32_t> words, bool expect_ds, bool vm_wait = true,
                        std::vector<uint32_t> tail = {}, uint32_t offset = 0) {
    // flat_load_dwordx4 v[2:5], v[7:8] glc
    words.insert(words.end(), {0xdc5d0000u | offset, 0x02000007});
    if (vm_wait) {
      words.push_back(0xbf8c0f70);
    }
    const auto consumer = words.size() * 4;
    words.push_back(0x7e140302); // v_mov_b32 v10, v2
    words.insert(words.end(), tail.begin(), tail.end());
    words.push_back(0xbf810000);
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, IsaFamily::Cdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const auto pending = [&](WaitCounterKind kind) {
      return std::ranges::any_of(report.diagnostics, [&](const auto &d) {
        return d.counter == kind && d.section_offset == consumer;
      });
    };
    EXPECT_EQ(pending(WaitCounterKind::Ds), expect_ds) << diagnostic_summary(report);
    EXPECT_EQ(pending(WaitCounterKind::Load), !vm_wait) << diagnostic_summary(report);
  };
  check(setup, false);
  check(setup, false, false);
  check(setup, true, true, {}, 16); // Do not assume the displaced address keeps the same tag.
  auto changed = setup;
  changed.insert(changed.begin(), 0xbf84000e); // One path bypasses the comparison.
  check(changed, true);
  changed = setup;
  changed.insert(changed.begin() + 3, 0xbe8500c1); // Overwrite only the upper half of the mask.
  check(changed, true);
  changed = setup;
  changed.push_back(0x7e100201); // v_mov_b32 v8, s1
  check(changed, true);
  changed = setup;
  changed.push_back(0xbefe01c1); // s_mov_b64 exec, -1
  check(changed, true);
  changed = setup;
  changed[2] = 0x00020e07; // Compare only the low address word.
  check(changed, true);
  changed = setup;
  // s_mov_b32 m0, 1; s_movreld_b32 s3, s1 changes s4.
  changed.insert(changed.begin() + 3, {0xbefc0081, 0xbe832c01});
  check(changed, true);
  changed = setup;
  changed.insert(changed.begin() + 3, 0xbefe01c1); // Restore EXEC after comparing inactive lanes.
  changed.insert(changed.begin() + 1, 0xbefe0180); // s_mov_b64 exec, 0
  check(changed, false);
  changed = setup;
  changed.insert(changed.begin() + 3, 0xbf108080); // s_setvskip 0, 0
  changed.insert(changed.begin() + 1, 0xbf108081); // s_setvskip 1, 0 skips the comparison.
  check(changed, true);
  // The compact comparison writes VCC. Only the adjacent full-width
  // S_AND_SAVEEXEC in the same basic block can consume that fact.
  auto compact = setup;
  compact.erase(compact.begin() + 1);
  compact[1] = 0x7d9a1007; // v_cmp_ne_u32_e32 vcc, s7, v8
  compact[2] = 0xbe86206a; // s_and_saveexec_b64 s[6:7], vcc
  check(compact, false);
  check(compact, false, false);
  changed = compact;
  changed.insert(changed.begin() + 2, 0xbeeb00c1); // s_mov_b32 vcc_hi, -1
  check(changed, true);
  changed = compact;
  changed.insert(changed.begin() + 1, 0xbf840001); // Bypass only the VCC comparison.
  check(changed, true);
  // Reuse the mask on a backedge, then try changing its address after the load.
  check(setup, false, true, {0xbf85fffb});
  check(setup, true, true, {0x7e100201, 0xbf85fffa});
}

TEST(WaitcheckTest, Gfx950NonReturningFlatAtomicDoesNotDefineVdst) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_global_atomic_add_x2(program, 0, 40, 36, false);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950ReturningFlatAtomicDefinesVdst) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_global_atomic_add_x2(program, 0, 40, 36, true);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, Gfx950BufferAtomicAlwaysReadsPayload) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_atomic_add(program, 0, false);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, Gfx950DoesNotTreatDirectToLdsBufferLoadAsVgprProducer) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950DirectToLdsBufferLoadAgesVmcnt) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_s_waitcnt_vmcnt_1(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, CdnaLdsDmaRequiresVmcntBeforeOverlappingDsRead) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    const auto machine = arch == rocjitsu::IsaFamily::Cdna3 ? EF_AMDGPU_MACH_AMDGCN_GFX942
                                                            : EF_AMDGPU_MACH_AMDGCN_GFX950;
    for (bool buffer : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << buffer << '/' << waited);
        // Both forms write the first work-item's dword at M0. Its initial v0
        // is zero, so DS reads those same bytes regardless of the global base.
        std::vector<uint32_t> program{buffer ? 0xc00a0100u : 0xc0060080u, 0u, // s_load descriptor
                                      0xbefc0080u};                           // s_mov_b32 m0, 0
        append_gfx950_s_waitcnt_lgkmcnt_0(program);
        if (buffer) {
          program.insert(program.end(), {0xe0511000u, 0x80010000u}); // buffer_load_dword lds
        } else {
          program.insert(program.end(), {0xdca88000u, 0x00020000u}); // global_load_lds_dword
        }
        if (waited) {
          append_gfx950_s_waitcnt_vmcnt_0(program);
        }
        program.insert(program.end(), {0xd86c0000u, 0x01000000u}); // ds_read_b32 v1, v0
        append_gfx950_s_waitcnt_lgkmcnt_0(program);
        program.insert(program.end(), {0x680c0301u, 0xbf810000u}); // v_add_u32 v6, v1, v1; end
        const auto image = waitcheck_test::make_gfx_code_object(program, machine);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u) << diagnostic_summary(report);
        if (!waited) {
          const auto &diag = report.diagnostics.front();
          EXPECT_EQ(diag.counter, WaitCounterKind::Load);
          EXPECT_EQ(diag.access, WaitcheckAccessKind::MemoryOrder);
          EXPECT_EQ(diag.required_count, 0u);
          EXPECT_EQ(diag.producer_section_offset, 16u);
          EXPECT_EQ(diag.section_offset, 24u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, CdnaLdsDmaTracksM0ThroughAnSgprAtEitherDispatchRoot) {
  for (auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    const auto machine =
        arch == IsaFamily::Cdna3 ? EF_AMDGPU_MACH_AMDGCN_GFX942 : EF_AMDGPU_MACH_AMDGCN_GFX950;
    for (bool preload : {false, true}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << preload << '/' << waited);
        std::vector<uint32_t> words;
        if (preload) {
          // Compatibility prologue loads s[2:3] and branches to byte 256.
          words = {0xc0060080u, 0u, 0xbf8cc07fu, 0xbf82003cu};
          words.resize(64, 0xbf800000u);
        }
        words.insert(words.end(),
                     {
                         0xc00a0100u, 0u,          // s_load_dwordx4 s[4:7], s[0:1], 0
                         0xbe8800c0u, 0xbefc0008u, // s_mov_b32 s8, 64; s_mov_b32 m0, s8
                         0xbf8cc07fu,              // s_waitcnt lgkmcnt(0)
                         0xe0511000u, 0x80010000u, // buffer_load_dword v0, s[4:7], 0 offen lds
                         0xbefc00c1u,              // s_mov_b32 m0, -1
                         waited ? 0xbf8c0f70u : 0xbf800000u, // s_waitcnt vmcnt(0) or s_nop 0
                         0xd86c0040u, 0x01000000u,           // ds_read_b32 v1, v0 offset:64
                         0xbf8cc07fu, 0xbf810000u,           // s_waitcnt lgkmcnt(0); s_endpgm
                     });
        auto image = waitcheck_test::make_gfx_code_object(words, machine);
        if (preload) {
          const auto *header = reinterpret_cast<const Elf64_Ehdr *>(image.data());
          const auto *sections =
              reinterpret_cast<const Elf64_Shdr *>(image.data() + header->e_shoff);
          constexpr uint16_t preload_dwords = 2;
          std::memcpy(image.data() + sections[2].sh_offset +
                          offsetof(amdhsa::kernel_descriptor_t, kernarg_preload),
                      &preload_dwords, sizeof(preload_dwords));
        }
        const AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u) << diagnostic_summary(report);
        if (!waited) {
          const auto &diag = report.diagnostics.front();
          EXPECT_EQ(diag.counter, WaitCounterKind::Load);
          EXPECT_EQ(diag.access, WaitcheckAccessKind::MemoryOrder);
          EXPECT_EQ(diag.required_count, 0u);
          EXPECT_EQ(diag.kernel_entry_offset, 0u);
          EXPECT_EQ(diag.producer_section_offset, preload ? 276u : 20u);
          EXPECT_EQ(diag.section_offset, preload ? 292u : 36u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, CdnaLdsDmaDistinguishesPendingBuffersAfterPartialWait) {
  for (bool partial : {false, true}) {
    std::vector<uint32_t> program{
        0xbefc00c0u, 0x7e040280u,              // s_mov_b32 m0, 64; v_mov_b32 v2, 0
        0xdca89fc0u, 0x00020000u,              // global_load_lds_dword v0, s[2:3] offset:-64
        0xbefc00ffu, 1024u,       0xbf800000u, // s_mov_b32 m0, 1024; s_nop 0
        0xe0511004u, 0x80010000u,              // buffer_load_dword v0, s[4:7], 0 offen offset:4 lds
    };
    if (partial) {
      append_gfx950_s_waitcnt_vmcnt_1(program);
    }
    program.insert(program.end(),
                   {
                       0xd86c0200u, 0x05000002u, // ds_read_b32 v5, v2 offset:512 (neither buffer)
                       0xd81a0000u, 0x00000402u, // ds_write_b32 v2, v4
                       0xd81a0404u, 0x00000402u, // ds_write_b32 v2, v4 offset:1028
                   });
    const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), partial ? 1u : 2u) << diagnostic_summary(report);
    if (!partial) {
      EXPECT_EQ(report.diagnostics.front().producer_section_offset, 8u);
      EXPECT_EQ(report.diagnostics.front().required_count, 1u);
    }
    EXPECT_EQ(report.diagnostics.back().producer_section_offset, 28u);
    EXPECT_EQ(report.diagnostics.back().required_count, 0u);
    EXPECT_EQ(report.diagnostics.back().access, WaitcheckAccessKind::MemoryOrder);
  }
}

TEST(WaitcheckTest, CdnaLdsDmaChecksOnlyOverlappingBytesWithKnownAddresses) {
  const std::vector<uint32_t> program{
      0xbefc0080u, 0x7e000280u, // s_mov_b32 m0, 0; v_mov_b32 v0, 0
      0xe0591000u, 0x80010000u, // buffer_load_dwordx3 v0, s[4:7], 0 offen lds
      0xd86c000cu, 0x05000000u, // ds_read_b32 v5, v0 offset:12 (the skipped fourth dword)
      0xd8ec0008u, 0x02000000u, // ds_read_b64 v[2:3], v0 offset:8 (one dword overlaps)
      0x7e000304u,              // v_mov_b32 v0, v4 (unknown)
      0xd86c0000u, 0x06000000u, // ds_read_b32 v6, v0
      0x7e000280u, 0xbefe0182u, // v_mov_b32 v0, 0; s_mov_b64 exec, 2 (lane zero disabled)
      0xd86c0000u, 0x07000000u, // ds_read_b32 v7, v0
  };
  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::MemoryOrder);
  EXPECT_EQ(report.diagnostics.front().section_offset, 24u);
}

TEST(WaitcheckTest, CdnaLdsDmaChecksTheEffectiveDsAddress) {
  for (uint32_t offset : {0u, 4u, 8u}) {
    SCOPED_TRACE(offset);
    const auto image = waitcheck_test::make_gfx_code_object(
        {0xbefc0080u, 0x7e0602c4u,          // s_mov_b32 m0, 0; v_mov_b32 v3, -4
         0xdca88000u, 0x00000002u,          // global_load_lds_dword v2, s[0:1]
         0xd86c0000u | offset, 0x01000003u, // ds_read_b32 v1, v3 offset:N
         0xbf810000u},                      // s_endpgm
        EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), offset == 4 ? 1u : 0u) << diagnostic_summary(report);
    if (offset == 4) {
      const auto &diag = report.diagnostics.front();
      EXPECT_EQ(diag.producer_section_offset, 8u);
      EXPECT_EQ(diag.section_offset, 16u);
      EXPECT_EQ(diag.access, WaitcheckAccessKind::MemoryOrder);
      EXPECT_EQ(diag.counter, WaitCounterKind::Load);
      EXPECT_EQ(diag.required_count, 0u);
    }
  }
}

// Counter-parity fixtures retain final-ISA shapes from LLVM's
// waitcnt-overflow.mir, waitcnt-flat.ll, waitcnt-sample-{out-order,waw}.mir,
// waitcnt-bvh.mir, waitcnt-gfx1250.mir, lds-direct-hazards-gfx12.mir,
// memory-legalizer-barriers.ll, and waitcnt-loop-*.mir tests, plus the
// checked-in LLVM-produced Triton fixtures and extracted ROCm PyTorch objects.
// The encoded waits are stable inputs: normal tests neither invoke LLVM nor
// weaken a kernel before analysis.
TEST(WaitcheckTest, Gfx950CounterParityMatchesRequiredVmcnt) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_s_waitcnt_vmcnt_1(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics.empty());
}

TEST(WaitcheckTest, Gfx950CounterParityMatchesPendingReplacementDefinitionsLikeLlvm) {
  std::vector<uint32_t> program;
  append_gfx950_v_mov_b32_v0_v2(program); // Initialize v0.
  append_gfx950_v_mov_b32_v1_v0(program); // Initialize v1.
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
  append_gfx950_s_waitcnt_vmcnt_0(program);
  program.push_back(0x68040300u); // v_add_u32_e32 v2, v0, v1.

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics.empty());
}

TEST(WaitcheckTest, Gfx950CounterParityForcesZeroForDsWithPendingScalarMemory) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950RejectsPartialLgkmcntForDsWithPendingScalarMemory) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_waitcnt_lgkmcnt_1(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_EQ(report.diagnostics[0].producer_instruction, "ds_read_b32 v0, v4");
}

TEST(WaitcheckTest, Gfx950CounterParityReportsStrongerEmittedVmcnt) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_s_waitcnt_vmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_EQ(diag.counter, WaitCounterKind::Load);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 1u);
  EXPECT_TRUE(diag.has_required_dependency);
  EXPECT_EQ(diag.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diag.reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(diag.wait_section_offset, 16u);
  EXPECT_EQ(diag.consumer_section_offset, 20u);
  EXPECT_EQ(diag.producer_section_offset, 0u);
}

TEST(WaitcheckTest, CdnaLegacyBufferWbl2CompletionWaitNeedsVmcntZero) {
  for (const auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    // From the gfx942/gfx950 release sequence in PyTorch's c10d barrier:
    // global_load_dwordx2, BUFFER_WBL2, vmcnt(0), global_atomic_add_x2.
    std::vector<uint32_t> program{0xDC548010u, 0x000C0000u, 0xE0A0C000u, 0u,
                                  0xBF8C0F70u, 0xDF888008u, 0x007F0200u, 0xBF810000u};
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto exact = analyze_waitcnts(program, arch, options);
    ASSERT_TRUE(exact.supported && exact.complete) << exact.analysis_error;
    EXPECT_TRUE(exact.diagnostics.empty()) << diagnostic_summary(exact);
    EXPECT_EQ(exact.counter_parity_fields_checked, 1u);
    EXPECT_EQ(exact.counter_parity_exact, 1u);
    EXPECT_TRUE(exact.counter_underaccounting_diagnostics.empty()) << diagnostic_summary(exact);

    // With only the writeback outstanding, vmcnt(1) is too weak to retire
    // its ACK and must not receive the zero-wait completion attribution.
    const std::vector<uint32_t> weak_program{0xE0A0C000u, 0u,          0xBF8C0F71u,
                                             0xDF888008u, 0x007F0200u, 0xBF810000u};
    const auto weak = analyze_waitcnts(weak_program, arch, options);
    ASSERT_TRUE(weak.supported && weak.complete) << weak.analysis_error;
    EXPECT_EQ(weak.counter_parity_exact, 0u) << diagnostic_summary(weak);
    ASSERT_EQ(weak.counter_underaccounting_diagnostics.size(), 1u);
    EXPECT_EQ(weak.counter_underaccounting_diagnostics.front().emitted_count, 1u);
  }
}

TEST(WaitcheckTest, Gfx950CounterParityUsesNoWaitSentinelWhenNoDependencyIsModeled) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_s_waitcnt_vmcnt_0(program);
  append_gfx950_v_mov_b32_v8_v10(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_NE(diag.message.find("no attributable modeled dependency"), std::string::npos)
      << diag.message;
  EXPECT_EQ(diag.counter, WaitCounterKind::Load);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 63u);
  EXPECT_FALSE(diag.has_required_dependency);
}

TEST(WaitcheckTest, Gfx950CounterParityCombinesConsecutiveWaits) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_s_waitcnt_vmcnt_1(program);
  append_gfx950_s_waitcnt_vmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 1u);
  EXPECT_NE(diag.wait_instruction.find(';'), std::string::npos);
}

TEST(WaitcheckTest, Gfx950CounterParityPreservesKernelIdentityInCodeObject) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_s_waitcnt_vmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_TRUE(diag.has_kernel);
  EXPECT_EQ(diag.kernel_name, "waitcheck");
  EXPECT_EQ(diag.kernel_entry_offset, 0u);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 1u);
}

TEST(WaitcheckTest, Gfx950CounterParityReportsStrongerEmittedLgkmcnt) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  append_gfx950_ds_read_b128_v82_v13_offset64(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_EQ(diag.counter, WaitCounterKind::Ds);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 1u);
  EXPECT_TRUE(diag.has_required_dependency);
}

TEST(WaitcheckTest, Gfx950CounterParityDecodesExpcntField) {
  std::vector<uint32_t> program;
  append_gfx950_s_waitcnt_expcnt_0(program);
  append_gfx950_v_mov_b32_v8_v10(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  const auto &diag = report.counter_underaccounting_diagnostics.front();
  EXPECT_EQ(diag.counter, WaitCounterKind::Exp);
  EXPECT_EQ(diag.emitted_count, 0u);
  EXPECT_EQ(diag.required_count, 7u);
  EXPECT_FALSE(diag.has_required_dependency);
}

TEST(WaitcheckTest, Gfx950CounterParityFollowsUnconditionalBranchToGuardedUse) {
  std::vector<uint32_t> program;
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  program.push_back(0xBF820001u); // s_branch over the dead instruction.
  program.push_back(0xBF800000u); // s_nop 0.
  append_gfx950_s_mov_b32_s8_s4(program);
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950CounterParityContinuesAcrossFallthroughBlockLabel) {
  std::vector<uint32_t> program;
  program.push_back(0xBF840003u); // s_cbranch_scc0 to the guarded use.
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  // This instruction starts a basic block because it is also the branch
  // target, while the wait reaches it through the fallthrough predecessor.
  append_gfx950_s_mov_b32_s8_s4(program);
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
  EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
}

TEST(WaitcheckTest, Gfx950CounterParityFindsGuardedUseAfterIndependentInstruction) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  program.push_back(0xD86C0000u); // ds_read_b32 v2, v4.
  program.push_back(0x02000004u);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v8_v10(program);
  append_gfx950_v_mov_b32_v0_v2(program);
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950CounterParityCollectsAllUsesBeforeNextWait) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  program.push_back(0xD86C0000u); // ds_read_b32 v2, v4.
  program.push_back(0x02000004u);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);
  program.push_back(0xBF8A0000u); // s_barrier consumes the younger DS event.
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950CounterParityAttributesLegacyLgkmDrainToBarrier) {
  std::vector<uint32_t> program;
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  program.push_back(0xBF8A0000u); // s_barrier.
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950DoesNotRequireBarrierWaitForRegisterOnlyDsLoad) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  program.push_back(0xBF8A0000u); // s_barrier does not consume the VGPR result.
  program.push_back(0xBF810000u); // s_endpgm.

  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950CounterParityTracksPartialDirectToLdsWaitBeforeBarrier) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dwordx4_v0_s64_offen_lds(program);
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_s_waitcnt_vmcnt_1(program);
  program.push_back(0xBF8A0000u); // s_barrier.
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950CounterParityForcesZeroWithPendingFlatEvent) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  program.push_back(0xDC500000u); // flat_load_dword v109, v[12:13].
  program.push_back(0x6D00000Cu);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);
  program.push_back(0xBF810000u); // s_endpgm.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx942CounterParityMatchesLegacyVmcnt) {
  std::vector<uint32_t> program;
  append_gfx942_buffer_load_dword(program, 0, 8);
  append_gfx942_buffer_load_dword(program, 2, 8);
  program.push_back(0xBF8C0F71u); // s_waitcnt vmcnt(1).
  append_gfx942_v_mov_b32_v1_v0(program);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_wait_groups, 1u);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Wave64PartialForwardingNeedsTwoSourcesAcrossScalarExecOnOnePath) {
  constexpr uint32_t write_a = 0x7e060280; // v_mov_b32 v3, 0
  constexpr uint32_t write_b = 0x7e0a0280; // v_mov_b32 v5, 0
  constexpr uint32_t other = 0x7e140280;   // v_mov_b32 v10, 0
  constexpr uint32_t mask = 0xbe802302;    // s_or_saveexec_b64 s[0:1], s[2:3]
  constexpr uint32_t use = 0x06180b03;     // v_add_f32 v12, v3, v5
  constexpr uint32_t wait0 = 0xbf880f9f;   // s_waitcnt_depctr depctr_va_vdst(0)
  constexpr uint32_t wait1 = 0xbf881f9f;   // s_waitcnt_depctr depctr_va_vdst(1)
  struct Probe {
    std::vector<uint32_t> words;
    bool hazard;
    bool exact = false;
  };
  const Probe probes[] = {
      {{0x7e063880, mask, 0x7f063880, 0x64190703}, true}, // distinct halves of v3
      {{0x7e063880, mask, 0x7f063880, wait0, 0x64190703}, false, true},
      {{0x7e063880, mask, 0x7f0a3880, 0x64190b83}, false}, // older writer misses v3.hi
      {{0x7f063880, mask, 0x7f0a3880, 0x64190b83}, true},
      {{0x7e063880, mask, 0x7e063880, 0x64190703}, false}, // only v3.lo was written
      {{0x7e063880, mask, 0xd59c4003, 0x02010080, 0xd532100c, 0x02020703}, true},
      {{write_a, mask, write_b, wait0, other, use}, false, true},
      {{write_a, mask, write_b, wait0, other, other, other, other, use}, false, true},
      {{write_a, mask, write_b, wait0, other, other, other, other, other, use}, false},
      {{write_a, mask, write_b, wait0, write_a, use}, false},
      {{write_a, mask, write_b, wait0, other, 0xd8500000, 0, use}, false},
      {{write_a, mask, write_b, wait0, other, 0xce100008, use}, false},
      {{write_a, mask, write_b, wait0, other, 0xbfa10001, write_a, use}, false, true},
      {{0xbfa10002, write_a, 0xbfa00002, mask, write_b, wait0, other, use}, false},
      {{write_a, mask, write_b, use}, true},
      {{write_a, mask, write_b, wait0, use}, false, true},
      {{write_a, mask, write_b, wait1, use}, true},
      {{write_a, other, mask, other, write_b, other, other, other, other, use}, true},
      {{write_a, other, mask, other, other, write_b, use}, false},
      {{write_a, mask, write_b, other, other, other, other, other, use}, false},
      {{write_a, write_b, use}, false},
      {{write_a, mask, write_b, write_a, use}, false},          // both latest writers follow EXEC
      {{write_a, mask, write_b, 0x06180703}, false},            // v3 appears twice
      {{write_a, 0x7d940903, write_b, use}, false},             // VALU CMPX modifies EXEC
      {{write_a, mask, write_b, 0xd8500000, 0, use}, false},    // ds_nop
      {{write_a, mask, write_b, 0xbfa00001, other, use}, true}, // branch goes directly to use
      // Either arm reaches the use; only one arm contains both the mask
      // change and B. A is on the other, mutually exclusive arm.
      {{0xbfa10002, write_a, 0xbfa00002, mask, write_b, use}, false},
  };
  for (const auto &probe : probes) {
    for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5}) {
      for (uint32_t wave : {32u, 64u}) {
        std::vector<uint32_t> words = probe.words;
        words.push_back(0xbfb00000); // s_endpgm
        WaitcheckKernelInfo kernel;
        kernel.code_size = words.size() * sizeof(uint32_t);
        kernel.wavefront_size = wave;
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report =
            analyze_waitcnts_for_kernel(TestCodeObject(words), arch, kernel, options);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        EXPECT_EQ(report.diagnostics.size(), wave == 64 && probe.hazard ? 1u : 0u)
            << diagnostic_summary(report);
        EXPECT_EQ(report.counter_parity_exact, wave == 64 && probe.exact ? 1u : 0u);
      }
    }
  }
}

TEST(WaitcheckTest, OrderedQueueAdmissionAppliesToAdjacentOperandsAndExactWaits) {
  for (bool cdna5 : {false, true}) {
    const unsigned capacity = cdna5 ? 63 : 15;
    const auto arch = cdna5 ? rocjitsu::IsaFamily::Cdna5 : rocjitsu::IsaFamily::Cdna4;
    const auto mach = cdna5 ? EF_AMDGPU_MACH_AMDGCN_GFX1250 : EF_AMDGPU_MACH_AMDGCN_GFX950;
    const auto counter = cdna5 ? WaitCounterKind::Load : WaitCounterKind::Ds;
    for (bool adjacent : {false, true}) {
      for (bool issuing_consumer : {false, true}) {
        for (unsigned younger : {capacity - 2, capacity - 1, capacity}) {
          SCOPED_TRACE(testing::Message() << cdna5 << " adjacent " << adjacent << " issuing "
                                          << issuing_consumer << " younger " << younger);
          std::vector<uint32_t> words;
          auto append_read = [&](unsigned dst, unsigned address) {
            if (cdna5) {
              words.insert(words.end(), {0xee05007c, dst, address});
            } else {
              words.insert(words.end(), {0xd86c0000, (dst << 24) | address});
            }
          };
          auto younger_reads = [&] {
            for (unsigned i = 0; i < younger; ++i) {
              append_read(20 + i, cdna5 ? 0 : 1);
            }
          };
          append_read(9, cdna5 ? 0 : 1);
          if (adjacent) {
            younger_reads();
          }
          const size_t wait_word = words.size();
          words.push_back(0);
          if (!adjacent) {
            words.push_back(0xbf800000); // s_nop
            younger_reads();
          }
          const auto consumer_pc = words.size() * sizeof(uint32_t);
          if (issuing_consumer) {
            append_read(7, cdna5 ? 8 : 9); // physical global address v[8:9] or LDS address v9
          } else {
            words.push_back(0x7e060309); // v_mov_b32 v3,v9
          }
          words.push_back(cdna5 ? 0xbfb00000 : 0xbf810000);
          const bool pending = younger + unsigned(issuing_consumer) < capacity;
          const unsigned threshold = adjacent ? younger : 0u;
          for (const unsigned encoded : {0u, 1u, capacity}) {
            words[wait_word] = cdna5 ? 0xbfc00000 | encoded : 0xbf8cc07f | (encoded << 8);
            const auto image = waitcheck_test::make_gfx_code_object(words, mach, cdna5);
            AmdGpuCodeObject object(image.data(), image.size());
            WaitcheckOptions options;
            options.check_counter_parity = true;
            const auto report = analyze_waitcnts(object, arch, options);
            ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
            EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                          [&](const auto &d) {
                                            return d.counter == counter &&
                                                   d.producer_section_offset == 0 &&
                                                   d.section_offset == consumer_pc;
                                          }),
                      pending && encoded > threshold);
            if (encoded) {
              continue;
            }
            const auto diag = std::ranges::find_if(
                report.counter_underaccounting_diagnostics, [&](const auto &d) {
                  return d.counter == counter &&
                         d.wait_section_offset == wait_word * sizeof(uint32_t);
                });
            if (pending && threshold == 0) {
              EXPECT_EQ(diag, report.counter_underaccounting_diagnostics.end());
              EXPECT_EQ(report.counter_parity_exact, 1u);
            } else {
              ASSERT_NE(diag, report.counter_underaccounting_diagnostics.end());
              EXPECT_EQ(diag->has_required_dependency, pending);
              if (pending) {
                EXPECT_EQ(diag->required_count, threshold);
              }
            }
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx950IndexedLdsParityFollowsQueueAdmissionToTheActualConsumer) {
  for (unsigned younger_after_wait : {12u, 13u, 14u, 24u}) {
    for (bool ds_consumer : {false, true}) {
      SCOPED_TRACE(testing::Message() << younger_after_wait << " DS consumer " << ds_consumer);
      std::vector<uint32_t> words{0xd86c0000, 0x09000001,  // ds_read_b32 v9, v1
                                  0xd86c0000, 0x08000001,  // ds_read_b32 v8, v1
                                  0xbf8cc07f, 0xbf800000}; // s_waitcnt lgkmcnt(0); s_nop
      for (unsigned i = 0; i < younger_after_wait; ++i) {
        words.insert(words.end(), {0xd86c0000, 0x08000001});
      }
      const auto consumer_pc = words.size() * sizeof(uint32_t);
      if (ds_consumer) {
        words.insert(words.end(), {0xd86c0000, 0x07000009}); // issue before reading v9
      } else {
        words.push_back(0x7e060309); // v_mov_b32 v3,v9
      }
      words.push_back(0xbf810000);
      const auto analyze = [&](uint32_t count) {
        words[4] = 0xbf8cc07fu | (count << 8);
        const auto image =
            waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX950, false);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        return analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna4, options);
      };
      const bool still_pending = 1u + younger_after_wait + unsigned(ds_consumer) < 15u;
      for (uint32_t count : {0u, 1u, 2u, 15u}) {
        const auto report = analyze(count);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::Ds &&
                                               d.producer_section_offset == 0 &&
                                               d.section_offset == consumer_pc;
                                      }),
                  count > 1 && still_pending);
        if (count) {
          continue;
        }
        const auto field =
            std::ranges::find_if(report.counter_underaccounting_diagnostics, [](const auto &d) {
              return d.counter == WaitCounterKind::Ds && d.wait_section_offset == 0x10;
            });
        ASSERT_NE(field, report.counter_underaccounting_diagnostics.end());
        EXPECT_EQ(field->has_required_dependency, still_pending);
        if (still_pending) {
          EXPECT_EQ(field->required_count, 1u);
          EXPECT_EQ(field->consumer_section_offset, consumer_pc);
        }
      }
    }
  }
}

TEST(WaitcheckTest, SplitCounterFlatLoadsAgeBothRoutesIndependently) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned load : {3u, 4u}) {
      for (unsigned ds : {3u, 4u}) {
        SCOPED_TRACE(testing::Message() << arch << " load=" << load << " ds=" << ds);
        std::vector<uint32_t> program;
        for (uint32_t dst = 0; dst < 4; ++dst) {
          append_inst(program, flat_load_b32(dst));
        }
        append_inst(program, sopp(72, (load << 8) | ds));
        append_inst(program, v_mov_b32(5, 0));
        TestCodeObject object(program);
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        ASSERT_EQ(report.diagnostics.size(), (load > 3) + (ds > 3)) << diagnostic_summary(report);
        for (const auto &diagnostic : report.diagnostics) {
          EXPECT_EQ(diagnostic.required_count, 3u);
          EXPECT_TRUE((diagnostic.counter == WaitCounterKind::Load && load > 3) ||
                      (diagnostic.counter == WaitCounterKind::Ds && ds > 3));
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx9IndirectPcProofRequiresAllocatedScalarPairAndTemporary) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  const auto check = [&](const std::vector<uint32_t> &words, uint32_t requested, bool complete) {
    SCOPED_TRACE(requested);
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"first", words}, {"alias", words}}, EF_AMDGPU_MACH_AMDGCN_GFX942);
    Elf64_Ehdr header{};
    std::memcpy(&header, image.data(), sizeof(header));
    Elf64_Shdr rodata{};
    std::memcpy(&rodata, image.data() + header.e_shoff + 2 * sizeof(rodata), sizeof(rodata));
    // The two descriptors dispatch the same code. The larger alias cannot
    // establish that the smaller dispatch writes the high-numbered SGPRs.
    for (size_t i = 0; i < 2; ++i) {
      const auto offset = rodata.sh_offset + i * sizeof(amdhsa::kernel_descriptor_t);
      amdhsa::kernel_descriptor_t kd{};
      std::memcpy(&kd, image.data() + offset, sizeof(kd));
      if (i) {
        kd.kernel_code_entry_byte_offset -= words.size() * sizeof(uint32_t);
      }
      kd.compute_pgm_rsrc1 |= (((i ? 104 : requested) / 8) - 1) << 6;
      std::memcpy(image.data() + offset, &kd, sizeof(kd));
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, complete) << report.analysis_error;
    if (!complete) {
      EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
    }
  };
  for (uint16_t pair : {80, 102}) {
    SCOPED_TRACE(pair);
    const std::vector<uint32_t> words{
        build_s_getpc_b64(pair, arch).value(),
        build_s_add_u32(pair, pair, 255, arch).value(),
        20, // .text+0x18
        build_s_addc_u32(pair + 1, pair + 1, 128, arch).value(),
        build_s_swappc_b64(30, pair, arch).value(),
        build_s_endpgm(arch).value(),
        build_s_setpc_b64(30, arch).value(),
    };
    check(words, 32, false);
    check(words, 48, false); // s[30:31] is allocated and does not alias VCC.
    // Selectors 102:103 are FLAT_SCRATCH even under the largest allocation.
    check(words, 104, pair == 80);
  }
  const std::vector<uint32_t> temp{
      build_s_getpc_b64(8, arch).value(),
      0x815084ffu,
      20, // s_add_i32 s80, 20, 4
      build_s_add_u32(8, 8, 80, arch).value(),
      build_s_addc_u32(9, 9, 128, arch).value(),
      build_s_swappc_b64(30, 8, arch).value(),
      build_s_endpgm(arch).value(),
      build_s_setpc_b64(30, arch).value(),
  };
  check(temp, 32, false);
  check(temp, 48, false); // s[30:31] is allocated and does not alias VCC.
  check(temp, 88, true);
}

TEST(WaitcheckTest, Gfx950CounterParityFollowsResolvedCallReturn) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;

  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);                               // 0x00.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x08.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x0c.
  program.push_back(24);           // 0x10 -> helper 0x24.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x14.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x18.
  append_gfx950_v_mov_b32_v1_v0(program);                                                // 0x1c.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());                 // 0x20.
  append_gfx950_s_waitcnt_vmcnt_0(program); // 0x24 helper.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0,
                                        kReturnSreg)
                        .value()); // 0x28 return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 0u);
}

TEST(WaitcheckTest, Gfx950SharedReturnWaitRetainsTheDependentCaller) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  std::vector<uint32_t> program;
  auto call_helper = [&](uint32_t target_distance) {
    program.push_back(build_s_getpc_b64(8, arch).value());
    program.push_back(build_s_add_u32(8, 8, 255, arch).value());
    program.push_back(target_distance);
    program.push_back(build_s_addc_u32(9, 9, 128, arch).value());
    program.push_back(build_s_swappc_b64(30, 8, arch).value());
  };
  program.push_back(0xBF840007u); // s_cbranch_scc0 to the second call at 0x20.
  call_helper(60);                // Return to the v0 consumer at 0x18.
  append_gfx950_v_mov_b32_v1_v0(program);
  program.push_back(build_s_endpgm(arch).value());
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  call_helper(24); // The second caller's continuation drains the load independently.
  append_gfx950_s_waitcnt_vmcnt_0(program);
  program.push_back(build_s_endpgm(arch).value());
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program); // Shared helper, 0x44.
  append_gfx950_s_waitcnt_vmcnt_0(program);                // Shared return wait, 0x4c.
  program.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(object, arch, options);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_GE(report.counter_parity_exact, 1u);
  EXPECT_FALSE(std::ranges::any_of(report.counter_underaccounting_diagnostics,
                                   [](const auto &d) { return d.wait_section_offset == 0x4c; }));
}

TEST(WaitcheckTest, Gfx950SharedWaitUsesTheStrongestCallerThresholdOnce) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (bool younger_load : {false, true}) {
    for (bool partial : {false, true}) {
      SCOPED_TRACE(testing::Message() << younger_load << ", " << partial);
      std::vector<uint32_t> program;
      append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
      if (younger_load) {
        append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
      }
      program.push_back(build_s_call_b64(30, 5, arch).value());
      append_gfx950_s_waitcnt_vmcnt_0(program);
      append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
      program.push_back(build_s_call_b64(30, 1, arch).value());
      program.push_back(build_s_endpgm(arch).value());
      program.push_back(0xbf800000u); // s_nop 0 inside the shared helper.
      if (partial) {
        append_gfx950_s_waitcnt_vmcnt_1(program);
      } else {
        append_gfx950_s_waitcnt_vmcnt_0(program);
      }
      program.push_back(0x7e060300u); // v_mov_b32 v3, v0
      program.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());
      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
      AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts(object, arch, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics_observed, partial ? (younger_load ? 1u : 2u) : 0u);
      EXPECT_EQ(report.counter_parity_fields_checked, 2u);
      EXPECT_EQ(report.counter_parity_exact, partial ? 0u : 1u);
    }
  }
}

TEST(WaitcheckTest, Gfx950PartialWaitChecksYoungerLoadsAfterItsFirstExactUse) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (unsigned callers : {0u, 1u, 2u, 3u}) {
    for (bool use_younger : {false, true}) {
      for (bool drain : {false, true}) {
        SCOPED_TRACE(testing::Message() << callers << ", " << use_younger << ", " << drain);
        std::vector<uint32_t> program;
        auto issue = [&] {
          append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
          append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
        };
        auto helper = [&] {
          program.push_back(0xbf800000u); // s_nop 0.
          append_gfx950_s_waitcnt_vmcnt_1(program);
          program.push_back(0x7e060300u); // v_mov_b32 v3, v0 needs vmcnt(1).
          if (drain) {
            append_gfx950_s_waitcnt_vmcnt_0(program);
          }
          if (use_younger) {
            program.push_back(0x7e080301u); // v_mov_b32 v4, v1 needs vmcnt(0).
          }
        };
        if (!callers) {
          issue();
          helper();
        } else {
          program.push_back(0xbf820000u); // s_branch main.
          helper();
          program.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());
          program[0] |= static_cast<uint32_t>(program.size() - 1);
          for (unsigned call = 0; call < callers; ++call) {
            if (call) {
              append_gfx950_s_waitcnt_vmcnt_0(program);
            }
            issue();
            program.push_back(
                build_s_call_b64(30, -static_cast<int>(program.size()), arch).value());
          }
        }
        program.push_back(build_s_endpgm(arch).value());
        const auto image =
            waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(report.diagnostics_observed, use_younger && !drain ? std::max(callers, 1u) : 0u);
        EXPECT_EQ(report.counter_parity_exact, use_younger ? (drain ? 2u : 0u) : 1u);
        if (!callers) {
          const auto stream = analyze_waitcnts(program, arch, options);
          EXPECT_EQ(stream.diagnostics_observed, report.diagnostics_observed);
          EXPECT_EQ(stream.counter_parity_exact, report.counter_parity_exact);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx950PartialWaitChecksSiblingBranchAndIgnoresPostWaitProducers) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (bool reissue : {false, true}) {
    std::vector<uint32_t> program;
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
    append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
    append_gfx950_s_waitcnt_vmcnt_1(program);
    program.push_back(0x7e060300u); // v_mov_b32 v3, v0.
    program.push_back(0xbf840001u); // s_cbranch_scc0 to the younger read path.
    program.push_back(build_s_endpgm(arch).value());
    if (reissue) {
      append_gfx950_s_waitcnt_vmcnt_0(program);
      append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
    }
    program.push_back(0x7e080301u); // v_mov_b32 v4, v1.
    program.push_back(build_s_endpgm(arch).value());
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, arch, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, 1u);
    // The second physical wait independently guards the v1 overwrite.
    EXPECT_EQ(report.counter_parity_exact, reissue ? 2u : 0u);
  }
}

TEST(WaitcheckTest, Gfx950PartialLgkmcntGuardsOlderReadBeforeBarrier) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  append_gfx950_ds_read_b32_v0_v4(program);
  program.back() |= 1u << 24; // ds_read_b32 v1, v4.
  append_gfx950_s_waitcnt_lgkmcnt_1(program);
  program.push_back(0x7e060300u); // v_mov_b32 v3, v0.
  program.push_back(0xbf8a0000u); // s_barrier does not consume v1.
  program.push_back(build_s_endpgm(arch).value());
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(object, arch, options);
  EXPECT_EQ(report.diagnostics_observed, 0u);
  EXPECT_EQ(report.counter_parity_exact, 1u);
}

TEST(WaitcheckTest, PartialEmbeddedWaitChecksOtherOriginalValuResults) {
  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (bool use_younger : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2)); // Enable expert scheduling.
    append_inst(program, v_add_f32_e32(0, 257, 1));               // Reads v1, then reaches age 1.
    append_inst(program, v_add_f32_e32(4, 261, 5));               // Reads v5, still age 0.
    append_inst(program, ds_param_load_with_waits(1, 1, 1));
    append_inst(program, ds_param_load_with_waits(use_younger ? 5 : 12, 15, 1));
    append_inst(program, s_endpgm());
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4, options);
    EXPECT_EQ(report.diagnostics_observed, use_younger ? 1u : 0u);
    EXPECT_EQ(report.counter_parity_exact, use_younger ? 0u : 1u);
  }
}

TEST(WaitcheckTest, Gfx950PhysicalWaitCombinesOrdinaryAndReturnPaths) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (bool issue_load : {false, true}) {
    for (bool partial : {false, true}) {
      SCOPED_TRACE(testing::Message() << issue_load << ", " << partial);
      std::vector<uint32_t> program{0xbf840003u}; // Branch to the call at 0x10.
      if (issue_load) {
        append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
      } else {
        program.insert(program.end(), 2, 0xbf800000u); // Preserve the layout.
      }
      program.push_back(0xbf820001u); // Branch to the same wait without calling.
      program.push_back(build_s_call_b64(30, 3, arch).value());
      if (partial) {
        append_gfx950_s_waitcnt_vmcnt_1(program);
      } else {
        append_gfx950_s_waitcnt_vmcnt_0(program);
      }
      append_gfx950_v_mov_b32_v1_v0(program);
      program.push_back(build_s_endpgm(arch).value());
      program.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());

      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
      AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts(object, arch, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.empty(), !(issue_load && partial));
      EXPECT_EQ(std::ranges::count_if(report.counter_underaccounting_diagnostics,
                                      [](const auto &d) { return d.wait_section_offset == 0x14; }),
                issue_load ? 0 : 1);
    }
  }
}

TEST(WaitcheckTest, Gfx950CounterParityPreservesFunctionPrologWaitDependency) {
  constexpr uint8_t kTargetSreg = 26;
  constexpr uint8_t kReturnSreg = 30;
  constexpr uint8_t kLiteralOperand = 0xff;
  constexpr uint8_t kInlineInt0 = 128;

  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);                               // 0x00.
  append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);                               // 0x08.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x10.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x14.
  program.push_back(20);           // 0x18 -> helper 0x28.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x1c.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x20.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());                 // 0x24.
  const size_t helper_entry = program.size();
  append_gfx950_s_waitcnt_vmcnt_0(program); // 0x28 helper.
  program.push_back(0x7E040300u);           // 0x2c: v_mov_b32_e32 v2, v0.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0,
                                        kReturnSreg)
                        .value()); // 0x30 return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 0u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics[0].has_required_dependency);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].required_count, 1u);
  EXPECT_NE(report.counter_underaccounting_diagnostics[0].message.find("function ABI"),
            std::string::npos);
  // The same data dependency applies at an interior block with no ABI policy.
  program.insert(program.begin() + helper_entry, 0xbf820000u); // s_branch to next instruction
  const auto interior_image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject interior(interior_image.data(), interior_image.size());
  const auto inner = analyze_waitcnts(interior, rocjitsu::IsaFamily::Cdna4, options);
  ASSERT_TRUE(inner.passed()) << diagnostic_summary(inner);
  ASSERT_EQ(inner.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_TRUE(inner.counter_underaccounting_diagnostics[0].has_required_dependency);
  EXPECT_EQ(inner.counter_underaccounting_diagnostics[0].required_count, 1u);
}

TEST(WaitcheckTest, Gfx950CounterParityPreservesFunctionReturnWaitDependency) {
  constexpr uint8_t kTargetSreg = 26;
  constexpr uint8_t kReturnSreg = 30;
  constexpr uint8_t kLiteralOperand = 0xff;
  constexpr uint8_t kInlineInt0 = 128;

  std::vector<uint32_t> program;
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x00.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x04.
  program.push_back(24);           // PC 0x04 -> helper 0x1c.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x0c.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x10.
  program.push_back(0x7E040300u); // 0x14: v_mov_b32_e32 v2, v0.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value()); // 0x18.
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);               // 0x1c helper.
  append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);               // 0x24.
  append_gfx950_s_waitcnt_vmcnt_0(program);                              // 0x2c return wait.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0,
                                        kReturnSreg)
                        .value()); // 0x30 return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_parity_exact, 0u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  EXPECT_EQ(report.counter_unmodeled_wait_observed, 0u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_TRUE(report.counter_underaccounting_diagnostics[0].has_required_dependency);
  EXPECT_EQ(report.counter_underaccounting_diagnostics[0].required_count, 1u);
  EXPECT_NE(report.counter_underaccounting_diagnostics[0].message.find("function ABI"),
            std::string::npos);
}

TEST(WaitcheckTest, Gfx950SharedReturnWaitAccountsForPartialCallerDrains) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (unsigned callers : {1u, 2u, 3u}) {
    const bool separate_call = callers == 2;
    const bool exact_caller = callers == 3;
    for (bool partial : {false, true}) {
      for (bool relax_return : {false, true}) {
        std::vector<uint32_t> program;
        if (separate_call || exact_caller) {
          program.push_back(0xbf840000u); // s_cbranch_scc0 to the second caller
        }
        std::vector<size_t> call_literals;
        auto call = [&] {
          program.push_back(build_s_getpc_b64(8, arch).value());
          program.push_back(build_s_add_u32(8, 8, 255, arch).value());
          call_literals.push_back(program.size());
          program.push_back(0);
          program.push_back(build_s_addc_u32(9, 9, 128, arch).value());
          program.push_back(build_s_swappc_b64(30, 8, arch).value());
        };
        call();
        program.push_back(0x7e040300u); // v_mov_b32 v2, v0
        if (separate_call) {
          program.push_back(build_s_endpgm(arch).value());
          program[0] |= static_cast<uint32_t>(program.size() - 1);
          call();
        }
        if (partial) {
          append_gfx950_s_waitcnt_vmcnt_1(program);
        } else {
          append_gfx950_s_waitcnt_vmcnt_0(program);
        }
        const auto younger_consumer = program.size() * 4;
        program.push_back(0x7e060301u); // v_mov_b32 v3, v1
        program.push_back(build_s_endpgm(arch).value());
        if (exact_caller) {
          program[0] |= static_cast<uint32_t>(program.size() - 1);
          call();
          program.push_back(0x7e060301u); // This caller already requires the younger load.
          program.push_back(build_s_endpgm(arch).value());
        }
        for (size_t literal : call_literals) {
          program[literal] = (program.size() - literal + 1) * 4;
        }
        append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
        const auto younger_producer = program.size() * 4;
        append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
        const auto return_wait = program.size() * 4;
        if (relax_return) {
          append_gfx950_s_waitcnt_vmcnt_1(program);
        } else {
          append_gfx950_s_waitcnt_vmcnt_0(program);
        }
        program.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());

        const auto image =
            waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        if (relax_return && (partial || exact_caller)) {
          ASSERT_EQ(report.diagnostics.size(), unsigned(partial) + unsigned(exact_caller))
              << diagnostic_summary(report);
          if (partial) {
            EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
              return d.section_offset == younger_consumer &&
                     d.producer_section_offset == younger_producer && d.required_count == 0;
            }));
          }
        } else {
          EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
        }
        if (relax_return) {
          continue;
        }
        const auto &diagnostics = report.counter_underaccounting_diagnostics;
        auto found =
            std::ranges::find(diagnostics, return_wait,
                              &WaitcheckCounterUnderaccountingDiagnostic::wait_section_offset);
        if (exact_caller || (partial && !separate_call)) {
          EXPECT_EQ(found, diagnostics.end());
          // The original caller already requiring zero and the staged witness
          // refer to one shared helper wait.
          EXPECT_GE(report.counter_parity_exact, 1u);
          continue;
        }
        ASSERT_NE(found, diagnostics.end());
        EXPECT_EQ(found->has_required_dependency, !partial);
        if (partial) {
          EXPECT_NE(found->message.find("unresolved"), std::string::npos);
        } else {
          EXPECT_EQ(found->required_count, 1u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, SkippedVectorIssuesCannotCreditAnOlderLoadAtAPartialWait) {
  constexpr uint32_t enabled = 0xbf108081, disabled = 0xbf108080;
  constexpr uint32_t dynamic = 0xbf108002; // s_setvskip s2, 0
  // Independently assembled gfx942 schedules. In the first, a repeated s12
  // comparison controls the younger load and the MFMA. The second uses two
  // comparisons of the masked split count before its accumulator write.
  const std::vector<uint32_t> matrix{0xe05c1000, 0x800e000a, 0xbf06810c, 0xbf850004, enabled,
                                     0xe05c1000, 0x800e040b, disabled,   0xbf800000, 0xbf06810c,
                                     0xbf850003, 0xbf8c0f71, 0xd3e18000, 0x0402010c, 0xbf810000};
  const std::vector<uint32_t> accumulator{
      0x860cff37, 0x00003fff, 0xbf06810c, 0xbf850002, 0xe0501000, 0x800e000a, 0x8608ff37,
      0x00003fff, 0x81888108, 0xbf008008, 0xbf850004, enabled,    0xe0501000, 0x800e040b,
      disabled,   0xbf8c0f71, 0xd3d94000, 0x18000100, 0xbf810000};
  auto check = [=](std::vector<uint32_t> words, size_t mode, size_t wait, size_t producer) {
    for (uint32_t setting : {enabled, disabled, dynamic}) {
      for (uint32_t threshold : {0u, 1u}) {
        words[mode] = setting;
        words[wait] = 0xbf8c0f70u + threshold;
        const auto image =
            waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
        const AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
        ASSERT_TRUE(report.complete) << report.analysis_error;
        const bool hazard = setting != disabled && threshold != 0;
        ASSERT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
        if (hazard) {
          EXPECT_EQ(report.diagnostics.front().producer_section_offset, producer);
          EXPECT_EQ(report.diagnostics.front().section_offset, (wait + 1) * sizeof(uint32_t));
          EXPECT_EQ(report.diagnostics.front().required_count, 0u);
        }
      }
    }
  };
  check(matrix, 4, 11, 0);
  check(accumulator, 11, 15, 16);
}

TEST(WaitcheckTest, VectorSkipModeControlsWholeInstructionsAndCounterCredits) {
  const auto check = [](std::vector<uint32_t> mode, unsigned expected) {
    std::vector<uint32_t> words{0xe05c1000, 0x800e000a}; // buffer_load_dwordx4 v[0:3]
    words.insert(words.end(), mode.begin(), mode.end());
    words.insert(words.end(), {0xe05c1000, 0x800e040b, // buffer_load_dwordx4 v[4:7]
                               0xbf108080,             // s_setvskip 0, 0
                               0xbf8c0f71,             // s_waitcnt vmcnt(1)
                               0x7e140300,             // v_mov_b32 v10, v0
                               0xbf810000});
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), expected) << diagnostic_summary(report);
  };
  check({0xbf108081}, 1);    // Explicit enable.
  check({0xbf108080}, 0);    // Explicit disable.
  check({0xbf108002}, 1);    // Run-time selector can enable the skip.
  check({0xba000701, 1}, 1); // Immediate write to MODE[28].
  check({0xba000701, 0}, 0);
  // MODE[27] enables GPR_IDX. With M0 = 0 it preserves the unindexed read and
  // does not set VSKIP. With unknown M0 the same read may select v4.
  check({0xbefc0080, 0xba0006c1, 1}, 0);
  check({0xba0006c1, 1}, 1);
  check({0xb9070701}, 1); // Register-sourced MODE[28] write.
}

TEST(WaitcheckTest, MatrixUseRespectsRepeatedScalarGuardsOnYoungerLoads) {
  const auto check = [](uint32_t second_compare, uint32_t intervening, uint32_t wait,
                        size_t expected) {
    std::vector<uint32_t> words{
        0xe05c1000,
        0x800e000a, // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0xbf06810c, // s_cmp_eq_u32 s12, 1
        0xbf850002, // s_cbranch_scc1 +2 (skip the younger load)
        0xe05c1000,
        0x800e040b, // buffer_load_dwordx4 v[4:7], v11, s[56:59], 0 offen
        intervening,        second_compare,
        0xbf850003,         // s_cbranch_scc1 +3 (skip the consumer)
        0xbf8c0f70u | wait, // s_waitcnt vmcnt(wait)
        0xd3e18000,
        0x0402010c, // v_mfma_f32_16x16x16_bf16 acc[0:3], v[12:13], v[0:1], acc[0:3]
        0xbf810000, // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), expected) << diagnostic_summary(report);
    if (expected != 0) {
      EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
      EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
      EXPECT_EQ(report.diagnostics[0].required_count, 0u);
    }
  };
  constexpr uint32_t same = 0xbf06810c, independent = 0xbf06810d;
  constexpr uint32_t nop = 0xbf800000, redefine = 0xbe8c0090;
  check(same, nop, 1, 0);
  check(independent, nop, 1, 1);
  check(same, redefine, 1, 1);
  check(independent, nop, 0, 0);
  check(same, nop, 2, 1);
}

TEST(WaitcheckTest, MatrixWaitCountsAccountForYoungerLoadsAndCompetingUses) {
  const auto check = [](uint32_t second_compare, uint32_t wait, bool use_younger, size_t ordinary,
                        size_t exact, bool expects_one) {
    const std::vector<uint32_t> words{
        0xe05c1000,
        0x800e000a, // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0xbf06810c, // s_cmp_eq_u32 s12, 1
        0xbf850002, // s_cbranch_scc1 skip_load
        0xe05c1000,
        0x800e040b, // buffer_load_dwordx4 v[4:7], v11, s[56:59], 0 offen
        second_compare,
        0xbf850004,         // s_cbranch_scc1 exit
        0xbf8c0f70u | wait, // s_waitcnt vmcnt(wait)
        0xd3e18000,
        0x0402010c,                              // MFMA uses v[0:1]
        use_younger ? 0x7e1e0304u : 0xbf800000u, // v_mov_b32 v15, v4 or s_nop
        0xbf810000,                              // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), ordinary) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_fields_checked, 1u);
    EXPECT_EQ(report.counter_parity_exact, exact);
    EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
    ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), expects_one ? 1u : 0u);
    if (expects_one) {
      const auto &field = report.counter_underaccounting_diagnostics.front();
      EXPECT_TRUE(field.has_required_dependency);
      EXPECT_EQ(field.reg.index, 0u);
      EXPECT_EQ(field.required_count, 1u);
    }
  };
  constexpr uint32_t same = 0xbf06810c, other = 0xbf06810d;
  check(same, 0, false, 0, 0, true);
  check(same, 1, false, 0, 1, false);
  check(same, 2, false, 1, 0, false);
  check(other, 0, false, 0, 1, false);
  check(other, 1, false, 1, 0, false);
  check(same, 0, true, 0, 1, false);
  check(same, 1, true, 1, 0, false);
}

TEST(WaitcheckTest, GuardedCdna3MatrixWaitCountsAnEmptyVmemIssue) {
  constexpr uint32_t nop = 0xbf800000;
  constexpr uint32_t exec_zero = 0xbefe0180;    // s_mov_b64 exec, 0
  constexpr uint32_t exec_unknown = 0xbefe0102; // s_mov_b64 exec, s[2:3]
  constexpr uint32_t exec_full = 0xbefe01c1;    // s_mov_b64 exec, -1
  constexpr uint32_t vskip_on = 0xbf108081, vskip_off = 0xbf108080;
  constexpr uint32_t load_buffer = 0xe05c1000, load_lds = 0xd8d80000;
  constexpr uint32_t buffer_operands = 0x800e040b, lds_operands = 0x0400000b;
  struct Issue {
    uint32_t mask;
    uint32_t vskip;
    uint32_t memory;
    uint32_t operands;
    unsigned required;
  };
  const Issue cases[] = {
      {exec_zero, nop, load_buffer, buffer_operands, 1},
      {exec_unknown, nop, load_buffer, buffer_operands, 1},
      {exec_full, nop, load_buffer, buffer_operands, 1},
      {exec_zero, vskip_on, load_buffer, buffer_operands, 0},
      {exec_zero, nop, load_lds, lds_operands, 0},
  };
  for (const auto &issue : cases) {
    for (uint32_t threshold : {0u, 1u, 2u}) {
      SCOPED_TRACE(testing::Message() << "mask " << issue.mask << " vskip " << issue.vskip
                                      << " memory " << issue.memory << " threshold " << threshold);
      const std::vector<uint32_t> words{
          0xe05c1000,
          0x800e000a, // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
          0xbf06810c, // s_cmp_eq_u32 s12, 1
          0xbf850006, // s_cbranch_scc1 skip_load
          issue.mask,
          issue.vskip,
          issue.memory,
          issue.operands,
          vskip_off,
          exec_full,
          0xbf06810c,              // s_cmp_eq_u32 s12, 1
          0xbf850003,              // s_cbranch_scc1 exit
          0xbf8c0f70u | threshold, // s_waitcnt vmcnt(threshold)
          0xd3e18000,
          0x0402010c, // MFMA reads v[0:1].
          0xbf810000, // s_endpgm
      };
      const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
      const AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report =
          analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), threshold > issue.required);
      EXPECT_EQ(report.counter_parity_fields_checked, 1u);
      EXPECT_EQ(report.counter_parity_exact, threshold == issue.required);
      EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), threshold < issue.required);
      if (threshold < issue.required) {
        const auto &finding = report.counter_underaccounting_diagnostics.front();
        EXPECT_TRUE(finding.has_required_dependency);
        EXPECT_EQ(finding.required_count, issue.required);
        EXPECT_EQ(finding.reg.index, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, Cdna3MatrixWaitCountsAnEmptyReissueAtTheSameInstruction) {
  for (const uint32_t threshold : {0u, 1u, 2u}) {
    SCOPED_TRACE(threshold);
    const std::vector<uint32_t> words{
        0xbe8c0080, // s_mov_b32 s12, 0
        0xe05c1000,
        0x800e000a, // loop: buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0xbf06810c, // s_cmp_eq_u32 s12, 1
        0xbf850003, // s_cbranch_scc1 consume
        0xbe8c0081, // s_mov_b32 s12, 1
        0xbefe0180, // s_mov_b64 exec, 0
        0xbf82fff9, // s_branch loop
        0xbefe01c1, // consume: s_mov_b64 exec, -1
        0xbf8c0f70u | threshold,
        0xd3e18000,
        0x0402010c, // MFMA reads v[0:1] from the first trip.
        0xbf810000,
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    for (const bool parity : {false, true}) {
      SCOPED_TRACE(parity);
      options.check_counter_parity = parity;
      const auto report =
          analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), threshold == 2);
      if (threshold == 2) {
        EXPECT_EQ(report.diagnostics.front().required_count, 1u);
      }
      if (!parity) {
        continue;
      }
      EXPECT_EQ(report.counter_parity_fields_checked, 1u);
      EXPECT_EQ(report.counter_parity_exact, threshold == 1);
      EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), threshold == 0);
      if (threshold == 0) {
        const auto &finding = report.counter_underaccounting_diagnostics.front();
        EXPECT_TRUE(finding.has_required_dependency);
        EXPECT_EQ(finding.required_count, 1u);
        EXPECT_EQ(finding.producer_section_offset, 4u);
      }
    }
  }
}

// Keep the masked count (s55) and buffer resource (s[60:63]) inside
// ordinary storage, below gfx942's allocation-dependent special pairs.
WaitcheckReport analyze_masked_accumulator(const std::vector<uint32_t> &words,
                                           WaitcheckOptions options = {}) {
  const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
  const AmdGpuCodeObject object(image.data(), image.size());
  auto kernel = waitcheck_kernels(object).at(0);
  kernel.min_sgprs = kernel.max_sgprs = 80;
  return analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, kernel, options);
}

TEST(WaitcheckTest, AccumulatorWaitNeedsAFeasibleMaskedUse) {
  const auto check = [](uint32_t mask, uint32_t clobber, uint32_t wait, size_t ordinary,
                        size_t exact, bool unattributed, size_t indeterminate) {
    const std::vector<uint32_t> words{
        0x860cff37,
        0x3fff,     // s_and_b32 s12, s55, 0x3fff
        0xbf06810c, // s_cmp_eq_u32 s12, 1
        0xbf850002, // s_cbranch_scc1 wait
        0xe050d000,
        0x0d0f0017,         // buffer_load_dword v0, v23, s[60:63], s13
        0xbf8c0f70u | wait, // s_waitcnt vmcnt(wait)
        clobber,
        0x8608ff37,
        mask,       // s_and_b32 s8, s55, mask
        0x81888108, // s_sub_i32 s8, s8, 1
        0xbf008008, // s_cmp_eq_i32 s8, 0
        0xbf840002, // s_cbranch_scc0 exit
        0xd3d94000,
        0x18000100, // v_accvgpr_write acc0, v0
        0xbf810000, // s_endpgm
    };
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_masked_accumulator(words, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), ordinary) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_exact, exact);
    EXPECT_EQ(report.counter_parity_indeterminate_groups, indeterminate);
    ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), unattributed ? 1u : 0u);
    if (unattributed) {
      EXPECT_FALSE(report.counter_underaccounting_diagnostics.front().has_required_dependency);
    }
  };
  constexpr uint32_t mask = 0x3fff, nop = 0xbf800000, redefine_root = 0xbeb70081;
  check(mask, nop, 0, 0, 0, true, 0);
  check(mask, nop, 1, 0, 0, true, 0);
  check(0xffff, nop, 0, 0, 1, false, 0);
  check(0xffff, nop, 1, 1, 0, false, 0);
  check(mask, redefine_root, 0, 0, 1, false, 0);
  check(mask, 0xbe872a64, 0, 0, 0, false, 1); // the relative SGPR path query is inconclusive
}

TEST(WaitcheckTest, AccumulatorCopyCorrelatesMaskedCountsWithAnOptionalSubtraction) {
  constexpr uint32_t nop = 0xbf800000, split_count = 0x3fffu;
  const auto check = [&](uint32_t first_branch, uint32_t first_mask, uint32_t between,
                         uint32_t late_mask, uint32_t after_mask, size_t expected) {
    const std::vector<uint32_t> words{
        0x860cff37,   first_mask,             // s_and_b32 s12, s55, mask
        0xbf06810c,                           // s_cmp_eq_u32 s12, 1
        first_branch, 0xe050d000, 0x0d0f0017, // buffer_load_dword v0, v23, s[60:63], s13
        between,      0x8608ff37, late_mask,  // s_and_b32 s8, s55, mask
        0x81888108,                           // s_sub_i32 s8, s8, 1
        after_mask,
        0xbf008008,               // s_cmp_eq_i32 s8, 0
        0xbf850001,               // s_cbranch_scc1 +1 (skip the drain)
        0xbf8c0f70,               // s_waitcnt vmcnt(0)
        0xd3d94000,   0x18000100, // v_accvgpr_write acc0, v0
        0xbf810000,               // s_endpgm
    };
    const auto report = analyze_masked_accumulator(words);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), expected) << diagnostic_summary(report);
    if (expected) {
      EXPECT_EQ(report.diagnostics[0].producer_section_offset, 16u);
      EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
      EXPECT_EQ(report.diagnostics[0].required_count, 0u);
    }
  };
  constexpr uint32_t bypass_equal = 0xbf85000c, bypass_unequal = 0xbf84000c;
  check(bypass_equal, split_count, nop, split_count, nop, 0);
  check(bypass_unequal, split_count, nop, split_count, nop, 1);
  check(bypass_equal, split_count, 0xbeb70081, split_count, nop, 1); // redefine s55
  check(bypass_equal, 0xffff, nop, split_count, nop, 1);
  check(bypass_equal, split_count, nop, split_count, 0xbe880080, 1); // redefine s8
  check(bypass_equal, split_count, nop, split_count, 0xbeb70080, 1); // redefine the AND root
}

TEST(WaitcheckTest, AccumulatorMaskedGuardsUseThePhysicalScalarSource) {
  for (bool write_fallback : {false, true}) {
    SCOPED_TRACE(write_fallback);
    // Both ANDs read s0 through unallocated s96. Only writing s0 can
    // change the guard so that the second branch bypasses the drain.
    const std::vector<uint32_t> words{
        0x860c8360,
        0xbf06810c,
        0xbf850009, // exit if (s96 & 3) == 1
        0xdc508000,
        0x00040017,                                 // global_load_dword v0, v23, s[4:5]
        write_fallback ? 0xbe800081u : 0xbee00081u, // s_mov_b32 s0 or s96, 1
        0x86088360,
        0xbf068108,
        0xbf850001, // skip the wait if (s96 & 3) == 1
        0xbf8c0f70, // s_waitcnt vmcnt(0)
        0xd3d94000,
        0x18000100, // v_accvgpr_write acc0, v0
        0xbf810000, // s_endpgm
    };
    const auto report = analyze_masked_accumulator(words);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), write_fallback ? 1u : 0u) << diagnostic_summary(report);
    if (write_fallback) {
      EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 0, 1}));
      EXPECT_EQ(report.diagnostics.front().section_offset, 40u);
    }
  }
}

TEST(WaitcheckTest, MatrixEpilogueRetainsSavedAndDecrementedTripCountParity) {
  constexpr uint32_t nop = 0xbf800000;
  const auto check = [&](uint32_t copy, uint32_t clobber, uint32_t branch, size_t expected) {
    const std::vector<uint32_t> words{
        copy,                   // save trip count
        0xe05c1000, 0x800e000a, // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0x80858105,             // s_sub_u32 s5, s5, 1
        0xbf008205,             // s_cmp_eq_i32 s5, 2
        0xbf840003,             // s_cbranch_scc0 +3 (drain)
        clobber,
        0x861f8106, // s_and_b32 s31, s6, 1
        branch,
        0xbf8c0f70,             // s_waitcnt vmcnt(0)
        0xd3e18000, 0x0402010c, // v_mfma_f32_16x16x16_bf16 acc[0:3], v[12:13], v[0:1], acc[0:3]
        0xbf810000,             // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), expected) << diagnostic_summary(report);
    if (expected) {
      EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
      EXPECT_EQ(report.diagnostics[0].required_count, 0u);
    }
  };
  constexpr uint32_t saved = 0xbe860005, other = 0xbe860008;
  constexpr uint32_t skips_if_even = 0xbf840001, skips_if_odd = 0xbf850001;
  check(saved, nop, skips_if_even, 0);
  check(saved, nop, skips_if_odd, 1);
  check(other, nop, skips_if_even, 1);
  check(saved, 0xbe860080, skips_if_even, 1); // overwrite s6
}

TEST(WaitcheckTest, MatrixWaitUsesTheSavedAndDecrementedTripCountAtTheConsumer) {
  const auto check = [](uint32_t branch, uint32_t count, bool hazard, bool exact, bool unused) {
    const std::vector<uint32_t> words{
        0xbe860005, // s_mov_b32 s6, s5
        0xe05c1000,
        0x800e000a,          // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0x80858105,          // s_sub_u32 s5, s5, 1
        0xbf008205,          // s_cmp_eq_i32 s5, 2
        0xbf840005,          // s_cbranch_scc0 exit
        0xbf8c0f70u | count, // s_waitcnt vmcnt(count)
        0x861f8106,          // s_and_b32 s31, s6, 1
        branch,              // test saved count before MFMA
        0xd3e18000,
        0x0402010c, // MFMA uses v[0:1]
        0xbf810000, // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(!report.diagnostics.empty(), hazard);
    EXPECT_EQ(report.counter_parity_exact, exact ? 1u : 0u);
    EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
    ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), unused ? 1u : 0u);
    if (unused) {
      EXPECT_FALSE(report.counter_underaccounting_diagnostics.front().has_required_dependency);
    }
  };
  constexpr uint32_t skip_odd = 0xbf850002, skip_even = 0xbf840002;
  check(skip_odd, 0, false, false, true);
  check(skip_odd, 1, false, false, true);
  check(skip_even, 0, false, true, false);
  check(skip_even, 1, true, false, false);
}

TEST(WaitcheckTest, MatrixPipelineComparesYoungerIssueEqualityWithAnUnsignedBound) {
  auto check = [](uint32_t bound, uint32_t redefine, uint32_t exit, uint32_t wait, size_t ordinary,
                  size_t exact, bool modeled, bool byte_permute) {
    const std::vector<uint32_t> words{
        0xe05c1000,
        0x800e000a, // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0xbf068105, // s_cmp_eq_u32 s5, 1
        0xbf850002, // s_cbranch_scc1 skip_load
        0xe05c1000,
        0x800e040b, // buffer_load_dwordx4 v[4:7], v11, s[56:59], 0 offen
        redefine,
        bound,              // s_cmp_le_u32 s5, 2, or with a different root/bound
        exit,               // branch to end
        0xbf8c0f70u | wait, // s_waitcnt vmcnt(wait)
        byte_permute ? 0xd1ed0020u : 0xd3e18000u,
        byte_permute ? 0x007e010cu : 0x0402010cu, // V_PERM_B32 or MFMA reads v0.
        0xbf810000,                               // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), ordinary);
    EXPECT_EQ(report.counter_parity_exact, exact);
    EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
    ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), modeled ? 1u : 0u);
    if (modeled) {
      EXPECT_EQ(report.counter_underaccounting_diagnostics.front().required_count, 1u);
    }
  };
  constexpr uint32_t le = 0xbf0b8205, nop = 0xbf800000, exit_small = 0xbf850003;
  for (const bool byte_permute : {false, true}) {
    SCOPED_TRACE(byte_permute);
    check(le, nop, exit_small, 0, 0, 0, true, byte_permute);
    check(le, nop, exit_small, 1, 0, 1, false, byte_permute);
    check(le, nop, exit_small, 2, 1, 0, false, byte_permute);
    // The consumer runs on the small trip count.
    check(le, nop, 0xbf840003, 1, 1, 0, false, byte_permute);
    check(0xbf0b8206, nop, exit_small, 1, 1, 0, false, byte_permute); // Unguarded s6.
    check(le, 0xbe850083, exit_small, 1, 1, 0, false, byte_permute);  // s_mov_b32 s5, 3.
    check(0xbf0b8005, nop, exit_small, 1, 1, 0, false,
          byte_permute); // A one-trip path exceeds zero.
  }
}

TEST(WaitcheckTest, Gfx942GuardedBytePermuteAccountsForVmcntCapacity) {
  for (uint32_t younger_count : {62u, 63u}) {
    SCOPED_TRACE(younger_count);
    std::vector<uint32_t> words{
        0xe05c1000,
        0x800e000a,                       // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0xbf068105,                       // s_cmp_eq_u32 s5, 1
        0xbf850000 | (2 * younger_count), // s_cbranch_scc1 skip_loads
    };
    for (uint32_t i = 0; i < younger_count; ++i) {
      words.push_back(0xe05c1000);
      words.push_back(0x800e040b); // buffer_load_dwordx4 v[4:7], v11, s[56:59], 0 offen
    }
    const std::array tail{
        0xbf0b8205u,              // s_cmp_le_u32 s5, 2
        0xbf850002u,              // s_cbranch_scc1 end
        0xd1ed0020u, 0x007e010cu, // v_perm_b32 v32, v12, v0, exec_lo
        0xbf810000u,              // s_endpgm
    };
    words.insert(words.end(), tail.begin(), tail.end());
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), younger_count == 62 ? 1u : 0u)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, MatrixEpilogueChecksExcludedValuesBelowSmallUnrollLimit) {
  const auto check = [](uint32_t excluded, size_t expected) {
    const std::vector<uint32_t> words{
        0xbe860005,             // s_mov_b32 s6, s5
        0xbf068005,             // s_cmp_eq_u32 s5, 0
        0xbf85000c,             // s_cbranch_scc1 end
        excluded,               // s_cmp_eq_u32 s5, 1 or 4
        0xbf85000a,             // s_cbranch_scc1 end
        0xe05c1000, 0x800e000a, // buffer_load_dwordx4 v[0:3], v10, s[56:59], 0 offen
        0xbf0b8205,             // s_cmp_le_u32 s5, 2
        0xbf840002,             // s_cbranch_scc0 drain
        0x861f8106,             // s_and_b32 s31, s6, 1
        0xbf850001,             // s_cbranch_scc1 consume
        0xbf8c0f70,             // s_waitcnt vmcnt(0)
        0xd3e18000, 0x0402010c, // v_mfma_f32_16x16x16_bf16 acc[0:3], v[12:13], v[0:1], acc[0:3]
        0x80858105,             // s_sub_u32 s5, s5, 1
        0xbf810000,             // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), expected) << diagnostic_summary(report);
  };
  check(0xbf068105, 0);
  check(0xbf068405, 1); // The odd incoming count of one reaches the unwaited consumer.
}

TEST(WaitcheckTest, Gfx950DoesNotTreatMfmaAccCdAccumulatorAsVgprUse) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b128_v18_v12_offset64(program);
  append_gfx950_v_mfma_f32_16x16x32_bf16_acc16_acc_cd_1(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950StillTracksMfmaVgprAccumulatorUse) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b128_v18_v12_offset64(program);
  append_gfx950_v_mfma_f32_16x16x32_bf16_v16_acc_cd_0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 18);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx950ReportsKnownInc0001LgkmcntTwoHazardInIsolation) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b128_v82_v13_offset64(program);
  append_gfx950_ds_read_b128_v148_v13_offset1056(program);
  append_gfx950_ds_read_b128_v90_v13_offset1120(program);
  append_gfx950_s_waitcnt_lgkmcnt_2(program);
  append_gfx950_v_cvt_pk_bf16_f32_v86_v148_v149(program);
  append_gfx950_v_cvt_pk_bf16_f32_v88_v90_v91(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 148u);
  EXPECT_EQ(report.diagnostics[0].required_count, 1u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 90u);
  EXPECT_EQ(report.diagnostics[1].required_count, 0u);
}

TEST(WaitcheckTest, Gfx950AcceptsKnownInc0001LgkmcntZeroFixInIsolation) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b128_v82_v13_offset64(program);
  append_gfx950_ds_read_b128_v148_v13_offset1056(program);
  append_gfx950_ds_read_b128_v90_v13_offset1120(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_cvt_pk_bf16_f32_v86_v148_v149(program);
  append_gfx950_v_cvt_pk_bf16_f32_v88_v90_v91(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950BufferOffenUsesSingleVaddrRegister) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
  append_gfx950_buffer_load_dword_v2_v0_s0_offen(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950BufferOffsetModeDoesNotReadEncodedVaddr) {
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  append_gfx950_buffer_load_dword_v1_off_s0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950BufferResourceUsesPhysicalDescriptorRegister) {
  std::vector<uint32_t> program;
  append_gfx950_s_buffer_load_dwordx8_s0_s28_imm16(program);
  append_gfx950_buffer_load_dword_v1_v1_s24_offen(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950ReportsMissingLgkmcntBeforePhysicalBufferResourceUse) {
  std::vector<uint32_t> program;
  append_gfx950_s_buffer_load_dwordx8_s24_s28_imm16(program);
  append_gfx950_buffer_load_dword_v1_v1_s24_offen(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 24u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt lgkmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVmVsrcBeforeVmemSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0)); // uses v8 as the vector offset.
  append_inst(program, v_mov_b32(8, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::WaitCounter);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 8u);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_vm_vsrc(0)"), std::string::npos);
}

TEST(WaitcheckTest, AcceptsWaitAluVmVsrcBeforeVmemSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(8, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ModeSetregBankWritesUseConcreteGpuSemantics) {
  // An AOTriton spill saves v0 before a writelane whose encoded v0 may
  // resolve to v256 after an immediate write to MODE[25].
  for (const auto machine : {EF_AMDGPU_MACH_AMDGCN_GFX1250, EF_AMDGPU_MACH_AMDGCN_GFX1251}) {
    const auto check = [&](std::vector<uint32_t> program, bool hazard) {
      for (uint32_t word : {0xed0680fcu, 0u, 0x0002a800u, // scratch_store_b32 off,v0,off offset:680
                            0xd7610000u, 0x02010205u,     // v_writelane_b32 v0,s5,1
                            0xbfb00000u}) {               // s_endpgm
        program.push_back(word);
      }
      const auto image = waitcheck_test::make_gfx_code_object(program, machine, true);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
      if (hazard) {
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::X);
        EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 0, 1}));
      }
    };
    for (unsigned bit : {24u, 25u}) {
      SCOPED_TRACE(testing::Message() << "machine=" << machine << " mode bit=" << bit);
      std::vector<uint32_t> program;
      append_inst(program, s_setreg_imm32_b32(hwreg(1, bit, 1), 0x1001));
      check(program, machine == EF_AMDGPU_MACH_AMDGCN_GFX1251);
      append_inst(program, s_set_vgpr_msb(0));
      check(program, machine == EF_AMDGPU_MACH_AMDGCN_GFX1251); // Dropped on gfx1250.
      program.clear();
      append_inst(program, s_setreg_imm32_b32(hwreg(1, bit, 1), 1));
      check(program, true);
      program.clear();
      append_inst(program, s_set_vgpr_msb(vgpr_msb_mode(0, 0, 0, 1)));
      program.push_back(0xb9070000u | hwreg(1, bit, 1));        // s_setreg_b32 MODE field,s7
      check(program, machine == EF_AMDGPU_MACH_AMDGCN_GFX1250); // Unknown source may select v0.
    }
  }
}

TEST(WaitcheckTest, CodeObjectSelectsConcreteDecoderFromCallerRegistry) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna5;
  // v_pk_fma_f64 v[4:7], v[8:11], v[12:15], v[16:19]; s_endpgm.
  const std::vector<uint32_t> program{0xcc3b4004u, 0x1c421908u, 0xbfb00000u};
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1251);
  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_EQ(object.target_id(), ROCJITSU_CODE_TARGET_GFX1251);
  const auto report = analyze_waitcnts(object, arch);
  ASSERT_TRUE(report.passed()) << report.analysis_error;
  EXPECT_EQ(report.instructions_analyzed, 2u);

  // Raw input uses the registry's architecture default. Only gfx1251 decodes the FMA.
  EXPECT_FALSE(analyze_waitcnts(program, arch).supported);
  WaitcheckOptions concrete;
  concrete.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1251;
  EXPECT_TRUE(analyze_waitcnts(program, arch, concrete).passed());
  concrete.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1250;
  const auto conflict = analyze_waitcnts(object, arch, concrete);
  EXPECT_FALSE(conflict.supported);
  EXPECT_NE(conflict.analysis_error.find("conflicts with ELF machine"), std::string::npos);
  concrete.concrete_gpu_target = ROCJITSU_CODE_TARGET_GFX1100;
  EXPECT_FALSE(analyze_waitcnts(program, arch, concrete).supported);
  const auto *cdna5 = default_isa_target_registry().find(arch);
  ASSERT_NE(cdna5, nullptr);
  auto descriptor = *cdna5;
  descriptor.default_target = ROCJITSU_CODE_TARGET_GFX1251;
  const std::array<IsaTargetDescriptor, 1> targets{descriptor};
  const IsaTargetRegistry registry(targets);
  WaitcheckOptions options;
  options.registry = registry;
  EXPECT_TRUE(analyze_waitcnts(program, arch, options).passed());

  const std::array<IsaTargetDescriptor, 0> no_targets{};
  const IsaTargetRegistry empty_registry(no_targets);
  options.registry = empty_registry;
  EXPECT_FALSE(analyze_waitcnts(object, arch, options).supported);
}

TEST(WaitcheckTest, RelativeWaitSelectorIsAReadBeforeItsCounterIsApplied) {
  using amdgpu::WaitCounterPolicy;
  for (auto arch : {rocjitsu::IsaFamily::Rdna1, rocjitsu::IsaFamily::Rdna2}) {
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    constexpr uint32_t load_words[] = {0xf4000100u, 0xfa000004u}; // s_load_dword s4, s[0:1], 4
    std::unique_ptr<Instruction> load(decode_valid(*decoder, load_words));
    ASSERT_NE(load, nullptr);
    const InstDefUse producer(*load, 32);
    for (uint32_t selector : {4u, 5u, 125u}) {
      const uint32_t word = 0xbd000000u | (selector << 16); // s_waitcnt_lgkmcnt sN, 0
      std::unique_ptr<Instruction> wait(decode_valid(*decoder, &word));
      ASSERT_NE(wait, nullptr);
      const Operand *source = WaitCounterPolicy::relative_wait_operand(*wait, arch);
      if (selector == 125) {
        EXPECT_EQ(source, nullptr); // NULL is an immediate zero base.
        continue;
      }
      ASSERT_NE(source, nullptr);
      const auto reg = source->to_register_ref();
      ASSERT_TRUE(reg);
      EXPECT_TRUE(InstDefUse(*wait, 32).uses.contains(*reg));
      EXPECT_EQ(producer.defs.contains(*reg), selector == 4);
    }
  }
}

TEST(WaitcheckTest, ExactDescriptorDiscoveryKeepsDispatchAllocation) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(16));
  append_inst(program, v_mov_b32(1, 16));
  append_inst(program, s_endpgm());
  const auto image =
      waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201, /*wave32=*/true);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto exact = waitcheck_kernels_exact(object);
  const auto grouped = waitcheck_kernels(object);
  ASSERT_EQ(exact.size(), 2u);
  ASSERT_EQ(grouped.size(), 1u);
  ASSERT_EQ(exact[0].max_vgprs, 8u);
  ASSERT_EQ(exact[1].max_vgprs, 256u);
  EXPECT_EQ(exact[0].entry_offset, exact[1].entry_offset);
  EXPECT_NE(exact[0].descriptor_vaddr, exact[1].descriptor_vaddr);
  const auto small = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, exact[0]);
  const auto large = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, exact[1]);
  const auto offline = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, grouped[0]);
  ASSERT_TRUE(small.complete && large.complete && offline.complete);
  EXPECT_EQ(small.diagnostics_observed, 0u) << diagnostic_summary(small);
  EXPECT_EQ(large.diagnostics_observed, 1u) << diagnostic_summary(large);
  EXPECT_EQ(offline.diagnostics_observed, 1u) << diagnostic_summary(offline);
}

TEST(WaitcheckTest, OutOfRangeVectorSourcesReadVgprZero) {
  enum class Consumer { DsAddress, DsData, GlobalAddress, ValuSource };
  for (const auto &[arch, machine, allocation] :
       {std::tuple{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201, 8u},
        std::tuple{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250, 16u}}) {
    for (const auto consumer_kind :
         {Consumer::DsAddress, Consumer::DsData, Consumer::GlobalAddress, Consumer::ValuSource}) {
      for (bool out_of_range : {false, true}) {
        for (bool waited : {false, true}) {
          SCOPED_TRACE(testing::Message() << machine << '/' << static_cast<int>(consumer_kind)
                                          << '/' << out_of_range << '/' << waited);
          std::vector<uint32_t> program;
          append_inst(program, global_load_b32(0, 2));
          if (waited) {
            append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
          }
          const uint64_t consumer = program.size() * sizeof(uint32_t);
          const uint32_t source = out_of_range ? 32 : 0;
          switch (consumer_kind) {
          case Consumer::DsAddress:
            append_inst(program, ds_store_b32(source, 2));
            break;
          case Consumer::DsData:
            append_inst(program, ds_store_b32(2, source));
            break;
          case Consumer::GlobalAddress:
            append_inst(program, global_load_b32(4, source));
            break;
          case Consumer::ValuSource:
            append_inst(program, v_mov_b32(4, source));
            break;
          }
          append_inst(program, sopp(64, 0));
          append_inst(program, s_endpgm());
          const auto report =
              analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, allocation);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          const bool warning = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
            return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
                   d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 0;
          });
          EXPECT_EQ(warning, !waited) << diagnostic_summary(report);
        }
      }
    }
  }
}

TEST(WaitcheckTest, OutOfRangeValuTupleAndVopdSourcesUseArchitecturalFallback) {
  enum class Consumer { WideOutside, WideStraddling, Vopd };
  for (const auto &[arch, machine, allocation] :
       {std::tuple{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201, 8u},
        std::tuple{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250, 16u}}) {
    for (Consumer kind : {Consumer::WideOutside, Consumer::WideStraddling, Consumer::Vopd}) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << machine << '/' << static_cast<int>(kind) << '/' << waited);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(1, 2));
        if (waited) {
          append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
        }
        const uint64_t consumer = program.size() * sizeof(uint32_t);
        if (kind == Consumer::Vopd) {
          program.insert(program.end(), {0xca100121u, 0x04040102u});
        } else {
          const uint32_t source = kind == Consumer::WideOutside ? 32 : allocation - 1;
          program.push_back(0x3e080080u |
                            (source << 9)); // v_lshlrev_b64 v[4:5],0,v[source:source+1]
        }
        append_inst(program, sopp(64, 0));
        append_inst(program, s_endpgm());
        const auto report =
            analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, allocation);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::Load && d.producer_section_offset == 0 &&
                 d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 1;
        });
        EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, OutOfRangeMovreldUnindexedSourceReadsVgprZero) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << waited);
      std::vector<uint32_t> program{0xbefd0080u}; // s_mov_b32 m0,0
      const uint64_t producer = program.size() * sizeof(uint32_t);
      append_inst(program, global_load_b32(0, 2));
      if (waited) {
        append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
      }
      const uint64_t consumer = program.size() * sizeof(uint32_t);
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        append_inst(program, cdna5::build_vop1(cdna5::kVMovreldB32Vop1, {.src0 = 288, .vdst = 4}));
      } else {
        append_inst(program, rdna4::build_vop1(rdna4::kVMovreldB32Vop1, {.src0 = 288, .vdst = 4}));
      }
      append_inst(program, sopp(64, 0));
      append_inst(program, s_endpgm());
      const auto report = analyze_gfx12_with_vgpr_allocation(program, machine, arch, true, 16);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const auto count = std::ranges::count_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::Load && d.producer_section_offset == producer &&
               d.section_offset == consumer && d.reg.cls == RegClass::VGPR && d.reg.index == 0;
      });
      EXPECT_EQ(count, waited ? 0 : 1) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, ExpertValuRegisterHazardsRequireOrderedIssueCredits) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool read : {false, true}) {
      for (bool mixed : {false, true}) {
        for (unsigned count : {0u, 1u, 2u, 15u}) {
          SCOPED_TRACE(testing::Message() << arch << "/" << read << "/" << mixed << "/" << count);
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, v_mov_b32(read ? 8 : 12, read ? 3 : 8));
          if (mixed) {
            append_inst(code, v_sqrt_f32(14, 11));
          } else {
            append_inst(code, v_mov_b32(14, 11));
          }
          append_inst(code, sopp(8, 0x0f9f | (count << 12)));
          append_inst(code, global_load_b32(read ? 4 : 8, read ? 8 : 2));
          append_inst(code, s_endpgm());
          const auto report = analyze_waitcnts(TestCodeObject(code), arch);
          ASSERT_TRUE(report.supported) << report.analysis_error;
          const unsigned required = mixed ? 0 : 1;
          ASSERT_EQ(report.diagnostics.size(), count > required ? 1u : 0u)
              << diagnostic_summary(report);
          if (count > required) {
            const auto &d = report.diagnostics.front();
            EXPECT_EQ(d.counter, WaitCounterKind::VaVdst);
            EXPECT_EQ(d.required_count, required);
            EXPECT_EQ(d.reg.index, 8u);
            EXPECT_EQ(d.access, read ? WaitcheckAccessKind::Use : WaitcheckAccessKind::Def);
          }
        }
      }
    }
    for (unsigned mode : {0u, 2u}) {
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), mode));
      append_inst(code, v_mov_b32(8, 3));
      append_inst(code, v_mov_b32(8, 8));       // Interlocked VALU WAW and RAW.
      append_inst(code, global_load_b32(8, 2)); // External WAW on v8.
      append_inst(code, s_endpgm());
      const auto report = analyze_waitcnts(TestCodeObject(code), arch);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [](const auto &d) {
                                      return d.counter == WaitCounterKind::VaVdst &&
                                             d.access == WaitcheckAccessKind::Def;
                                    }),
                mode == 2)
          << diagnostic_summary(report);
      for (const auto &d : report.diagnostics) {
        EXPECT_EQ(d.section_offset, 16u) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertValuForwardingDoesNotCompleteVaForMemory) {
  for (const auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool delay : {false, true}) {
      for (bool wait_va : {false, true}) {
        SCOPED_TRACE(testing::Message() << arch << " delay=" << delay << " VA=" << wait_va);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, v_mov_b32(8, 3));
        append_inst(code, delay ? s_delay_alu(1) : sopp(0));
        const auto alu = code.size() * sizeof(uint32_t);
        append_inst(code, v_mov_b32(12, 8)); // Direct VALU forwarding is allowed.
        if (wait_va) {
          append_inst(code, sopp(8, 0x0f9f)); // depctr_va_vdst(0).
        }
        const auto memory = code.size() * sizeof(uint32_t);
        append_inst(code, global_load_b32(4, 8)); // Later non-VALU address read.
        append_inst(code, s_endpgm());
        const auto report = analyze_waitcnts(TestCodeObject(code), arch);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        const auto missing_at = [&](uint64_t pc) {
          return std::ranges::any_of(report.diagnostics, [&](const auto &row) {
            return row.counter == WaitCounterKind::VaVdst && row.reg.index == 8 &&
                   row.section_offset == pc;
          });
        };
        EXPECT_FALSE(missing_at(alu)) << diagnostic_summary(report);
        EXPECT_EQ(missing_at(memory), !wait_va) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, OptionalExpertDelayDoesNotMakeVaWaitExcessive) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const bool receives_when_empty : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(receives_when_empty);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      append_inst(code, s_mov_b32(126, 129));
      append_inst(code, v_mov_b32(8, 3));
      const auto field = code.size() * sizeof(uint32_t);
      append_inst(code, sopp(8, 0x0f9f)); // s_wait_alu depctr_va_vdst(0)
      append_inst(code, s_mov_b32(126, 128));
      append_inst(code, s_delay_alu(1));
      if (receives_when_empty) {
        const auto readlane = build_v_readlane_b32(9, 20, 0, arch);
        ASSERT_TRUE(readlane.succeeded());
        append_inst(code, readlane.value());
      } else {
        append_inst(code, v_mov_b32(20, 3));
      }
      append_inst(code, s_mov_b32(126, 129));
      append_inst(code, global_load_b32(9, 8));
      append_inst(code, s_endpgm());
      const auto bytes = waitcheck_test::make_gfx_code_object(code, machine, true);
      const AmdGpuCodeObject object(bytes.data(), bytes.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0, options);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      const auto row = std::ranges::find_if(report.counter_underaccounting_diagnostics,
                                            [&](const auto &diagnostic) {
                                              return diagnostic.wait_section_offset == field &&
                                                     diagnostic.counter == WaitCounterKind::VaVdst;
                                            });
      EXPECT_EQ(row, report.counter_underaccounting_diagnostics.end());
    }
  }
}

TEST(WaitcheckTest, ExpertWave32VccHiPreservesTheSavedBranchCondition) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const uint32_t dst : {106u, 107u}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(dst);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      append_inst(code, s_mov_b32(126, 131)); // EXEC_LO = 3.
      code.push_back(0xbf068004);             // s_cmp_eq_u32 s4, 0
      append_inst(code, sopp(34, 3));         // s_cbranch_scc1 alternate
      const auto producer = code.size() * sizeof(uint32_t);
      append_inst(code, v_mov_b32(16, 2));
      append_inst(code, s_mov_b32(9, 128)); // s9 = 0 on the producer arm.
      append_inst(code, sopp(32, 1));       // s_branch join
      append_inst(code, s_mov_b32(9, 193)); // alternate: s9 = -1
      code.push_back(0x8b6a097e);           // join: s_and_b32 vcc_lo, exec_lo, s9
      append_inst(code, s_mov_b32(dst, 129));
      append_inst(code, v_mov_b32(32, 2));
      const size_t branch = code.size();
      append_inst(code, sopp(35));        // s_cbranch_vccz done
      append_inst(code, sopp(8, 0x2f9f)); // VA_VDST(2).
      const auto consumer = code.size() * sizeof(uint32_t);
      append_inst(code, global_load_b32(12, 16));
      if (arch == rocjitsu::IsaFamily::Cdna5) {
        append_inst(code, sopp(69, 0)); // XCNT(0).
      }
      append_inst(code, sopp(64, 0)); // LOADCNT(0).
      code[branch] |= static_cast<uint32_t>(code.size() - branch - 1);
      append_inst(code, s_endpgm());

      const auto bytes = waitcheck_test::make_gfx_code_object(code, machine, true);
      const AmdGpuCodeObject object(bytes.data(), bytes.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics_observed, dst == 106 ? 1u : 0u) << diagnostic_summary(report);
      if (dst == 106) {
        const auto &diagnostic = report.diagnostics.front();
        EXPECT_EQ(diagnostic.counter, WaitCounterKind::VaVdst);
        EXPECT_EQ(diagnostic.producer_section_offset, producer);
        EXPECT_EQ(diagnostic.section_offset, consumer);
        EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 16, 1}));
        EXPECT_EQ(diagnostic.required_count, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertParityKeepsOnlyProducersThatCanReachTheVccGuardedWait) {
  enum class Control {
    Zero,
    Nonzero,
    ClobberMask,
    ClobberVcc,
    ClobberVccHi,
    ClobberVccPair,
    ImplicitVcc,
    Relative,
    Deferred,
    Drained,
    Cutoff
  };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const auto control :
         {Control::Zero, Control::Nonzero, Control::ClobberMask, Control::ClobberVcc,
          Control::ClobberVccHi, Control::ClobberVccPair, Control::ImplicitVcc, Control::Relative,
          Control::Deferred, Control::Drained, Control::Cutoff}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(static_cast<unsigned>(control));
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      append_inst(code, s_mov_b32(126, 129)); // EXEC_LO = 1.
      const auto older = code.size() * sizeof(uint32_t);
      append_inst(code, v_mov_b32(24, 3));
      for (unsigned i = 0; i < 16; ++i) {
        append_inst(code, v_mov_b32(6, 5));
      }
      code.push_back(0xbf068004); // s_cmp_eq_u32 s4, 0
      const size_t skip = code.size();
      append_inst(code, sopp(34)); // s_cbranch_scc1 alternate.
      const auto younger = code.size() * sizeof(uint32_t);
      append_inst(code, v_mov_b32(16, 2));
      if (control == Control::Deferred || control == Control::Drained) {
        append_inst(code, s_load_b32(9, 6));
      }
      if (control == Control::Drained) {
        append_inst(code, sopp(71, 0)); // s_wait_kmcnt 0.
      }
      append_inst(code, s_mov_b32(9, control == Control::Nonzero ? 193 : 128));
      if (control == Control::Relative) {
        code.push_back(0xbe844205); // s_movreld_b32 s4, s5
      }
      if (control == Control::Cutoff) {
        for (unsigned i = 0; i < 65; ++i) {
          append_inst(code, sopp(0));
        }
      }
      const size_t join = code.size();
      append_inst(code, sopp(32)); // s_branch join.
      code[skip] |= static_cast<uint32_t>(code.size() - skip - 1);
      append_inst(code, s_mov_b32(9, 193)); // Alternate arm sets s9 = -1.
      code[join] |= static_cast<uint32_t>(code.size() - join - 1);
      if (control == Control::ClobberMask) {
        append_inst(code, s_mov_b32(9, 193));
      }
      code.push_back(0x8b6a097e);           // s_and_b32 vcc_lo, exec_lo, s9
      append_inst(code, s_mov_b32(9, 193)); // Capture survives this overwrite.
      append_inst(code, v_mov_b32(32, 2));  // One younger issue before the field.
      if (control == Control::ClobberVcc) {
        append_inst(code, s_mov_b32(106, 129));
      }
      if (control == Control::ClobberVccHi) {
        append_inst(code, s_mov_b32(107, 129));
      }
      if (control == Control::ClobberVccPair) {
        code.push_back(0xbeea0181); // s_mov_b64 vcc, 1
      }
      if (control == Control::ImplicitVcc) {
        code.push_back(0x7c940702); // v_cmp_eq_u32_e32 vcc_lo, v2, v3
      }
      const size_t bypass = code.size();
      append_inst(code, sopp(35)); // s_cbranch_vccz exit.
      const auto wait = code.size() * sizeof(uint32_t);
      append_inst(code, sopp(64, 0));     // Grouped LOADCNT.
      append_inst(code, sopp(8, 0x0f9f)); // VA_VDST(0).
      append_inst(code, sopp(0));
      append_inst(code, global_load_b32(12, 16));
      append_inst(code, global_load_b32(14, 24));
      code[bypass] |= static_cast<uint32_t>(code.size() - bypass - 1);
      append_inst(code, s_endpgm());
      const auto bytes = waitcheck_test::make_gfx_code_object(code, machine, true);
      const AmdGpuCodeObject object(bytes.data(), bytes.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0, options);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      const auto &rows = report.counter_underaccounting_diagnostics;
      const auto field = std::ranges::find_if(rows, [&](const auto &row) {
        return row.counter == WaitCounterKind::VaVdst && row.wait_section_offset == wait;
      });
      const auto before = analyze_waitcnts_for_kernel(object, arch, 0, WaitcheckOptions{});
      EXPECT_EQ(before.diagnostics.size(), report.diagnostics.size());
      const bool bypassed = control == Control::Zero || control == Control::Drained ||
                            control == Control::ClobberVccHi;
      if (bypassed) {
        ASSERT_NE(field, rows.end());
        EXPECT_TRUE(field->has_required_dependency);
        EXPECT_EQ(field->producer_section_offset, older);
        EXPECT_EQ(field->required_count, 14u);
      } else if (control == Control::Nonzero || control == Control::ClobberMask ||
                 control == Control::ClobberVcc || control == Control::ClobberVccPair ||
                 control == Control::ImplicitVcc) {
        ASSERT_NE(field, rows.end());
        EXPECT_TRUE(field->has_required_dependency);
        EXPECT_EQ(field->producer_section_offset, younger);
      }
    }
  }
}

TEST(WaitcheckTest, OptionalExpertDelayAfterWaitGroupCannotCompleteVa) {
  enum class Primary { None, Before, After };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const auto primary : {Primary::None, Primary::Before, Primary::After}) {
      for (const uint32_t count : {0u, 2u}) {
        SCOPED_TRACE(arch);
        SCOPED_TRACE(static_cast<int>(primary));
        SCOPED_TRACE(count);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, s_mov_b32(126, 129));
        const auto producer = code.size() * sizeof(uint32_t);
        append_inst(code, v_mov_b32(8, 3));
        append_inst(code, s_delay_alu(1));
        const auto field = code.size() * sizeof(uint32_t);
        if (primary == Primary::Before) {
          append_inst(code, sopp(64, 0)); // LOADCNT(0).
        }
        append_inst(code, sopp(8, 0x0f9f | (count << 12)));
        if (primary == Primary::After) {
          append_inst(code, sopp(64, 0));
        }
        append_inst(code, v_mov_b32(12, 11));
        const auto consumer = code.size() * sizeof(uint32_t);
        append_inst(code, ds_load_b32(8, 4));
        append_inst(code, s_endpgm());
        const auto bytes = waitcheck_test::make_gfx_code_object(code, machine, true);
        const AmdGpuCodeObject object(bytes.data(), bytes.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts_for_kernel(object, arch, 0, options);
        ASSERT_TRUE(report.complete) << report.analysis_error;
        const auto missing = std::ranges::find_if(report.diagnostics, [&](const auto &row) {
          return row.counter == WaitCounterKind::VaVdst &&
                 row.producer_section_offset == producer && row.section_offset == consumer &&
                 row.reg.index == 8;
        });
        EXPECT_EQ(missing != report.diagnostics.end(), count == 2);
        if (missing != report.diagnostics.end()) {
          EXPECT_EQ(missing->required_count, 1u);
        }
        const auto parity =
            std::ranges::find_if(report.counter_underaccounting_diagnostics, [&](const auto &row) {
              return row.counter == WaitCounterKind::VaVdst && row.wait_section_offset == field;
            });
        EXPECT_EQ(parity, report.counter_underaccounting_diagnostics.end());
      }
    }
  }
}

TEST(WaitcheckTest, ExpertDelayCannotRetireVaAcrossAJoin) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (unsigned mask : {128u, 129u, 7u}) { // Literal zero, one, or unknown s7.
      for (unsigned tag : {0u, 1u, 2u, 3u, 4u, (3u << 7) | (1u << 4)}) {
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, s_mov_b32(126, 129));
        const auto producer = code.size() * sizeof(uint32_t);
        append_inst(code, v_mov_b32(8, 3));
        append_inst(code, s_cmp_eq_u32(1, 128));
        append_inst(code, sopp(34, 2));
        append_inst(code, v_mov_b32(14, 17));
        append_inst(code, sopp(32, 1));
        code.push_back(0x041c2510); // v_add_f64_e32 v[14:15], v[16:17], v[18:19].
        append_inst(code, s_mov_b32(126, mask));
        append_inst(code, v_mov_b32(22, 23));
        append_inst(code, s_mov_b32(126, 129));
        append_inst(code, sopp(7, tag));
        if (tag > 15) {
          append_inst(code, sopp(0));
        }
        append_inst(code, v_mov_b32(16, 18));
        const auto consumer = code.size() * sizeof(uint32_t);
        append_inst(code, global_load_b32(9, 8));
        append_inst(code, s_endpgm());
        const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [&](const auto &d) {
                                        return d.counter == WaitCounterKind::VaVdst &&
                                               d.reg.index == 8 &&
                                               d.producer_section_offset == producer &&
                                               d.section_offset == consumer;
                                      }),
                  true)
            << mask << '/' << tag << ' ' << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertDelayCannotRetireVaAcrossCfgPaths) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const unsigned tag : {0u, 2u, 3u, 5u, (2u << 7) | (1u << 4)}) {
      for (const bool bypass_delay : {false, true}) {
        for (const bool unknown_issue : {false, true}) {
          SCOPED_TRACE(testing::Message()
                       << arch << '/' << tag << '/' << bypass_delay << '/' << unknown_issue);
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, s_mov_b32(126, 129));
          const auto producer = code.size() * sizeof(uint32_t);
          append_inst(code, v_mov_b32(8, 3));
          append_inst(code, s_cmp_eq_u32(1, 128));
          append_inst(code, sopp(34, 2)); // s_cbranch_scc1 to DP.
          append_inst(code, v_mov_b32(14, 17));
          const auto branch = code.size();
          append_inst(code, sopp(32, 1)); // s_branch to the join.
          code.push_back(0x041c2510);     // v_add_f64_e32 v[14:15], v[16:17], v[18:19].
          if (unknown_issue) {
            append_inst(code, s_mov_b32(126, 5));
            append_inst(code, v_sqrt_f32(22, 23)); // May skip; different delay class.
            append_inst(code, s_mov_b32(126, 129));
          }
          if (!bypass_delay) {
            code[branch] = std::bit_cast<uint32_t>(sopp(32, code.size() - branch - 1));
          }
          append_inst(code, sopp(7, tag)); // S_DELAY_ALU.
          if (tag > 15) {
            append_inst(code, sopp(0)); // S_NOP consumes the SKIP position.
          }
          if (bypass_delay) {
            code[branch] = std::bit_cast<uint32_t>(sopp(32, code.size() - branch - 1));
          }
          append_inst(code, v_mov_b32(16, 18));
          const auto consumer = code.size() * sizeof(uint32_t);
          append_inst(code, global_load_b32(9, 8));
          append_inst(code, s_endpgm());
          const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
          AmdGpuCodeObject object(image.data(), image.size());
          const auto report = analyze_waitcnts(object, arch);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          // The optional delay hint cannot establish completion for the later
          // memory consumer on either path.
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [&](const auto &d) {
                                          return d.counter == WaitCounterKind::VaVdst &&
                                                 d.reg.index == 8 &&
                                                 d.producer_section_offset == producer &&
                                                 d.section_offset == consumer;
                                        }),
                    true)
              << diagnostic_summary(report);
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertSecondDelayTagCannotRetireVa) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool wait : {false, true}) {
      for (unsigned skip : {0u, 1u, 2u, 5u, 6u}) {
        SCOPED_TRACE(testing::Message() << arch << "/" << wait << "/" << skip);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, v_mov_b32(8, 3));
        append_inst(code, sopp(7, (1u << 7) | (skip << 4)));
        append_inst(code, wait ? sopp(8, 0xff9f) : sopp(0, 0));
        append_inst(code, v_mov_b32(14, 11));
        append_inst(code, global_load_b32(4, 8));
        append_inst(code, s_endpgm());
        const auto report = analyze_waitcnts(TestCodeObject(code), arch);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [](const auto &d) {
                                        return d.counter == WaitCounterKind::VaVdst &&
                                               d.reg.index == 8;
                                      }),
                  true)
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertNonemptyExecEdgeSuppliesOnlyItsOwnValuCredits) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (bool alternate : {false, true}) {
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      append_inst(code, s_mov_b32(126, 3)); // Unknown s3.
      if (alternate) {
        append_inst(code, s_cmp_eq_u32(2, 128));
        append_inst(code, sopp(34, 1)); // A second edge bypasses the EXEC test.
      }
      const size_t branch = code.size();
      append_inst(code, sopp(37)); // s_cbranch_execz to the end.
      // READLANE uses v8 independently of EXEC. Only the following ordinary
      // VALU is conditional on the tested mask.
      code.push_back(0xd7600001); // v_readlane_b32 s1, v8, 0.
      code.push_back(0x02010108);
      append_inst(code, v_mov_b32(12, 3));
      append_inst(code, s_mov_b32(126, 129));
      append_inst(code, sopp(8, 0x1f9f));
      append_inst(code, ds_load_b32(8, 5));
      code[branch] = std::bit_cast<uint32_t>(sopp(37, code.size() - branch - 1));
      append_inst(code, s_endpgm());
      const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, arch);
      ASSERT_TRUE(report.complete) << report.analysis_error;
      EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                    [](const auto &diag) {
                                      return diag.counter == WaitCounterKind::VaVdst &&
                                             diag.reg.index == 8;
                                    }),
                alternate)
          << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, ExpertValuIssueUsesAllNonemptyLoopEntryEdges) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (bool nonempty_backedge : {false, true}) {
      for (unsigned wait : {0u, 1u, 2u}) {
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, s_mov_b32(126, 3));
        const size_t forward = code.size();
        append_inst(code, sopp(37));
        const auto producer = code.size() * sizeof(uint32_t);
        code.insert(code.end(), {0xd7600001, 0x02010108}); // READLANE reads v8 for any EXEC.
        append_inst(code, v_mov_b32(12, 9));
        append_inst(code, s_mov_b32(126, 129)); // The consumer can always write v8.
        const auto emitted = code.size() * sizeof(uint32_t);
        append_inst(code, sopp(8, 0x0f9f | (wait << 12)));
        const auto consumer = code.size() * sizeof(uint32_t);
        append_inst(code, ds_load_b32(8, 4));
        append_inst(code, s_mov_b32(126, 5));
        // Alternate the backedge polarity. A zero-taking edge cannot guarantee
        // that the MOV after READLANE occupies a VA FIFO position.
        append_inst(code, sopp(nonempty_backedge ? 38 : 37,
                               static_cast<int>(forward) - static_cast<int>(code.size())));
        code[forward] = std::bit_cast<uint32_t>(sopp(37, code.size() - forward - 1));
        append_inst(code, s_endpgm());
        const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
        AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report = analyze_waitcnts(object, arch, options);
        ASSERT_TRUE(report.complete);
        const auto missing = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
                 d.section_offset == consumer && d.reg.index == 8;
        });
        const unsigned bound = nonempty_backedge ? 1u : 0u;
        EXPECT_EQ(missing != report.diagnostics.end(), wait > bound);
        if (missing != report.diagnostics.end()) {
          EXPECT_EQ(missing->required_count, bound);
        }
        const bool stronger =
            std::ranges::any_of(report.counter_underaccounting_diagnostics, [&](const auto &d) {
              return d.counter == WaitCounterKind::VaVdst && d.wait_section_offset == emitted &&
                     d.has_required_dependency && d.required_count == bound;
            });
        EXPECT_EQ(stronger, wait < bound);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertValuIssueRestoresWave32ScalarVccSaves) {
  enum class Write {
    None,
    Scalar,
    Pair,
    Compare,
    ScalarCompare,
    Relative,
    PendingLoad,
    OtherLoad,
    DifferentHalf,
    Cmpx
  };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (unsigned saved : {106u, 107u}) {
      for (auto write : {Write::None, Write::Scalar, Write::Pair, Write::Compare,
                         Write::ScalarCompare, Write::Relative, Write::PendingLoad,
                         Write::OtherLoad, Write::DifferentHalf, Write::Cmpx}) {
        for (unsigned count : {0u, 1u, 2u}) {
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, s_mov_b32(126, 129)); // One issuing lane.
          if (write == Write::PendingLoad || write == Write::OtherLoad) {
            append_inst(code, s_load_b32(write == Write::PendingLoad ? saved : saved ^ 1u, 12));
          }
          if (write == Write::Cmpx) {
            append_inst(code, s_mov_b32(saved, 126));
            code.push_back(0x7d894623); // GFX12 CMPX writes EXEC.
          } else {
            code.push_back(0xbe802080 | (saved << 16)); // s_and_saveexec_b32 saved, 0.
          }
          switch (write) {
          case Write::Scalar:
            append_inst(code, s_mov_b32(saved, 128));
            break;
          case Write::Pair:
            code.push_back(0xbeea0180); // s_mov_b64 vcc, 0.
            break;
          case Write::Compare:
            append_inst(code, v_cmp_gt_u32_e32(5, 12)); // Implicit VCC mask destination.
            break;
          case Write::ScalarCompare:
            append_v_cmp_gt_u32_s2_s5_v12(code); // Compare writes s2, leaving VCC stable.
            break;
          case Write::Relative:
            code.push_back(0xbe804280); // s_movreld_b32 s0, 0 with unknown M0.
            break;
          default:
            break;
          }
          const unsigned mask = write == Write::DifferentHalf ? (saved ^ 1u) : saved;
          code.push_back(0x8c7e007e | (mask << 8)); // s_or_b32 exec_lo, exec_lo, mask.
          const auto producer = code.size() * sizeof(uint32_t);
          code.insert(code.end(), {0xd7600001, 0x02010108}); // READLANE reads v8 for any EXEC.
          append_inst(code, v_mov_b32(12, 9));
          append_inst(code, s_mov_b32(126, 129));
          append_inst(code, sopp(8, 0x0f9f | (count << 12)));
          const auto consumer = code.size() * sizeof(uint32_t);
          append_inst(code, ds_load_b32(8, 4));
          append_inst(code, s_endpgm());
          const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
          AmdGpuCodeObject object(image.data(), image.size());
          const auto report = analyze_waitcnts(object, arch);
          ASSERT_TRUE(report.complete);
          const auto missing = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
            return d.counter == WaitCounterKind::VaVdst && d.producer_section_offset == producer &&
                   d.section_offset == consumer && d.reg.index == 8;
          });
          const unsigned limit =
              write == Write::None || write == Write::Cmpx || write == Write::ScalarCompare ? 1 : 0;
          EXPECT_EQ(missing != report.diagnostics.end(), count > limit)
              << saved << " " << static_cast<int>(write) << " " << diagnostic_summary(report);
          if (missing != report.diagnostics.end()) {
            EXPECT_EQ(missing->required_count, limit);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertValuIssuePreservesNonemptyExecAcrossSelfOr) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (bool active : {false, true}) {
      for (bool reads_exec : {false, true}) {
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, s_mov_b32(126, active ? 129 : 128));
        // s_or_b32 exec_lo, 0, exec_lo/s8. Only the former retains the old lanes.
        code.push_back(reads_exec ? 0x8c7e7e80 : 0x8c7e0880);
        code.insert(code.end(), {0xd7600001, 0x02010108});
        append_inst(code, v_mov_b32(12, 9));
        append_inst(code, s_mov_b32(126, 129));
        append_inst(code, sopp(8, 0x1f9f));
        append_inst(code, ds_load_b32(8, 4));
        append_inst(code, s_endpgm());
        const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.complete);
        EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                      [](const auto &d) {
                                        return d.counter == WaitCounterKind::VaVdst &&
                                               d.reg.index == 8;
                                      }),
                  !(active && reads_exec))
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertWaitReusesEarlierWaitUnderRepeatedExecFilter) {
  enum class Prefix { None, Scalar, LoadWait, Branch };
  const auto check = [](uint32_t machine, rocjitsu::IsaFamily arch, Prefix prefix, bool same_mask,
                        unsigned earlier, unsigned later, bool joined = false) {
    SCOPED_TRACE(testing::Message()
                 << machine << '/' << static_cast<int>(prefix) << '/' << same_mask << '/' << earlier
                 << '/' << later << '/' << joined);
    std::vector<uint32_t> code;
    append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
    const auto producer = code.size() * sizeof(uint32_t);
    append_inst(code, v_mov_b32(8, 3));
    append_inst(code, v_mov_b32(12, 11));
    code.push_back(0xbe8a2009); // s_and_saveexec_b32 s10, s9
    code.push_back(0xbfa50001); // s_cbranch_execz restore
    const auto first_wait = code.size() * sizeof(uint32_t);
    append_inst(code, sopp(8, 0x0f9f | (earlier << 12)));
    code.push_back(0x8c7e0a7e); // s_or_b32 exec_lo, exec_lo, s10
    code.push_back(same_mask ? 0xbe8a2009 : 0xbe8a200b);
    const auto branch = code.size();
    code.push_back(0xbfa50000); // s_cbranch_execz end
    if (prefix == Prefix::Scalar) {
      code.push_back(0xbe940081); // s_mov_b32 s20, 1
    }
    if (prefix == Prefix::Branch) {
      code.push_back(0xbfa00000); // s_branch to the next block
    }
    const auto wait = code.size() * sizeof(uint32_t);
    if (prefix == Prefix::LoadWait) {
      append_inst(code, sopp(64, 0)); // s_wait_loadcnt 0
    }
    append_inst(code, sopp(8, 0x0f9f | (later << 12)));
    if (joined) {
      append_inst(code, sopp(0, 0)); // s_nop 0
      code[branch] |= code.size() - branch - 1;
      append_inst(code, s_mov_b32(126, 129)); // s_mov_b32 exec_lo, 1
    }
    const auto consumer = code.size() * sizeof(uint32_t);
    append_inst(code, global_load_b32(8, 2));
    if (!joined) {
      code[branch] |= code.size() - branch - 1;
    }
    append_inst(code, s_endpgm());
    const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, arch, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool needs_wait = !same_mask || earlier == 15;
    const auto &fields = report.counter_underaccounting_diagnostics;
    const auto attributed = std::ranges::find_if(fields, [&](const auto &field) {
      return field.counter == WaitCounterKind::VaVdst && field.wait_section_offset == wait &&
             field.has_required_dependency;
    });
    EXPECT_EQ(attributed != fields.end(), later == 0 && needs_wait);
    if (attributed != fields.end()) {
      EXPECT_EQ(attributed->producer_section_offset, producer);
      EXPECT_EQ(attributed->consumer_section_offset, consumer);
      EXPECT_EQ(attributed->required_count, 1u);
    }
    if (joined) {
      EXPECT_FALSE(std::ranges::any_of(fields, [&](const auto &field) {
        return field.counter == WaitCounterKind::VaVdst &&
               field.wait_section_offset == first_wait && field.has_required_dependency;
      }));
    }
    const auto &diagnostics = report.diagnostics;
    const auto hazard = std::ranges::find_if(diagnostics, [&](const auto &diagnostic) {
      return diagnostic.counter == WaitCounterKind::VaVdst && diagnostic.section_offset == consumer;
    });
    EXPECT_EQ(hazard != diagnostics.end(), joined || (later == 15 && needs_wait));
    if (hazard != diagnostics.end()) {
      EXPECT_EQ(hazard->producer_section_offset, producer);
      EXPECT_EQ(hazard->required_count, 1u);
    }
  };
  for (auto prefix : {Prefix::None, Prefix::Scalar, Prefix::LoadWait, Prefix::Branch}) {
    for (bool same_mask : {false, true}) {
      for (unsigned earlier : {1u, 15u}) {
        for (unsigned later : {0u, 15u}) {
          check(EF_AMDGPU_MACH_AMDGCN_GFX1201, rocjitsu::IsaFamily::Rdna4, prefix, same_mask,
                earlier, later);
          check(EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, prefix, same_mask,
                earlier, later);
        }
      }
    }
  }
  check(EF_AMDGPU_MACH_AMDGCN_GFX1201, rocjitsu::IsaFamily::Rdna4, Prefix::None, true, 1, 0, true);
  check(EF_AMDGPU_MACH_AMDGCN_GFX1250, rocjitsu::IsaFamily::Cdna5, Prefix::None, true, 1, 0, true);
}

TEST(WaitcheckTest, ExpertKernelPathRetainsOnlyOrderedSourcesInTheActiveMode) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const bool same_fifo : {false, true}) {
      for (const bool leave_expert : {false, true}) {
        for (unsigned count : {0u, 1u, 2u}) {
          SCOPED_TRACE(testing::Message()
                       << arch << '/' << same_fifo << '/' << leave_expert << '/' << count);
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          const auto producer = code.size() * sizeof(uint32_t);
          append_inst(code, ds_load_b32(2, 6));
          append_inst(code, s_mov_b32(126, 5)); // Unknown younger EXEC.
          if (same_fifo) {
            append_inst(code, ds_load_b32(3, 7));
          } else {
            append_inst(code, global_load_b32(3, 20));
          }
          if (leave_expert) {
            append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 0));
            append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          }
          append_inst(code, s_wait_alu_vm_vsrc(count));
          append_inst(code, s_mov_b32(126, 129)); // A real active destination lane.
          const auto consumer = code.size() * sizeof(uint32_t);
          append_inst(code, ds_load_b32(6, 9));
          append_inst(code, s_endpgm());
          const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
          AmdGpuCodeObject object(image.data(), image.size());
          const auto report = analyze_waitcnts(object, arch);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          EXPECT_EQ(std::ranges::any_of(report.diagnostics,
                                        [&](const auto &d) {
                                          return d.counter == WaitCounterKind::VmVsrc &&
                                                 d.producer_section_offset == producer &&
                                                 d.section_offset == consumer && d.reg.index == 6;
                                        }),
                    !leave_expert && count > static_cast<unsigned>(same_fifo))
              << diagnostic_summary(report);
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertVmSourceNestedSavesRetainEachIntactMask) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (bool restore_outer : {false, true}) {
      for (unsigned invalidated : {0u, 4u, 5u}) {
        for (unsigned wait : {0u, 1u, 2u}) {
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, s_mov_b32(126, 129));
          const auto producer = code.size() * sizeof(uint32_t);
          append_inst(code, global_store_b32(11, 0, 124));
          code.push_back(0xbe842006); // s_and_saveexec_b32 s4,s6
          code.push_back(0xbfa50001); // s_cbranch_execz over one NOP
          append_inst(code, sopp(0));
          code.push_back(0x8c7e047e); // s_or_b32 exec_lo,exec_lo,s4
          code.push_back(0xbe852006); // s_and_saveexec_b32 s5,s6
          if (invalidated) {
            append_inst(code, s_mov_b32(invalidated, 128));
          }
          append_inst(code, s_mov_b32(126, 128));
          code.push_back(restore_outer ? 0x8c7e047e : 0x8c7e057e);
          append_inst(code, global_load_b32(4, 8, 124));
          append_inst(code, s_wait_alu_vm_vsrc(wait));
          append_inst(code, s_mov_b32(126, 129));
          const auto consumer = code.size() * sizeof(uint32_t);
          append_inst(code, v_mov_b32(11, 13));
          append_inst(code, s_endpgm());
          const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
          AmdGpuCodeObject object(image.data(), image.size());
          const auto report = analyze_waitcnts(object, arch);
          ASSERT_TRUE(report.complete);
          const auto bound = unsigned(invalidated != (restore_outer ? 4u : 5u));
          const auto it = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
            return d.counter == WaitCounterKind::VmVsrc && d.section_offset == consumer &&
                   d.producer_section_offset == producer && d.reg.index == 11;
          });
          EXPECT_EQ(it != report.diagnostics.end(), wait > bound) << diagnostic_summary(report);
          if (it != report.diagnostics.end()) {
            EXPECT_EQ(it->required_count, bound);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, PartialStoreWaitRetiresOnlyOlderDedicatedStoreSources) {
  enum class Younger { Store, MaskedStore, OptionalStore, Load, Writeback, Invalidate };
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (const auto younger : {Younger::Store, Younger::MaskedStore, Younger::OptionalStore,
                               Younger::Load, Younger::Writeback, Younger::Invalidate}) {
      for (const unsigned reg : {5u, 11u}) {
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        code.push_back(0xbefe0081u); // s_mov_b32 exec_lo, 1
        append_inst(code, global_store_b32(5, 16, 124));
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          append_inst(code, s_wait_xcnt_0());
        }
        if (younger == Younger::OptionalStore) {
          code.push_back(0xbfa10003u); // s_cbranch_scc0 over the store.
        }
        if (younger == Younger::MaskedStore) {
          code.push_back(0xbefe0080u); // Empty EXEC, older STORECNT remains live.
        }
        if (younger == Younger::Writeback) {
          append_inst(code, global_wb());
        } else if (younger == Younger::Invalidate) {
          append_inst(code, global_inv());
        } else if (younger == Younger::Load) {
          append_inst(code, global_load_b32(6, 11, 124));
        } else {
          append_inst(code, global_store_b32(11, 18, 124));
        }
        if (younger == Younger::MaskedStore) {
          code.push_back(0xbefe0081u); // Reactivate the consumer.
        }
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          append_inst(code, s_wait_xcnt_0());
          append_inst(code, sopp(0, 0)); // Keep XCNT and VM_VSRC in separate groups.
        }
        const auto pcs = code.size() * sizeof(uint32_t);
        append_inst(code, s_wait_alu_vm_vsrc(7));
        append_inst(code, sopp(0, 0));
        append_inst(code, sopp(65, 1)); // STORECNT(1)
        append_inst(code, sopp(0, 0));
        const auto consumer = code.size() * sizeof(uint32_t);
        append_inst(code, v_mov_b32(reg, 25));
        append_inst(code, s_endpgm());
        // The existing primary policy also orders global writeback on STORECNT.
        const bool store_pair = younger == Younger::Store || younger == Younger::MaskedStore;
        const bool has_source = reg == 5 || younger == Younger::Store ||
                                younger == Younger::OptionalStore || younger == Younger::Load;
        const bool required =
            has_source && !((store_pair || younger == Younger::Writeback) && reg == 5);
        for (const unsigned bound : {0u, 7u}) {
          code[pcs / sizeof(uint32_t)] = std::bit_cast<uint32_t>(s_wait_alu_vm_vsrc(bound));
          const auto machine = arch == rocjitsu::IsaFamily::Cdna5 ? EF_AMDGPU_MACH_AMDGCN_GFX1250
                                                                  : EF_AMDGPU_MACH_AMDGCN_GFX1201;
          const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, arch, options);
          ASSERT_TRUE(report.complete);
          const bool warned = std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
            return diagnostic.counter == WaitCounterKind::VmVsrc &&
                   diagnostic.section_offset == consumer && diagnostic.reg.index == reg;
          });
          EXPECT_EQ(warned, bound == 7 && required) << "younger " << static_cast<int>(younger)
                                                    << " reg " << reg << diagnostic_summary(report);
          if (bound == 0 && store_pair && reg == 5) {
            const auto it = std::ranges::find_if(
                report.counter_underaccounting_diagnostics, [&](const auto &row) {
                  return row.wait_section_offset == pcs && row.counter == WaitCounterKind::VmVsrc;
                });
            EXPECT_NE(it, report.counter_underaccounting_diagnostics.end())
                << "arch " << arch << " younger " << static_cast<int>(younger);
            if (it == report.counter_underaccounting_diagnostics.end()) {
              continue;
            }
            EXPECT_FALSE(it->has_required_dependency);
            EXPECT_EQ(it->required_count, 7u);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertVmSourceMaskRecoveredOnlyFromItsOwnIntactSavedExec) {
  enum class Save {
    Intact,
    Overwrite,
    Bypass,
    OtherRegister,
    SpecialDestination,
    PendingSmem,
    DrainedSmem,
    PartialSmem,
    MayDrainSmem
  };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (Save test : {Save::Intact, Save::Overwrite, Save::Bypass, Save::OtherRegister,
                      Save::SpecialDestination, Save::PendingSmem, Save::DrainedSmem,
                      Save::PartialSmem, Save::MayDrainSmem}) {
      for (uint32_t wait : {0u, 1u, 2u}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << static_cast<int>(test) << '/' << wait);
        const unsigned saved = test == Save::SpecialDestination ? 124 : 4;
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        if (test == Save::PendingSmem || test == Save::DrainedSmem || test == Save::PartialSmem ||
            test == Save::MayDrainSmem) {
          append_inst(code, s_load_b32(saved, 8));
          if (test == Save::MayDrainSmem) {
            code.push_back(0xbfa10001u); // One predecessor bypasses KMCNT(0).
          }
          if (test != Save::PendingSmem) {
            append_inst(code, sopp(71, test == Save::PartialSmem ? 1 : 0));
          }
        }
        const auto producer = 4 * code.size();
        append_inst(code, global_store_b32(11, 0, 124));
        if (test == Save::Bypass) {
          code.push_back(0xbfa10002u); // SCC0 skips the real save on one incoming path.
          code.push_back(0xbe802000u | (saved << 16)); // s_and_saveexec_b32 saved,s0
          code.push_back(0xbfa00001u); // s_branch over the alternative EXEC definition.
          append_inst(code, s_mov_b32(126, 6));
        } else {
          code.push_back(0xbe802000u | (saved << 16));
          code.push_back(0xbfa50001u); // s_cbranch_execz skips one instruction.
          if (test == Save::Overwrite) {
            append_inst(code, s_mov_b32(saved, 128));
          } else {
            append_inst(code, sopp(0, 0));
          }
        }
        code.push_back(0x8c7e007eu | ((test == Save::OtherRegister ? 5 : saved) << 8));
        append_inst(code, scratch_load_b128_off(0));
        append_inst(code, s_wait_alu_vm_vsrc(wait));
        append_inst(code, s_mov_b32(126, 129));
        const auto consumer = 4 * code.size();
        append_inst(code, scratch_load_b128_off(8));
        append_inst(code, s_endpgm());
        const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool hazard = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::VmVsrc && d.producer_section_offset == producer &&
                 d.section_offset == consumer && d.reg.index == 11;
        });
        EXPECT_EQ(hazard,
                  wait > static_cast<unsigned>(test == Save::Intact || test == Save::DrainedSmem))
            << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, ExpertVmSourcesSurviveMonotoneExecMaskUpdates) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const bool wave32 : {false, true}) {
      if (arch == rocjitsu::IsaFamily::Cdna5 && !wave32) {
        continue;
      }
      for (const auto &[mask, preserves] : {
               std::pair{0x8c7e067eu, true},  // s_or_b32 exec_lo, exec_lo, s6
               std::pair{0x8c7e7e06u, true},  // s_or_b32 exec_lo, s6, exec_lo
               std::pair{0x8cfe047eu, true},  // s_or_b64 exec, exec, s[4:5]
               std::pair{0x8c7f7f06u, true},  // s_or_b32 exec_hi, s6, exec_hi
               std::pair{0x8c7e067fu, false}, // s_or_b32 exec_lo, exec_hi, s6
               std::pair{0x8c7e0706u, false}, // s_or_b32 exec_lo, s6, s7
               std::pair{0xbefe0006u, false}, // s_mov_b32 exec_lo, s6
           }) {
        for (const auto &[dst, valid] : {std::pair{0u, true}, std::pair{96u, false}}) {
          for (unsigned wait : {0u, 1u, 2u}) {
            SCOPED_TRACE(testing::Message()
                         << machine << '/' << wave32 << '/' << mask << '/' << dst << '/' << wait);
            std::vector<uint32_t> code;
            append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
            const auto producer = code.size() * sizeof(uint32_t);
            append_inst(code, global_store_b32(11, 0, 124));
            append_inst(code, mask);
            append_inst(code, scratch_load_b128_off(dst));
            append_inst(code, s_wait_alu_vm_vsrc(wait));
            append_inst(code, s_mov_b32(126, 129));
            const auto consumer = code.size() * sizeof(uint32_t);
            append_inst(code, scratch_load_b128_off(8));
            append_inst(code, s_endpgm());
            const auto image = waitcheck_test::make_gfx_code_object(code, machine, wave32);
            AmdGpuCodeObject object(image.data(), image.size());
            const auto report = analyze_waitcnts(object, arch);
            ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
            const auto hazard = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
              return d.counter == WaitCounterKind::VmVsrc && d.section_offset == consumer &&
                     d.producer_section_offset == producer && d.reg.index == 11;
            });
            const unsigned required = preserves && valid ? 1 : 0;
            EXPECT_EQ(hazard != report.diagnostics.end(), wait > required)
                << diagnostic_summary(report);
            if (hazard != report.diagnostics.end()) {
              EXPECT_EQ(hazard->required_count, required);
            }
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertEmptyExecIssueCanFollowAYoungerActiveSourceOnItsPrimary) {
  enum class Store { Absent, Older, Younger, Drained, Bypassed, Empty };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const auto store : {Store::Absent, Store::Older, Store::Younger, Store::Drained,
                             Store::Bypassed, Store::Empty}) {
      for (unsigned count : {0u, 1u, 2u, 3u}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << int(store) << '/' << count);
        std::vector<uint32_t> code;
        append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
        append_inst(code, s_mov_b32(126, 129));
        if (store == Store::Older) {
          append_inst(code, global_store_b32(5, 16, 124));
        }
        const auto producer = code.size() * sizeof(uint32_t);
        append_inst(code, global_load_b32(2, 8));
        if (store == Store::Bypassed) {
          code.push_back(0xbfa10003u); // s_cbranch_scc0 skips store.
        }
        if (store == Store::Empty) {
          append_inst(code, s_mov_b32(126, 128));
        }
        if (store != Store::Older && store != Store::Absent) {
          append_inst(code, global_store_b32(5, 16, 124));
        }
        if (store == Store::Drained) {
          code.push_back(0xbfc10000u); // s_wait_storecnt 0.
        }
        append_inst(code, s_mov_b32(126, 128));
        append_inst(code, global_store_b32(7, 20, 124));
        if (arch == rocjitsu::IsaFamily::Cdna5) {
          append_inst(code, s_wait_xcnt(0));
        }
        append_inst(code, s_wait_alu_vm_vsrc(count));
        append_inst(code, s_mov_b32(126, 129));
        const auto consumer = code.size() * sizeof(uint32_t);
        append_inst(code, v_mov_b32(8, 13));
        append_inst(code, s_endpgm());
        const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, arch);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const auto hazard = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
          return d.counter == WaitCounterKind::VmVsrc && d.section_offset == consumer &&
                 d.producer_section_offset == producer && d.reg.index == 8;
        });
        const unsigned required = store == Store::Younger ? 2 : store == Store::Drained ? 1 : 0;
        EXPECT_EQ(hazard != report.diagnostics.end(), count > required)
            << diagnostic_summary(report);
        if (hazard != report.diagnostics.end()) {
          EXPECT_EQ(hazard->required_count, required);
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertEmptyExecMemoryIssuesFollowTheLivePrimaryCounter) {
  enum class Younger { Load, Store, Ds, FlatStore };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (const auto younger : {Younger::Load, Younger::Store, Younger::Ds, Younger::FlatStore}) {
      for (const bool drained : {false, true}) {
        for (unsigned count : {0u, 1u, 2u}) {
          SCOPED_TRACE(testing::Message()
                       << arch << '/' << int(younger) << '/' << drained << '/' << count);
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, s_mov_b32(126, 129)); // EXEC_LO = 1.
          const auto producer = code.size() * sizeof(uint32_t);
          if (younger == Younger::FlatStore) {
            append_inst(code, flat_load_b32(2));
          } else {
            append_inst(code, global_load_b32(2, 8));
          }
          if (drained) {
            append_inst(code, sopp(72, 0)); // LOADCNT and DSCNT.
          }
          append_inst(code, s_mov_b32(126, 128)); // EXEC_LO = 0 in wave32.
          switch (younger) {
          case Younger::Load:
            append_inst(code, global_load_b32(3, 20));
            break;
          case Younger::Store:
            append_inst(code, global_store_b32(3, 20));
            break;
          case Younger::Ds:
            append_inst(code, ds_load_b32(3, 20));
            break;
          case Younger::FlatStore: {
            auto store = flat_store_b32(3);
            store.vaddr = 20;
            append_inst(code, store);
            break;
          }
          }
          append_inst(code, s_wait_alu_vm_vsrc(count));
          append_inst(code, s_mov_b32(126, 129));
          const auto consumer = code.size() * sizeof(uint32_t);
          append_inst(code, v_mov_b32(8, 13));
          append_inst(code, v_mov_b32(20, 13)); // Empty issue owns no vector sources.
          append_inst(code, s_endpgm());
          const auto image = waitcheck_test::make_gfx_code_object(code, machine, true);
          AmdGpuCodeObject object(image.data(), image.size());
          WaitcheckOptions options;
          options.check_counter_parity = true;
          const auto report = analyze_waitcnts(object, arch, options);
          ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
          const bool same = younger == Younger::Load || younger == Younger::FlatStore;
          const auto source = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
            return d.counter == WaitCounterKind::VmVsrc && d.producer_section_offset == producer &&
                   d.section_offset == consumer && d.reg.index == 8;
          });
          ASSERT_EQ(source != report.diagnostics.end(), !drained && count > unsigned(same))
              << diagnostic_summary(report);
          if (source != report.diagnostics.end()) {
            EXPECT_EQ(source->required_count, unsigned(same));
          }
          EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [](const auto &d) {
            return d.counter == WaitCounterKind::VmVsrc && d.reg.index == 20;
          })) << diagnostic_summary(report);
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExpertVmSourceWaitCountsYoungerRequestsInTheSameFifo) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (bool lds : {false, true}) {
      for (bool change_mask : {false, true}) {
        for (unsigned count : {0u, 1u, 2u, 7u}) {
          SCOPED_TRACE(testing::Message()
                       << arch << "/" << lds << "/" << change_mask << "/" << count);
          std::vector<uint32_t> code;
          append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
          append_inst(code, global_load_b32(22, 16)); // Older, unrelated source class.
          append_inst(code, ds_load_b32(2, 6));
          if (change_mask) {
            append_inst(code, s_mov_b32(126, 5)); // Unknown new EXEC.
          }
          if (lds) {
            append_inst(code, ds_load_b32(3, 7));
          } else {
            append_inst(code, global_load_b32(3, 20));
          }
          append_inst(code, sopp(8, 0xff83 | (count << 2)));
          append_inst(code, ds_load_b32(6, 7)); // Writes the first LDS address.
          append_inst(code, s_endpgm());
          const auto report = analyze_waitcnts(TestCodeObject(code), arch);
          ASSERT_TRUE(report.supported) << report.analysis_error;
          const unsigned required = lds ? 1 : 0;
          auto it = std::ranges::find_if(report.diagnostics, [](const auto &d) {
            return d.counter == WaitCounterKind::VmVsrc && d.reg.index == 6;
          });
          ASSERT_EQ(it != report.diagnostics.end(), count > required) << diagnostic_summary(report);
          if (it != report.diagnostics.end()) {
            EXPECT_EQ(it->required_count, required);
          }
        }
      }
    }
  }
}

TEST(WaitcheckTest, ScratchOffDoesNotReadVaddrZero) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, scratch_load_b128_off(4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, LoadcntZeroAlsoClearsVmemSourceRead) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(8, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsWrongLoadcntForNewestEvent) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(64, 1)); // leaves the newest load pending
  append_inst(program, v_mov_b32(2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 1u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsLoadcntOneForOlderEvent) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(64, 1)); // completes the older load, leaves v1 pending
  append_inst(program, v_mov_b32(2, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, LoadcntOneRetiresOnlyOlderVmemSourceRead) {
  std::vector<uint32_t> program;
  auto older = global_load_b32(0);
  older.vaddr = 8;
  auto newer = global_load_b32(1);
  newer.vaddr = 9;
  append_inst(program, older);
  append_inst(program, newer);
  append_inst(program, sopp(64, 1)); // leaves only the newer load and its source read pending
  append_inst(program, v_mov_b32(8, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsUnorderedVmemLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
}

TEST(WaitcheckTest, ReportsUnorderedImageSampleOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_sample(4));
  append_inst(program, image_sample(4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Sample);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
}

TEST(WaitcheckTest, ReportsFlatToVmemLoadOverwriteOnUnresolvedDsCounter) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, global_load_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  for (const auto &diagnostic : report.diagnostics) {
    EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Def);
    EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  }
}

TEST(WaitcheckTest, CdnaMatrixVectorSourcesAlsoCoverUnbiasedSelectors) {
  for (uint32_t selector : {128u, 384u, 258u}) {
    // global_load_dword v128, v[8:9], off. The MFMA A operand reads
    // v[128:129] even if its VGPR selector bit is missing.
    const std::vector<uint32_t> code{0xdc508000u, 0x807f0008u, 0xd3c98000u, 0x02020800u | selector};
    const auto report = analyze_waitcnts(code, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    if (selector == 258) {
      // A reads v[2:3]. The same selector 128 in C is an inline zero.
      EXPECT_TRUE(report.passed()) << diagnostic_summary(report);
      continue;
    }
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 128, 1}));
    EXPECT_EQ(report.diagnostics.front().required_count, 0u);
  }
}

TEST(WaitcheckTest, LegacyWideSourcesCanStraddleTheAccumulatorBank) {
  for (bool matrix : {false, true}) {
    for (bool crosses : {false, true}) {
      // ds_read_b32 acc0, v1 followed by a two-word FLAT address or a
      // 16-register MFMA C operand. The last in-bank tuple stops at v255.
      std::vector<uint32_t> code{0xda6c0000u, 1};
      if (matrix) {
        const uint32_t c = 256u + (crosses ? 248u : 240u);
        code.insert(code.end(), {0xd3de0040u, 256u | (258u << 9) | (c << 18)});
      } else {
        code.insert(code.end(), {0xdc500000u, crosses ? 255u : 254u});
      }
      WaitcheckKernelInfo kernel;
      kernel.code_size = code.size() * sizeof(uint32_t);
      kernel.min_vgprs = kernel.max_vgprs = kernel.max_memory_vgprs = 256;
      kernel.max_memory_acc_vgprs = 256;
      const auto arch = matrix ? rocjitsu::IsaFamily::Cdna4 : rocjitsu::IsaFamily::Cdna3;
      const auto report = analyze_waitcnts_for_kernel(TestCodeObject(code), arch, kernel);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), crosses ? 1u : 0u) << diagnostic_summary(report);
      if (crosses) {
        EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::ACC_VGPR, 0, 1}));
      }
    }
  }
}

TEST(WaitcheckTest, LegacyScalarLoadProtectsBothXnackMaskWords) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    for (uint32_t selector : {104u, 105u}) {
      // s_load_dwordx2 xnack_mask, s[0:1], 0 followed by s_mov_b32 s2, xnack_mask_{lo,hi}.
      std::vector<uint32_t> program{0xc0061a00u, 0, 0xbe820000u | selector};
      const auto report = analyze_waitcnts(program, arch);
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
      EXPECT_EQ(report.diagnostics[0].reg.index, selector);
      EXPECT_EQ(report.diagnostics[0].required_count, 0u);
      program.insert(program.end() - 1, 0xbf8cc07fu); // s_waitcnt lgkmcnt(0).
      EXPECT_TRUE(analyze_waitcnts(program, arch).passed());
    }
  }
}

TEST(WaitcheckTest, AcceptsGfx942FlatToScratchOverwriteAfterLgkmcntWaitLikeLlvm) {
  // LLVM SIInsertWaitcnts relies on same-class VMEM loads writing VGPR
  // results in order.  The lgkmcnt wait retires the older generic FLAT load's
  // possible LDS completion; no vmcnt wait is needed before the scratch load.
  std::vector<uint32_t> program{
      0xDC500000u, 0x6D00000Cu, // flat_load_dword v109, v[12:13]
      0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
      0xDC504000u, 0x6D210000u, // scratch_load_dword v109, off, s33
  };

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Cdna3And4ActiveFlatLoadsCreditBothPartialWaitCounters) {
  // Both generic FLAT loads issue VM and LGKM credits, even though each
  // lane's result completes on only one route. LLVM MC encodes the same
  // instructions on gfx942 and gfx950.
  const std::vector<uint32_t> prefix{
      0xDC500000u, 0x0000000Cu, // flat_load_dword v0, v[12:13]
      0xDC500000u, 0x0100000Eu, // flat_load_dword v1, v[14:15]
  };
  const auto check = [&](rocjitsu::IsaFamily arch, uint32_t wait) {
    auto program = prefix;
    program.insert(program.end(), {wait, 0x7E040300u, 0xBF810000u}); // v_mov v2,v0; end
    return analyze_waitcnts(program, arch);
  };
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    const auto both = check(arch, 0xBF8C0070u); // vmcnt(0) lgkmcnt(0)
    ASSERT_TRUE(both.supported && both.complete) << both.analysis_error;
    EXPECT_TRUE(both.diagnostics.empty()) << diagnostic_summary(both);

    const auto weak_vm = check(arch, 0xBF8C0071u); // vmcnt(1) lgkmcnt(0)
    ASSERT_TRUE(weak_vm.supported && weak_vm.complete) << weak_vm.analysis_error;
    ASSERT_EQ(weak_vm.diagnostics.size(), 1u) << diagnostic_summary(weak_vm);
    EXPECT_EQ(weak_vm.diagnostics.front().counter, WaitCounterKind::Load);

    const auto weak_ds = check(arch, 0xBF8C0170u); // vmcnt(0) lgkmcnt(1)
    ASSERT_TRUE(weak_ds.supported && weak_ds.complete) << weak_ds.analysis_error;
    ASSERT_EQ(weak_ds.diagnostics.size(), 1u) << diagnostic_summary(weak_ds);
    EXPECT_EQ(weak_ds.diagnostics.front().counter, WaitCounterKind::Ds);
  }
}

TEST(WaitcheckTest, LegacyUnroutedFlatCannotMakeOlderNativeLoadReadyAtCountOne) {
  for (auto arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool ds : {false, true}) {
      for (bool full_wait : {false, true}) {
        SCOPED_TRACE(ds);
        std::vector<uint32_t> program =
            ds ? std::vector<uint32_t>{0xD86C0000u, 0x00000001u}   // ds_read_b32 v0,v1
               : std::vector<uint32_t>{0xDC508000u, 0x007F0002u};  // global_load_dword v0
        program.insert(program.end(), {0xDC500000u, 0x0100000Eu}); // flat_load_dword v1
        const uint32_t weak_wait = ds ? 0xBF8C0170u : 0xBF8C0071u;
        program.insert(program.end(), {full_wait ? 0xBF8C0070u : weak_wait, 0x7E040300u,
                                       0xBF810000u}); // v_mov v2,v0; end
        const auto report = analyze_waitcnts(program, arch);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool missing = std::ranges::any_of(report.diagnostics, [&](const auto &d) {
          return d.counter == (ds ? WaitCounterKind::Ds : WaitCounterKind::Load) &&
                 d.producer_section_offset == 0 && d.section_offset == 20 &&
                 d.access == WaitcheckAccessKind::Use;
        });
        EXPECT_EQ(missing, !full_wait) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, ReportsFlatToDsLoadOverwriteOnBothPossibleFlatCounters) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, ds_load_b32(0, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
}

TEST(WaitcheckTest, ReportsDsToFlatLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, flat_load_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
}

TEST(WaitcheckTest, ReportsVmemToFlatLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, flat_load_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ReportsLoadcntBeforeImageLoadSampleOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_load(4));
  append_inst(program, image_sample(4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsLoadcntBeforeImageLoadSampleOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_load(4));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, image_sample(4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsSamplecntBeforeImageSampleLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_sample(4));
  append_inst(program, image_load(4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Sample);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsSamplecntBeforeImageSampleLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_sample(4));
  append_inst(program, sopp(66, 0)); // s_wait_samplecnt 0
  append_inst(program, image_load(4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsLoadcntAndDscntBeforeFlatLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 0u);
}

TEST(WaitcheckTest, ReportsDscntWhenOnlyLoadcntWaitsFlatLoad) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ReportsLoadcntWhenOnlyDscntWaitsFlatLoad) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, sopp(70, 0)); // s_wait_dscnt 0
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsCombinedLoadcntDscntBeforeFlatLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, flat_load_b32(0));
  append_inst(program, sopp(72, 0)); // s_wait_loadcnt_dscnt loadcnt(0), dscnt(0)
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsMissingWaitAluSaSdstBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0)); // VALU reads s102, tracking its SGPR pair.
  append_inst(program, s_mov_b32(102, 128));      // SALU writes the tracked SGPR.
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::SgprDepctr);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Depctr);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 102u);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, SaluConsumerDoesNotRequireWaitAluSaSdst) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, s_mov_b32(0, 102));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, AcceptsWaitAluSaSdstBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, s_wait_alu_sa_sdst_0());
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, AcceptsDelayAluSaluCycleBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, s_delay_alu(9)); // SALU_CYCLE_1 for the next instruction.
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, AcceptsDelayAluSkippedSaluCycleBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, s_delay_alu((3u << 4u) | (9u << 7u)));
  append_inst(program, s_mov_b32(0, 128));
  append_inst(program, s_mov_b32(1, 128));
  append_inst(program, s_mov_b32(2, 128));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, JoinedSaluDelaysCannotClearAnInterveningWrite) {
  for (bool same_deadline : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, v_add_f32_e32(0, 8, 0));
    program.push_back(0xbf068003); // s_cmp_eq_u32 s3, 0
    program.push_back(0xbfa20002); // s_cbranch_scc1 other
    append_inst(program, s_delay_alu((2u << 4u) | (9u << 7u)));
    program.push_back(0xbfa00001); // s_branch join
    // At the join there is one step left on the first arm. An immediate
    // clear on the other arm would leave the S8 write pending.
    append_inst(program, s_delay_alu(same_deadline ? (1u << 4u) | (9u << 7u) : 9u));
    append_inst(program, s_mov_b32(8, 128));
    append_inst(program, v_add_f32_e32(1, 8, 1));
    program.push_back(0xbfb00000); // s_endpgm

    const auto report = analyze_waitcnts(TestCodeObject(program), rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), same_deadline ? 0u : 1u) << diagnostic_summary(report);
    if (!same_deadline) {
      EXPECT_EQ(report.diagnostics.front().kind, WaitcheckDiagnosticKind::SgprDepctr);
      EXPECT_EQ(report.diagnostics.front().producer_section_offset, 24u);
      EXPECT_EQ(report.diagnostics.front().reg.index, 8u);
    }
  }
}

TEST(WaitcheckTest, ReportsWaitAluSaSdstAfterOnlyThreeDsNops) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, ds_nop());
  append_inst(program, ds_nop());
  append_inst(program, ds_nop());
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Depctr);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, FourDsNopsCullTrackedSgprHazardState) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, ds_nop());
  append_inst(program, ds_nop());
  append_inst(program, ds_nop());
  append_inst(program, ds_nop());
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, NonFlatVmemCullClearsTrackedSgprHazardState) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, global_load_b32(4));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ScalarMemoryCullClearsTrackedSgprHazardState) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ScratchLoadDoesNotCullTrackedSgprHazardState) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 102, 0));
  append_inst(program, s_mov_b32(102, 128));
  append_inst(program, scratch_load_b32(4));
  append_inst(program, v_add_f32_e32(1, 102, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Depctr);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 102u);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVaSdstBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0)); // VALU reads s2, tracking its SGPR pair.
  append_v_cmp_gt_u32_s2_s5_v12(program);       // VALU writes s2 as a scalar mask.
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Depctr);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 2u);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_va_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, UnrelatedSaluRegisterOperandWaitsForValuSgprWrites) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0)); // Track the s[2:3] pair.
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(readlane.succeeded());
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  append_inst(program, s_or_saveexec_b32(/*sdst=*/68, /*ssrc0=*/193)); // 193 is inline constant -1.
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, SpecialSaluRegisterOperandsWaitForValuSgprWrites) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(readlane.succeeded());
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  program.push_back(0xBEFC01EBu); // s_mov_b64 null, src_shared_base
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ImplicitSaluRegisterOperandWaitsForValuSgprWrites) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(readlane.succeeded());
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  append_inst(program, sopp(/*op=*/33, /*simm16=*/0)); // s_cbranch_scc0
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, HiddenModeRegisterOperandWaitsForValuSgprWrites) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0));
  const auto readlane =
      build_v_readlane_b32(/*sdst=*/2, /*vsrc=*/40, /*lane=*/0, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(readlane.succeeded());
  program.insert(program.end(), readlane.value().begin(), readlane.value().end());
  append_inst(program, s_setreg_imm32_b32(hwreg(/*id=*/1, /*offset=*/0, /*size=*/32), 0));
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, SaluWithoutRegisterOperandDoesNotWaitForValuSgprWrites) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0));
  append_v_cmp_gt_u32_s2_s5_v12(program);
  append_inst(program, sopp(/*op=*/0, /*simm16=*/0)); // s_nop 0
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_va_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, AcceptsWaitAluVaSdstBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0));
  append_v_cmp_gt_u32_s2_s5_v12(program);
  append_inst(program, s_wait_alu_va_sdst_0());
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, AcceptsDelayAluValuDepBeforeValuReadsTrackedSgpr) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 2, 0));
  append_v_cmp_gt_u32_s2_s5_v12(program);
  append_inst(program, s_delay_alu(1)); // VALU_DEP_1 for the next instruction.
  append_inst(program, v_add_f32_e32(1, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVaVccBeforeValuReadsTrackedVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1)); // VALU reads VCC, tracking it.
  append_inst(program, v_cmp_gt_u32_e32(5, 12));      // VALU writes VCC.
  append_inst(program, v_cndmask_b32_e32(2, 128, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Depctr);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VCC);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_va_vcc(0)"), std::string::npos);
}

TEST(WaitcheckTest, AcceptsWaitAluVaVccBeforeValuReadsTrackedVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1));
  append_inst(program, v_cmp_gt_u32_e32(5, 12));
  append_inst(program, s_wait_alu_va_vcc_0());
  append_inst(program, v_cndmask_b32_e32(2, 128, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, AcceptsDelayAluValuDepBeforeValuReadsTrackedVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1));
  append_inst(program, v_cmp_gt_u32_e32(5, 12));
  append_inst(program, s_delay_alu(1)); // VALU_DEP_1 for the next instruction.
  append_inst(program, v_cndmask_b32_e32(2, 128, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitAluSaSdstBeforeValuReadsSaluWrittenVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1)); // VALU reads VCC, tracking it.
  append_inst(program, s_cselect_b32(106));           // SALU writes vcc_lo.
  append_inst(program, v_cndmask_b32_e32(2, 128, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Depctr);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VCC);
  EXPECT_NE(report.diagnostics[0].message.find("depctr_sa_sdst(0)"), std::string::npos);
}

TEST(WaitcheckTest, AcceptsWaitAluSaSdstBeforeValuReadsSaluWrittenVcc) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1));
  append_inst(program, s_cselect_b32(106));
  append_inst(program, s_wait_alu_sa_sdst_0());
  append_inst(program, v_cndmask_b32_e32(2, 128, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, SaluVccReadClearsValuVccHazard) {
  std::vector<uint32_t> program;
  append_inst(program, v_cndmask_b32_e32(0, 128, 1));
  append_inst(program, v_cmp_gt_u32_e32(5, 12));
  append_inst(program, s_mov_b32(0, 106)); // SALU reads vcc_lo, clearing the VALU VCC hazard.
  append_inst(program, v_cndmask_b32_e32(2, 128, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ScalarVccBranchRetiresConcurrentValuSgprAndVccWrites) {
  for (uint32_t branch : {35u, 36u}) {
    std::vector<uint32_t> program;
    append_inst(program, v_add_f32_e32(0, 2, 0));       // Track s2.
    append_inst(program, v_cndmask_b32_e32(0, 128, 1)); // Track VCC.
    const auto readlane = build_v_readlane_b32(2, 40, 0, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(readlane.succeeded());
    program.insert(program.end(), readlane.value().begin(), readlane.value().end());
    append_inst(program, v_cmp_gt_u32_e32(5, 12));
    const auto jump = build_s_setpc_b64(8, rocjitsu::IsaFamily::Rdna4).value();
    auto control = program;
    control.push_back(jump);
    const auto outstanding = analyze_waitcnts(control, rocjitsu::IsaFamily::Rdna4);
    ASSERT_EQ(outstanding.diagnostics.size(), 2u) << diagnostic_summary(outstanding);
    bool sdst = false, vcc = false;
    for (const auto &diagnostic : outstanding.diagnostics) {
      sdst |= diagnostic.message.find("depctr_va_sdst(0)") != std::string::npos;
      vcc |= diagnostic.message.find("depctr_va_vcc(0)") != std::string::npos;
    }
    EXPECT_TRUE(sdst && vcc) << diagnostic_summary(outstanding);
    append_inst(program, sopp(branch, 0));
    program.push_back(jump);
    const auto drained = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    EXPECT_TRUE(drained.diagnostics.empty()) << diagnostic_summary(drained);
  }
}

// Typed operand classification must retain both selector-encoded halves and
// the fieldless VCC operands of VALU instructions, without confusing SGPRs.
TEST(WaitcheckTest, VccSelectorHalvesPreserveSaluReadAndWriteHazards) {
  for (uint32_t selector : {0u, 106u, 107u}) {
    SCOPED_TRACE(selector);
    std::vector<uint32_t> program;
    append_inst(program, v_cndmask_b32_e32(0, 128, 1));
    append_inst(program, s_cselect_b32(selector));
    append_inst(program, v_cndmask_b32_e32(2, 128, 2));
    auto written = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(written.supported);
    if (selector == 0) {
      EXPECT_TRUE(written.diagnostics.empty()) << diagnostic_summary(written);
    } else {
      ASSERT_EQ(written.diagnostics.size(), 1u) << diagnostic_summary(written);
      EXPECT_EQ(written.diagnostics[0].reg.cls, RegClass::VCC);
    }

    program.clear();
    append_inst(program, v_cndmask_b32_e32(0, 128, 1));
    append_inst(program, v_cmp_gt_u32_e32(5, 12));
    append_inst(program, s_mov_b32(4, selector));
    append_inst(program, v_cndmask_b32_e32(2, 128, 2));
    auto read = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(read.supported);
    if (selector == 0) {
      ASSERT_EQ(read.diagnostics.size(), 1u) << diagnostic_summary(read);
      EXPECT_EQ(read.diagnostics[0].reg.cls, RegClass::VCC);
    } else {
      EXPECT_TRUE(read.diagnostics.empty()) << diagnostic_summary(read);
    }
  }
}

TEST(WaitcheckTest, ExecSelectorHalvesPreserveExportOverwriteHazards) {
  for (uint32_t selector : {4u, 126u, 127u}) {
    SCOPED_TRACE(selector);
    std::vector<uint32_t> program;
    append_inst(program, export_mrt0_v0());
    append_inst(program, s_mov_b32(selector, 128));
    auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported);
    if (selector == 4) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    } else {
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Exp);
      EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::EXEC);
    }
  }
}

TEST(WaitcheckTest, ReportsMissingDscntBeforeDsLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsDscntZeroBeforeDsLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(70, 0)); // s_wait_dscnt 0
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, DscntPartialWaitCountsYoungerDsSwizzles) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(29, 4));
  append_inst(program, ds_swizzle_b32(28, 4));
  append_inst(program, ds_swizzle_b32(5, 19));
  append_inst(program, sopp(70, 2)); // s_wait_dscnt 2 retires the oldest result.
  append_inst(program, v_mov_b32(29, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsDscntMaxCountForOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_ds_loads(program, 40, 99);
  append_inst(program, v_mov_b32(40, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  expect_single_overflow_diagnostic(report, WaitCounterKind::Ds, WaitcheckAccessKind::Use,
                                    RegClass::VGPR, 0);
}

TEST(WaitcheckTest, AcceptsDscntMaxCountForOldestOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_ds_loads(program, 40, 99);
  append_inst(program, sopp(70, kOverflowRequiredCount)); // s_wait_dscnt 39
  append_inst(program, v_mov_b32(40, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, DscntMaxCountLeavesSecondOldestOverflowSizedQueuePending) {
  std::vector<uint32_t> program;
  append_ds_loads(program, 40, 99);
  append_inst(program, sopp(70, kOverflowRequiredCount)); // s_wait_dscnt 39
  append_inst(program, v_mov_b32(40, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 1u);
  EXPECT_EQ(report.diagnostics[0].required_count, kOverflowRequiredCount - 1);
}

TEST(WaitcheckTest, ReportsLoadcntMaxCountForOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_global_loads(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  expect_single_overflow_diagnostic(report, WaitCounterKind::Load, WaitcheckAccessKind::Use,
                                    RegClass::VGPR, kOverflowBaseVgpr);
}

TEST(WaitcheckTest, AcceptsLoadcntMaxCountForOldestOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_global_loads(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, sopp(64, kOverflowRequiredCount)); // s_wait_loadcnt 39
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, AcceptsStorecntOverflowSizedQueueBeforeProgramEnd) {
  std::vector<uint32_t> program;
  append_global_stores(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, s_endpgm());
  WaitcheckOptions options;
  options.max_diagnostics = 1;

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics_observed, 0u);
  EXPECT_FALSE(report.diagnostics_truncated);
}

TEST(WaitcheckTest, ReportsKmcntZeroForOverflowSizedSmemQueue) {
  std::vector<uint32_t> program;
  append_s_loads(program, kOverflowQueueSize, kOverflowKmcntBaseSgpr, kOverflowKmcntSbase);
  append_inst(program, s_mov_b32(kOverflowKmcntConsumerSgpr, kOverflowKmcntBaseSgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, kOverflowKmcntBaseSgpr);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_wait_kmcnt 0"), std::string::npos);
}

TEST(WaitcheckTest, NonzeroKmcntDoesNotRetireOldestSmemResult) {
  std::vector<uint32_t> program;
  append_s_loads(program, kOverflowQueueSize, kOverflowKmcntBaseSgpr, kOverflowKmcntSbase);
  append_inst(program, sopp(71, kOverflowRequiredCount)); // s_wait_kmcnt 39
  append_inst(program, s_mov_b32(kOverflowKmcntConsumerSgpr, kOverflowKmcntBaseSgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, KmcntZeroRetiresOverflowSizedSmemQueue) {
  std::vector<uint32_t> program;
  append_s_loads(program, kOverflowQueueSize, kOverflowKmcntBaseSgpr, kOverflowKmcntSbase);
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_mov_b32(kOverflowKmcntConsumerSgpr, kOverflowKmcntBaseSgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsSamplecntMaxCountForOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_image_samples(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  expect_single_overflow_diagnostic(report, WaitCounterKind::Sample, WaitcheckAccessKind::Use,
                                    RegClass::VGPR, kOverflowBaseVgpr);
}

TEST(WaitcheckTest, AcceptsSamplecntMaxCountForOldestOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_image_samples(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, sopp(66, kOverflowRequiredCount)); // s_wait_samplecnt 39
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, BvhcntAdmissionReleasesOldestResult) {
  std::vector<uint32_t> program;
  append_image_bvhs(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, v_mov_b32(196, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, AcceptsBvhcntMaxCountForOldestOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_image_bvhs(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, sopp(67, 6)); // Largest non-sentinel 3-bit wait value.
  append_inst(program, v_mov_b32(196, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ExpcntAdmissionReleasesOldestResult) {
  std::vector<uint32_t> program;
  append_ds_direct_loads(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, AcceptsExpcntMaxCountForOldestOverflowSizedQueue) {
  std::vector<uint32_t> program;
  append_ds_direct_loads(program, kOverflowQueueSize, kOverflowBaseVgpr);
  append_inst(program, sopp(68, 6)); // Largest non-sentinel 3-bit wait value.
  append_inst(program, v_mov_b32(kOverflowConsumerVgpr, kOverflowBaseVgpr));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVmVsrcBeforeDsSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, v_mov_b32(4, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
}

TEST(WaitcheckTest, AcceptsWaitAluVmVsrcBeforeDsSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(4, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, DscntZeroAlsoClearsDsSourceRead) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(70, 0)); // s_wait_dscnt 0
  append_inst(program, v_mov_b32(4, 10));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, VopdMovDoesNotReadUnusedVsrc1Encoding) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(0, 10));
  append_v_dual_lshlrev_b32_v17_2_v9_dual_mov_b32_v9_s11(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, BufferOffenUsesSingleVaddrRegister) {
  std::vector<uint32_t> program;
  append_inst(program, ds_load_b32(8, 10));
  append_buffer_load_b128_v32_v7_s4_offen(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna5);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVmVsrcBeforeDsStoreDataOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_store_b32(4, 0));
  append_inst(program, v_mov_b32(0, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVmVsrcBeforeDsStoreAddressOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_store_b32(4, 0));
  append_inst(program, v_mov_b32(4, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
}

TEST(WaitcheckTest, AcceptsWaitAluVmVsrcBeforeDsStoreSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_store_b32(4, 0));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(0, 1));
  append_inst(program, v_mov_b32(4, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingKmcntBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, s_mov_b32(8, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
}

TEST(WaitcheckTest, AcceptsKmcntZeroBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_mov_b32(8, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, RawStreamWaveSizeIsExplicitAndDefaultsToWave64) {
  EXPECT_EQ(waitcheck_default_wavefront_size(rocjitsu::IsaFamily::Rdna4), 32u);
  EXPECT_EQ(waitcheck_default_wavefront_size(rocjitsu::IsaFamily::Cdna5), 32u);
  EXPECT_EQ(waitcheck_default_wavefront_size(rocjitsu::IsaFamily::Cdna4), 64u);
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 16));
  append_v_div_scale_f32_v5_s2_s8_s9_s8(program);
  const auto wave64 = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
  WaitcheckOptions wave32_options;
  wave32_options.fallback_wavefront_size = 32;
  const auto wave32 = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, wave32_options);
  WaitcheckOptions invalid_options;
  invalid_options.fallback_wavefront_size = 16;
  const auto invalid = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, invalid_options);
  ASSERT_TRUE(wave64.supported && wave32.supported);
  EXPECT_EQ(wave64.diagnostics_observed, 1u) << diagnostic_summary(wave64);
  EXPECT_EQ(wave32.diagnostics_observed, 0u) << diagnostic_summary(wave32);
  EXPECT_FALSE(invalid.supported);
  EXPECT_NE(invalid.analysis_error.find("wavefront size"), std::string::npos);
}

TEST(WaitcheckTest, SymbolLessWave32FallbackGuidesIndirectCfgRecovery) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna4;
  std::vector<uint32_t> program;
  program.push_back(build_s_getpc_b64(4, arch).value());
  program.push_back(build_s_add_u32(4, 4, 255, arch).value());
  const size_t delta_word = program.size();
  program.push_back(0);
  program.push_back(build_s_addc_u32(5, 5, 128, arch).value());
  append_inst(program, s_wait_alu_sa_sdst_0());
  append_v_cmp_gt_u32_sdst_s5_v12(program, 3); // Wave64 also clobbers target s4.
  append_inst(program, s_wait_alu_va_sdst_0());
  program.push_back(build_s_setpc_b64(4, arch).value());
  program.push_back(build_s_endpgm(arch).value());
  const uint64_t target = program.size() * sizeof(uint32_t);
  program[delta_word] = static_cast<uint32_t>(target - sizeof(uint32_t));
  program.push_back(build_s_endpgm(arch).value());
  const auto image = waitcheck_test::make_gfx_symbol_less_code_object(
      program, EF_AMDGPU_MACH_AMDGCN_GFX1201, /*wave32=*/true);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_TRUE(waitcheck_kernels(object).empty());
  const auto automatic = analyze_waitcnts(object, arch);
  WaitcheckOptions wave32;
  wave32.fallback_wavefront_size = 32;
  const auto explicit32 = analyze_waitcnts(object, arch, wave32);
  ASSERT_TRUE(automatic.supported && explicit32.supported);
  EXPECT_FALSE(automatic.complete);
  EXPECT_FALSE(explicit32.complete);
  EXPECT_TRUE(automatic.diagnostics.empty()) << diagnostic_summary(automatic);
  EXPECT_TRUE(explicit32.diagnostics.empty()) << diagnostic_summary(explicit32);
}

TEST(WaitcheckTest, ExplicitEntryDecodesSymbolLessDescriptorlessTextWithoutAllocation) {
  const auto image = waitcheck_test::make_gfx_symbol_less_code_object(
      {0xbfb00000u}, EF_AMDGPU_MACH_AMDGCN_GFX1201, /*wave32=*/true);
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_TRUE(waitcheck_kernels(object).empty());
  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, 0, options);
  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete);
  EXPECT_NE(report.analysis_error.find("VGPR allocation"), std::string::npos);
  EXPECT_EQ(report.instructions_analyzed, 1u);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  const auto missing_wave = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, 0);
  EXPECT_FALSE(missing_wave.supported);
  EXPECT_NE(missing_wave.analysis_error.find("wavefront size"), std::string::npos);
  for (uint64_t entry : {2u, 4u}) {
    const auto invalid =
        analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, entry, options);
    EXPECT_FALSE(invalid.supported);
    EXPECT_NE(invalid.analysis_error.find("aligned executable text"), std::string::npos);
  }
}

TEST(WaitcheckTest, ExplicitDescriptorlessEntryAllowsUnrelatedFunctionSymbol) {
  auto image = waitcheck_test::make_gfx_function_only_code_object(
      {{"unnamed", {0xbfb00000u}}, {"helper", {0xbfb00000u}}}, EF_AMDGPU_MACH_AMDGCN_GFX1201,
      /*wave32=*/true);
  auto *header = reinterpret_cast<Elf64_Ehdr *>(image.data());
  auto *sections = reinterpret_cast<Elf64_Shdr *>(image.data() + header->e_shoff);
  auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + sections[3].sh_offset);
  symbols[2] = {}; // Keep the helper symbol at .text+4, hide the entry at .text+0.
  const AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  ASSERT_TRUE(waitcheck_kernels(object).empty());

  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  const auto selected = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, 0, options);
  EXPECT_TRUE(selected.supported) << selected.analysis_error;
  EXPECT_FALSE(selected.complete);
  EXPECT_EQ(selected.instructions_analyzed, 1u);
  EXPECT_NE(selected.analysis_error.find("VGPR allocation"), std::string::npos);
}

TEST(WaitcheckTest, ExplicitDescriptorlessEntryCannotCertifyVgprSourceAliases) {
  for (const bool waited : {false, true}) {
    SCOPED_TRACE(waited);
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(1, 2));
    if (waited) {
      append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
    }
    const uint64_t consumer = program.size() * sizeof(uint32_t);
    program.push_back(0x3e080080u | (32u << 9)); // v_lshlrev_b64 v[4:5],0,v[32:33]
    append_inst(program, sopp(64, 0));
    append_inst(program, s_endpgm());

    const auto described = analyze_gfx12_with_vgpr_allocation(
        program, EF_AMDGPU_MACH_AMDGCN_GFX1201, rocjitsu::IsaFamily::Rdna4, true, 8);
    ASSERT_TRUE(described.supported && described.complete) << described.analysis_error;
    const auto hazard = [&](const auto &d) {
      return d.counter == WaitCounterKind::Load && d.section_offset == consumer &&
             d.reg.cls == RegClass::VGPR && d.reg.index == 1;
    };
    EXPECT_EQ(std::ranges::count_if(described.diagnostics, hazard), waited ? 0 : 1)
        << diagnostic_summary(described);

    const auto stripped = waitcheck_test::make_gfx_symbol_less_code_object(
        program, EF_AMDGPU_MACH_AMDGCN_GFX1201, /*wave32=*/true);
    const AmdGpuCodeObject object(stripped.data(), stripped.size());
    WaitcheckOptions options;
    options.fallback_wavefront_size = 32;
    const auto descriptorless =
        analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna4, 0, options);
    EXPECT_TRUE(descriptorless.supported) << descriptorless.analysis_error;
    EXPECT_FALSE(descriptorless.complete);
    EXPECT_NE(descriptorless.analysis_error.find("VGPR allocation"), std::string::npos);
  }
}

TEST(WaitcheckTest, DescriptorlessCodeNeedsExplicitEntryAndWaveContract) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  const std::vector<uint32_t> code{build_s_endpgm(arch).value()};
  const auto image = waitcheck_test::make_gfx_function_only_code_object(
      {{"helper", code}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  EXPECT_TRUE(waitcheck_kernels(object).empty());

  const auto implicit = analyze_waitcnts(object, arch);
  EXPECT_TRUE(implicit.supported);
  EXPECT_FALSE(implicit.complete);
  EXPECT_NE(implicit.analysis_error.find("descriptorless"), std::string::npos);

  WaitcheckOptions wave64;
  wave64.fallback_wavefront_size = 64;
  const auto with_wave_only = analyze_waitcnts(object, arch, wave64);
  EXPECT_FALSE(with_wave_only.complete);
  const auto selected = analyze_waitcnts_for_kernel(object, arch, 0, wave64);
  EXPECT_TRUE(selected.supported) << selected.analysis_error;
  EXPECT_FALSE(selected.complete);
  EXPECT_NE(selected.analysis_error.find("VGPR allocation"), std::string::npos);

  const auto no_inventory =
      analyze_waitcnts_for_kernels(object, arch, std::span<const WaitcheckKernelInfo>{}, wave64);
  EXPECT_FALSE(no_inventory.supported);
  EXPECT_FALSE(no_inventory.complete);
  EXPECT_NE(no_inventory.analysis_error.find("no kernel descriptors"), std::string::npos);
}

TEST(WaitcheckTest, Gfx950ReportsMissingLgkmcntBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_mov_b32_s8_s4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt lgkmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx950AcceptsSWaitcntLgkmcntZeroBeforeScalarLoadUse) {
  std::vector<uint32_t> program;
  append_gfx950_s_load_dword_s4_s0(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_s_mov_b32_s8_s4(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950ReportsMissingLgkmcntBeforeDsReadUse) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_NE(report.diagnostics[0].message.find("s_waitcnt lgkmcnt(0)"), std::string::npos);
}

TEST(WaitcheckTest, Gfx950AcceptsSWaitcntLgkmcntZeroBeforeDsReadUse) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program);
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950FmoeDsOverwritesRequireOrderedLgkmWaits) {
  for (bool insert_waits : {false, true}) {
    SCOPED_TRACE(insert_waits);
    // Encodings from fMoE, with LLVM SIInsertWaitcnts' lgkmcnt(1)/lgkmcnt(0)
    // repair as the control. These are physical writes, even without a read
    // of either DS result before its destination is overwritten.
    std::vector<uint32_t> program{
        0xd9fe1140u,
        0x60000006u, // ds_read_b128 v[96:99], v6 offset:4416
        0xd9fe1180u,
        0x64000006u, // ds_read_b128 v[100:103], v6 offset:4480
    };
    if (insert_waits) {
      append_gfx950_s_waitcnt_lgkmcnt_1(program);
    }
    program.insert(program.end(), {0xd1340060u, 0x00007902u}); // v_add_u32 v96, v2, s60
    if (insert_waits) {
      append_gfx950_s_waitcnt_lgkmcnt_0(program);
    }
    program.insert(program.end(), {0xd1340064u, 0x00007902u}); // v_add_u32 v100, v2, s60

    auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    if (insert_waits) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    } else {
      ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
      for (size_t i = 0; i < report.diagnostics.size(); ++i) {
        const auto &diagnostic = report.diagnostics[i];
        EXPECT_EQ(diagnostic.counter, WaitCounterKind::Ds);
        EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Def);
        EXPECT_EQ(diagnostic.reg,
                  (RegisterRef{RegClass::VGPR, static_cast<uint16_t>(96 + 4 * i), 1}));
        EXPECT_EQ(diagnostic.producer_section_offset, 8 * i);
        EXPECT_EQ(diagnostic.section_offset, 16 + 8 * i);
        EXPECT_EQ(diagnostic.required_count, 1 - i);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx950ReportsReadAndWriteWhileDsReplacementIsPending) {
  std::vector<uint32_t> program;
  append_gfx950_v_mov_b32_v0_v2(program);   // Initialize v0.
  append_gfx950_ds_read_b32_v0_v4(program); // Start an asynchronous replacement.
  append_gfx950_v_mov_b32_v1_v0(program);   // Cannot assume the old v0 value.
  append_gfx950_v_mov_b32_v0_v2(program);   // Cannot overwrite a pending physical destination.
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program); // The load has completed.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 4u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 12u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[1].producer_section_offset, 4u);
  EXPECT_EQ(report.diagnostics[1].section_offset, 16u);
  EXPECT_EQ(report.diagnostics[1].required_count, 0u);
}

TEST(WaitcheckTest, Gfx950ReportsLiveInVgprUseWhileReplacementIsPending) {
  std::vector<uint32_t> program;
  append_gfx950_v_mov_b32_v1_v0(program);   // Read the ABI/live-in v0 value.
  append_gfx950_ds_read_b32_v0_v4(program); // Start an asynchronous replacement.
  append_gfx950_v_mov_b32_v1_v0(program);   // Cannot assume the old v0 value.
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program); // The load has completed.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 4u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 12u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Gfx950ReportsSynchronousOverwriteAndReadAfterDsRead) {
  std::vector<uint32_t> program;
  append_gfx950_ds_read_b32_v0_v4(program); // Issue an asynchronous load.
  append_gfx950_v_mov_b32_v0_v2(program);   // Overwrite its pending destination.
  append_gfx950_v_mov_b32_v1_v0(program);   // The overwrite does not retire the load.
  append_gfx950_s_waitcnt_lgkmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program); // The load has completed.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 8u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics[1].producer_section_offset, 0u);
  EXPECT_EQ(report.diagnostics[1].section_offset, 12u);
  EXPECT_EQ(report.diagnostics[1].required_count, 0u);
}

TEST(WaitcheckTest, Gfx950ReportsPendingVgprUseWithOtherInitializedRegisters) {
  std::vector<uint32_t> program;
  append_gfx950_v_mov_b32_v0_v2(program); // An unrelated initialized register.
  append_gfx950_buffer_load_dword_v1_v8_s0_offen(program);
  append_gfx950_v_mov_b32_v8_v10(program); // Another unrelated definition.
  program.push_back(0x7E040301u);          // v_mov_b32_e32 v2, v1.

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 1, 1}));
}

TEST(WaitcheckTest, ReportsKmcntBeforeScalarLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, s_load_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsKmcntBeforeScalarLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(4, 0));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_load_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsKmcntBeforeSendmsgRtnB32Use) {
  std::vector<uint32_t> program;
  append_inst(program, s_sendmsg_rtn_b32(4));
  append_inst(program, s_mov_b32(8, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 4u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsKmcntBeforeSendmsgRtnB32Use) {
  std::vector<uint32_t> program;
  append_inst(program, s_sendmsg_rtn_b32(4));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_mov_b32(8, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsKmcntBeforeSendmsgRtnB64Use) {
  std::vector<uint32_t> program;
  append_inst(program, s_sendmsg_rtn_b64(4));
  append_inst(program, s_mov_b32(8, 5));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 5u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, Vop3CompareSdstDoesNotOverlapAdjacentScalarLoadResult) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(3, 0));
  append_v_cmp_gt_u32_s2_s5_v12(program);

  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsKmcntWhenVop3CompareOverwritesLoadedScalarMask) {
  std::vector<uint32_t> program;
  append_inst(program, s_load_b32(2, 0));
  append_v_cmp_gt_u32_s2_s5_v12(program);

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 2u);
}

TEST(WaitcheckTest, ReportsKmcntBeforeSccUseAfterBarrierSignalIsfirst) {
  std::vector<uint32_t> program;
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, s_cselect_b32(1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SCC);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsKmcntBeforeSccUseAfterBarrierSignalIsfirst) {
  std::vector<uint32_t> program;
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, sopp(71, 0)); // s_wait_kmcnt 0
  append_inst(program, s_cselect_b32(1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, NamedBarrierLeaveNeedsKmcntForScc) {
  WaitcheckOptions options;
  options.fallback_wavefront_size = 32;
  options.check_counter_parity = true;
  for (bool overwrite : {false, true}) {
    SCOPED_TRACE(overwrite);
    std::array program{
        0xbf950000u,                           // s_barrier_leave
        0xbf940001u,                           // s_barrier_wait 1, no longer joined
        overwrite ? 0xbf068180u : 0x98048081u, // s_cmp_eq_u32 0, 1 or s_cselect_b32 s4, 1, 0
    };
    auto report = analyze_waitcnts(program, IsaFamily::Cdna5, options);
    ASSERT_TRUE(report.supported && report.complete);
    ASSERT_EQ(report.diagnostics.size(), 1u);
    const auto &hazard = report.diagnostics.front();
    EXPECT_EQ(hazard.producer_section_offset, 0u);
    EXPECT_EQ(hazard.section_offset, 8u);
    EXPECT_EQ(hazard.counter, WaitCounterKind::Km);
    EXPECT_EQ(hazard.reg.cls, RegClass::SCC);
    EXPECT_EQ(hazard.access, overwrite ? WaitcheckAccessKind::Def : WaitcheckAccessKind::Use);
    EXPECT_EQ(hazard.required_count, 0u);

    program[1] = 0xbfc70000u; // s_wait_kmcnt 0
    report = analyze_waitcnts(program, IsaFamily::Cdna5, options);
    EXPECT_TRUE(report.passed());
    EXPECT_EQ(report.counter_parity_exact, 1u);
  }
}

TEST(WaitcheckTest, MatchingBarrierWaitClearsSccWrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, sopp(20, 0)); // s_barrier_wait 0
  append_inst(program, s_cselect_b32(1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, DifferentBarrierWaitDoesNotClearSccWrite) {
  std::vector<uint32_t> program;
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, sopp(20, 1)); // s_barrier_wait 1
  append_inst(program, s_cselect_b32(1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SCC);
}

TEST(WaitcheckTest, ReportsSccWriteFromOtherBlockBeforeSccUse) {
  std::vector<uint32_t> program;
  append_inst(program, s_cmp_eq_u32(0, 128)); // s_cmp_eq_u32 s0, 0
  append_inst(program, sopp(33, 1));          // s_cbranch_scc0 over signal
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, s_cselect_b32(1));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Km);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SCC);
}

TEST(WaitcheckTest, BarrierWaitClearsSccWriteFromOtherBlock) {
  std::vector<uint32_t> program;
  append_inst(program, s_cmp_eq_u32(0, 128)); // s_cmp_eq_u32 s0, 0
  append_inst(program, sopp(33, 1));          // s_cbranch_scc0 over signal
  append_inst(program, s_barrier_signal_isfirst(0));
  append_inst(program, sopp(20, 0)); // s_barrier_wait 0
  append_inst(program, s_cselect_b32(1));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsMissingSamplecntBeforeImageSampleUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_sample(0));
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Sample);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsSamplecntZeroBeforeImageSampleUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_sample(0));
  append_inst(program, sopp(66, 0)); // s_wait_samplecnt 0
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsMissingSamplecntBeforeImageMsaaLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_msaa_load(0));
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Sample);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsSamplecntZeroBeforeImageMsaaLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_msaa_load(0));
  append_inst(program, sopp(66, 0)); // s_wait_samplecnt 0
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingLoadcntBeforeImageAtomicResultUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_atomic_add_uint(0));
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsLoadcntZeroBeforeImageAtomicResultUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_atomic_add_uint(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsImageAtomicWaitsBeforeImageMsaaOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_atomic_add_uint(0));
  append_inst(program, image_msaa_load(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[1].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[1].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsImageAtomicWaitsBeforeImageMsaaOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_atomic_add_uint(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, image_msaa_load(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingBvhcntBeforeImageBvhUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_bvh_intersect_ray(0));
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Bvh);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsBvhcntZeroBeforeImageBvhUse) {
  std::vector<uint32_t> program;
  append_inst(program, image_bvh_intersect_ray(0));
  append_inst(program, sopp(67, 0)); // s_wait_bvhcnt 0
  append_inst(program, v_mov_b32(4, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsBvhcntBeforeVmemOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_bvh_intersect_ray(0));
  append_inst(program, global_load_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Bvh);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsBvhcntBeforeVmemOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_bvh_intersect_ray(0));
  append_inst(program, sopp(67, 0)); // s_wait_bvhcnt 0
  append_inst(program, global_load_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsBvhcntBeforeImageSampleOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_bvh_intersect_ray(0));
  append_inst(program, image_sample(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Bvh);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ReportsLoadcntBeforeBvhOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, image_bvh_intersect_ray(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsLoadcntBeforeBvhOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, image_bvh_intersect_ray(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVmVsrcBeforeVmemStoreSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(0));
  append_inst(program, v_mov_b32(0, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, StoreSourceReadDoesNotNeedExpcnt) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(0));
  append_inst(program, v_mov_b32(1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, GlobalWbDoesNotInventMemoryDependency) {
  std::vector<uint32_t> program;
  append_inst(program, global_wb());
  append_inst(program, global_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, GlobalWbinvDoesNotInventMemoryDependency) {
  std::vector<uint32_t> program;
  append_inst(program, global_wbinv());
  append_inst(program, global_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, GlobalInvDoesNotInventMemoryDependency) {
  std::vector<uint32_t> program;
  append_inst(program, global_inv());
  append_inst(program, global_store_b32(0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, GlobalInvalidationOccupiesOrderedLoadCompletionStream) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    for (unsigned invalidations : {0u, 1u, 2u, 62u, 63u, 80u}) {
      for (unsigned threshold : {0u, 1u, 2u, 61u, 62u, 63u}) {
        SCOPED_TRACE(testing::Message()
                     << arch << " invalidations=" << invalidations << " threshold=" << threshold);
        std::vector<uint32_t> program;
        append_inst(program, global_load_b32(0));
        for (unsigned i = 0; i < invalidations; ++i) {
          append_inst(program, global_inv());
        }
        append_inst(program, sopp(64, threshold));
        append_inst(program, v_mov_b32(1, 0));
        const auto report = analyze_waitcnts(program, arch);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        const unsigned required = std::min(invalidations, 63u);
        const bool missing = threshold > required;
        ASSERT_EQ(report.diagnostics.size(), missing) << diagnostic_summary(report);
        if (missing) {
          EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);
          EXPECT_EQ(report.diagnostics.front().required_count, required);
        }
      }
    }
  }
}

TEST(WaitcheckTest, GlobalWritebackDoesNotOccupyLoadCompletionStream) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    std::vector<uint32_t> program;
    append_inst(program, global_load_b32(0));
    append_inst(program, global_wb());
    append_inst(program, sopp(64, 1));
    append_inst(program, v_mov_b32(1, 0));
    const auto report = analyze_waitcnts(program, arch);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);
    EXPECT_EQ(report.diagnostics.front().required_count, 0u);
  }
}

TEST(WaitcheckTest, IndexedLdsWritesStayOrderedAndNopsConsumeQueuePositions) {
  for (unsigned younger : {0u, 1u, 61u, 62u}) {
    std::vector<uint32_t> program;
    append_inst(program, ds_swizzle_b32(2, 1));
    append_inst(program, ds_swizzle_b32(2, 1));
    for (unsigned i = 0; i < younger; ++i) {
      append_inst(program, ds_nop());
    }
    if (younger == 1) {
      append_inst(program, sopp(70, 1));
    }
    append_inst(program, ds_swizzle_b32(3, 2));
    const auto report = analyze_gfx1250_normal(program);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [](const auto &d) {
      return d.access == WaitcheckAccessKind::Def;
    })) << diagnostic_summary(report);
    EXPECT_EQ(!report.diagnostics.empty(), younger == 0 || younger == 61)
        << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx950AdmissionReservesTheActualScalarTransferWidth) {
  for (bool doubleword : {false, true}) {
    std::vector<uint32_t> program;
    // Fourteen ordered LDS reads fit in the 15-entry legacy LGKM queue.
    for (uint32_t dst = 5; dst < 19; ++dst) {
      program.insert(program.end(), {0xd86c0000, (dst << 24) | 1}); // ds_read_b32 vdst,v1
    }
    program.insert(program.end(), {doubleword ? 0xc0060100u : 0xc0020100u, 0});
    append_inst(program, v_mov_b32(20, 5));
    const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), doubleword ? 0u : 1u) << diagnostic_summary(report);
    if (!doubleword) {
      EXPECT_EQ(report.diagnostics.front().required_count, 13u);
    }
  }
}

TEST(WaitcheckTest, MixedLgkmRetiresOnlyTheBoundedLdsFifo) {
  for (unsigned younger : {0u, 1u}) {
    std::vector<uint32_t> program{0xd86c0000, 0x05000001}; // ds_read_b32 v5,v1
    append_gfx942_s_load_dword_s4_s0(program);
    if (younger) {
      program.insert(program.end(), {0xd86c0000, 0x06000001}); // ds_read_b32 v6,v1
    }
    program.push_back(0xbf8cc17f); // lgkmcnt(1)
    append_inst(program, v_mov_b32(7, 5));
    const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), younger == 0) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, AcceptsEndpgmAfterPendingVmemStore) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(0));
  append_inst(program, s_endpgm());

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, EndpgmClearsPendingStateBeforeNextEntry) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Rdna4).value());
  append_inst(program, v_mov_b32(1, 0));

  const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.complete) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, TrapTwoIdWidthMatchesTargetGeneration) {
  for (const auto &[arch, immediate, trap_two] :
       {std::tuple{rocjitsu::IsaFamily::Rdna3, uint16_t{0x12}, false},
        std::tuple{rocjitsu::IsaFamily::Rdna3, uint16_t{0x102}, true},
        std::tuple{rocjitsu::IsaFamily::Rdna4, uint16_t{0x12}, true},
        std::tuple{rocjitsu::IsaFamily::Cdna5, uint16_t{0x12}, true}}) {
    const uint32_t word = build_s_trap(arch, immediate).value();
    auto decoder = Decoder::create(arch);
    ASSERT_NE(decoder, nullptr);
    std::unique_ptr<Instruction> inst(decode_valid(*decoder, &word));
    ASSERT_NE(inst, nullptr);
    EXPECT_EQ(is_software_trap_two(*inst, arch), trap_two);
    if (trap_two) {
      EXPECT_TRUE(is_program_path_terminator(*inst, arch));
      EXPECT_FALSE(is_program_path_terminator(*inst, arch, /*assume_trap_two_aborts=*/false));
    }
  }
}

TEST(WaitcheckTest, TrapTwoAtSizedFunctionZeroGap) {
  for (const auto &[arch, mach] :
       {std::pair{rocjitsu::IsaFamily::Cdna3, EF_AMDGPU_MACH_AMDGCN_GFX942},
        std::pair{rocjitsu::IsaFamily::Cdna4, EF_AMDGPU_MACH_AMDGCN_GFX950},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1150},
        std::pair{rocjitsu::IsaFamily::Rdna3_5, EF_AMDGPU_MACH_AMDGCN_GFX1151}}) {
    const std::vector<uint32_t> trapping{build_s_trap(arch, 2).value()};
    const std::vector<uint32_t> padding(4, 0u);
    const std::vector<uint32_t> next{build_s_endpgm(arch).value()};
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"trapping", trapping}, {"padding", padding}, {"next", next}}, mach);
    auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
    auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
    auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
    symbols[3] = {}; // The zero span has no kernel descriptor or function symbol.
    symbols[4] = {};
    AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const auto report = analyze_waitcnts(object, arch);
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.kernels_analyzed, 2u);
    // CDNA3/4 decode the zero words as V_CNDMASK_B32. On gfx115x
    // the first word in the sized alignment gap cannot be decoded.
    EXPECT_EQ(report.instructions_analyzed,
              arch == rocjitsu::IsaFamily::Cdna3 || arch == rocjitsu::IsaFamily::Cdna4 ? 7u : 2u);
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, ZeroPaddingAfterResumableTrapUsesVgprZero) {
  for (const auto &[arch, mach] :
       {std::pair{rocjitsu::IsaFamily::Cdna3, EF_AMDGPU_MACH_AMDGCN_GFX942},
        std::pair{rocjitsu::IsaFamily::Cdna4, EF_AMDGPU_MACH_AMDGCN_GFX950}}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << "machine=" << mach << " waited=" << waited);
      const std::vector<uint32_t> words{
          0xdc508000u, 0x007f0002u,           // global_load_dword v0, v[2:3], off
          waited ? 0xbf8c0f70u : 0xbf800000u, // s_waitcnt vmcnt(0) or s_nop 0
          build_s_trap(arch, 2).value(),      // s_trap 2
          0u};                                // v_cndmask_b32 v0, s0, v0, vcc
      auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
          {{"first", words}, {"next", {build_s_endpgm(arch).value()}}}, mach);
      auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
      auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
      auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
      symbols[2].st_size -= sizeof(uint32_t); // Leave the zero word outside both functions.
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u) << diagnostic_summary(report);
      if (!waited) {
        const auto &d = report.diagnostics.front();
        EXPECT_EQ(d.producer_section_offset, 0u);
        EXPECT_EQ(d.section_offset, 16u);
        EXPECT_EQ(d.counter, WaitCounterKind::Load);
        EXPECT_EQ(d.access, WaitcheckAccessKind::Use);
        EXPECT_EQ(d.reg, (RegisterRef{RegClass::VGPR, 0, 1}));
        EXPECT_EQ(d.required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, ExceptionReturnsCannotCreditAFallthroughWait) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (bool bypass : {false, true}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << bypass);
      std::vector<uint32_t> program;
      append_inst(program, global_load_b32(0, 8));
      if (bypass) {
        program.push_back(0xbfa00001); // s_branch past the exception return
      }
      program.push_back(0xbe804a00); // s_rfe_b64 / s_rfe_i64 s[0:1]
      program.push_back(0xbfc00000); // s_wait_loadcnt 0
      append_inst(program, v_mov_b32(1, 0));
      append_inst(program, s_endpgm());
      const auto image = waitcheck_test::make_gfx_code_object(program, machine, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, arch);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.complete, bypass) << report.analysis_error;
      EXPECT_EQ(report.instructions_analyzed, bypass ? 5u : 2u);
      if (bypass) {
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      } else {
        EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
      }
    }
  }
}

TEST(WaitcheckTest, SharedCfgDefaultKeepsTrapTwoTerminal) {
  constexpr auto arch = rocjitsu::IsaFamily::Rdna3;
  std::vector<uint32_t> words{build_s_trap(arch, 2).value()};
  append_gfx1100_v_mov_b32_v1_v0(words);
  words.push_back(build_s_endpgm(arch).value());
  const TestCodeObject object(words);
  auto decoder = Decoder::create(arch);
  ASSERT_NE(decoder, nullptr);
  const std::array<uint64_t, 1> entries{0};
  const auto ordinary =
      BasicBlock::build_cfg(object, *decoder, arch, {.entries = entries, .wave_size = 32});
  ASSERT_TRUE(ordinary.succeeded());
  ASSERT_EQ(ordinary.value().size(), 1u);
  EXPECT_EQ(ordinary.value().front()->num_instructions(), 1u);

  const auto resumable = BasicBlock::build_cfg(
      object, *decoder, arch, {.entries = entries, .wave_size = 32, .trap_two_may_resume = true});
  ASSERT_TRUE(resumable.succeeded());
  EXPECT_TRUE(std::ranges::any_of(resumable.value(),
                                  [](const auto &block) { return block->start_offset() == 4; }));
}

TEST(WaitcheckTest, ExecutableZeroGapAfterSizedTrapRetainsPendingLoad) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  constexpr auto machine = EF_AMDGPU_MACH_AMDGCN_GFX942;
  for (unsigned trap_id : {2u, 3u}) {
    for (bool sized_gap : {false, true}) {
      SCOPED_TRACE(testing::Message() << "trap=" << trap_id << " sized=" << sized_gap);
      const std::vector<uint32_t> first{0xdc508000u, 0x047f0002u,
                                        build_s_trap(arch, trap_id).value()};
      const std::vector<uint32_t> zero_words(4, 0u);
      const std::vector<uint32_t> second{0x7e0a0304u, build_s_endpgm(arch).value()};
      auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
          {{"first", first}, {"padding", zero_words}, {"second", second}}, machine);
      auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
      auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
      auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
      symbols[3] = {};
      symbols[4] = {};
      if (!sized_gap) {
        symbols[2].st_size += zero_words.size() * sizeof(uint32_t);
      }
      AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics.front().producer_section_offset, 0u);
      EXPECT_EQ(report.diagnostics.front().section_offset, 28u);
      EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Load);

      WaitcheckOptions options;
      options.assume_trap_two_aborts = true;
      EXPECT_FALSE(analyze_waitcnts(first, arch, options).complete);
      const auto scoped = analyze_waitcnts_for_kernel(object, arch, 0, options);
      ASSERT_TRUE(scoped.supported && scoped.complete) << scoped.analysis_error;
      EXPECT_EQ(scoped.kernels_analyzed, 1u);
      EXPECT_EQ(scoped.diagnostics_observed, trap_id == 2 ? 0u : 1u);
      EXPECT_EQ(scoped.instructions_analyzed, trap_id == 2 ? 2u : report.instructions_analyzed);
    }
  }
}

TEST(WaitcheckTest, TerminatingTrapTwoKeepsBranchAroundTrap) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  const std::vector<uint32_t> words{0xdc508000u,
                                    0x047f0002u, // global_load_dword v4, v[2:3], off
                                    0xbf068000u, // s_cmp_eq_u32 s0, 0
                                    0xbf850001u, // s_cbranch_scc1 +1
                                    build_s_trap(arch, 2).value(),
                                    0x7e0a0304u, // v_mov_b32 v5, v4
                                    build_s_endpgm(arch).value()};
  const auto image = waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX942);
  AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.assume_trap_two_aborts = true;
  const auto report = analyze_waitcnts(object, arch, options);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().producer_section_offset, 0u);
  EXPECT_EQ(report.diagnostics.front().section_offset, 20u);
}

TEST(WaitcheckTest, AcceptsStorecntBeforeEndpgmAfterVmemStore) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(0));
  append_inst(program, sopp(65, 0)); // s_wait_storecnt 0
  append_inst(program, s_endpgm());

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, AcceptsWaitAluVmVsrcBeforeVmemStoreSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(0));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(0, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitAluVmVsrcBeforeImageStoreSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_store_b32(0));
  append_inst(program, v_mov_b32(0, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  EXPECT_EQ(report.memory_events_tracked, 2u);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, AcceptsWaitAluVmVsrcBeforeImageStoreSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, image_store_b32(0));
  append_inst(program, s_wait_alu_vm_vsrc_0());
  append_inst(program, v_mov_b32(0, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingExpcntBeforeDsParamLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, ds_param_load(1));
  append_inst(program, v_mov_b32(2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Exp);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 1u);
}

TEST(WaitcheckTest, ReportsMissingWaitVmVsrcBeforeDsParamLoadSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0)); // uses v8 as the vector offset.
  append_inst(program, ds_param_load_with_waits(8, 15, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VmVsrc);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 8u);
}

TEST(WaitcheckTest, AcceptsDsParamLoadWaitVmVsrcBeforeSourceOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0)); // uses v8 as the vector offset.
  append_inst(program, ds_param_load_with_waits(8, 15, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitVaVdstBeforeDsParamLoadAfterImmediateValuRead) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, ds_param_load_with_waits(1, 15, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].kind, WaitcheckDiagnosticKind::VaVdst);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VaVdst);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 1u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsWaitVaVdstZeroBeforeDsParamLoadAfterImmediateValuRead) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, ds_param_load_with_waits(1, 0, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingWaitVaVdstWithOneInterveningValu) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, v_add_f32_e32(2, 258, 2));
  append_inst(program, ds_param_load_with_waits(1, 15, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VaVdst);
  EXPECT_EQ(report.diagnostics[0].required_count, 1u);
}

TEST(WaitcheckTest, AcceptsWaitVaVdstOneWithOneInterveningValu) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, v_add_f32_e32(2, 258, 2));
  append_inst(program, ds_param_load_with_waits(1, 1, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsWaitVaVdstZeroForTransMixedDsParamLoadHazard) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, v_sqrt_f32(2, 2));
  append_inst(program, v_add_f32_e32(3, 258, 2));
  append_inst(program, ds_param_load_with_waits(1, 1, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::VaVdst);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsWaitVaVdstZeroForTransMixedDsParamLoadHazard) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, v_sqrt_f32(2, 2));
  append_inst(program, v_add_f32_e32(3, 258, 2));
  append_inst(program, ds_param_load_with_waits(1, 0, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, VaVdstProducerWitnessConvergesAcrossInterlockingBackedges) {
  for (auto [arch, mach] : {std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250},
                            std::pair{rocjitsu::IsaFamily::Rdna4, EF_AMDGPU_MACH_AMDGCN_GFX1201}}) {
    for (uint32_t mode : {0u, 2u}) {
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), mode));
      code.insert(code.end(), {
                                  0xbfa10001, //           s_cbranch_scc0 block2
                                  0xbfa10002, // block1:   s_cbranch_scc0 writer_a
                                  0xbfa00000, // block2:   s_branch block3
                                  0xbfa1fffd, // block3:   s_cbranch_scc0 block1
                                  0x7e000280, // writer_a: v_mov_b32 v0, 0
                                  0xbfa1fffd, //           s_cbranch_scc0 block3
                                  0x7e000281, // writer_b: v_mov_b32 v0, 1
                                  0xbfa1fff9, //           s_cbranch_scc0 block1
                                  0xbfb00000, //           s_endpgm
                              });
      const auto image = waitcheck_test::make_gfx_code_object(code, mach, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, arch);
      EXPECT_TRUE(report.complete && report.supported) << report.analysis_error;
      EXPECT_TRUE(report.diagnostics.empty());
    }
  }
}

TEST(WaitcheckTest, VaVdstJoinKeepsTransExpiryAndTheYoungOrdinaryProducer) {
  for (const unsigned trans_age : {13u, 14u}) {
    for (const unsigned count : {0u, 1u, 2u, 15u}) {
      SCOPED_TRACE(testing::Message() << "TRANS age " << trans_age << ", embedded wait " << count);
      std::vector<uint32_t> code;
      append_inst(code, s_setreg_imm32_b32(hwreg(26, 0, 2), 2));
      // The fallthrough producer requires a zero wait until it ages out.
      append_inst(code, sopp(33, trans_age + 2)); // s_cbranch_scc0 to ordinary
      const size_t trans_pc = code.size() * sizeof(uint32_t);
      append_inst(code, v_sqrt_f32(1, 1));
      for (unsigned i = 0; i < trans_age; ++i) {
        append_inst(code, v_add_f32_e32(8, 264, 8));
      }
      append_inst(code, sopp(32, 1)); // s_branch to join
      const size_t ordinary_pc = code.size() * sizeof(uint32_t);
      append_inst(code, v_add_f32_e32(1, 257, 1));
      // After this issue only the age-13 TRANS can still need zero.
      append_inst(code, v_add_f32_e32(8, 264, 8));
      const size_t consumer_pc = code.size() * sizeof(uint32_t);
      append_inst(code, ds_param_load_with_waits(1, count, 1));
      append_inst(code, s_endpgm());
      const TestCodeObject object(code);
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4, options);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      const bool trans_live = trans_age == 13;
      const unsigned required = trans_live ? 0 : 1;
      const auto missing = std::ranges::find_if(report.diagnostics, [&](const auto &d) {
        return d.counter == WaitCounterKind::VaVdst && d.section_offset == consumer_pc;
      });
      if (count <= required) {
        EXPECT_EQ(missing, report.diagnostics.end()) << diagnostic_summary(report);
      } else {
        ASSERT_NE(missing, report.diagnostics.end()) << diagnostic_summary(report);
        EXPECT_EQ(missing->required_count, required);
        EXPECT_EQ(missing->producer_section_offset, trans_live ? trans_pc : ordinary_pc);
      }
      if (count < 15) {
        EXPECT_EQ(report.counter_parity_exact, count == required ? 1u : 0u);
      }
    }
  }
}

TEST(WaitcheckTest, AcceptsWaitVaVdstFifteenAfterVmemExpiry) {
  std::vector<uint32_t> program;
  append_inst(program, v_add_f32_e32(0, 257, 1)); // VALU reads v1.
  append_inst(program, global_load_b32(4));
  append_inst(program, ds_param_load_with_waits(1, 15, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReportsMissingExpcntBeforeDsDirectLoadOverwrite) {
  std::vector<uint32_t> program;
  append_inst(program, ds_direct_load(1));
  append_inst(program, v_mov_b32(1, 4));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Exp);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 1u);
}

TEST(WaitcheckTest, AcceptsExpcntBeforeDsDirectLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, ds_direct_load(1));
  append_inst(program, sopp(68, 0)); // s_wait_expcnt 0
  append_inst(program, v_mov_b32(2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, AcceptsVinterpWaitExpBeforeDsDirectLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, ds_direct_load(1));
  append_inst(program, v_interp_p10_f32(2, 1, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsVinterpWaitExpOneLeavesNewestDsDirectLoadPending) {
  std::vector<uint32_t> program;
  append_inst(program, ds_direct_load(1));
  append_inst(program, ds_direct_load(2));
  append_inst(program, v_interp_p10_f32(3, 2, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Exp);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 2u);
  EXPECT_EQ(report.diagnostics[0].required_count, 0u);
}

TEST(WaitcheckTest, AcceptsVinterpWaitExpOneForOlderDsDirectLoad) {
  std::vector<uint32_t> program;
  append_inst(program, ds_direct_load(1));
  append_inst(program, ds_direct_load(2));
  append_inst(program, v_interp_p10_f32(3, 1, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ReportsMissingExpcntBeforeExecOverwriteAfterExport) {
  std::vector<uint32_t> program;
  append_inst(program, export_mrt0_v0());
  append_inst(program, s_mov_b64_exec_from_s0());

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Exp);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::EXEC);
}

TEST(WaitcheckTest, ExportTracksOnlyEnabledVectorChannels) {
  for (bool enabled_v0 : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, rdna4::build_vexport({.en = 1,
                                               .tgt = 0,
                                               .vsrc0 = static_cast<uint8_t>(enabled_v0 ? 0 : 1),
                                               .vsrc1 = static_cast<uint8_t>(enabled_v0 ? 2 : 0)}));
    program.insert(program.end(), {0xd7610000u, 0x02010000u}); // v_writelane_b32 v0,s0,0.
    const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    const bool hazard = std::ranges::any_of(report.diagnostics, [](const auto &row) {
      return row.counter == WaitCounterKind::Exp && row.reg.cls == RegClass::VGPR &&
             row.reg.index == 0 && row.access == WaitcheckAccessKind::Def;
    });
    EXPECT_EQ(hazard, enabled_v0) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, EmptyExecDoneAndPositionExportsKeepOnlyExecSourceLock) {
  for (const auto &[target, done] :
       {std::pair<uint8_t, uint8_t>{0, 1}, std::pair<uint8_t, uint8_t>{12, 0}}) {
    std::vector<uint32_t> program{0xbefe0180u}; // s_mov_b64 exec, 0.
    append_inst(program, rdna4::build_vexport({.en = 1, .tgt = target, .done = done, .vsrc0 = 0}));
    program.insert(program.end(), {0xd7610000u, 0x02010000u}); // v_writelane_b32 v0,s0,0.
    program.push_back(0xbefe0181u);                            // s_mov_b64 exec, 1.
    const auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_FALSE(std::ranges::any_of(report.diagnostics, [](const auto &row) {
      return row.counter == WaitCounterKind::Exp && row.reg.cls == RegClass::VGPR;
    })) << diagnostic_summary(report);
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &row) {
      return row.counter == WaitCounterKind::Exp && row.reg.cls == RegClass::EXEC;
    })) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, EmptyExecSkipsNonDoneNonPositionShaderExports) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    for (const uint8_t target : {0u, 12u}) {
      for (const uint8_t done : {0u, 1u}) {
        SCOPED_TRACE(testing::Message()
                     << static_cast<unsigned>(arch) << " target=" << static_cast<unsigned>(target)
                     << " done=" << static_cast<unsigned>(done));
        std::vector<uint32_t> program{0xbefe0180u}; // s_mov_b64 exec, 0
        if (arch == rocjitsu::IsaFamily::Rdna4) {
          append_inst(program,
                      rdna4::build_vexport({.en = 1, .tgt = target, .done = done, .vsrc0 = 0}));
        } else if (arch == rocjitsu::IsaFamily::Rdna3_5) {
          append_inst(program,
                      rdna3_5::build_exp({.en = 1, .tgt = target, .done = done, .vsrc0 = 0}));
        } else {
          append_inst(program,
                      rdna3::build_exp({.en = 1, .tgt = target, .done = done, .vsrc0 = 0}));
        }
        program.push_back(0xbefe0181u); // s_mov_b64 exec, 1

        const auto report = analyze_waitcnts(program, arch);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        EXPECT_EQ(report.diagnostics.size(), done || target == 12 ? 1u : 0u)
            << diagnostic_summary(report);
        if (done || target == 12) {
          EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Exp);
          EXPECT_EQ(report.diagnostics.front().reg.cls, RegClass::EXEC);
        }
      }
    }
  }
}

TEST(WaitcheckTest, ExportExecSkipRequiresProofOnEveryIncomingPath) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    const auto export_words = arch == rocjitsu::IsaFamily::Rdna4
                                  ? rdna4::build_vexport({.en = 1, .tgt = 0, .vsrc0 = 0})
                                  : rdna3::build_exp({.en = 1, .tgt = 0, .vsrc0 = 0});
    std::vector<uint32_t> unknown_write{0xbefe0180u, 0xbefe0100u};
    append_inst(unknown_write, export_words);
    unknown_write.push_back(0xbefe0181u);
    const auto unknown = analyze_waitcnts(unknown_write, arch);
    ASSERT_TRUE(unknown.supported) << unknown.analysis_error;
    ASSERT_EQ(unknown.diagnostics.size(), 1u) << diagnostic_summary(unknown);
    EXPECT_EQ(unknown.diagnostics.front().counter, WaitCounterKind::Exp);

    std::vector<uint32_t> bypass;
    append_inst(bypass, s_cmp_eq_u32(0, 129)); // dynamic compare s0 == 1
    append_inst(bypass, sopp(34, 1));          // branch skips EXEC=0
    bypass.push_back(0xbefe0180u);
    append_inst(bypass, export_words);
    bypass.push_back(0xbefe0181u);
    const uint32_t machine = arch == rocjitsu::IsaFamily::Rdna3     ? EF_AMDGPU_MACH_AMDGCN_GFX1100
                             : arch == rocjitsu::IsaFamily::Rdna3_5 ? EF_AMDGPU_MACH_AMDGCN_GFX1150
                                                                    : EF_AMDGPU_MACH_AMDGCN_GFX1201;
    const auto image = waitcheck_test::make_gfx_code_object(bypass, machine, /*wave32=*/true);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto merged = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(merged.supported) << merged.analysis_error;
    ASSERT_EQ(merged.diagnostics.size(), 1u) << diagnostic_summary(merged);
    EXPECT_EQ(merged.diagnostics.front().counter, WaitCounterKind::Exp);
  }
}

TEST(WaitcheckTest, Wave64LowExecZeroDoesNotSkipNonDoneExport) {
  for (auto arch :
       {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5, rocjitsu::IsaFamily::Rdna4}) {
    SCOPED_TRACE(static_cast<unsigned>(arch));
    std::vector<uint32_t> program{0xbefe01c1u, 0xbefe0080u}; // EXEC=-1; EXEC_LO=0
    if (arch == rocjitsu::IsaFamily::Rdna4) {
      append_inst(program, rdna4::build_vexport({.en = 1, .tgt = 0, .vsrc0 = 0}));
    } else if (arch == rocjitsu::IsaFamily::Rdna3_5) {
      append_inst(program, rdna3_5::build_exp({.en = 1, .tgt = 0, .vsrc0 = 0}));
    } else {
      append_inst(program, rdna3::build_exp({.en = 1, .tgt = 0, .vsrc0 = 0}));
    }
    program.push_back(0xbefe0181u); // overwrite both EXEC halves
    const uint32_t machine = arch == rocjitsu::IsaFamily::Rdna3     ? EF_AMDGPU_MACH_AMDGCN_GFX1100
                             : arch == rocjitsu::IsaFamily::Rdna3_5 ? EF_AMDGPU_MACH_AMDGCN_GFX1150
                                                                    : EF_AMDGPU_MACH_AMDGCN_GFX1201;
    const auto image = waitcheck_test::make_gfx_code_object(program, machine, /*wave32=*/false);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Exp);
    EXPECT_EQ(report.diagnostics.front().reg.cls, RegClass::EXEC);
  }
}

TEST(WaitcheckTest, AcceptsExpcntZeroBeforeExecOverwriteAfterExport) {
  std::vector<uint32_t> program;
  append_inst(program, export_mrt0_v0());
  append_inst(program, sopp(68, 0)); // s_wait_expcnt 0
  append_inst(program, s_mov_b64_exec_from_s0());

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, CombinedLoadcntDscntWaitsBothCounters) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, ds_load_b32(1, 4));
  append_inst(program, sopp(72, 0)); // s_wait_loadcnt_dscnt loadcnt(0), dscnt(0)
  append_inst(program, v_mov_b32(2, 0));
  append_inst(program, v_mov_b32(3, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, CombinedLoadcntDscntLeavesNewestLoadPending) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, ds_load_b32(2, 4));
  append_inst(program, sopp(72, 0x100)); // loadcnt(1), dscnt(0)
  append_inst(program, v_mov_b32(3, 1));
  append_inst(program, v_mov_b32(4, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 1u);
}

TEST(WaitcheckTest, CombinedStorecntDscntWaitsBothCounters) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(10));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(73, 0)); // s_wait_storecnt_dscnt storecnt(0), dscnt(0)
  append_inst(program, v_mov_b32(2, 0));
  append_inst(program, s_endpgm());

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, CombinedStorecntDscntLeavesStorePending) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(10));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(73, 0x100)); // storecnt(1), dscnt(0)
  append_inst(program, v_mov_b32(2, 0));
  append_inst(program, s_endpgm());

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, CombinedStorecntDscntLeavesDsPending) {
  std::vector<uint32_t> program;
  append_inst(program, global_store_b32(10));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(73, 1)); // storecnt(0), dscnt(1)
  append_inst(program, v_mov_b32(2, 0));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, CombinedLoadcntDscntDecodesSixBitFields) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, ds_load_b32(1, 4));
  append_inst(program, sopp(72, 0x3F01)); // loadcnt(63), dscnt(1)
  append_inst(program, v_mov_b32(2, 0));
  append_inst(program, v_mov_b32(3, 1));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
  EXPECT_EQ(report.diagnostics[1].counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics[1].reg.index, 1u);
}

TEST(WaitcheckTest, ReportsOverwriteBeforeLoadCompletes) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, v_mov_b32(0, 2));

  auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ObjectAnalysisIgnoresUnreachableSkippedUse) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(32, 1)); // s_branch over the next instruction
  append_inst(program, v_mov_b32(1, 0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(2, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, Gfx950KernelAnalysisIgnoresHazardInUnreachableBlock) {
  const std::vector<uint32_t> program{
      0xBF820004u,              // 0x00: s_branch to s_endpgm.
      0xC00E0A00u, 0x00000050u, // 0x04: dead s_load_dwordx8 s[40:47], s[0:1], 0x50.
      0xC0020B40u, 0x0000008Cu, // 0x0c: dead s_load_dword s45, s[0:1], 0x8c.
      0xBF810000u,              // 0x14: s_endpgm.
  };
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"dead_block", program}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  EXPECT_EQ(report.instructions_analyzed, 2u);
  EXPECT_EQ(report.memory_events_tracked, 0u);
}

TEST(WaitcheckTest, Gfx950KernelAnalysisAttributesRank1HazardToReachableProducer) {
  const std::vector<uint32_t> program{
      0xBF068205u,              // 0x00: s_cmp_eq_u32 s5, 2.
      0xBF850003u,              // 0x04: s_cbranch_scc1 to the alternate path.
      0xC00E0A00u, 0x00000050u, // 0x08: fallthrough s_load_dwordx8 s[40:47].
      0xBF820004u,              // 0x10: s_branch to the join.
      0xC00E0A00u, 0x00000050u, // 0x14: reachable s_load_dwordx8 s[40:47].
      0xC0020B40u, 0x0000008Cu, // 0x1c: s_load_dword s45 overlaps the reachable load.
      0xBF8CC07Fu,              // 0x24: s_waitcnt lgkmcnt(0).
      0xBF810000u,              // 0x28: s_endpgm.
  };
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"rank1_branch", program}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());

  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::SGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 45u);
  EXPECT_EQ(report.diagnostics[0].producer_section_offset, 0x14u);
  EXPECT_EQ(report.diagnostics[0].section_offset, 0x1cu);
}

TEST(WaitcheckTest, ObjectAnalysisReportsPathThatSkipsWaitAtJoin) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(33, 1)); // s_cbranch_scc0 over the wait
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0 on fallthrough only
  append_inst(program, v_mov_b32(1, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ScratchVectorAddressZeroDependsOnEnableBit) {
  for (auto arch : {rocjitsu::IsaFamily::Rdna3, rocjitsu::IsaFamily::Rdna3_5,
                    rocjitsu::IsaFamily::Rdna4, rocjitsu::IsaFamily::Cdna5}) {
    const bool legacy = arch == rocjitsu::IsaFamily::Rdna3 || arch == rocjitsu::IsaFamily::Rdna3_5;
    for (bool enabled : {false, true}) {
      SCOPED_TRACE(arch);
      SCOPED_TRACE(enabled);
      std::vector<uint32_t> words = legacy
                                        ? std::vector<uint32_t>{0xdc510000, 0x007c0000, 0xdc550010,
                                                                enabled ? 0x10fc0000u : 0x107c0000u}
                                        : std::vector<uint32_t>{0xed05007c,
                                                                0x00000000,
                                                                0x00000000,
                                                                0xed05007c,
                                                                enabled ? 0x00020010u : 0x00000010u,
                                                                0x00001000};
      const auto result = analyze_waitcnts(words, arch);
      ASSERT_TRUE(result.supported) << result.analysis_error;
      EXPECT_EQ(std::ranges::any_of(result.diagnostics,
                                    [](const WaitcheckDiagnostic &diagnostic) {
                                      return diagnostic.access == WaitcheckAccessKind::Use &&
                                             diagnostic.reg == (RegisterRef{RegClass::VGPR, 0, 1});
                                    }),
                enabled)
          << diagnostic_summary(result);
    }
  }
}

TEST(WaitcheckTest, RelativeVgprUseRespectsPendingLoadOnLoopEntry) {
  for (const bool drained : {false, true}) {
    for (const bool known_offset : {false, true}) {
      SCOPED_TRACE(drained);
      SCOPED_TRACE(known_offset);
      std::vector<uint32_t> program{
          known_offset ? 0xbe810083u : 0xbe810002u, // s_mov_b32 s1, 3 or s2
          0xdc520000u,
          0x047c0000u,                         // global_load_b32 v4, v[0:1], off
          0xbfa00002u,                         // s_branch to the loop header
          0x81018401u,                         // s_add_i32 s1, s1, 4
          0xbfa00000u,                         // s_branch to the loop header
          0x817dc301u,                         // s_add_i32 m0, s1, -3
          0x7e0e8700u,                         // v_movrels_b32_e32 v7, v0
          drained ? 0xbf8903f7u : 0xbf800000u, // s_waitcnt vmcnt(0) or s_nop 0
          0xbfa2fffau,                         // s_cbranch_scc1 to the backedge
          0xbfb00000u,                         // s_endpgm
      };
      const auto image = rocjitsu::waitcheck_test::make_gfx_code_object(
          program, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto result = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
      ASSERT_TRUE(result.supported) << result.analysis_error;
      EXPECT_EQ(std::ranges::any_of(result.diagnostics,
                                    [](const WaitcheckDiagnostic &diagnostic) {
                                      return diagnostic.instruction.starts_with("v_movrels");
                                    }),
                !drained || !known_offset)
          << diagnostic_summary(result);
    }
  }
}

TEST(WaitcheckTest, Gfx942FlatScratchWordsStayDistinctWithoutADescriptor) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  const auto check = [&](std::initializer_list<uint32_t> consumer, bool reads_high) {
    // s_load_dword flat_scratch_hi, s[0:1], 0
    std::vector<uint32_t> program{0xc00219c0, 0};
    program.insert(program.end(), consumer);
    const auto report = analyze_waitcnts(program, arch);
    ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), reads_high ? 1u : 0u) << diagnostic_summary(report);
    if (reads_high) {
      EXPECT_EQ(report.diagnostics.front().reg.cls, RegClass::FLAT_SCRATCH);
      EXPECT_EQ(report.diagnostics.front().reg.index, 1);
      EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
    }
  };
  check({build_sop1_encoding(arch, 0, 8, 102).value()}, false); // flat_scratch_lo
  check({build_sop1_encoding(arch, 0, 8, 103).value()}, true);  // flat_scratch_hi
  check({0xdc504000, 0x01030000}, true);                        // scratch_load_dword v1, off, s3
  check({0xdc500000, 0x01000004}, true);  // flat_load_dword v1, v[4:5] can select private memory.
  check({0xdc508000, 0x017f0004}, false); // global_load_dword v1, v[4:5], off
}

TEST(WaitcheckTest, Gfx950FlatScratchResultsReachScalarAndMemoryConsumers) {
  for (bool memory : {false, true}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << memory << '/' << waited);
      std::vector<uint32_t> code{0xc0061980, 0}; // s_load_dwordx2 flat_scratch, s[0:1], 0
      if (waited) {
        code.push_back(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
      }
      if (memory) {
        code.insert(code.end(), {0xdc504000, 0x01030000}); // scratch_load_dword v1, off, s3
      } else {
        code.push_back(0xbe840166); // s_mov_b64 s[4:5], flat_scratch
      }
      code.push_back(0xbf810000);
      const auto image = waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX950);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna4);
      ASSERT_TRUE(report.complete && report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), waited ? 0u : 1u) << diagnostic_summary(report);
      if (!waited) {
        // This fixture allocates 48 SGPRs, placing FLAT_SCRATCH at s[42:43].
        EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::SGPR, 42, 1}));
        EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Ds);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx9ScalarSourcesAndRepeatedPredicatesUseTheRoundedAllocation) {
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna3, EF_AMDGPU_MACH_AMDGCN_GFX942},
        std::pair{rocjitsu::IsaFamily::Cdna4, EF_AMDGPU_MACH_AMDGCN_GFX950}}) {
    const auto check = [&](const std::vector<uint32_t> &code, bool small, bool merged, bool large) {
      const auto image = waitcheck_test::make_gfx_code_object(code, machine);
      const AmdGpuCodeObject object(image.data(), image.size());
      // Encode 56 SGPRs. Both targets allocate the whole block through s63.
      amdhsa::kernel_descriptor_t kd{};
      RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1,
                         amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 56 / 8 - 1);
      const auto rounded = waitcheck_kernel_from_descriptor("", 0, 0, 0, arch, kd).min_sgprs;
      ASSERT_EQ(rounded, 64u);
      for (const auto &[min_count, max_count, hazard] :
           {std::tuple{rounded, rounded, small}, {rounded, 112u, merged}, {112u, 112u, large}}) {
        SCOPED_TRACE(testing::Message() << machine << '/' << min_count << '/' << max_count);
        auto kernel = waitcheck_kernels(object).at(0);
        kernel.min_sgprs = min_count;
        kernel.max_sgprs = max_count;
        const auto report = analyze_waitcnts_for_kernel(object, arch, kernel);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
      }
    };
    constexpr uint32_t end = 0xbf810000, wait = 0xbf8cc07f; // s_waitcnt lgkmcnt(0)
    // s_load_dword s0, s[4:5], 0 followed by s_mov_b32 s8, s96.
    check({0xc0020002, 0, 0xbe880060, end}, true, true, false);
    check({0xc0020002, 0, wait, 0xbe880060, end}, false, false, false);
    check({0xc0020002, 0, 0xbe880039, end}, false, false, false); // s57 is allocated
    // A pair at s[96:97] redirects to s[0:1], including the pending s1.
    check({0xc0020042, 0, 0xbe880160, end}, true, true, false);
    // The merged descriptor must retain the encoded s96 as well.
    check({0xc0021802, 0, 0xbe880060, end}, false, true, true);
    // s96 == 0 guards both the load and its wait. Changing s0 can change
    // the second comparison whenever s96 resolves to the fallback.
    constexpr uint32_t cmp = 0xbf068060;
    check({0xbe800080, cmp, 0xbf840007,  // s0 = 0, branch to end if s96 != 0
           0xdc508000, 0x08040000,       // global_load_dword v8, v0, s[4:5]
           0xbe800081, cmp, 0xbf840001,  // s0 = 1, bypass wait if s96 != 0
           0xbf8c0f70, 0x7e0e0308, end}, // s_waitcnt vmcnt(0), v_mov_b32 v7, v8
          true, true, false);
  }
}

void check_scalar_load_aliases(rocjitsu::IsaFamily arch) {
  for (uint16_t named : {102, 106}) { // FLAT_SCRATCH and VCC selectors.
    // With 48 SGPRs, the corresponding ordinary pairs start at s42 and s46.
    const uint16_t numbered = named - 60;
    for (bool reverse : {false, true}) {
      const uint16_t dst = reverse ? named : numbered;
      const uint16_t src = reverse ? numbered : named;
      const auto check = [&](uint32_t consumer, bool overlap, WaitcheckAccessKind kind,
                             std::optional<uint32_t> m0 = {}) {
        for (unsigned allocated : {48u, 64u}) {
          for (bool waited : {false, true}) {
            SCOPED_TRACE(testing::Message() << "dst=" << dst << " consumer=" << consumer
                                            << " allocated=" << allocated << " waited=" << waited);
            // Load only the high word of the pair. The low word stays independent.
            std::vector<uint32_t> program{0xc0020000u | ((dst + 1u) << 6), 0};
            if (m0) {
              program.push_back(0xbefc0080u + *m0); // s_mov_b32 m0, 0/1
            }
            if (waited) {
              program.push_back(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
            }
            program.push_back(consumer);
            program.push_back(build_s_endpgm(arch).value());
            const auto image =
                waitcheck_test::make_gfx_code_object(program, elf_mach_for_arch(arch));
            const AmdGpuCodeObject object(image.data(), image.size());
            amdhsa::kernel_descriptor_t kd{};
            RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1,
                               amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                               allocated / 8 - 1);
            const auto kernel = waitcheck_kernel_from_descriptor("waitcheck", 0, 0, 0, arch, kd);
            WaitcheckOptions options;
            options.check_counter_parity = true;
            const auto report = analyze_waitcnts_for_kernel(object, arch, kernel, options);
            ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
            const bool pending_word = allocated == 48 && overlap;
            if (waited) {
              EXPECT_EQ(report.counter_parity_exact, pending_word ? 1u : 0u);
              EXPECT_EQ(report.counter_unmodeled_wait_observed, pending_word ? 0u : 1u);
            }
            const bool hazard = pending_word && !waited;
            ASSERT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
            if (hazard) {
              EXPECT_EQ(report.diagnostics.front().reg.cls, RegClass::SGPR);
              EXPECT_EQ(report.diagnostics.front().reg.index, numbered + 1);
              EXPECT_EQ(report.diagnostics.front().access, kind);
            }
          }
        }
      };
      check(build_sop1_encoding(arch, 0x00, 8, src).value(), false, WaitcheckAccessKind::Use);
      check(build_sop1_encoding(arch, 0x00, 8, src + 1).value(), true, WaitcheckAccessKind::Use);
      check(build_sop1_encoding(arch, 0x00, src + 1, 128).value(), true, WaitcheckAccessKind::Def);
      if (src == 102) {
        // s_movrels_b32 s8, flat_scratch_lo
        check(0xbe882a66, false, WaitcheckAccessKind::Use, 0);
        check(0xbe882a66, true, WaitcheckAccessKind::Use, 1);
      }
      if (src == 106) {
        check(0xbe8700fb, true, WaitcheckAccessKind::Use); // s_mov_b32 s7, src_vccz
      }
    }
  }
}

TEST(WaitcheckTest, Gfx942ScalarLoadsShareStorageWithNamedSgprPairs) {
  check_scalar_load_aliases(rocjitsu::IsaFamily::Cdna3);
}

TEST(WaitcheckTest, Gfx950ScalarLoadsShareStorageWithNamedSgprPairs) {
  check_scalar_load_aliases(rocjitsu::IsaFamily::Cdna4);
}

TEST(WaitcheckTest, Gfx942NamedWritesInvalidateGuardsOnNumberedAliases) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  for (uint16_t named : {102, 106}) {         // FLAT_SCRATCH and VCC
    const uint16_t guard = named - 60;        // s42 and s46 with 48 SGPRs
    const uint32_t cmp = 0xbf068000u | guard; // s_cmp_eq_u32 guard, 0
    const auto check = [&](uint16_t dest, uint32_t min_sgprs, uint32_t max_sgprs, bool waited,
                           bool hazard) {
      SCOPED_TRACE(testing::Message()
                   << dest << '/' << min_sgprs << '/' << max_sgprs << '/' << waited);
      // Issue the load when the guard is zero. Read s4 only when the guard is nonzero.
      std::vector<uint32_t> code{
          build_sop1_encoding(arch, 0, guard, 128).value(), // s_mov_b32 guard, 0
          cmp,
          0xbf840002, // s_cbranch_scc0 skips load
          0xc0020100,
          0,                                                // s_load_dword s4, s[0:1], 0
          build_sop1_encoding(arch, 0, dest, 129).value()}; // s_mov_b32 dest, 1
      if (waited) {
        code.push_back(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
      }
      code.insert(code.end(), {cmp, 0xbf850001, 0xbe850004, 0xbf810000});
      const auto image = waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX942);
      const AmdGpuCodeObject object(image.data(), image.size());
      auto kernel = waitcheck_kernels(object).at(0);
      kernel.min_sgprs = min_sgprs;
      kernel.max_sgprs = max_sgprs;
      const auto report = analyze_waitcnts_for_kernel(object, arch, kernel);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), hazard ? 1u : 0u) << diagnostic_summary(report);
      if (hazard) {
        EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::SGPR, 4, 1}));
        EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Ds);
        EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
      }
    };
    check(named, 48, 48, false, true);
    check(named, 48, 64, false, true); // One of the matching descriptors aliases the guard.
    check(named, 48, 48, true, false);
    check(named + 1, 48, 48, false, false); // Independent high word.
    check(named, 64, 64, false, false);     // Allocation moves the named pairs.
  }
}

TEST(WaitcheckTest, ScalarMemoryProtectsEachVccDwordAndWholeWaveMaskUses) {
  struct Consumer {
    uint32_t word;
    uint8_t halves;
    WaitcheckAccessKind access;
  };
  constexpr Consumer consumers[] = {
      {0xbe87006a, 1, WaitcheckAccessKind::Use}, // s_mov_b32 s7, vcc_lo
      {0xbe87006b, 2, WaitcheckAccessKind::Use}, // s_mov_b32 s7, vcc_hi
      {0xbeeb0080, 2, WaitcheckAccessKind::Def}, // s_mov_b32 vcc_hi, 0
      {0xbe8700fb, 3, WaitcheckAccessKind::Use}, // s_mov_b32 s7, src_vccz
      {0x00040903, 3, WaitcheckAccessKind::Use}, // v_cndmask_b32_e32 v2, v3, v4, vcc
      {0xbe872a64, 1, WaitcheckAccessKind::Use}, // s_movrels_b32 s7, s100 (s100+6 = VCC_LO)
      {0xbe872a65, 2, WaitcheckAccessKind::Use}, // s_movrels_b32 s7, s101 (s101+6 = VCC_HI)
  };
  for (unsigned produced : {1u, 2u, 3u}) {
    for (const auto &consumer : consumers) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << "produced=" << produced << " consumer=" << std::hex
                                        << consumer.word << " waited=" << waited);
        // s_load_dword vcc_lo/hi or s_load_dwordx2 vcc from the same address.
        const uint32_t load = produced == 1 ? 0xc0021a80 : produced == 2 ? 0xc0021ac0 : 0xc0061a80;
        std::vector<uint32_t> program = {0xbefc0086, load, 0}; // s_mov_b32 m0, 6
        if (waited) {
          program.push_back(0xbf8cc07f); // s_waitcnt lgkmcnt(0)
        }
        program.push_back(consumer.word);
        program.push_back(0xbf810000); // s_endpgm
        auto report = analyze_waitcnts(program, rocjitsu::IsaFamily::Cdna3);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const unsigned overlap = produced & consumer.halves;
        ASSERT_EQ(report.diagnostics.size(), !waited && overlap ? 1u : 0u)
            << diagnostic_summary(report);
        if (!report.diagnostics.empty()) {
          EXPECT_EQ(report.diagnostics.front().reg.cls, RegClass::VCC);
          EXPECT_EQ(report.diagnostics.front().reg.index, overlap & 1 ? 0u : 1u);
          EXPECT_EQ(report.diagnostics.front().access, consumer.access);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx1250MessageResultsProtectOnlyConsumedExecWords) {
  struct Consumer {
    uint32_t word;
    uint8_t halves;
    WaitcheckAccessKind access;
  };
  constexpr Consumer consumers[] = {
      {0xbe84007e, 1, WaitcheckAccessKind::Use}, // s_mov_b32 s4, exec_lo
      {0xbe84007f, 2, WaitcheckAccessKind::Use}, // s_mov_b32 s4, exec_hi
      {0xbefe0080, 1, WaitcheckAccessKind::Def}, // s_mov_b32 exec_lo, 0
      {0xbeff0080, 2, WaitcheckAccessKind::Def}, // s_mov_b32 exec_hi, 0
      {0x7e040280, 1, WaitcheckAccessKind::Use}, // v_mov_b32_e32 v2, 0
      {0xbfa50000, 1, WaitcheckAccessKind::Use}, // s_cbranch_execz 0
      {0xbe8420c1, 1, WaitcheckAccessKind::Use}, // s_and_saveexec_b32 s4, -1
      {0xbe8421c1, 3, WaitcheckAccessKind::Use}, // s_and_saveexec_b64 s[4:5], -1
      {0xbf800000, 0, WaitcheckAccessKind::Use}, // s_nop 0
  };
  for (unsigned produced : {1u, 2u, 3u}) {
    // s_sendmsg_rtn_b32 exec_lo/hi or s_sendmsg_rtn_b64 exec.
    const uint32_t send = produced == 1 ? 0xbefe4c80 : produced == 2 ? 0xbeff4c80 : 0xbefe4d80;
    for (const auto &consumer : consumers) {
      for (bool waited : {false, true}) {
        SCOPED_TRACE(testing::Message() << produced << '/' << consumer.word << '/' << waited);
        std::vector<uint32_t> code{send};
        if (waited) {
          code.push_back(0xbfc70000); // s_wait_kmcnt 0
        }
        code.insert(code.end(), {consumer.word, 0xbfb00000});
        const auto image =
            waitcheck_test::make_gfx_code_object(code, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        const AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const unsigned overlap = produced & consumer.halves;
        ASSERT_EQ(report.diagnostics.size(), !waited && overlap ? 1u : 0u)
            << diagnostic_summary(report);
        if (!report.diagnostics.empty()) {
          const auto &d = report.diagnostics.front();
          EXPECT_EQ(d.counter, WaitCounterKind::Km);
          EXPECT_EQ(d.reg.cls, RegClass::EXEC);
          EXPECT_EQ(d.reg.index, overlap & 1u ? 0u : 1u);
          EXPECT_EQ(d.access, consumer.access);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Wave64ZeroExecPathsPreserveScalarAndUnmaskedLaneAccesses) {
  const auto check = [](std::vector<uint32_t> program, size_t expected) {
    program.push_back(0xbf810000); // s_endpgm
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    AmdGpuCodeObject object(image.data(), image.size());
    auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    EXPECT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), expected) << diagnostic_summary(report);
  };
  constexpr uint32_t ds_read = 0xd86c0000, ds_args = 0x05000001; // ds_read_b32 v5,v1
  constexpr uint32_t exec_zero = 0xbefe0180, exec_unknown = 0xbefe010a, exec_all = 0xbefe01c1;
  constexpr uint32_t branch_z = 0xbf880001, branch_nz = 0xbf890001, wait = 0xbf8cc07f;
  constexpr uint32_t consume = 0x7e0e0305; // v_mov_b32_e32 v7,v5
  check({ds_read, ds_args, exec_unknown, branch_z, wait, consume}, 0);
  check({ds_read, ds_args, exec_unknown, branch_nz, wait, consume}, 1);
  check({ds_read, ds_args, exec_zero, consume}, 0);
  check({ds_read, ds_args, exec_zero, exec_all, consume}, 1);
  check({exec_zero, 0xdc500000, 0x05000002, exec_all, consume}, 0); // flat_load_dword
  check({ds_read, ds_args, exec_zero, 0x7e0e0505}, 1);              // v_readfirstlane_b32 s7,v5
  check({ds_read, ds_args, exec_zero, 0xd2890007, 0x00010105}, 1);  // v_readlane_b32 s7,v5,0
  check({ds_read, ds_args, exec_zero, 0xd28a0005, 0x00010007}, 1);  // v_writelane_b32 v5,s7,0
  check({exec_zero, 0xc00201c0, 0, 0xbe880007}, 1); // s_load_dword s7; s_mov_b32 s8,s7
}

TEST(WaitcheckTest, RelativeScalarDestinationCanInvalidateVccBranchFacts) {
  for (bool clobber : {false, true}) {
    for (bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << clobber << '/' << waited);
      std::vector<uint32_t> words{
          0xf4080100,
          0xf8000000, // s_load_b128 s[4:7], s[0:1], 0
          0xbe8200c1,
          0x8b6a027e, // s2 = -1; vcc_lo = exec_lo & s2
      };
      if (clobber) {
        words.insert(words.end(), {0xbefd0086, 0xbee44280}); // m0 = 6; s[100 + m0] = 0
      }
      if (waited) {
        words.push_back(0xbf89fc07); // lgkmcnt(0)
      }
      words.insert(words.end(), {0xbfa40001, 0xbe850080, 0xbf89fc07, 0xbfb00000});
      const auto image =
          waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
      AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), clobber && !waited) << diagnostic_summary(report);
      if (!report.diagnostics.empty()) {
        EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::SGPR, 5, 1}));
      }
    }
  }
}

TEST(WaitcheckTest, Wave32KernelMasksDistinguishReachableScalarLoadOverwrites) {
  // A real kernel descriptor gives the entry EXEC invariant. Both branch
  // forms skip the overwriting instruction when their mask is nonzero.
  for (bool use_vcc : {false, true}) {
    for (bool clobber : {false, true}) {
      SCOPED_TRACE(testing::Message() << "VCC=" << use_vcc << " clobber=" << clobber);
      std::vector<uint32_t> program = {0xf4004100, 0xf8000100}; // s_load_b128 s[4:7], s[0:1], 256
      if (use_vcc) {
        program.push_back(0xbe8200c1); // s_mov_b32 s2, -1
        if (clobber) {
          program.push_back(0xbe820003); // s_mov_b32 s2, s3
        }
        program.push_back(0x8b6a027e); // s_and_b32 vcc_lo, exec_lo, s2
      } else if (clobber) {
        program.push_back(0xbefe0003); // s_mov_b32 exec_lo, s3
      }
      program.push_back(use_vcc ? 0xbfa40001u : 0xbfa60001u); // s_cbranch_{vcc,exec}nz +1
      program.push_back(0xbe850080);                          // s_mov_b32 s5, 0
      program.push_back(0xbfc70000);                          // s_wait_kmcnt 0
      program.push_back(0xbfb00000);                          // s_endpgm
      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
      AmdGpuCodeObject object(image.data(), image.size());
      auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), clobber ? 1u : 0u) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, GuardedLoadKeepsScalarFullDrainProofWhenLaneSearchIsIncomplete) {
  for (const bool rewrite_predicate : {false, true}) {
    for (const uint32_t prior_wait : {0u, 1u}) {
      for (const uint32_t final_wait : {0u, 1u}) {
        SCOPED_TRACE(testing::Message()
                     << rewrite_predicate << '/' << prior_wait << '/' << final_wait);
        std::vector<uint32_t> words;
        // Independent VCC diamonds create many lane states with the same
        // scalar decision about whether the producer bypasses the full drain.
        for (uint32_t reg = 4; reg < 20; ++reg) {
          words.push_back(0xbeea0028);               // s_mov_b32 vcc_lo, s40
          words.push_back(0xbfa30001);               // s_cbranch_vccz +1
          words.push_back(0xbe800080 | (reg << 16)); // s_mov_b32 sN, 0
          words.push_back(0x8b6a007e | (reg << 8));  // s_and_b32 vcc_lo, exec_lo, sN
        }
        words.push_back(0xbefe0029);               // s_mov_b32 exec_lo, s41
        append_inst(words, s_cmp_eq_u32(22, 129)); // s22 == 1
        append_inst(words, sopp(34, 3));           // skip load on equality
        append_inst(words, global_load_b32(4));
        if (rewrite_predicate) {
          append_inst(words, s_mov_b32(22, 129));
        }
        append_inst(words, s_cmp_eq_u32(22, 129));
        append_inst(words, sopp(34, 1)); // skip prior wait on equality
        append_inst(words, sopp(64, prior_wait));
        append_inst(words, sopp(64, final_wait));
        append_inst(words, v_mov_b32(2, 4));
        append_inst(words, s_endpgm());
        const auto image =
            waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1250, true);
        AmdGpuCodeObject object(image.data(), image.size());
        const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna5);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        const bool hazard = final_wait != 0 && (prior_wait != 0 || rewrite_predicate);
        EXPECT_EQ(report.diagnostics_observed, hazard ? 1u : 0u) << diagnostic_summary(report);
      }
    }
  }
}

TEST(WaitcheckTest, Wave32ExecDerivedSccGuardProvesOnlyFeasibleWaitPaths) {
  constexpr uint32_t load = 0xdc520000, load_args = 0x017c0004; // global_load_b32 v1
  constexpr uint32_t minus_one = 0xbe8200c1, zero = 0xbe820080;
  constexpr uint32_t unknown = 0xbe820003; // s_mov_b32 s2,s3
  constexpr uint32_t and_scc = 0x8b007e02; // s_and_b32 s0,s2,exec_lo
  constexpr uint32_t and_vcc = 0x8b6a087e; // s_and_b32 vcc_lo,exec_lo,s8
  constexpr uint32_t branch_scc_zero = 0xbfa10001, branch_vcc_zero = 0xbfa30001;
  constexpr uint32_t full_wait = 0xbf8903f7, weak_wait = 0xbf8907f7;
  constexpr uint32_t overwrite = 0x7e020280, end = 0xbfb00000; // v_mov_b32 v1,0
  const auto check = [&](std::vector<uint32_t> program, bool expected_waw) {
    const auto image =
        waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool waw = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.reg == RegisterRef{RegClass::VGPR, 1, 1} &&
             diag.access == WaitcheckAccessKind::Def;
    });
    EXPECT_EQ(waw, expected_waw) << diagnostic_summary(report);
  };

  const std::vector<uint32_t> guarded{load,      load_args, minus_one, and_scc, branch_scc_zero,
                                      full_wait, overwrite, end};
  check(guarded, false);
  auto zero_mask = guarded;
  zero_mask[2] = zero;
  check(zero_mask, true);
  auto unknown_mask = guarded;
  unknown_mask[2] = unknown;
  check(unknown_mask, true);
  auto weakened_wait = guarded;
  weakened_wait[5] = weak_wait;
  check(weakened_wait, true);

  auto changed_exec = guarded;
  changed_exec.insert(changed_exec.begin() + 3, 0xbefe0003); // s_mov_b32 exec_lo,s3
  changed_exec.insert(changed_exec.end() - 2, 0xbefe00c1);   // restore active EXEC
  check(changed_exec, true);

  auto deferred_scalar = guarded;
  deferred_scalar.insert(deferred_scalar.begin(), {0xf4000082, 0xf8000008}); // s_load_b32 s2
  check(deferred_scalar, true);
  auto unrelated_scalar = guarded;
  unrelated_scalar.insert(unrelated_scalar.begin(), {0xf4000100, 0xf8000008}); // s_load_b32 s4
  check(unrelated_scalar, false);

  auto pending_message = guarded;
  pending_message.insert(pending_message.begin() + 2, 0xbe824c01); // s_sendmsg_rtn_b32 s2
  check(pending_message, true);
  pending_message.insert(pending_message.begin() + 3, 0xbf89fc07); // lgkmcnt(0)
  check(pending_message, false);

  check({0xbf06c102, load, load_args, 0xf4000080, 0xf8000008, 0xbf06c102, 0xbfa20001, end,
         0xbf89fc07, and_scc, branch_scc_zero, full_wait, overwrite, end},
        true); // A compare of a pending scalar result cannot constrain its value after a wait.

  auto overwritten_scc = guarded;
  overwritten_scc.insert(overwritten_scc.begin() + 4, 0x8c068080); // s_or_b32 s6,0,0
  check(overwritten_scc, true);

  check({load, load_args, 0xbfa10002, full_wait, 0xbfa00001, 0xbf900002, overwrite, end},
        true); // GFX11.0 privileged trap 2 can fall through without draining.

  auto vcc_guard = guarded;
  vcc_guard[2] = 0xbe880080; // s_mov_b32 s8,0
  vcc_guard[3] = and_vcc;
  vcc_guard[4] = branch_vcc_zero;
  check(vcc_guard, true);
  vcc_guard[2] = 0xbe8800c1; // s_mov_b32 s8,-1
  check(vcc_guard, false);

  check({0xbefe00c1, load, load_args, 0xbeea00c1, 0xf4001a82, 0xf8000008, 0xbfa30004, 0xbf89fc07,
         0xbfa30001, full_wait, overwrite, end},
        true); // A pending VCC result may change after an earlier VCC branch.
}

TEST(WaitcheckTest, Wave32PendingSccResultKeepsUnsafeWaitPath) {
  const auto check = [&](std::vector<uint32_t> program, bool expected_waw) {
    const auto image =
        waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1201, true);
    AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    const bool waw = std::ranges::any_of(report.diagnostics, [](const auto &diag) {
      return diag.reg == RegisterRef{RegClass::VGPR, 1, 1} &&
             diag.access == WaitcheckAccessKind::Def;
    });
    EXPECT_EQ(waw, expected_waw) << diagnostic_summary(report);
  };
  std::vector<uint32_t> program{0xee050000, 0x00000001, 0x00000008,  // global_load_b32 v1
                                0xbe804f80,                          // s_barrier_signal_isfirst 0
                                0xbe8200c1, 0x8b007e02, 0xbfa10001,  // s2=-1; SCC=EXEC&s2; branch
                                0xbfc00000, 0x7e020280, 0xbfb00000}; // loadcnt(0); overwrite; end
  check(program, true);
  program.insert(program.begin() + 4, 0xbfc70000); // kmcnt(0) drains the pending SCC write
  check(program, false);

  check({0xbe820003, 0xbf06c102, 0xee050000, 0x00000001, 0x00000008, 0xbe804f80, 0xbf06c102,
         0xbfa10005, 0xbfc70000, 0x8b007e02, 0xbfa10001, 0xbfc00000, 0x7e020280, 0xbfb00000},
        true); // A pending SCC return can invalidate a repeated comparison's branch fact.
}

TEST(WaitcheckTest, Wave32PathStateLimitKeepsMissingWait) {
  std::vector<uint32_t> program{0xbefe00c1, 0xdc520000, 0x017c0004}; // EXEC=-1; global_load v1
  program.insert(program.end(), 200001, 0xbf800000);                 // s_nop 0
  program.insert(program.end(), {0x7e020280, 0xbfb00000});           // overwrite v1; end
  const auto image =
      waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
  AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &diag) {
    return diag.reg == RegisterRef{RegClass::VGPR, 1, 1} && diag.access == WaitcheckAccessKind::Def;
  })) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942ChecksConsumerInsideNeutralRun) {
  const std::vector<uint32_t> program{
      0xbf880001, 0xbf800000,             // EXEC guard: use lane-aware replay.
      0xbf068106, 0xbf850002,             // Skip the load if s6 == 1.
      0xe05c1000, 0x80040402,             // buffer_load_dwordx4 v[4:7]
      0xbf800000, 0x7e080280, 0xbf800000, // v_mov_b32 v4, 0 inside a neutral run
      0xbf068106, 0xbf850001, 0xbf8c0f70, // Drain whenever the load issued.
      0xbf800000, 0x7e0a0280, 0xbf810000, // v_mov_b32 v5, 0 is safe.
  };
  const auto image = waitcheck_test::make_gfx942_code_object(program);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 4, 1}));
  EXPECT_EQ(report.diagnostics.front().section_offset, 7u * sizeof(uint32_t));
}

TEST(WaitcheckTest, Gfx950ChecksSharedCalleeConsumerInsideNeutralRun) {
  constexpr rocjitsu::IsaFamily kArch = rocjitsu::IsaFamily::Cdna4;
  for (bool waited : {false, true}) {
    SCOPED_TRACE(waited);
    std::vector<uint32_t> program{
        0xbf880001u,
        0xbf800000u,                                         // s_cbranch_execz +1; s_nop 0
        build_s_call_b64(30, waited ? 5 : 4, kArch).value(), // First call: no pending load.
        0xe05c1000u,
        0x80040402u, // buffer_load_dwordx4 v[4:7]
    };
    if (waited) {
      append_gfx950_s_waitcnt_vmcnt_0(program);
    }
    program.push_back(build_s_call_b64(30, 1, kArch).value()); // Second call.
    program.push_back(build_s_endpgm(kArch).value());
    const uint64_t overwrite_offset = (program.size() + 1) * sizeof(uint32_t);
    program.insert(program.end(), {
                                      0xbf800000u, // s_nop 0
                                      0x7e080280u, // v_mov_b32 v4, 0
                                      0xbf800000u, // s_nop 0
                                      build_s_setpc_b64(30, kArch).value(),
                                  });
    const std::vector<uint8_t> image =
        waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
    const AmdGpuCodeObject object(image.data(), image.size());
    const WaitcheckReport report = analyze_waitcnts(object, kArch);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    if (waited) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    } else {
      ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 4, 1}));
      EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Def);
      EXPECT_EQ(report.diagnostics.front().section_offset, overwrite_offset);
    }
  }
}

TEST(WaitcheckTest, UnrelatedScalarExecAndKeepsGuardedWaitProof) {
  std::vector<uint32_t> program{0xbe872a64}; // s_movrels_b32 s7,s100; dynamic scalar read
  for (uint32_t reg = 4; reg < 90; ++reg) {
    program.push_back(0xbeea0003);               // s_mov_b32 vcc_lo,s3: unknown condition
    program.push_back(0xbfa30001);               // s_cbranch_vccz +1
    program.push_back(0xbe800080 | (reg << 16)); // s_mov_b32 sN,0 on one branch
    program.push_back(0x8b00007e | (reg << 8));  // s_and_b32 s0,exec_lo,sN; SCC is unused
  }
  append_inst(program, s_cmp_eq_u32(2, 128)); // An unknown backedge revisits the diamonds.
  const int16_t backedge = 1 - static_cast<int>(program.size() + 1);
  program.push_back(0xbfa20000u | static_cast<uint16_t>(backedge));
  append_inst(program, s_cmp_eq_u32(22, 129)); // The repeated comparison gates the load.
  append_inst(program, sopp(34, 3));
  program.insert(program.end(), {0xdc520000, 0x047c0004}); // global_load_b32 v4,v[4:5]
  append_inst(program, s_cmp_eq_u32(22, 129));
  append_inst(program, sopp(34, 1));
  program.push_back(0xbf8903f7); // s_waitcnt vmcnt(0) drains every issued load.
  program.push_back(0x7e040304); // v_mov_b32 v2,v4
  append_inst(program, s_endpgm());
  const auto image =
      waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
  AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna3);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942RepeatedTestCorrelatesSkippedIssueAndPartialWait) {
  // The second load and the partial wait share one guard. Skipping the load
  // also skips the use, so vmcnt(1) always has a younger load behind v[4:7].
  // Testing a different register makes the skipped-load path reach the use.
  for (const bool same_guard : {true, false}) {
    SCOPED_TRACE(same_guard);
    const std::vector<uint32_t> program{
        0xe05c1000u,
        0x80040402u, // buffer_load_dwordx4 v[4:7], v2, s[16:19], 0 offen
        0xbf068104u, // s_cmp_eq_u32 s4, 1
        0xbf850002u, // s_cbranch_scc1 +2
        0xe05c1000u,
        0x80040802u, // buffer_load_dwordx4 v[8:11], v2, s[16:19], 0 offen
        same_guard ? 0xbf068104u : 0xbf068105u, // s_cmp_eq_u32 s4 or s5, 1
        0xbf850002u,                            // s_cbranch_scc1 +2
        0xbf8c0f71u,                            // s_waitcnt vmcnt(1)
        0x02280904u,                            // v_add_f32 v20, v4, v4
        0xbf8c0f70u,                            // s_waitcnt vmcnt(0)
        0xbf810000u,                            // s_endpgm
    };
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    if (same_guard) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      continue;
    }
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    const auto &diagnostic = report.diagnostics.front();
    EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
    EXPECT_EQ(diagnostic.reg.index, 4u);
    EXPECT_EQ(diagnostic.producer_section_offset, 0u);
    EXPECT_EQ(diagnostic.section_offset, 36u);
  }
}

TEST(WaitcheckTest, Gfx942RepeatedTestDoesNotCorrelatePendingScalarLoad) {
  // The first comparison can see the old s4 and skip the younger load.
  // After the scalar wait, the same comparison can reach the v4 use.
  // An unrelated test of s4 before the producer makes the search correlate
  // s4 even without the repeated tests.
  for (const bool earlier_test : {false, true}) {
    SCOPED_TRACE(earlier_test);
    std::vector<uint32_t> program;
    if (earlier_test) {
      program.insert(program.end(), {0xbf068104u,   // s_cmp_eq_u32 s4, 1
                                     0xbf850001u,   // s_cbranch_scc1 +1
                                     0x7e2c0280u}); // v_mov_b32 v22, 0
    }
    const uint64_t start = 4 * program.size();
    program.insert(program.end(),
                   {
                       0xbe840081u, // s_mov_b32 s4, 1
                       0xc0020100u,
                       0u, // s_load_dword s4, s[0:1], 0
                       0xe05c1000u,
                       0x80040402u, // buffer_load_dwordx4 v[4:7], v2, s[16:19], 0 offen
                       0xbf068104u, // s_cmp_eq_u32 s4, 1
                       0xbf850002u, // s_cbranch_scc1 +2
                       0xe05c1000u,
                       0x80040802u, // buffer_load_dwordx4 v[8:11], v2, s[16:19], 0 offen
                       0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
                       0xbf068104u, // s_cmp_eq_u32 s4, 1
                       0xbf850002u, // s_cbranch_scc1 +2
                       0xbf8c0f71u, // s_waitcnt vmcnt(1)
                       0x02280904u, // v_add_f32 v20, v4, v4
                       0xbf8c0f70u, // s_waitcnt vmcnt(0)
                       0xbf810000u, // s_endpgm
                   });
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
      return diagnostic.access == WaitcheckAccessKind::Use &&
             diagnostic.reg.cls == RegClass::SGPR && diagnostic.reg.index == 4u &&
             diagnostic.producer_section_offset == start + 4 &&
             diagnostic.section_offset == start + 20;
    }));
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
      return diagnostic.access == WaitcheckAccessKind::Use &&
             diagnostic.reg.cls == RegClass::VGPR && diagnostic.reg.index == 4u &&
             diagnostic.producer_section_offset == start + 12 &&
             diagnostic.section_offset == start + 52;
    }));
  }
}

TEST(WaitcheckTest, Gfx942RepeatedTestsPreserveProofWhenSearchRunsOutOfStates) {
  // The first comparison guards the producer. The second ensures that
  // every path that issued it also issues the younger load and waits.
  std::vector<uint32_t> program{
      0xbf068104u, // s_cmp_eq_u32 s4, 1
      0xbf850002u, // s_cbranch_scc1 +2
      0xe05c1000u,
      0x80000402u, // buffer_load_dwordx4 v[4:7], v2, s[0:3], 0 offen
  };
  // These independent tests multiply the replay states without affecting
  // either load or the guard on the partial wait.
  constexpr unsigned flag_count = 13;
  for (unsigned test_index = 0; test_index < 2 * flag_count; ++test_index) {
    const unsigned flag = test_index % flag_count;
    const unsigned sgpr = flag < 4 ? flag : flag + 1;
    program.insert(program.end(), {0xbf068100u | sgpr, // s_cmp_eq_u32 s[sgpr], 1
                                   0xbf850001u,        // s_cbranch_scc1 +1
                                   0x7e3c031fu});      // v_mov_b32 v30, v31
  }
  program.insert(program.end(), {0xbf068104u, // s_cmp_eq_u32 s4, 1
                                 0xbf850003u, // s_cbranch_scc1 +3
                                 0xe05c1000u,
                                 0x80000802u,   // buffer_load_dwordx4 v[8:11], v2, s[0:3], 0 offen
                                 0xbf8c0f71u,   // s_waitcnt vmcnt(1)
                                 0x02280904u,   // v_add_f32 v20, v4, v4
                                 0xbf8c0f70u,   // s_waitcnt vmcnt(0)
                                 0xbf810000u}); // s_endpgm
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx942RepeatedTestsKeepHazardWhenSearchRunsOutOfStates) {
  // The producer always issues. With s4 == 1 the younger load is skipped,
  // and with s18 != 1 the use follows a partial wait that is too weak.
  std::vector<uint32_t> program{
      0xe05c1000u,
      0x80000402u, // buffer_load_dwordx4 v[4:7], v2, s[0:3], 0 offen
      0xbf068104u, // s_cmp_eq_u32 s4, 1
      0xbf850002u, // s_cbranch_scc1 +2
      0xe05c1000u,
      0x80000802u, // buffer_load_dwordx4 v[8:11], v2, s[0:3], 0 offen
  };
  // Repeating these independent tests exhausts the search with the added
  // predicates.
  constexpr unsigned flag_count = 13;
  for (unsigned test_index = 0; test_index < 2 * flag_count; ++test_index) {
    const unsigned sgpr = 5 + test_index % flag_count;
    program.insert(program.end(), {0xbf068100u | sgpr, // s_cmp_eq_u32 s[sgpr], 1
                                   0xbf850001u,        // s_cbranch_scc1 +1
                                   0x7e3c031fu});      // v_mov_b32 v30, v31
  }
  program.insert(program.end(), {0xbf068112u,   // s_cmp_eq_u32 s18, 1
                                 0xbf850002u}); // s_cbranch_scc1 +2
  const uint64_t use_offset = 4 * (program.size() + 1);
  program.insert(program.end(), {0xbf8c0f71u,   // s_waitcnt vmcnt(1)
                                 0x02280904u,   // v_add_f32 v20, v4, v4
                                 0xbf8c0f70u,   // s_waitcnt vmcnt(0)
                                 0xbf810000u}); // s_endpgm
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  const auto &diagnostic = report.diagnostics.front();
  EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
  EXPECT_EQ(diagnostic.reg.cls, RegClass::VGPR);
  EXPECT_EQ(diagnostic.reg.index, 4u);
  EXPECT_EQ(diagnostic.producer_section_offset, 0u);
  EXPECT_EQ(diagnostic.section_offset, use_offset);
}

TEST(WaitcheckTest, Gfx942FullDrainRetryDoesNotCorrelatePendingScalarLoad) {
  // If the first test sees the old s4 and the scalar load returns 1, the
  // wave issues the global load and branches past vmcnt(0) to the use.
  // The repeated independent tests exhaust the search with the added
  // predicates, so the full-drain retry decides the result.
  std::vector<uint32_t> program{
      0u,          // s_cbranch_execz to s_endpgm, patched below
      0xbe840080u, // s_mov_b32 s4, 0
      0xc0020100u,
      0u,          // s_load_dword s4, s[0:1], 0
      0xbf068104u, // s_cmp_eq_u32 s4, 1
      0xbf850002u, // s_cbranch_scc1 +2
      0xdc508000u,
      0x047f0002u, // global_load_dword v4, v[2:3], off
      0xbf8cc07fu, // s_waitcnt lgkmcnt(0)
      0xbf068104u, // s_cmp_eq_u32 s4, 1
      0u,          // s_cbranch_scc1 to the use, patched below
  };
  const size_t use_branch = program.size() - 1;
  constexpr unsigned flag_count = 14;
  for (unsigned test_index = 0; test_index < 2 * flag_count; ++test_index) {
    const unsigned sgpr = 5 + test_index % flag_count;
    program.insert(program.end(), {0xbf068100u | sgpr, // s_cmp_eq_u32 s[sgpr], 1
                                   0xbf850001u,        // s_cbranch_scc1 +1
                                   0x7e3c031fu});      // v_mov_b32 v30, v31
  }
  program.push_back(0xbf8c0f70u); // s_waitcnt vmcnt(0)
  const size_t use = program.size();
  program[use_branch] = 0xbf850000u | static_cast<uint32_t>(use - use_branch - 1);
  program.push_back(0x02280904u); // v_add_f32 v20, v4, v4
  program[0] = 0xbf880000u | static_cast<uint32_t>(program.size() - 1);
  program.push_back(0xbf810000u); // s_endpgm
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [](const auto &diagnostic) {
    return diagnostic.access == WaitcheckAccessKind::Use && diagnostic.reg.cls == RegClass::SGPR &&
           diagnostic.reg.index == 4u && diagnostic.producer_section_offset == 8u &&
           diagnostic.section_offset == 16u;
  }));
  EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
    return diagnostic.access == WaitcheckAccessKind::Use && diagnostic.reg.cls == RegClass::VGPR &&
           diagnostic.reg.index == 4u && diagnostic.producer_section_offset == 24u &&
           diagnostic.section_offset == 4 * use;
  }));
}

TEST(WaitcheckTest, Gfx942RepeatedTestIgnoresUnrelatedPendingScalarLoads) {
  // Both s4 tests follow the producer, as in the shared-guard case. Each
  // scalar load between them has its own guard, so the loads can leave any
  // subset of their destinations pending. Only a pending load into s4 can
  // make the two tests disagree.
  for (const bool loads_guard : {false, true}) {
    SCOPED_TRACE(loads_guard);
    std::vector<uint32_t> program{
        0xe05c1000u,
        0x80040402u, // buffer_load_dwordx4 v[4:7], v2, s[16:19], 0 offen
    };
    const uint64_t guard_load_offset = 4 * program.size();
    if (loads_guard) {
      program.insert(program.end(), {0xc0020100u, 0u}); // s_load_dword s4, s[0:1], 0
    }
    const uint64_t first_test_offset = 4 * program.size();
    program.insert(program.end(),
                   {0xbf068104u, // s_cmp_eq_u32 s4, 1
                    0xbf850002u, // s_cbranch_scc1 +2
                    0xe05c1000u,
                    0x80040802u}); // buffer_load_dwordx4 v[8:11], v2, s[16:19], 0 offen
    for (unsigned flag = 5; flag < 25; ++flag) {
      const unsigned dest = flag + 27;
      program.insert(program.end(), {0xbf068100u | flag,        // s_cmp_eq_u32 s[flag], 1
                                     0xbf850002u,               // s_cbranch_scc1 +2
                                     0xc0020000u | (dest << 6), // s_load_dword s[dest], s[0:1], 0
                                     0u});
    }
    program.insert(program.end(), {0xbf8cc07fu,   // s_waitcnt lgkmcnt(0)
                                   0xbf068104u,   // s_cmp_eq_u32 s4, 1
                                   0xbf850002u}); // s_cbranch_scc1 +2
    const uint64_t use_offset = 4 * (program.size() + 1);
    program.insert(program.end(), {0xbf8c0f71u,   // s_waitcnt vmcnt(1)
                                   0x02280904u,   // v_add_f32 v20, v4, v4
                                   0xbf8c0f70u,   // s_waitcnt vmcnt(0)
                                   0xbf810000u}); // s_endpgm
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    // Allocate every register used here so none aliases s0.
    auto kernel = waitcheck_kernels(object).at(0);
    kernel.min_sgprs = kernel.max_sgprs = 64;
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Cdna3, kernel);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    if (!loads_guard) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      continue;
    }
    ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
      return diagnostic.access == WaitcheckAccessKind::Use &&
             diagnostic.reg.cls == RegClass::SGPR && diagnostic.reg.index == 4u &&
             diagnostic.producer_section_offset == guard_load_offset &&
             diagnostic.section_offset == first_test_offset;
    }));
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
      return diagnostic.access == WaitcheckAccessKind::Use &&
             diagnostic.reg.cls == RegClass::VGPR && diagnostic.reg.index == 4u &&
             diagnostic.producer_section_offset == 0u && diagnostic.section_offset == use_offset;
    }));
  }
}

TEST(WaitcheckTest, Gfx942RepeatedTestCorrelatesLowerAddressSuccessors) {
  for (const bool same_guard : {true, false}) {
    SCOPED_TRACE(same_guard);
    const std::vector<uint32_t> program{
        0xbf82000au, // s_branch to the producer after s_endpgm
        0xbf068104u, // s_cmp_eq_u32 s4, 1
        0xbf850002u, // s_cbranch_scc1 +2
        0xe05c1000u,
        0x80040802u, // buffer_load_dwordx4 v[8:11], v2, s[16:19], 0 offen
        same_guard ? 0xbf068104u : 0xbf068105u, // s_cmp_eq_u32 s4 or s5, 1
        0xbf850002u,                            // s_cbranch_scc1 +2
        0xbf8c0f71u,                            // s_waitcnt vmcnt(1)
        0x02280904u,                            // v_add_f32 v20, v4, v4
        0xbf8c0f70u,                            // s_waitcnt vmcnt(0)
        0xbf810000u,                            // s_endpgm
        0xe05c1000u,
        0x80040402u, // buffer_load_dwordx4 v[4:7], v2, s[16:19], 0 offen
        0xbf82fff3u, // s_branch to the first comparison
    };
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    if (same_guard) {
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      continue;
    }
    ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
    const auto &diagnostic = report.diagnostics.front();
    EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
    EXPECT_EQ(diagnostic.reg.index, 4u);
    EXPECT_EQ(diagnostic.producer_section_offset, 44u);
    EXPECT_EQ(diagnostic.section_offset, 32u);
  }
}

TEST(WaitcheckTest, Gfx942MaskedGuardDoesNotTrustPendingScalarLoad) {
  // Each guard skips its block if (s4 & 1) == 1. The first AND can read the
  // old s4 and skip the younger load. After the scalar wait, the second AND
  // can read the loaded value and reach the v4 use behind only vmcnt(1).
  // An extra s5 test in each guard must not hide that path, and neither may
  // a drain between the first AND and its comparison.
  for (const bool s5_guard : {false, true}) {
    for (const bool drain_before_compare : {false, true}) {
      SCOPED_TRACE(testing::Message()
                   << "s5_guard=" << s5_guard << " drain_before_compare=" << drain_before_compare);
      std::vector<uint32_t> program{
          0xbe840081u, // s_mov_b32 s4, 1
          0xc0020100u,
          0u, // s_load_dword s4, s[0:1], 0
          0xe05c1000u,
          0x80040402u, // buffer_load_dwordx4 v[4:7], v2, s[16:19], 0 offen
      };
      std::vector<size_t> skip_load;
      std::vector<size_t> skip_use;
      const auto append_guard = [&](std::vector<size_t> &branches, bool drain) {
        if (s5_guard) {
          program.push_back(0xbf068105u); // s_cmp_eq_u32 s5, 1
          branches.push_back(program.size());
          program.push_back(0u); // s_cbranch_scc1, patched below
        }
        program.push_back(0x86068104u); // s_and_b32 s6, s4, 1
        if (drain) {
          program.push_back(0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
        }
        program.push_back(0xbf068106u); // s_cmp_eq_u32 s6, 1
        branches.push_back(program.size());
        program.push_back(0u); // s_cbranch_scc1, patched below
      };
      const auto branch_to = [&](const std::vector<size_t> &branches) {
        for (size_t branch : branches) {
          program[branch] = 0xbf850000u | static_cast<uint32_t>(program.size() - branch - 1);
        }
      };
      const uint64_t first_read = 4 * (program.size() + (s5_guard ? 2 : 0));
      append_guard(skip_load, drain_before_compare);
      // buffer_load_dwordx4 v[8:11], v2, s[16:19], 0 offen
      program.insert(program.end(), {0xe05c1000u, 0x80040802u});
      branch_to(skip_load);
      program.push_back(0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
      append_guard(skip_use, false);
      program.push_back(0xbf8c0f71u); // s_waitcnt vmcnt(1)
      const uint64_t use_offset = 4 * program.size();
      program.insert(program.end(), {0xd3d94000u, 0x18000104u}); // v_accvgpr_write_b32 a0, v4
      branch_to(skip_use);
      program.insert(program.end(), {0xbf8c0f70u,   // s_waitcnt vmcnt(0)
                                     0xbf810000u}); // s_endpgm
      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
      EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
        return diagnostic.access == WaitcheckAccessKind::Use &&
               diagnostic.reg.cls == RegClass::SGPR && diagnostic.reg.index == 4u &&
               diagnostic.producer_section_offset == 4u && diagnostic.section_offset == first_read;
      })) << diagnostic_summary(report);
      EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
        return diagnostic.access == WaitcheckAccessKind::Use &&
               diagnostic.reg.cls == RegClass::VGPR && diagnostic.reg.index == 4u &&
               diagnostic.producer_section_offset == 12u && diagnostic.section_offset == use_offset;
      })) << diagnostic_summary(report);
    }
  }
}

TEST(WaitcheckTest, Gfx942LoopParityDoesNotTrustPendingScalarLoad) {
  // Each guard skips its block if s4 is odd. The epilogue copies s7 into s4
  // and decrements s7, so s4 is treated as the saved parity of a loop count.
  // The first AND can read the old s4 and skip the younger load. After the
  // scalar wait, the second can read the loaded value and reach the v4 use
  // behind only vmcnt(1). An extra s5 test in each guard must not hide that.
  for (const bool s5_guard : {false, true}) {
    SCOPED_TRACE(s5_guard);
    std::vector<uint32_t> program{
        0xbe840081u, // s_mov_b32 s4, 1
        0xc0020100u,
        0u, // s_load_dword s4, s[0:1], 0
        0xe05c1000u,
        0x80040402u, // buffer_load_dwordx4 v[4:7], v2, s[16:19], 0 offen
    };
    std::vector<size_t> skip_load;
    std::vector<size_t> skip_use;
    const auto append_guard = [&](std::vector<size_t> &branches) {
      if (s5_guard) {
        program.push_back(0xbf068105u); // s_cmp_eq_u32 s5, 1
        branches.push_back(program.size());
        program.push_back(0u); // s_cbranch_scc1, patched below
      }
      program.push_back(0x86068104u); // s_and_b32 s6, s4, 1
      branches.push_back(program.size());
      program.push_back(0u); // s_cbranch_scc1, patched below
    };
    const auto branch_to = [&](const std::vector<size_t> &branches) {
      for (size_t branch : branches) {
        program[branch] = 0xbf850000u | static_cast<uint32_t>(program.size() - branch - 1);
      }
    };
    const uint64_t first_read = 4 * (program.size() + (s5_guard ? 2 : 0));
    append_guard(skip_load);
    // buffer_load_dwordx4 v[8:11], v2, s[16:19], 0 offen
    program.insert(program.end(), {0xe05c1000u, 0x80040802u});
    branch_to(skip_load);
    program.push_back(0xbf8cc07fu); // s_waitcnt lgkmcnt(0)
    append_guard(skip_use);
    program.push_back(0xbf8c0f71u); // s_waitcnt vmcnt(1)
    const uint64_t use_offset = 4 * program.size();
    program.insert(program.end(), {0xd1ed0014u, 0x00220904u}); // v_perm_b32 v20, v4, v4, s8
    branch_to(skip_use);
    program.insert(program.end(), {0xbf8c0f70u,   // s_waitcnt vmcnt(0)
                                   0xbe840007u,   // s_mov_b32 s4, s7
                                   0x80878107u,   // s_sub_u32 s7, s7, 1
                                   0xbf810000u}); // s_endpgm
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna3);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
      return diagnostic.access == WaitcheckAccessKind::Use &&
             diagnostic.reg.cls == RegClass::SGPR && diagnostic.reg.index == 4u &&
             diagnostic.producer_section_offset == 4u && diagnostic.section_offset == first_read;
    })) << diagnostic_summary(report);
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &diagnostic) {
      return diagnostic.access == WaitcheckAccessKind::Use &&
             diagnostic.reg.cls == RegClass::VGPR && diagnostic.reg.index == 4u &&
             diagnostic.producer_section_offset == 12u && diagnostic.section_offset == use_offset;
    })) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, ObjectAnalysisIgnoresBranchInfeasibleSkippedWaitPath) {
  std::vector<uint32_t> program;
  append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
  append_inst(program, sopp(34, 2));          // s_cbranch_scc1 over the load
  append_inst(program, global_load_b32(0));   // load executes only when s0 != 1
  append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
  append_inst(program, sopp(34, 1));          // s_cbranch_scc1 over the wait
  append_inst(program, sopp(64, 0));          // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(1, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ReadFirstLaneWaitUsesTheUnchangedNonemptyIssueMask) {
  for (const bool change_mask : {false, true}) {
    for (uint32_t count : {0u, 1u, 2u, 63u}) {
      SCOPED_TRACE(testing::Message() << change_mask << " " << count);
      const std::vector<uint32_t> words{
          0xbefe0006u, // s_mov_b32 exec_lo, s6
          0xbfa50007u, // s_cbranch_execz end
          0xdc520000u,
          0x007c0004u, // global_load_b32 v0, v[4:5], off
          0xdc520000u,
          0x017c0004u,                             // global_load_b32 v1, v[4:5], off
          change_mask ? 0xbefe0007u : 0xbf800000u, // s_mov_b32 exec_lo, s7 or s_nop 0
          0xbf8903f7u | (count << 10),             // s_waitcnt vmcnt(count)
          0x7e100500u,                             // v_readfirstlane_b32 s8, v0
          0xbfb00000u,                             // s_endpgm
      };
      const auto image =
          waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report =
          analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.diagnostics.size(), count > 1);
      EXPECT_EQ(report.counter_parity_fields_checked, count != 63);
      EXPECT_EQ(report.counter_parity_exact, !change_mask && count == 1);
      EXPECT_EQ(report.counter_parity_indeterminate_groups, change_mask && count != 63);
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), !change_mask && count == 0);
      if (!change_mask && count == 0) {
        EXPECT_TRUE(report.counter_underaccounting_diagnostics.front().has_required_dependency);
        EXPECT_EQ(report.counter_underaccounting_diagnostics.front().required_count, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, ReadFirstLaneNeedsAnActiveWitnessAtTheProposedCount) {
  for (const bool short_path_reads_load : {false, true}) {
    SCOPED_TRACE(short_path_reads_load);
    const std::vector<uint32_t> words{
        0xbefe0084u, // s_mov_b32 exec_lo, 4
        0xbfa5000au, // s_cbranch_execz end
        0xdc520000u,
        0x007c0004u, // global_load_b32 v0, v[4:5], off
        0xbf068000u,
        0xbfa20003u, // if s0 == 0, skip the younger load
        0xdc520000u,
        0x017c0004u,                                       // global_load_b32 v1, v[4:5], off
        0xbfa00001u,                                       // s_branch wait
        short_path_reads_load ? 0xbefe0084u : 0xbefe0082u, // select lane 2 or 1
        0xbf8903f7u,                                       // s_waitcnt vmcnt(0)
        0x7e100500u,                                       // v_readfirstlane_b32 s8, v0
        0xbfb00000u,                                       // s_endpgm
    };
    const auto image =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1100, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_exact, unsigned(short_path_reads_load));
    EXPECT_EQ(report.counter_parity_indeterminate_groups, unsigned(!short_path_reads_load));
    EXPECT_TRUE(report.counter_underaccounting_diagnostics.empty());
  }
}

TEST(WaitcheckTest, CounterParityRequiresPendingLoadAtActiveConsumer) {
  for (const uint32_t machine : {EF_AMDGPU_MACH_AMDGCN_GFX1150, EF_AMDGPU_MACH_AMDGCN_GFX1151}) {
    for (const bool active_consumer : {false, true}) {
      SCOPED_TRACE(machine);
      SCOPED_TRACE(active_consumer);
      std::vector<uint32_t> code;
      append_inst(code, s_cmp_eq_u32(0, 129));
      append_inst(code, sopp(34, 2)); // Skip the two-word load on one scalar path.
      code.insert(code.end(), {0xdc520000u, 0x007c0004u}); // global_load_b32 v0,v[4:5]
      append_inst(code, s_mov_b32(126, active_consumer ? 129 : 128));
      const auto wait = code.size() * sizeof(uint32_t);
      code.push_back(0xbf8903f7u); // VMcnt(0).
      code.push_back(0x7e000280u); // v_mov_b32 v0,0: overwrite, with no source use.
      append_inst(code, s_endpgm());

      const auto bytes = waitcheck_test::make_gfx_code_object(code, machine, true);
      const AmdGpuCodeObject object(bytes.data(), bytes.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report =
          analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      EXPECT_GE(report.counter_parity_fields_checked, 1u);
      EXPECT_EQ(report.counter_parity_exact, active_consumer ? 1u : 0u);
      EXPECT_EQ(report.counter_parity_indeterminate_groups, active_consumer ? 0u : 1u);
      EXPECT_FALSE(
          std::ranges::any_of(report.counter_underaccounting_diagnostics,
                              [&](const auto &row) { return row.wait_section_offset == wait; }));
    }
  }
}

TEST(WaitcheckTest, DisprovedOverwriteNeedsAFullDrainBeforeAnyOtherUse) {
  for (const bool active : {false, true}) {
    for (const bool scalar_copy : {false, true}) {
      for (const bool full_drain : {false, true}) {
        SCOPED_TRACE(testing::Message() << active << " " << scalar_copy << " " << full_drain);
        std::vector<uint32_t> words{
            0xbf068000u,
            0xbfa20002u, // Skip the load if s0 == 0.
            0xdc520000u,
            0x007c0004u,          // global_load_b32 v0, v[4:5], off
            0xbefe0080u | active, // s_mov_b32 exec_lo, 0 or 1
            0xbf8903f7u,          // s_waitcnt vmcnt(0)
            0x7e000280u,          // v_mov_b32 v0, 0
        };
        if (scalar_copy) {
          words.push_back(0xbe88007eu); // s_mov_b32 s8, exec_lo
        }
        words.push_back(full_drain ? 0xbf8903f7u : 0xbf8907f7u); // VMcnt(0) or VMcnt(1).
        words.push_back(0xbefe0081u);                            // s_mov_b32 exec_lo, 1
        words.push_back(0x7e100500u);                            // v_readfirstlane_b32 s8, v0
        words.push_back(0xbfb00000u);                            // s_endpgm
        const auto image =
            waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
        const AmdGpuCodeObject object(image.data(), image.size());
        WaitcheckOptions options;
        options.check_counter_parity = true;
        const auto report =
            analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
        EXPECT_EQ(report.counter_parity_exact, unsigned(active));
        EXPECT_EQ(report.counter_parity_indeterminate_groups, unsigned(!active && !full_drain));
        const auto &fields = report.counter_underaccounting_diagnostics;
        const auto field = std::ranges::find(
            fields, 20u, &WaitcheckCounterUnderaccountingDiagnostic::wait_section_offset);
        ASSERT_EQ(field != fields.end(), !active && full_drain);
        if (field != fields.end()) {
          EXPECT_FALSE(field->has_required_dependency);
        }
      }
    }
  }
}

TEST(WaitcheckTest, ConditionalOverwriteWaitNeedsALoadOnItsIncomingPath) {
  for (const auto &[force_empty, other_load] :
       {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
    for (const bool waited : {false, true}) {
      SCOPED_TRACE(testing::Message() << force_empty << " " << other_load << " " << waited);
      const std::vector<uint32_t> words{
          other_load ? 0xdc520000u : 0xbf800000u,
          other_load ? 0x027c0004u : 0xbf800000u, // Optional independent load into v2.
          0xbf068000u,                            // s_cmp_eq_u32 s0, 0
          0xbfa20004u,                            // Skip directly to the wait.
          0xdc520000u,
          0x007c0004u,                             // global_load_b32 v0, v[4:5], off
          force_empty ? 0xbefe0080u : 0xbf800000u, // Clear EXEC or keep issue lanes.
          0xbfa60004u,                             // s_cbranch_execnz to s_endpgm
          waited ? 0xbf8903f7u : 0xbf800000u,      // VMcnt(0) or NOP.
          0x7e000280u,                             // v_mov_b32 v0, 0
          0xbefe0081u,                             // Activate lane zero for a later consumer.
          other_load ? 0x7e020302u : 0x7e020300u,  // v_mov_b32 v1, v2 or v0
          0xbfb00000u,
      };
      const auto image =
          waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report =
          analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const bool pending = force_empty || other_load;
      EXPECT_EQ(report.diagnostics.size(), unsigned(!waited && pending))
          << diagnostic_summary(report);
      if (!report.diagnostics.empty()) {
        EXPECT_EQ(report.diagnostics.front().producer_section_offset, other_load ? 0u : 16u);
        EXPECT_EQ(report.diagnostics.front().section_offset, 44u);
      }
      EXPECT_EQ(report.counter_parity_indeterminate_groups, unsigned(waited && pending));
      EXPECT_EQ(report.counter_underaccounting_diagnostics.size(), unsigned(waited && !pending));
      if (!report.counter_underaccounting_diagnostics.empty()) {
        EXPECT_FALSE(report.counter_underaccounting_diagnostics.front().has_required_dependency);
      }
    }
  }
}

TEST(WaitcheckTest, LaterDrainDoesNotExcludeAWeakerOverwriteRequirement) {
  const std::vector<uint32_t> words{
      0xbf068000u,
      0xbfa20005u, // Take the one-load path if s0 == 0.
      0xdc520000u,
      0x007c0004u, // global_load_b32 v0, v[4:5], off
      0xdc520000u,
      0x017c0004u, // global_load_b32 v1, v[4:5], off
      0xbfa00003u, // s_branch wait
      0xdc520000u,
      0x007c0004u, // global_load_b32 v0, v[4:5], off
      0xbefe0080u, // s_mov_b32 exec_lo, 0
      0xbf8903f7u, // s_waitcnt vmcnt(0)
      0x7e000280u, // v_mov_b32 v0, 0
      0xbf8903f7u, // s_waitcnt vmcnt(0)
      0xbfb00000u, // s_endpgm
  };
  const auto image =
      waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
  const AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  EXPECT_EQ(report.counter_parity_indeterminate_groups, 1u);
  EXPECT_FALSE(
      std::ranges::any_of(report.counter_underaccounting_diagnostics,
                          [](const auto &field) { return field.wait_section_offset == 40; }));
}

TEST(WaitcheckTest, ConditionalLoadOverwriteUsesAgeOnActivePaths) {
  for (const bool short_path_active : {false, true}) {
    for (uint32_t count : {0u, 1u, 2u, 63u}) {
      SCOPED_TRACE(testing::Message() << short_path_active << " " << count);
      const std::vector<uint32_t> words{
          0xbf068000u,
          0xbfa20008u, // if s0 == 0, skip both loads
          0xdc520000u,
          0x007c0004u, // global_load_b32 v0, v[4:5], off
          0xbf068001u,
          0xbfa20003u, // if s1 == 0, take the short path
          0xdc520000u,
          0x017c0004u,                     // global_load_b32 v1, v[4:5], off
          0xbfa00001u,                     // s_branch wait
          0xbefe0080u | short_path_active, // s_mov_b32 exec_lo, 0 or 1
          0xbf8903f7u | (count << 10),     // s_waitcnt vmcnt(count)
          0x7e000280u,                     // v_mov_b32 v0, 0
          0xbfb00000u,                     // s_endpgm
      };
      const auto image =
          waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
      const AmdGpuCodeObject object(image.data(), image.size());
      WaitcheckOptions options;
      options.check_counter_parity = true;
      const auto report =
          analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      const uint32_t required = short_path_active ? 0u : 1u;
      ASSERT_EQ(report.diagnostics.size(), count > required);
      if (count > required) {
        EXPECT_EQ(report.diagnostics.front().required_count, required);
      }
      EXPECT_EQ(report.counter_parity_fields_checked, count != 63);
      EXPECT_EQ(report.counter_parity_exact, count == required);
      EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), count < required);
      if (count < required) {
        EXPECT_TRUE(report.counter_underaccounting_diagnostics.front().has_required_dependency);
        EXPECT_EQ(report.counter_underaccounting_diagnostics.front().required_count, required);
      }
    }
  }
}

TEST(WaitcheckTest, EitherConditionalProducerCanRequireTheOverwriteWait) {
  for (const bool first_active : {false, true}) {
    SCOPED_TRACE(first_active);
    const std::vector<uint32_t> words{
        0xbf068000u,
        0xbfa20004u, // if s0 == 0, take the second path
        0xdc520000u,
        0x007c0004u,                // global_load_b32 v0, v[4:5], off
        0xbefe0080u | first_active, // s_mov_b32 exec_lo, 0 or 1
        0xbfa00003u,                // s_branch wait
        0xdc520000u,
        0x007c0004u, // global_load_b32 v0, v[4:5], off
        0xbefe0080u | !first_active,
        0xbf8903f7u, // s_waitcnt vmcnt(0)
        0x7e000280u, // v_mov_b32 v0, 0
        0xbfb00000u, // s_endpgm
    };
    const auto image =
        waitcheck_test::make_gfx_code_object(words, EF_AMDGPU_MACH_AMDGCN_GFX1150, true);
    const AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report =
        analyze_waitcnts_for_kernel(object, rocjitsu::IsaFamily::Rdna3_5, 0, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    EXPECT_EQ(report.counter_parity_exact, 1u);
    EXPECT_EQ(report.counter_parity_indeterminate_groups, 0u);
    EXPECT_TRUE(report.counter_underaccounting_diagnostics.empty());
  }
}

TEST(WaitcheckTest, ObjectAnalysisPreservesInfeasiblePathWithReachabilityCacheDisabled) {
  std::vector<uint32_t> program;
  append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
  append_inst(program, sopp(34, 2));          // s_cbranch_scc1 over the load
  append_inst(program, global_load_b32(0));   // load executes only when s0 != 1
  append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
  append_inst(program, sopp(34, 1));          // s_cbranch_scc1 over the wait
  append_inst(program, sopp(64, 0));          // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(1, 0));

  TestCodeObject code_object(program);
  WaitcheckOptions options;
  options.max_reachability_cache_bytes = 0;
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ObjectAnalysisPreservesFeasiblePathWithReachabilityCacheDisabled) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(33, 1)); // s_cbranch_scc0 over the wait
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0 on fallthrough only
  append_inst(program, v_mov_b32(1, 0));

  TestCodeObject code_object(program);
  WaitcheckOptions options;
  options.max_reachability_cache_bytes = 0;
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4, options);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ObjectAnalysisCorrelatesUnsignedRangeChecksAroundWait) {
  std::vector<uint32_t> program;
  append_inst(program, s_cmp_ge_u32(0, 129)); // s0 >= 1
  append_inst(program, sopp(33, 2));          // s_cbranch_scc0 over the load
  append_inst(program, global_load_b32(0));   // load executes only when s0 >= 1
  append_inst(program, s_cmp_ge_u32(0, 129)); // s0 >= 1
  append_inst(program, sopp(33, 1));          // s_cbranch_scc0 over the wait
  append_inst(program, sopp(64, 0));          // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(1, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ObjectAnalysisPreservesPredicatesAndConsumersAcrossNeutralRuns) {
  for (bool rewrite : {false, true}) {
    for (unsigned padding : {0u, 64u}) {
      SCOPED_TRACE(::testing::Message() << "rewrite=" << rewrite << " padding=" << padding);
      std::vector<uint32_t> program;
      auto neutral_run = [&] {
        for (unsigned i = 0; i < padding; ++i) {
          append_inst(program, v_mov_b32(7, 6));
        }
      };
      append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
      append_inst(program, sopp(34, 2));          // skip load when s0 == 1
      append_inst(program, global_load_b32(0));
      neutral_run();
      if (rewrite) {
        append_inst(program, s_mov_b32(0, 129)); // invalidate the load's s0 != 1 fact
      }
      neutral_run();
      append_inst(program, s_cmp_eq_u32(0, 129));
      append_inst(program, sopp(34, 1)); // skip wait when s0 == 1
      append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
      neutral_run();
      std::vector<uint64_t> consumer_offsets;
      for (unsigned dst : {1u, 2u}) {
        consumer_offsets.push_back(program.size() * sizeof(uint32_t));
        append_inst(program, v_mov_b32(dst, 0));
        neutral_run();
      }

      TestCodeObject code_object(program);
      const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), rewrite ? consumer_offsets.size() : 0u)
          << diagnostic_summary(report);
      if (rewrite) {
        for (size_t i = 0; i < consumer_offsets.size(); ++i) {
          EXPECT_EQ(report.diagnostics[i].section_offset, consumer_offsets[i]);
          EXPECT_EQ(report.diagnostics[i].reg.index, 0u);
          EXPECT_EQ(report.diagnostics[i].access, WaitcheckAccessKind::Use);
        }
      }
    }
  }
}

TEST(WaitcheckTest, CorrelatedBranchesPreserveOutOfOrderScalarLoadsAtPartialWait) {
  for (uint32_t count : {0u, 1u}) {
    std::vector<uint32_t> program;
    append_inst(program, s_cmp_eq_u32(10, 129));
    append_inst(program, sopp(34, 4));
    append_inst(program, s_load_b32(4, 16));
    append_inst(program, s_load_b32(5, 16));
    append_inst(program, s_cmp_eq_u32(10, 129));
    append_inst(program, sopp(34, 1));
    append_inst(program, sopp(71, count));
    append_inst(program, s_mov_b32(6, 4));
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported);
    EXPECT_EQ(report.diagnostics_observed, count);
  }
}

TEST(WaitcheckTest, CorrelatedBranchesRetireOrderedLoadsAtPartialWait) {
  for (uint32_t count : {0u, 1u, 2u}) {
    std::vector<uint32_t> program;
    append_inst(program, s_cmp_eq_u32(10, 129));
    append_inst(program, sopp(34, 2 * sizeof(rdna4::VglobalMachineInst) / sizeof(uint32_t)));
    append_inst(program, global_load_b32(0));
    append_inst(program, global_load_b32(1));
    append_inst(program, s_cmp_eq_u32(10, 129));
    append_inst(program, sopp(34, 1));
    append_inst(program, sopp(64, count));
    append_inst(program, v_mov_b32(2, 0));
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.passed() || count == 2) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, count == 2 ? 1u : 0u);
  }
}

TEST(WaitcheckTest, CorrelatedBranchesRequireBothFlatSourceRoutes) {
  for (const bool wait_for_ds : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, s_setreg_imm32_b32(hwreg(26, 0, 2), 2)); // Enable expert scheduling.
    append_inst(program, s_cmp_eq_u32(10, 129));
    append_inst(program, sopp(34, sizeof(rdna4::VflatMachineInst) / sizeof(uint32_t)));
    append_inst(program, flat_load_b32(0));
    append_inst(program, s_cmp_eq_u32(10, 129));
    append_inst(program, sopp(34, 1));
    append_inst(program, sopp(wait_for_ds ? 72 : 64, 0));
    append_inst(program, v_mov_b32(8, 7));
    append_inst(program, s_endpgm());
    const auto report = analyze_gfx12_with_vgpr_allocation(program, EF_AMDGPU_MACH_AMDGCN_GFX1201,
                                                           rocjitsu::IsaFamily::Rdna4, true, 16);
    ASSERT_TRUE(report.complete) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, wait_for_ds ? 0u : 1u);
  }
}

TEST(WaitcheckTest, PredicateChangesBetweenCompareAndBranchKeepHazardReachable) {
  for (bool overwrite_scc : {false, true}) {
    std::vector<uint32_t> program;
    append_inst(program, s_cmp_eq_u32(0, 129));
    if (!overwrite_scc) {
      append_inst(program, s_mov_b32(0, 129));
    }
    append_inst(program, sopp(34, 2));
    append_inst(program, global_load_b32(0));
    append_inst(program, s_cmp_eq_u32(0, 129));
    if (overwrite_scc) {
      program.push_back(0x8c068180); // s_or_b32 s6, 0, 1
    }
    append_inst(program, sopp(34, 1));
    append_inst(program, sopp(64, 0));
    append_inst(program, v_mov_b32(1, 0));
    TestCodeObject object(program);
    const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.diagnostics_observed, 1u) << overwrite_scc;
  }
}

TEST(WaitcheckTest, ObjectAnalysisKeepsPathFeasibleAfterScalarRewrite) {
  std::vector<uint32_t> program;
  append_inst(program, global_load_b32(0));
  append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
  append_inst(program, sopp(34, 3));          // s_cbranch_scc1 to the wait
  append_inst(program, s_mov_b32(0, 129));    // redefine s0, invalidating prior path fact
  append_inst(program, s_cmp_eq_u32(0, 129)); // s0 == 1
  append_inst(program, sopp(34, 1));          // s_cbranch_scc1 over the wait
  append_inst(program, sopp(64, 0));          // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(1, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.cls, RegClass::VGPR);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, ObjectAnalysisRequiresZeroWaitForMixedLoadOrderAtJoin) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 7)); // s_cbranch_scc0 to the else path
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(32, 6)); // s_branch to join
  append_inst(program, global_load_b32(1));
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(64, 1)); // one predecessor still has v0 as newest load
  append_inst(program, v_mov_b32(2, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  for (const auto &diag : report.diagnostics) {
    EXPECT_EQ(diag.counter, WaitCounterKind::Load);
    EXPECT_EQ(diag.access, WaitcheckAccessKind::Use);
    EXPECT_EQ(diag.reg.cls, RegClass::VGPR);
    EXPECT_EQ(diag.reg.index, 0u);
    EXPECT_EQ(diag.required_count, 0u);
  }
}

TEST(WaitcheckTest, ObjectAnalysisAcceptsConsistentOlderLoadAtJoinAfterPartialWait) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 7)); // s_cbranch_scc0 to the else path
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(32, 6)); // s_branch to join
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(64, 1)); // both predecessors have v0 older than v1
  append_inst(program, v_mov_b32(2, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, ObjectAnalysisAcceptsZeroWaitForMixedLoadOrderAtJoin) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(33, 7)); // s_cbranch_scc0 to the else path
  append_inst(program, global_load_b32(0));
  append_inst(program, global_load_b32(1));
  append_inst(program, sopp(32, 6)); // s_branch to join
  append_inst(program, global_load_b32(1));
  append_inst(program, global_load_b32(0));
  append_inst(program, sopp(64, 0)); // s_wait_loadcnt 0
  append_inst(program, v_mov_b32(2, 0));

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, ObjectAnalysisKeepsCdnaPendingDestinationAcrossJoin) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool wait_at_join : {false, true}) {
      SCOPED_TRACE(wait_at_join);
      std::vector<uint32_t> program;
      append_gfx942_v_mov_b32_v4_v2(program);
      append_gfx942_ds_read_b32_v4_v0(program);
      program.push_back(0xbf850001u); // s_cbranch_scc1 skips the overwrite
      append_gfx942_v_mov_b32_v4_v2(program);
      if (wait_at_join) {
        append_gfx942_s_waitcnt_lgkmcnt_0(program);
      }
      append_gfx942_v_mov_b32_v5_v4(program);
      program.push_back(0xbf810000u); // s_endpgm
      TestCodeObject code_object(program);
      auto report = analyze_waitcnts(code_object, arch);

      ASSERT_TRUE(report.supported) << report.analysis_error;
      ASSERT_EQ(report.diagnostics.size(), wait_at_join ? 1u : 2u) << diagnostic_summary(report);
      EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Def);
      EXPECT_EQ(report.diagnostics[0].section_offset, 16u);
      if (!wait_at_join) {
        EXPECT_EQ(report.diagnostics[1].access, WaitcheckAccessKind::Use);
        EXPECT_EQ(report.diagnostics[1].section_offset, 20u);
      }
      for (const auto &diagnostic : report.diagnostics) {
        EXPECT_EQ(diagnostic.counter, WaitCounterKind::Ds);
        EXPECT_EQ(diagnostic.reg, (RegisterRef{RegClass::VGPR, 4, 1}));
        EXPECT_EQ(diagnostic.producer_section_offset, 4u);
        EXPECT_EQ(diagnostic.required_count, 0u);
      }
    }
  }
}

TEST(WaitcheckTest, AcyclicSwitchConvergesWithJoinsInReverseCaseOrder) {
  // Case i reaches slot i. Slots fall through in descending order. Visiting
  // slots before later cases arrive repeatedly propagates every load through
  // the same suffix and exhausts the fixed-point visit limit.
  constexpr uint32_t cases = 420;
  std::vector<uint32_t> code;
  for (uint32_t i = 0; i < cases; ++i) {
    code.insert(code.end(), {0xbf06ff04, i,                      // s_cmp_eq_u32 s4, i
                             0xbf840003,                         // s_cbranch_scc0 next
                             0xdc508000 + 4 * i, 0x08000000,     // global_load_dword v8
                             0xbf820001 + 7 * (cases - i - 1)}); // s_branch slot i
  }
  code.push_back(0xbf810000);                 // No case matched.
  code.insert(code.end(), cases, 0x80068106); // Each slot executes s_add_u32 s6, s6, 1.
  code.insert(code.end(), {0xbf8c0f70, 0x7e0e0308, 0xbf810000}); // vmcnt(0); read v8; end
  WaitcheckKernelInfo kernel;
  kernel.min_vgprs = kernel.max_vgprs = 16;
  const auto report = analyze_waitcnts_for_kernel(TestCodeObject(code), IsaFamily::Cdna3, kernel);
  EXPECT_TRUE(report.passed()) << report.analysis_error << diagnostic_summary(report);
  EXPECT_EQ(report.memory_events_tracked, cases);
}

TEST(WaitcheckTest, PendingEventBudgetAppliesAcrossCfgNodes) {
  // Each join can retain one more alternative load until the final drain.
  std::vector<uint32_t> code;
  for (uint32_t i = 0; i < 16; ++i) {
    code.insert(code.end(), {0xbf068004 + 256 * i, 0xbf840002, // skip unless s4 == i
                             0xdc508000 + 4 * i, 0x08000000}); // global_load_dword v8
  }
  code.insert(code.end(), {0xbf8c0f70, 0x7e0e0308, 0xbf810000});
  TestCodeObject object(code);
  WaitcheckKernelInfo kernel;
  kernel.min_vgprs = kernel.max_vgprs = 16;
  WaitcheckOptions options;
  options.max_diagnostics = 0;
  EXPECT_TRUE(analyze_waitcnts_for_kernel(object, IsaFamily::Cdna3, kernel, options).passed());
  options.max_cfg_event_bytes = 128 * 1024;
  const auto report = analyze_waitcnts_for_kernel(object, IsaFamily::Cdna3, kernel, options);
  EXPECT_TRUE(report.supported);
  EXPECT_FALSE(report.complete);
  EXPECT_FALSE(report.passed());
  EXPECT_EQ(report.kernels_analyzed, 0u);
  EXPECT_NE(report.analysis_error.find("pending-event storage exceeded"), std::string::npos);
}

TEST(WaitcheckTest, ObjectAnalysisConvergesWithRepeatedRegisterLoadsAroundLoop) {
  for (rocjitsu::IsaFamily arch : {rocjitsu::IsaFamily::Cdna3, rocjitsu::IsaFamily::Cdna4}) {
    SCOPED_TRACE(arch);
    for (bool wait_before_use : {false, true}) {
      SCOPED_TRACE(wait_before_use);
      // Reduced from the Tensile GEMM in ROCm/aorta#453. Repeated v0 loads
      // reach the loop through two pre-loop joins. Analysis must converge
      // without losing pending physical destinations as the joins are revisited.
      std::vector<uint32_t> program{
          0xbf850002u,              // s_cbranch_scc1 to the wait
          0xe0501000u, 0x80000008u, // buffer_load_dword v0, v8, s[0:3], 0 offen
          0xbf8c0f70u,              // s_waitcnt vmcnt(0)
          0xbf060100u,              // s_cmp_eq_u32 s0, s1: independent load condition
          0xbf850002u,              // s_cbranch_scc1 to loop header
          0xe0501000u, 0x80000008u, // buffer_load_dword v0, v8, s[0:3], 0 offen
          0xbf060302u,              // loop header: s_cmp_eq_u32 s2, s3
          0xbf850002u,              // s_cbranch_scc1 to exit
          0xbf850001u,              // s_cbranch_scc1 to exit
          0xbf84fffcu,              // s_cbranch_scc0 to loop header
      };
      // A fresh result at the exit must still be diagnosed unless waited for.
      // Convergence must not hide pending events or stop diagnostic emission.
      append_gfx942_buffer_load_dword(program, /*vdst=*/3, /*vaddr=*/8);
      if (wait_before_use) {
        append_gfx942_s_waitcnt_vmcnt_0(program);
      }
      program.push_back(0x7e020300u); // v_mov_b32 v1, v0: observe the loop-carried fact
      program.push_back(0x7e020303u); // v_mov_b32 v1, v3
      program.push_back(0xbf810000u); // s_endpgm
      TestCodeObject code_object(program);
      WaitcheckKernelInfo kernel;
      kernel.entry_offset = 0;
      kernel.code_size = program.size() * sizeof(uint32_t);
      kernel.wavefront_size = 64;
      kernel.min_vgprs = 16;
      kernel.max_vgprs = 16;
      auto report = analyze_waitcnts_for_kernel(code_object, arch, kernel);

      ASSERT_TRUE(report.supported) << report.analysis_error;
      if (wait_before_use) {
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
      } else {
        ASSERT_EQ(report.diagnostics.size(), 2u) << diagnostic_summary(report);
        for (const auto &diagnostic : report.diagnostics) {
          EXPECT_EQ(diagnostic.counter, WaitCounterKind::Load);
          EXPECT_EQ(diagnostic.access, WaitcheckAccessKind::Use);
        }
        EXPECT_EQ(report.diagnostics[0].reg, (RegisterRef{RegClass::VGPR, 0, 1}));
        EXPECT_EQ(report.diagnostics[1].reg, (RegisterRef{RegClass::VGPR, 3, 1}));
      }
    }
  }
}

TEST(WaitcheckTest, ObjectAnalysisReportsLoopCarriedDsLoadUse) {
  std::vector<uint32_t> program;
  append_inst(program, v_mov_b32(1, 0));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(34, static_cast<uint16_t>(-4))); // s_cbranch_scc1 to loop header

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().counter, WaitCounterKind::Ds);
  EXPECT_EQ(report.diagnostics.front().reg, (RegisterRef{RegClass::VGPR, 0, 1}));
  EXPECT_EQ(report.diagnostics.front().access, WaitcheckAccessKind::Use);
}

TEST(WaitcheckTest, ObjectAnalysisRetainsEachLoopCarriedUseAcrossNeutralRuns) {
  for (bool wait : {false, true}) {
    SCOPED_TRACE(wait);
    std::vector<uint32_t> program;
    if (wait) {
      append_inst(program, sopp(70, 0)); // s_wait_dscnt 0 at loop header
    }
    auto neutral_run = [&] {
      for (unsigned i = 0; i < 32; ++i) {
        append_inst(program, v_mov_b32(7, 6));
      }
    };
    neutral_run();
    for (unsigned dst : {1u, 2u}) {
      append_inst(program, v_mov_b32(dst, 0));
      neutral_run();
    }
    append_inst(program, ds_load_b32(0, 4));
    const int32_t backedge = -static_cast<int32_t>(program.size() + 1);
    append_inst(program, sopp(34, static_cast<uint16_t>(backedge)));

    TestCodeObject code_object(program);
    const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    ASSERT_EQ(report.diagnostics.size(), wait ? 0u : 2u) << diagnostic_summary(report);
    if (!wait) {
      EXPECT_EQ(std::ranges::count_if(report.diagnostics,
                                      [](const auto &diag) {
                                        return diag.access == WaitcheckAccessKind::Use &&
                                               diag.reg.index == 0;
                                      }),
                2);
    }
  }
}

TEST(WaitcheckTest, ObjectAnalysisAcceptsLoopCarriedDsLoadUseAfterWait) {
  std::vector<uint32_t> program;
  append_inst(program, sopp(70, 0)); // s_wait_dscnt 0 at loop header
  append_inst(program, v_mov_b32(1, 0));
  append_inst(program, ds_load_b32(0, 4));
  append_inst(program, sopp(34, static_cast<uint16_t>(-5))); // s_cbranch_scc1 to loop header

  TestCodeObject code_object(program);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported);
  EXPECT_TRUE(report.diagnostics.empty());
}

TEST(WaitcheckTest, DescriptorEntryAnalysisIgnoresPaddingAfterEndpgm) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_padded_code_object();
  AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());

  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty());
  EXPECT_EQ(report.instructions_analyzed, 2u);
}

TEST(WaitcheckTest, DescriptorEntryAnalysisStopsAtUnterminatedFunctionEnd) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1250_unterminated_stub_code_object();
  AmdGpuCodeObject code_object(image.data(), image.size());
  const auto kernels = waitcheck_kernels(code_object);

  ASSERT_EQ(kernels.size(), 1u);
  EXPECT_EQ(kernels[0].code_size, 2 * sizeof(uint32_t));

  auto report = analyze_waitcnts_for_kernel(code_object, rocjitsu::IsaFamily::Cdna5, kernels[0]);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
  EXPECT_EQ(report.instructions_analyzed, 1u);
}

TEST(WaitcheckTest, FunctionEntryAnalysisIgnoresInterFunctionPadding) {
  const auto image = rocjitsu::waitcheck_test::make_gfx1200_function_only_padded_code_object();
  AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());

  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.instructions_analyzed, 5u);
}

TEST(WaitcheckTest, SharedKernelEntryDiagnosticsAreReportedOnce) {
  std::vector<uint32_t> words;
  rocjitsu::waitcheck_test::append_inst(words, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(words, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  words.push_back(0xBFB00000U); // s_endpgm

  auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", words}, {"alias", words}}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  constexpr uint64_t kTextOffset = 0x100;
  constexpr uint64_t kTextVaddr = 0x1100;
  constexpr uint64_t kDescriptorSize = 64;
  constexpr uint64_t kEntryOffsetField = 16;
  const uint64_t text_size = 2 * words.size() * sizeof(uint32_t);
  const uint64_t rodata_offset = kTextOffset + text_size;
  const uint64_t rodata_vaddr = kTextVaddr + text_size + 0x1000;
  const uint64_t alias_descriptor_vaddr = rodata_vaddr + kDescriptorSize;
  const int64_t alias_entry_offset =
      static_cast<int64_t>(kTextVaddr) - static_cast<int64_t>(alias_descriptor_vaddr);
  std::memcpy(image.data() + rodata_offset + kDescriptorSize + kEntryOffsetField,
              &alias_entry_offset, sizeof(alias_entry_offset));

  AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());
  const auto kernels = waitcheck_kernels(code_object);
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);

  ASSERT_EQ(kernels.size(), 1u);
  EXPECT_EQ(kernels[0].entry_offset, 0u);
  EXPECT_EQ(kernels[0].alias_descriptor_vaddrs, (std::vector<uint64_t>{alias_descriptor_vaddr}));
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_EQ(report.diagnostics_observed, 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
}

TEST(WaitcheckTest, SharedCalleeDiagnosticIsAttributedToEachKernelEntry) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  // The first kernel visits the same producer and consumer in two call
  // contexts. Count one hazard there and a second one for the other kernel.
  std::vector<uint32_t> first{build_s_call_b64(30, 5, arch).value()};
  append_gfx950_s_waitcnt_vmcnt_0(first);
  first.push_back(build_s_call_b64(30, 3, arch).value());
  first.push_back(build_s_endpgm(arch).value());
  std::vector<uint32_t> second{build_s_call_b64(30, 1, arch).value(), build_s_endpgm(arch).value()};
  std::vector<uint32_t> helper;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(helper);
  helper.push_back(0x7e060300u);                                    // v_mov_b32 v3, v0
  helper.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value()); // s_setpc_b64 s[30:31]
  auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", first}, {"second", second}, {"helper", helper}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
  auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
  auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
  symbols[5] = {}; // Keep the helper STT_FUNC, but remove its dispatch descriptor.
  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const auto kernels = waitcheck_kernels(object);
  ASSERT_EQ(kernels.size(), 2u);
  const auto first_report = analyze_waitcnts_for_kernel(object, arch, kernels[0]);
  const auto second_report = analyze_waitcnts_for_kernel(object, arch, kernels[1]);
  const auto batch = analyze_waitcnts_for_kernels(object, arch, kernels);
  ASSERT_TRUE(first_report.complete && second_report.complete && batch.complete)
      << batch.analysis_error;
  EXPECT_EQ(first_report.diagnostics_observed, 1u) << diagnostic_summary(first_report);
  EXPECT_EQ(second_report.diagnostics_observed, 1u) << diagnostic_summary(second_report);
  ASSERT_EQ(batch.diagnostics_observed, 2u) << diagnostic_summary(batch);
  ASSERT_EQ(batch.diagnostics.size(), 2u);
  EXPECT_NE(batch.diagnostics[0].kernel_entry_offset, batch.diagnostics[1].kernel_entry_offset);
  EXPECT_EQ(batch.diagnostics[0].producer_section_offset,
            batch.diagnostics[1].producer_section_offset);

  WaitcheckOptions options;
  options.check_counter_parity = true;
  options.max_diagnostics = 0;
  const auto counted = analyze_waitcnts(object, arch, options);
  ASSERT_TRUE(counted.supported && counted.complete) << counted.analysis_error;
  EXPECT_EQ(counted.kernels_analyzed, 2u);
  EXPECT_EQ(counted.diagnostics_observed, 2u);
  EXPECT_TRUE(counted.diagnostics.empty());
  EXPECT_TRUE(counted.diagnostics_truncated);
}

TEST(WaitcheckTest, CountOnlyRetainsEveryDistinctLoadAndUsePair) {
  constexpr unsigned loads = 8, uses = 32;
  std::vector<uint32_t> words;
  for (unsigned i = 0; i < loads; ++i) {
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(words);
  }
  words.push_back(0xbf8cffffu);                 // s_waitcnt with no active fields
  words.insert(words.end(), uses, 0x7e020300u); // v_mov_b32 v1, v0
  words.push_back(0xbf810000u);                 // s_endpgm
  const auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", words}, {"second", words}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  options.max_diagnostics = 0;
  const auto report = analyze_waitcnts(object, rocjitsu::IsaFamily::Cdna4, options);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_EQ(report.kernels_analyzed, 2u);
  EXPECT_EQ(report.diagnostics_observed, 2 * loads * uses);
  EXPECT_TRUE(report.diagnostics.empty());
  EXPECT_TRUE(report.diagnostics_truncated);
}

TEST(WaitcheckTest, WeakDescriptorIsAnalyzedBesideStrongDescriptor) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  std::vector<uint32_t> weak;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(weak);
  weak.push_back(0x7e020300u); // v_mov_b32 v1, v0 without vmcnt(0).
  weak.push_back(build_s_endpgm(arch).value());
  const std::vector<uint32_t> strong{build_s_endpgm(arch).value()};
  auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"strong", strong}, {"weak", weak}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
  auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
  auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
  symbols[3].st_info = elf_symbol_info(kElfSymbolBindWeak, kElfSymbolTypeObject);
  symbols[4].st_info = elf_symbol_info(kElfSymbolBindWeak, kElfSymbolTypeFunc);

  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const auto kernels = waitcheck_kernels_exact(object);
  ASSERT_EQ(kernels.size(), 2u);
  const auto report = analyze_waitcnts(object, arch);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_EQ(report.kernels_discovered, 2u);
  EXPECT_EQ(report.kernels_analyzed, 2u);
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics.front().kernel_name, "weak");
}

TEST(WaitcheckTest, SharedWaitParityUsesStrongestRequirementAcrossKernelEntries) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (bool weaker_wait : {false, true}) {
    std::vector<uint32_t> first;
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(first);
    first.push_back(build_s_call_b64(30, 7, arch).value());
    first.push_back(build_s_endpgm(arch).value());
    std::vector<uint32_t> second;
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(second);
    append_gfx950_buffer_load_dword_v1_v8_s0_offen(second);
    second.push_back(build_s_call_b64(30, 1, arch).value());
    second.push_back(build_s_endpgm(arch).value());
    std::vector<uint32_t> helper;
    if (weaker_wait) {
      append_gfx950_s_waitcnt_vmcnt_1(helper);
    } else {
      append_gfx950_s_waitcnt_vmcnt_0(helper);
    }
    helper.push_back(0x7e040300u); // v_mov_b32 v2, v0.
    helper.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"first", first}, {"second", second}, {"helper", helper}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
    auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
    auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
    auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
    symbols[5] = {}; // The helper is a function, not a dispatch entry.
    AmdGpuCodeObject object(image.data(), image.size());
    ASSERT_TRUE(object.is_valid());
    const auto kernels = waitcheck_kernels(object);
    ASSERT_EQ(kernels.size(), 2u);
    WaitcheckOptions options;
    options.check_counter_parity = true;
    for (const auto &report : {analyze_waitcnts(object, arch, options),
                               analyze_waitcnts_for_kernels(object, arch, kernels, options)}) {
      ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
      EXPECT_EQ(report.kernels_analyzed, 2u);
      EXPECT_EQ(report.counter_parity_fields_checked, 1u);
      EXPECT_EQ(report.counter_underaccounting_observed, 0u);
      if (weaker_wait) {
        ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
        EXPECT_EQ(report.diagnostics.front().kernel_name, "first");
      } else {
        EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
        EXPECT_EQ(report.counter_parity_exact, 1u);
      }
    }
  }
}

TEST(WaitcheckTest, SharedWaitParityCannotRelaxWhenVectorSkipIsUnknown) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  constexpr uint32_t dynamic_skip = 0xbf108002;             // s_setvskip s2, 0
  constexpr uint32_t clear_skip = 0xbf108080;               // s_setvskip 0, 0
  const std::vector<uint32_t> first{0xdc508000, 0x007f0002, // global_load_dword v0, v[2:3]
                                    0xdc508000, 0x017f0002, // global_load_dword v1, v[2:3]
                                    0xbf820004};            // s_branch to the shared wait
  WaitcheckOptions options;
  options.check_counter_parity = true;
  for (uint32_t skip : {dynamic_skip, clear_skip}) {
    for (unsigned count : {0u, 1u}) {
      SCOPED_TRACE(testing::Message() << "skip=" << skip << " vmcnt=" << count);
      const std::vector<uint32_t> second{0xdc508000,
                                         0x007f0002, // global_load_dword v0, v[2:3]
                                         skip,
                                         0xbf820000,          // Set VSKIP and branch.
                                         0xbf8c0f70u + count, // s_waitcnt vmcnt(count)
                                         0x7e040300,          // v_mov_b32 v2, v0
                                         clear_skip,
                                         0xbf810000}; // Clear VSKIP and end.
      const auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
          {{"first", first}, {"second", second}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
      const AmdGpuCodeObject object(image.data(), image.size());
      auto kernels = waitcheck_kernels(object);
      ASSERT_EQ(kernels.size(), 2u);
      if (skip == dynamic_skip && count == 0) {
        const auto alone = analyze_waitcnts_for_kernel(object, arch, kernels.front(), options);
        ASSERT_TRUE(alone.supported && alone.complete) << alone.analysis_error;
        ASSERT_EQ(alone.counter_underaccounting_diagnostics.size(), 1u);
        EXPECT_EQ(alone.counter_underaccounting_diagnostics.front().required_count, 1u);
      }
      std::ranges::reverse(kernels);
      // An early veto must survive either visit order without counting a field twice.
      for (const auto &report : {analyze_waitcnts(object, arch, options),
                                 analyze_waitcnts_for_kernels(object, arch, kernels, options)}) {
        ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
        EXPECT_EQ(report.kernels_analyzed, 2u);
        EXPECT_EQ(report.counter_parity_fields_checked, 1u);
        EXPECT_EQ(report.counter_parity_indeterminate_groups, unsigned(skip == dynamic_skip));
        EXPECT_EQ(report.counter_parity_exact, unsigned(skip == clear_skip && count == 0));
        EXPECT_EQ(report.counter_underaccounting_observed, 0u);
        ASSERT_EQ(report.diagnostics.size(), count) << diagnostic_summary(report);
        if (count) {
          EXPECT_EQ(report.diagnostics.front().kernel_name, "second");
          EXPECT_EQ(report.diagnostics.front().required_count, 0u);
        }
      }
    }
  }
}

TEST(WaitcheckTest, SharedWaitParityIdentifiesTheFieldWhenOneEntrySkipsAPrefix) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  std::vector<uint32_t> first;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(first);
  first.push_back(0xbf820005u); // s_branch directly to the shared vmcnt(0).

  for (auto prefix : {append_gfx950_s_waitcnt_lgkmcnt_0, append_gfx950_s_waitcnt_vmcnt_1,
                      append_gfx950_s_waitcnt_vmcnt_0}) {
    std::vector<uint32_t> second;
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(second);
    append_gfx950_buffer_load_dword_v1_v8_s0_offen(second);
    prefix(second);
    SCOPED_TRACE(second.back());
    append_gfx950_s_waitcnt_vmcnt_0(second);
    second.push_back(0x7e040300u); // v_mov_b32 v2, v0.
    second.push_back(build_s_endpgm(arch).value());
    const auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"first", first}, {"second", second}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
    AmdGpuCodeObject object(image.data(), image.size());
    WaitcheckOptions options;
    options.check_counter_parity = true;
    const auto report = analyze_waitcnts(object, arch, options);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_EQ(report.kernels_analyzed, 2u);
    EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
    // Only the first entry needs vmcnt(0). The other has a younger load.
    const bool lgkm = prefix == append_gfx950_s_waitcnt_lgkmcnt_0;
    EXPECT_EQ(report.counter_parity_fields_checked, lgkm ? 2u : 1u);
    EXPECT_EQ(report.counter_parity_exact, 1u);
    EXPECT_EQ(report.counter_underaccounting_observed, lgkm ? 1u : 0u);
    if (lgkm) {
      ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
      EXPECT_EQ(report.counter_underaccounting_diagnostics.front().counter, WaitCounterKind::Ds);
    }
  }
}

TEST(WaitcheckTest, DeferredSharedParityKeepsOriginatingKernelIdentity) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  const std::vector<uint32_t> first{build_s_call_b64(30, 3, arch).value(),
                                    build_s_endpgm(arch).value()};
  const std::vector<uint32_t> second{build_s_call_b64(30, 1, arch).value(),
                                     build_s_endpgm(arch).value()};
  std::vector<uint32_t> helper;
  append_gfx950_s_waitcnt_vmcnt_0(helper);
  helper.push_back(0x7e040303u); // v_mov_b32 v2, v3; no memory dependency.
  helper.push_back(build_sop1_encoding(arch, 0x1d, 0, 30).value());
  auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"first", first}, {"second", second}, {"helper", helper}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
  auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
  auto *shdrs = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
  auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + shdrs[3].sh_offset);
  symbols[5] = {};
  AmdGpuCodeObject object(image.data(), image.size());
  WaitcheckOptions options;
  options.check_counter_parity = true;
  const auto report = analyze_waitcnts(object, arch, options);
  ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
  EXPECT_EQ(report.counter_parity_fields_checked, 1u);
  EXPECT_EQ(report.counter_underaccounting_observed, 1u);
  ASSERT_EQ(report.counter_underaccounting_diagnostics.size(), 1u);
  EXPECT_EQ(report.counter_underaccounting_diagnostics.front().kernel_name, "first");
}

TEST(WaitcheckTest, SharedKernelEntryPreservesDistinctWaveModes) {
  const std::vector<uint32_t> words{0xBFB00000U}; // s_endpgm.
  auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"wave64", words}, {"wave32", words}}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  constexpr uint64_t kTextOffset = 0x100;
  constexpr uint64_t kTextVaddr = 0x1100;
  constexpr uint64_t kDescriptorSize = 64;
  constexpr uint64_t kEntryOffsetField = 16;
  constexpr uint64_t kPropertiesField = 56;
  constexpr uint16_t kWave32 = 1u << 10u;
  const uint64_t text_size = 2 * words.size() * sizeof(uint32_t);
  const uint64_t rodata_offset = kTextOffset + text_size;
  const uint64_t rodata_vaddr = kTextVaddr + text_size + 0x1000;
  const uint64_t wave32_descriptor_vaddr = rodata_vaddr + kDescriptorSize;
  const int64_t shared_entry_offset =
      static_cast<int64_t>(kTextVaddr) - static_cast<int64_t>(wave32_descriptor_vaddr);
  std::memcpy(image.data() + rodata_offset + kDescriptorSize + kEntryOffsetField,
              &shared_entry_offset, sizeof(shared_entry_offset));
  std::memcpy(image.data() + rodata_offset + kDescriptorSize + kPropertiesField, &kWave32,
              sizeof(kWave32));

  AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());
  const auto kernels = waitcheck_kernels(code_object);

  ASSERT_EQ(kernels.size(), 2u);
  EXPECT_EQ(kernels[0].entry_offset, 0u);
  EXPECT_EQ(kernels[1].entry_offset, 0u);
  EXPECT_NE(kernels[0].wavefront_size, kernels[1].wavefront_size);
  const auto report = analyze_waitcnts_for_kernel(code_object, rocjitsu::IsaFamily::Rdna4, 0);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_EQ(report.kernels_analyzed, 2u);
}

TEST(WaitcheckTest, KnownKernelBatchReportsHazardsFromCompletedEntries) {
  std::vector<uint32_t> hazardous;
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::global_load_b32(0));
  rocjitsu::waitcheck_test::append_inst(hazardous, rocjitsu::waitcheck_test::v_mov_b32(1, 0));
  hazardous.push_back(0xBFB00000U); // s_endpgm
  const std::vector<uint32_t> clean{0xBFB00000U};
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"hazardous", hazardous}, {"clean", clean}}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());
  const auto kernels = waitcheck_kernels(code_object);
  ASSERT_EQ(kernels.size(), 2u);

  const auto report =
      analyze_waitcnts_for_kernels(code_object, rocjitsu::IsaFamily::Rdna4, kernels);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_EQ(report.kernels_discovered, 2u);
  EXPECT_EQ(report.kernels_analyzed, 2u);
  EXPECT_EQ(report.diagnostics_observed, 1u) << diagnostic_summary(report);
}

TEST(WaitcheckTest, KnownKernelBatchCountsOnlyCompleteEntries) {
  const std::vector<uint32_t> unresolved{build_s_setpc_b64(8, rocjitsu::IsaFamily::Rdna4).value()};
  const std::vector<uint32_t> clean{0xBFB00000U};
  const auto image = rocjitsu::waitcheck_test::make_gfx_multi_kernel_code_object(
      {{"unresolved", unresolved}, {"clean", clean}}, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  const AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());
  const auto kernels = waitcheck_kernels(code_object);
  ASSERT_EQ(kernels.size(), 2u);

  const auto report =
      analyze_waitcnts_for_kernels(code_object, rocjitsu::IsaFamily::Rdna4, kernels);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete);
  EXPECT_EQ(report.kernels_discovered, 2u);
  EXPECT_EQ(report.kernels_analyzed, 1u);
}

TEST(WaitcheckTest, Gfx950ResolvedSwappcHelperWaitAppliesBeforeContinuation) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;

  // The kernel leaves a VMEM result pending, builds the helper address relative
  // to s_getpc, and uses s_swappc to call it. The helper's entry wait is the only
  // wait before the continuation consumes v0. The checker must decode the
  // proven helper target without walking unrelated .text bytes and propagate
  // the helper state back through its matching s[30:31] return.
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);                               // 0x00.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x08.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x0c.
  program.push_back(24);           // 0x10 -> 0x24.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x14.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x18.
  append_gfx950_v_mov_b32_v1_v0(program);                                                // 0x1c.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());                 // 0x20.
  append_gfx950_s_waitcnt_vmcnt_0(program); // 0x24 helper.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0,
                                        kReturnSreg)
                        .value()); // 0x28 return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950ResolvedSwappcPropagatesHelperLoadToContinuation) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;

  std::vector<uint32_t> program;
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x00.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x04.
  program.push_back(24);           // 0x08 -> 0x1c.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x0c.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x10.
  append_gfx950_v_mov_b32_v1_v0(program);                                                // 0x14.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());                 // 0x18.
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program); // 0x1c helper.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0,
                                        kReturnSreg)
                        .value()); // 0x24 return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);

  ASSERT_TRUE(report.supported) << report.analysis_error;
  ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
  EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
  EXPECT_EQ(report.diagnostics[0].access, WaitcheckAccessKind::Use);
  EXPECT_EQ(report.diagnostics[0].reg.index, 0u);
}

TEST(WaitcheckTest, Gfx950RecoveredSetpcTargetOverridesMatchingReturnRegister) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (uint16_t target_sreg : {uint16_t{28}, uint16_t{30}}) {
    SCOPED_TRACE(target_sreg);
    std::vector<uint32_t> program;
    program.push_back(build_s_call_b64(30, 3, arch).value()); // Helper at 0x10.
    append_gfx950_s_waitcnt_vmcnt_0(program);
    append_gfx950_v_mov_b32_v1_v0(program);
    program.push_back(build_s_endpgm(arch).value());
    ASSERT_EQ(program.size() * sizeof(uint32_t), 0x10u);
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
    program.push_back(0xbea0011eu); // Save caller link s[30:31] in s[32:33].
    program.push_back(build_s_getpc_b64(target_sreg, arch).value());
    const uint64_t getpc_result = program.size() * sizeof(uint32_t);
    program.push_back(build_s_add_u32(target_sreg, target_sreg, 255, arch).value());
    const size_t delta_word = program.size();
    program.push_back(0);
    program.push_back(build_s_addc_u32(target_sreg + 1, target_sreg + 1, 128, arch).value());
    program.push_back(build_s_setpc_b64(target_sreg, arch).value());
    const uint64_t target = program.size() * sizeof(uint32_t);
    program[delta_word] = static_cast<uint32_t>(target - getpc_result);
    append_gfx950_v_mov_b32_v1_v0(program); // Recovered local target reads pending v0.
    program.push_back(0xbe9e0120u);         // Restore the caller link.
    program.push_back(build_s_setpc_b64(30, arch).value());

    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.supported && report.complete) << report.analysis_error;
    EXPECT_TRUE(std::ranges::any_of(report.diagnostics, [&](const auto &d) {
      return d.counter == WaitCounterKind::Load && d.section_offset == target && d.reg.index == 0;
    })) << diagnostic_summary(report);
  }
}

void check_scalar_return_aliases(rocjitsu::IsaFamily arch) {
  // Both a call and a scalar move discard an out-of-range destination.
  // Reading that pair can then use s[0:1] as a different jump target.
  // With 80 SGPRs, s[74:75] and s[78:79] alias FLAT_SCRATCH and VCC.
  // A write through the named selector also destroys an allocated link.
  for (const uint16_t pair : {74, 78, 80}) {
    SCOPED_TRACE(pair);
    for (bool backup : {false, true}) {
      SCOPED_TRACE(backup);
      const uint16_t link = backup ? 30 : pair;
      std::vector<uint32_t> program{build_s_call_b64(link, 1, arch).value(),
                                    build_s_endpgm(arch).value()};
      if (backup) {
        program.push_back(build_sop1_encoding(arch, 0x01, pair, 30).value());
      }
      if (pair < 80) {
        const uint16_t special = pair == 74 ? 102 : 106;
        program.push_back(build_sop1_encoding(arch, 0x01, special, 0).value());
      }
      if (backup) {
        program.push_back(build_sop1_encoding(arch, 0x01, 30, pair).value());
      }
      program.push_back(build_s_setpc_b64(link, arch).value());

      const auto image = waitcheck_test::make_gfx_code_object(program, elf_mach_for_arch(arch));
      const AmdGpuCodeObject object(image.data(), image.size());
      for (uint32_t requested : {80u, 88u}) {
        SCOPED_TRACE(requested);
        amdhsa::kernel_descriptor_t kd{};
        RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1,
                           amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                           requested / 8 - 1);
        const auto kernel = waitcheck_kernel_from_descriptor("waitcheck", 0, 0, 0, arch, kd);
        const auto report = analyze_waitcnts_for_kernel(object, arch, kernel);
        ASSERT_TRUE(report.supported) << report.analysis_error;
        EXPECT_EQ(report.complete, requested > 80) << report.analysis_error;
        if (requested == 80) {
          EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
        }
      }
    }
  }
}

TEST(WaitcheckTest, Gfx942RequiresAllocatedScalarReturnAndBackupPairs) {
  check_scalar_return_aliases(rocjitsu::IsaFamily::Cdna3);
}

TEST(WaitcheckTest, Gfx950RequiresAllocatedScalarReturnAndBackupPairs) {
  check_scalar_return_aliases(rocjitsu::IsaFamily::Cdna4);
}

TEST(WaitcheckTest, Gfx950OverwrittenReturnPairLeavesIndirectJumpIncomplete) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  std::vector<uint32_t> program;
  program.push_back(build_s_call_b64(30, 3, arch).value()); // Helper at 0x10.
  append_gfx950_s_waitcnt_vmcnt_0(program);
  append_gfx950_v_mov_b32_v1_v0(program);
  program.push_back(build_s_endpgm(arch).value());
  ASSERT_EQ(program.size() * sizeof(uint32_t), 0x10u);
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  program.push_back(build_sop1_encoding(arch, 0x01, 30, 8).value()); // s_mov_b64 s[30:31],s[8:9]
  program.push_back(build_s_setpc_b64(30, arch).value());

  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject object(image.data(), image.size());
  const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
  ASSERT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete) << diagnostic_summary(report);
  EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos)
      << report.analysis_error;
}

TEST(WaitcheckTest, Gfx950StandaloneHelperRequiresProvenExternalReturnLink) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  std::vector<uint32_t> program;
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
  program.push_back(build_sop1_encoding(arch, 0x01, 30, 8).value()); // Unknown target in s[8:9].
  program.push_back(build_s_setpc_b64(30, arch).value());
  auto image = waitcheck_test::make_gfx_function_only_code_object({{"helper", program}},
                                                                  EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject object(image.data(), image.size());
  ASSERT_TRUE(object.is_valid());
  const auto unknown = analyze_waitcnts(object, arch);
  EXPECT_TRUE(unknown.supported) << unknown.analysis_error;
  EXPECT_FALSE(unknown.complete) << diagnostic_summary(unknown);
  EXPECT_NE(unknown.analysis_error.find("incomplete control flow"), std::string::npos);

  // An untouched incoming link is a valid return to the external caller.
  program.erase(program.begin() + 2);
  image = waitcheck_test::make_gfx_function_only_code_object({{"helper", program}},
                                                             EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject returned(image.data(), image.size());
  ASSERT_TRUE(returned.is_valid());
  const auto direct_return = analyze_waitcnts(returned, arch);
  EXPECT_TRUE(direct_return.supported && !direct_return.complete) << direct_return.analysis_error;

  program.insert(program.begin() + 2,
                 build_sop1_encoding(arch, 0x01, 32, 30).value()); // Save incoming link.
  program.insert(program.begin() + 3,
                 build_sop1_encoding(arch, 0x01, 30, 8).value()); // Reuse link registers.
  program.insert(program.begin() + 4,
                 build_sop1_encoding(arch, 0x01, 30, 32).value()); // Restore incoming link.
  image = waitcheck_test::make_gfx_function_only_code_object({{"helper", program}},
                                                             EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject restored(image.data(), image.size());
  ASSERT_TRUE(restored.is_valid());
  const auto restored_return = analyze_waitcnts(restored, arch);
  EXPECT_TRUE(restored_return.supported && !restored_return.complete)
      << restored_return.analysis_error;
}

TEST(WaitcheckTest, RawIndirectTransfersRequireCfgBeforeFollowingWords) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (uint32_t transfer :
       {build_s_setpc_b64(8, arch).value(), build_s_swappc_b64(30, 8, arch).value()}) {
    std::vector<uint32_t> program;
    append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
    program.push_back(transfer);
    append_gfx950_s_waitcnt_vmcnt_0(program);
    append_gfx950_v_mov_b32_v1_v0(program);
    const auto report = analyze_waitcnts(std::span<const uint32_t>(program), arch);
    EXPECT_TRUE(report.supported) << report.analysis_error;
    EXPECT_FALSE(report.complete) << diagnostic_summary(report);
    EXPECT_FALSE(report.passed());
    EXPECT_NE(report.analysis_error.find("control flow"), std::string::npos);
  }
}

TEST(WaitcheckTest, Gfx950NestedCallRestoresLinkFromProvenVgprLanes) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (const auto &[clobber_spill, enable_vskip] :
       {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
    SCOPED_TRACE(testing::Message() << clobber_spill << '/' << enable_vskip);
    std::vector<uint32_t> program;
    program.push_back(build_s_call_b64(30, 1, arch).value()); // Helper at 0x08.
    program.push_back(build_s_endpgm(arch).value());
    if (enable_vskip) {
      program.push_back(0xbf108081u); // VSKIP can suppress both lane writes.
    }
    const size_t first_write = program.size();
    program.insert(program.end(), {0xd28a0002u, 0x0001001eu,   // v_writelane v2,s30,0.
                                   0xd28a0002u, 0x0001021fu}); // v_writelane v2,s31,1.
    const size_t inner_call = program.size();
    program.push_back(0);
    if (clobber_spill) {
      program.push_back(0x7e040300u); // v_mov_b32 v2,v0 destroys both saved lanes.
    }
    if (enable_vskip) {
      program.push_back(0xbf108080u); // Disable VSKIP before the lane reads.
    }
    program.insert(program.end(), {0xd289001eu, 0x00010102u,   // v_readlane s30,v2,0.
                                   0xd289001fu, 0x00010302u}); // v_readlane s31,v2,1.
    program.push_back(build_s_setpc_b64(30, arch).value());
    const size_t leaf = program.size();
    program[inner_call] =
        build_s_call_b64(30, static_cast<int>(leaf - inner_call - 1), arch).value();
    program.push_back(build_s_setpc_b64(30, arch).value());

    auto decoder = Decoder::create(arch);
    std::unique_ptr<Instruction> write(
        decode_valid(*decoder, &program[first_write], first_write * sizeof(uint32_t)));
    ASSERT_NE(write, nullptr);
    EXPECT_EQ(write->mnemonic(), "v_writelane_b32");
    EXPECT_EQ(write->num_src_operands(), 3);
    EXPECT_EQ(write->src_operand(1)->to_register_ref(), (RegisterRef{RegClass::SGPR, 30, 1}));
    EXPECT_EQ(write->src_operand(2)->const_value(), 0);
    EXPECT_TRUE(write->is_vskip_affected());
    const size_t read_index = inner_call + 1 + (clobber_spill ? 1 : 0) + (enable_vskip ? 1 : 0);
    std::unique_ptr<Instruction> read(
        decode_valid(*decoder, &program[read_index], read_index * sizeof(uint32_t)));
    ASSERT_NE(read, nullptr);
    EXPECT_EQ(read->mnemonic(), "v_readlane_b32");
    EXPECT_EQ(read->dst_operand(0)->to_register_ref(), (RegisterRef{RegClass::SGPR, 30, 1}));
    EXPECT_EQ(read->src_operand(0)->to_register_ref(), (RegisterRef{RegClass::VGPR, 2, 1}));
    EXPECT_EQ(read->src_operand(1)->const_value(), 0);
    EXPECT_TRUE(read->is_vskip_affected());

    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, !clobber_spill && !enable_vskip) << report.analysis_error << '\n'
                                                                << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, Gfx950LinkSpillCannotUseTheAccumulatorAllocation) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  const std::vector<uint32_t> program{
      build_s_call_b64(30, 1, arch).value(),
      build_s_endpgm(arch).value(),
      0xd28a007cu,
      0x0001001eu, // v_writelane_b32 v124, s30, 0
      0xd28a007cu,
      0x0001021fu, // v_writelane_b32 v124, s31, 1
      0xd289001eu,
      0x0001017cu, // v_readlane_b32 s30, v124, 0
      0xd289001fu,
      0x0001037cu, // v_readlane_b32 s31, v124, 1
      build_s_setpc_b64(30, arch).value(),
  };
  const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  const AmdGpuCodeObject object(image.data(), image.size());
  for (uint32_t split : {32u, 128u}) {
    SCOPED_TRACE(split);
    amdhsa::kernel_descriptor_t kd{};
    kd.compute_pgm_rsrc1 = 15; // 128 total VGPRs.
    kd.compute_pgm_rsrc3 = split / 4 - 1;
    const auto kernel = waitcheck_kernel_from_descriptor("waitcheck", 0, 0, 0, arch, kd);
    const auto report = analyze_waitcnts_for_kernel(object, arch, kernel);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, split == 128) << report.analysis_error;
    if (split == 32) {
      EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
    }
  }
}

TEST(WaitcheckTest, Gfx942IndexedLaneReadsCannotProveAReturn) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna3;
  // MODE[27] can enable indexing before the link is saved. Unrelated
  // writes and a literal clear leave the fixed lane addresses intact.
  for (const auto &[setup, indexed] :
       {std::pair{std::vector<uint32_t>{0xbf110181u}, true},    // s_set_gpr_idx_on 1, gpr_idx(SRC0)
        std::pair{std::vector<uint32_t>{0xb90e06c1u}, true},    // MODE[27] = s14
        std::pair{std::vector<uint32_t>{0xba0006c1u, 1}, true}, // MODE[27] = 1
        std::pair{std::vector<uint32_t>{0xba0006c1u, 0}, false}, // MODE[27] = 0
        std::pair{std::vector<uint32_t>{0xb90e0001u}, false}}) { // MODE[0] = s14
    SCOPED_TRACE(testing::Message() << std::hex << setup.front() << '/' << indexed);
    std::vector<uint32_t> program{build_s_call_b64(30, 1, arch).value(),
                                  build_s_endpgm(arch).value()};
    program.insert(program.end(), setup.begin(), setup.end());
    program.insert(program.end(), {
                                      0xd28a007cu,
                                      0x0001001eu, // v_writelane_b32 v124, s30, 0
                                      0xd28a007cu,
                                      0x0001021fu, // v_writelane_b32 v124, s31, 1
                                      0xd289001eu,
                                      0x0001017cu, // v_readlane_b32 s30, v124, 0
                                      0xd289001fu,
                                      0x0001037cu, // v_readlane_b32 s31, v124, 1
                                      build_s_setpc_b64(30, arch).value(),
                                  });
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX942);
    const AmdGpuCodeObject object(image.data(), image.size());
    amdhsa::kernel_descriptor_t kd{};
    kd.compute_pgm_rsrc1 = 15; // 128 allocated ordinary VGPRs.
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT,
                       5); // s[30:31] must be ordinary storage, clear of VCC.
    kd.compute_pgm_rsrc3 = 31;
    const auto kernel = waitcheck_kernel_from_descriptor("waitcheck", 0, 0, 0, arch, kd);
    const auto report = analyze_waitcnts_for_kernel(object, arch, kernel);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, !indexed) << report.analysis_error;
    if (indexed) {
      EXPECT_NE(report.analysis_error.find("incomplete control flow"), std::string::npos);
    }
  }
}

TEST(WaitcheckTest, Gfx950RepeatedLinkSpillCanRestoreEitherLiveCopy) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (uint32_t restore : {2u, 3u}) {
    for (uint32_t clobber : {2u, 3u}) {
      SCOPED_TRACE(testing::Message() << restore << '/' << clobber);
      std::vector<uint32_t> program{build_s_call_b64(30, 2, arch).value()};
      append_gfx950_v_mov_b32_v1_v0(program); // Read the helper's pending load.
      program.push_back(build_s_endpgm(arch).value());
      for (uint32_t vgpr : {2u, 3u}) {
        program.insert(program.end(), {0xd28a0000u | vgpr, 0x0001001eu,   // Save s30 in lane 0.
                                       0xd28a0000u | vgpr, 0x0001021fu}); // Save s31 in lane 1.
      }
      program.push_back(build_sop1_encoding(arch, 0x01, 30, 8).value()); // Reuse s[30:31].
      program.insert(program.end(),
                     {0xd28a0000u | clobber, 0x00010208u,   // Overwrite lane 1 with s8.
                      0xd289001eu, 0x00010100u | restore,   // Restore s30.
                      0xd289001fu, 0x00010300u | restore}); // Restore s31.
      append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);
      program.push_back(build_s_setpc_b64(30, arch).value());

      const auto image =
          waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      ASSERT_EQ(report.complete, clobber != restore) << report.analysis_error;
      if (report.complete) {
        ASSERT_EQ(report.diagnostics.size(), 1u) << diagnostic_summary(report);
        EXPECT_EQ(report.diagnostics[0].counter, WaitCounterKind::Load);
        EXPECT_EQ(report.diagnostics[0].section_offset, 4u);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx950SymbolledCalleePreservesAbiSavedLinkLane) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  for (const auto &[spill_vgpr, symbolled_leaf] :
       {std::pair{40u, true}, std::pair{40u, false}, std::pair{2u, true}}) {
    SCOPED_TRACE(testing::Message() << spill_vgpr << '/' << symbolled_leaf);
    std::vector<uint32_t> caller{build_s_call_b64(30, 1, arch).value(),
                                 build_s_endpgm(arch).value()};
    std::vector<uint32_t> outer{0xd28a0000u | spill_vgpr,
                                0x0001001eu, // Save s30 in lane 0.
                                0xd28a0000u | spill_vgpr,
                                0x0001021fu, // Save s31 in lane 1.
                                build_s_call_b64(30, 5, arch).value(),
                                0xd289001eu,
                                0x00010100u | spill_vgpr, // Restore s30.
                                0xd289001fu,
                                0x00010300u | spill_vgpr, // Restore s31.
                                build_s_setpc_b64(30, arch).value()};
    std::vector<uint32_t> leaf{0xdc70401cu,
                               0x00200000u | (spill_vgpr << 8),  // Save the VGPR in scratch.
                               0x7e000300u | (spill_vgpr << 17), // Clobber it temporarily.
                               0xdc50401cu,
                               (spill_vgpr << 24) | 0x00200000u, // Restore the VGPR.
                               build_s_setpc_b64(30, arch).value()};
    auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"caller", caller}, {"outer", outer}, {"leaf", leaf}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
    if (!symbolled_leaf) {
      const auto *ehdr = reinterpret_cast<const Elf64_Ehdr *>(image.data());
      const auto *sections = reinterpret_cast<const Elf64_Shdr *>(image.data() + ehdr->e_shoff);
      auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + sections[3].sh_offset);
      symbols[6].st_info = 0; // Keep the leaf code but remove its ABI function symbol.
    }
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, spill_vgpr == 40 && symbolled_leaf) << diagnostic_summary(report);
  }
}

TEST(WaitcheckTest, CdnaLocalCallCanOverwriteTheOuterReturnLane) {
  for (auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    const auto machine =
        arch == IsaFamily::Cdna3 ? EF_AMDGPU_MACH_AMDGCN_GFX942 : EF_AMDGPU_MACH_AMDGCN_GFX950;
    // Returning to +4 exits. A leaf that adds four to the link reaches an
    // unwaited DS result at +8, so assuming a normal return would hide it.
    const std::vector<uint32_t> caller{
        0xba9e0005u, 0xbf810000u, // s_call_b64 s[30:31], outer; s_endpgm
        0xd86c0000u, 0x01000000u, // ds_read_b32 v1, v0
        0x7e040301u, 0xbf810000u, // v_mov_b32 v2, v1; s_endpgm
    };
    const std::vector<uint32_t> outer{
        0xd28a0028u, 0x0001001eu, // v_writelane_b32 v40, s30, 0
        0xd28a0028u, 0x0001021fu, // v_writelane_b32 v40, s31, 1
        0xba980006u,              // s_call_b64 s[24:25], leaf
        0xd289001eu, 0x00010128u, // v_readlane_b32 s30, v40, 0
        0xd289001fu, 0x00010328u, // v_readlane_b32 s31, v40, 1
        0xbf800004u, 0xbe801d1eu, // s_nop 4; s_setpc_b64 s[30:31]
    };
    amdhsa::kernel_descriptor_t kd{};
    kd.compute_pgm_rsrc1 = 7; // Allocate 64 VGPRs and 64 SGPRs.
    kd.compute_pgm_rsrc3 = 15;
    RJ_AMDHSA_BITS_SET(kd.compute_pgm_rsrc1,
                       amdhsa::COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT, 7);
    const auto kernel = waitcheck_kernel_from_descriptor("caller", 0, 0, 0, arch, kd);
    for (uint32_t lane : {0u, 2u}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << lane);
      // The leaf has a function symbol but uses s[24:25] for its return link.
      const std::vector<uint32_t> leaf{
          0x800c841eu,                            // s_add_u32 s12, s30, 4
          0xd28a0028u, 0x0001000cu | (lane << 9), // v_writelane_b32 v40, s12, lane
          0xbf800004u, 0xbe801d18u,               // s_nop 4; s_setpc_b64 s[24:25]
      };
      const auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
          {{"caller", caller}, {"outer", outer}, {"leaf", leaf}}, machine);
      const AmdGpuCodeObject object(image.data(), image.size());
      const auto report = analyze_waitcnts_for_kernel(object, arch, kernel);
      ASSERT_TRUE(report.supported) << report.analysis_error;
      EXPECT_EQ(report.complete, lane != 0) << report.analysis_error;
      if (lane == 0) {
        EXPECT_NE(report.analysis_error.find("incomplete control flow in .text+0x40"),
                  std::string::npos);
      }
    }
  }
}

TEST(WaitcheckTest, Gfx950NestedLinkRestoreCannotRestoreCallerFromBorrowedLanes) {
  constexpr auto arch = rocjitsu::IsaFamily::Cdna4;
  const auto save = {0xd28a0028u, 0x0001001eu,  // v_writelane v40,s30,0
                     0xd28a0028u, 0x0001021fu}; // v_writelane v40,s31,1
  const auto read = {0xd289001eu, 0x00010128u,  // v_readlane s30,v40,0
                     0xd289001fu, 0x00010328u}; // v_readlane s31,v40,1
  const std::vector<uint32_t> caller{build_s_call_b64(30, 1, arch).value(),
                                     build_s_endpgm(arch).value()};
  std::vector<uint32_t> leaf{0x7e060328u}; // Save v40 in v3.
  leaf.insert(leaf.end(), save);
  leaf.push_back(0xbe9e0180u); // s_mov_b64 s[30:31],0
  leaf.insert(leaf.end(), read);
  leaf.push_back(0x7e500303u); // Restore v40 from v3.
  leaf.push_back(build_s_setpc_b64(30, arch).value());
  for (bool restore : {false, true}) {
    SCOPED_TRACE(restore);
    std::vector<uint32_t> outer{0x7e040328u}; // Save v40 in v2.
    outer.insert(outer.end(), save);
    outer.push_back(build_s_call_b64(30, restore ? 6 : 2, arch).value());
    // The leaf leaves its own continuation in s[30:31]. Only an explicit
    // read of v40 after the leaf returns can recover the caller's link.
    if (restore) {
      outer.insert(outer.end(), read);
    }
    outer.push_back(0x7e500302u); // Restore v40 from v2.
    outer.push_back(build_s_setpc_b64(30, arch).value());
    const auto image = waitcheck_test::make_gfx_multi_kernel_code_object(
        {{"caller", caller}, {"outer", outer}, {"leaf", leaf}}, EF_AMDGPU_MACH_AMDGCN_GFX950);
    const AmdGpuCodeObject object(image.data(), image.size());
    const auto report = analyze_waitcnts_for_kernel(object, arch, 0);
    ASSERT_TRUE(report.supported) << report.analysis_error;
    EXPECT_EQ(report.complete, restore) << report.analysis_error;
    if (!restore) {
      EXPECT_NE(report.analysis_error.find("incomplete control flow in .text+0x24"),
                std::string::npos);
    }
  }
}

TEST(WaitcheckTest, Gfx950SharedSwappcReturnsToMatchingContinuation) {
  constexpr uint16_t kTargetSreg = 8;
  constexpr uint16_t kReturnSreg = 30;
  constexpr uint16_t kLiteralOperand = 255;
  constexpr uint16_t kInlineInt0 = 128;

  // The branch selects exactly one call to the shared helper. The B1 path has
  // a pending VMEM load but waits in its own continuation. Pairing the helper's
  // return with the B0 continuation would create an impossible path to the B0
  // v0 consumer and a false missing-wait diagnostic.
  std::vector<uint32_t> program;
  program.push_back(0xBF840007u); // 0x00: s_cbranch_scc0 to B1 at 0x20.

  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x04.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x08.
  program.push_back(60);           // Base 0x08 -> helper 0x44.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x10.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x14.
  append_gfx950_v_mov_b32_v1_v0(program);                                                // 0x18 B0.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());                 // 0x1c.

  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);                               // 0x20 B1.
  program.push_back(build_s_getpc_b64(kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x28.
  program.push_back(build_s_add_u32(kTargetSreg, kTargetSreg, kLiteralOperand,
                                    rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x2c.
  program.push_back(24);           // Base 0x2c -> helper 0x44.
  program.push_back(build_s_addc_u32(kTargetSreg + 1, kTargetSreg + 1, kInlineInt0,
                                     rocjitsu::IsaFamily::Cdna4)
                        .value()); // 0x34.
  program.push_back(
      build_s_swappc_b64(kReturnSreg, kTargetSreg, rocjitsu::IsaFamily::Cdna4).value()); // 0x38.
  append_gfx950_s_waitcnt_vmcnt_0(program);                                              // 0x3c B1.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());                 // 0x40.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0,
                                        kReturnSreg)
                        .value()); // 0x44 shared return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_TRUE(report.diagnostics.empty()) << diagnostic_summary(report);
}

TEST(WaitcheckTest, Gfx950RecursiveHelperReportsIncomplete) {
  constexpr uint16_t kReturnSreg = 30;

  // The helper recursively calls its own entry before waiting for a VMEM load.
  // A finite context graph cannot prove its eventual return state.
  std::vector<uint32_t> program;
  program.push_back(
      build_s_call_b64(kReturnSreg, 2, rocjitsu::IsaFamily::Cdna4).value()); // 0x00 -> 0x0c.
  append_gfx950_v_mov_b32_v1_v0(program);                                    // 0x04.
  program.push_back(build_s_endpgm(rocjitsu::IsaFamily::Cdna4).value());     // 0x08.
  append_gfx950_buffer_load_dword_v0_v8_s0_offen(program);                   // 0x0c helper.
  program.push_back(
      build_s_call_b64(kReturnSreg, -3, rocjitsu::IsaFamily::Cdna4).value()); // 0x14 -> 0x0c.
  append_gfx950_s_waitcnt_vmcnt_0(program);                                   // 0x18.
  program.push_back(build_sop1_encoding(rocjitsu::IsaFamily::Cdna4, 0x1d, 0, kReturnSreg)
                        .value()); // 0x1c return.

  const auto image =
      rocjitsu::waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
  AmdGpuCodeObject code_object(image.data(), image.size());
  auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);

  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete);
  EXPECT_FALSE(report.passed());
  EXPECT_FALSE(report.analysis_error.empty());
}

TEST(WaitcheckTest, Gfx950ReturningRecursiveCallCannotSkipCalleeLoad) {
  // A conditional helper recurses once and returns a load to the outer
  // continuation. A direct leaf call exposes the missing VMEM wait; a
  // recursive call must not be reported clean by skipping the inner callee.
  const std::vector<uint32_t> recursive{
      0xbe940081u, 0xba9e0001u, 0xbf810000u, 0xbf068014u, 0xbf850006u, 0xbea2011eu, 0xbe940080u,
      0xba9efffbu, 0x7e020300u, 0xbe9e0122u, 0xbe801d1eu, 0xe0501000u, 0x80000008u, 0xbe801d1eu};
  const auto check = [](const std::vector<uint32_t> &program) {
    const auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX950);
    AmdGpuCodeObject code_object(image.data(), image.size());
    EXPECT_TRUE(code_object.is_valid());
    return analyze_waitcnts(code_object, rocjitsu::IsaFamily::Cdna4);
  };

  const auto recursive_report = check(recursive);
  EXPECT_TRUE(recursive_report.supported) << recursive_report.analysis_error;
  EXPECT_FALSE(recursive_report.complete);
  EXPECT_FALSE(recursive_report.passed());
  EXPECT_NE(recursive_report.analysis_error.find("recursive call"), std::string::npos);

  auto direct_leaf = recursive;
  direct_leaf[7] = 0xba9e0003u; // Retarget inner call to the leaf load.
  const auto leaf_report = check(direct_leaf);
  ASSERT_TRUE(leaf_report.supported && leaf_report.complete) << leaf_report.analysis_error;
  ASSERT_EQ(leaf_report.diagnostics.size(), 1u) << diagnostic_summary(leaf_report);
  EXPECT_EQ(leaf_report.diagnostics.front().counter, WaitCounterKind::Load);
}

TEST(WaitcheckTest, ExecutableFallthroughBeyondTextCannotCertifyAKernel) {
  enum class Tail { Segment, Section, Unmapped, Terminated };
  for (const auto &[arch, machine] :
       {std::pair{rocjitsu::IsaFamily::Cdna4, EF_AMDGPU_MACH_AMDGCN_GFX950},
        std::pair{rocjitsu::IsaFamily::Cdna5, EF_AMDGPU_MACH_AMDGCN_GFX1250}}) {
    for (auto tail : {Tail::Segment, Tail::Section, Tail::Unmapped, Tail::Terminated}) {
      SCOPED_TRACE(testing::Message() << machine << '/' << static_cast<int>(tail));
      const bool gfx1250 = arch == rocjitsu::IsaFamily::Cdna5;
      const uint32_t end = build_s_endpgm(arch).value();
      // Leave the use of the pending s4 immediately beyond .text.
      std::vector<uint32_t> words = gfx1250 ? std::vector<uint32_t>{0xf4000100, 0xf8000000}
                                            : std::vector<uint32_t>{0xc0020100, 0};
      if (tail == Tail::Terminated) {
        words.push_back(end);
      }
      const uint64_t size = words.size() * sizeof(uint32_t);
      words.insert(words.end(), {0xbe850004, end}); // s_mov_b32 s5, s4; s_endpgm
      auto image = waitcheck_test::make_gfx_code_object(words, machine, gfx1250, false);
      auto *ehdr = reinterpret_cast<Elf64_Ehdr *>(image.data());
      auto *sections = reinterpret_cast<Elf64_Shdr *>(image.data() + ehdr->e_shoff);
      auto *symbols = reinterpret_cast<Elf64_Sym *>(image.data() + sections[3].sh_offset);
      sections[1].sh_size = symbols[2].st_size = size;
      if (tail == Tail::Unmapped) {
        auto *segments = reinterpret_cast<Elf64_Phdr *>(image.data() + ehdr->e_phoff);
        segments[0].p_memsz = segments[0].p_filesz = size;
      }
      if (tail == Tail::Section) {
        // Give the same executable tail a second section named "text".
        auto continuation = sections[1];
        ++continuation.sh_name;
        continuation.sh_addr += size;
        continuation.sh_offset += size;
        continuation.sh_size = 2 * sizeof(uint32_t);
        const auto offset = ehdr->e_shoff + ehdr->e_shnum++ * sizeof(Elf64_Shdr);
        image.resize(offset + sizeof(Elf64_Shdr));
        std::memcpy(image.data() + offset, &continuation, sizeof(continuation));
      }
      const AmdGpuCodeObject object(image.data(), image.size());
      ASSERT_TRUE(object.is_valid());
      const bool complete = tail == Tail::Unmapped || tail == Tail::Terminated;
      const auto selected = analyze_waitcnts_for_kernel(object, arch, 0);
      ASSERT_TRUE(selected.supported) << selected.analysis_error;
      EXPECT_EQ(selected.complete, complete) << selected.analysis_error;
      EXPECT_EQ(selected.kernels_analyzed, complete ? 1u : 0u);
      if (!complete) {
        EXPECT_NE(selected.analysis_error.find("incomplete control flow"), std::string::npos);
        EXPECT_FALSE(selected.passed());
      }
      const auto whole = analyze_waitcnts(object, arch);
      EXPECT_EQ(whole.complete, complete) << whole.analysis_error;
      EXPECT_EQ(whole.kernels_analyzed, complete ? 1u : 0u);
    }
  }
}

TEST(WaitcheckTest, ExecutableSectionOutsideTextReportsIncomplete) {
  // The branch can skip the wait between the load and its use. The same
  // instructions in a non-text executable section lack CFG coverage.
  const std::vector<uint32_t> program{0xee05007cu, 0u,          0x8u,       0xbfa20001u,
                                      0xbfc00000u, 0x7e020300u, 0xbfb00000u};
  auto image = waitcheck_test::make_gfx_code_object(program, EF_AMDGPU_MACH_AMDGCN_GFX1200);
  AmdGpuCodeObject text_object(image.data(), image.size());
  ASSERT_TRUE(text_object.is_valid());
  const auto text_report = analyze_waitcnts(text_object, rocjitsu::IsaFamily::Rdna4);
  ASSERT_TRUE(text_report.supported && text_report.complete) << text_report.analysis_error;
  ASSERT_EQ(text_report.diagnostics.size(), 1u) << diagnostic_summary(text_report);

  const auto raw_report =
      analyze_waitcnts(std::span<const uint32_t>(program), rocjitsu::IsaFamily::Rdna4);
  EXPECT_TRUE(raw_report.supported) << raw_report.analysis_error;
  EXPECT_FALSE(raw_report.complete) << diagnostic_summary(raw_report);
  EXPECT_FALSE(raw_report.passed());
  EXPECT_NE(raw_report.analysis_error.find("control flow"), std::string::npos);

  // An executable section outside the load image does not need CFG coverage.
  auto auxiliary = image;
  const size_t header_offset = auxiliary.size();
  auxiliary.resize(header_offset + sizeof(Elf64_Shdr) + sizeof(uint32_t));
  auto *aux_header = reinterpret_cast<Elf64_Ehdr *>(auxiliary.data());
  ASSERT_EQ(header_offset, aux_header->e_shoff + aux_header->e_shnum * sizeof(Elf64_Shdr));
  ++aux_header->e_shnum;
  Elf64_Shdr aux{};
  aux.sh_type = SHT_PROGBITS;
  aux.sh_flags = SHF_EXECINSTR;
  aux.sh_offset = header_offset + sizeof(aux);
  aux.sh_size = sizeof(uint32_t);
  std::memcpy(auxiliary.data() + header_offset, &aux, sizeof(aux));
  AmdGpuCodeObject aux_object(auxiliary.data(), auxiliary.size());
  ASSERT_TRUE(aux_object.is_valid());
  const auto aux_report = analyze_waitcnts(aux_object, rocjitsu::IsaFamily::Rdna4);
  EXPECT_TRUE(aux_report.complete) << aux_report.analysis_error;
  EXPECT_EQ(aux_report.kernels_analyzed, 1u);
  EXPECT_EQ(aux_report.diagnostics.size(), text_report.diagnostics.size());

  auto extra_executable = image;
  auto *extra_ehdr = reinterpret_cast<Elf64_Ehdr *>(extra_executable.data());
  auto *extra_sections =
      reinterpret_cast<Elf64_Shdr *>(extra_executable.data() + extra_ehdr->e_shoff);
  extra_sections[2].sh_flags |= SHF_EXECINSTR; // Unreferenced executable .rodata.
  AmdGpuCodeObject extra_object(extra_executable.data(), extra_executable.size());
  ASSERT_TRUE(extra_object.is_valid());
  const auto whole_extra = analyze_waitcnts(extra_object, rocjitsu::IsaFamily::Rdna4);
  EXPECT_FALSE(whole_extra.complete);
  EXPECT_EQ(whole_extra.kernels_discovered, 1u);
  EXPECT_EQ(whole_extra.kernels_analyzed, 0u);
  const auto selected_offset =
      analyze_waitcnts_for_kernel(extra_object, rocjitsu::IsaFamily::Rdna4, 0);
  ASSERT_TRUE(selected_offset.supported && selected_offset.complete)
      << selected_offset.analysis_error;
  EXPECT_EQ(selected_offset.diagnostics.size(), 1u) << diagnostic_summary(selected_offset);
  const auto kernels = waitcheck_kernels(extra_object);
  ASSERT_EQ(kernels.size(), 1u);
  const auto batch =
      analyze_waitcnts_for_kernels(extra_object, rocjitsu::IsaFamily::Rdna4, kernels);
  EXPECT_FALSE(batch.complete);
  EXPECT_FALSE(batch.passed());
  EXPECT_EQ(batch.kernels_discovered, 1u);
  EXPECT_EQ(batch.kernels_analyzed, 0u);
  const auto selected_descriptor =
      analyze_waitcnts_for_kernel(extra_object, rocjitsu::IsaFamily::Rdna4, kernels[0]);
  ASSERT_TRUE(selected_descriptor.supported && selected_descriptor.complete)
      << selected_descriptor.analysis_error;
  EXPECT_EQ(selected_descriptor.diagnostics.size(), 1u) << diagnostic_summary(selected_descriptor);

  Elf64_Ehdr ehdr{};
  std::memcpy(&ehdr, image.data(), sizeof(ehdr));
  Elf64_Shdr text_section{}, section_names{};
  std::memcpy(&text_section, image.data() + ehdr.e_shoff + ehdr.e_shentsize, sizeof(text_section));
  std::memcpy(&section_names, image.data() + ehdr.e_shoff + ehdr.e_shentsize * ehdr.e_shstrndx,
              sizeof(section_names));
  std::memcpy(image.data() + section_names.sh_offset + text_section.sh_name, ".code", 5);
  AmdGpuCodeObject code_object(image.data(), image.size());
  ASSERT_TRUE(code_object.is_valid());
  const auto report = analyze_waitcnts(code_object, rocjitsu::IsaFamily::Rdna4);
  EXPECT_TRUE(report.supported) << report.analysis_error;
  EXPECT_FALSE(report.complete);
  EXPECT_FALSE(report.passed());
  EXPECT_NE(report.analysis_error.find(".code"), std::string::npos);
}

} // namespace
