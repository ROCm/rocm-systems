// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/analysis/waitcheck/target.h"

#include <initializer_list>
#include <vector>

namespace rocjitsu::test {

// With EXEC restored after a masked move, the same bytes can issue
// different numbers of VALUs depending on whether any v0 lane was zero.
inline const std::vector<uint32_t> kMaskedPermlane = {
    0x7d940080,             // v_cmpx_eq_u32 0, v0
    0x7e000300,             // v_mov_b32 v0, v0
    0xbefe00c1,             // s_mov_b32 exec_lo, -1
    0xd65b0001, 0x000c0500, // v_permlane16_b32 v1, v0, s2, s3
};

// The simulator and checker must agree on these straight-line programs
// with known register selectors and active lanes.
template <typename Check> void check_instruction_spacing_examples(Check check) {
  constexpr uint32_t snop = 0xbf800000;
  constexpr uint32_t vnop = 0x7e000000;
  constexpr uint32_t smov = 0xbe820087; // s_mov_b32 s2, 7
  const auto check_gap = [&](auto run, std::initializer_list<uint32_t> producer,
                             std::initializer_list<uint32_t> consumer, unsigned states) {
    for (unsigned gap = 0; gap <= states; ++gap) {
      if (gap && gap + 1 < states)
        continue;
      std::vector<uint32_t> words(producer);
      if (gap > 16)
        words.push_back(snop + 15);
      if (gap)
        words.push_back(snop + ((gap - 1) % 16));
      words.insert(words.end(), consumer);
      run(words, states - gap);
    }
  };

  const auto check_fp64_issue = [&](auto run) {
    // DGEMM writes v[4:5]. FMA and FMAC use only v[0:3].
    check_gap(run, {0xd3ef0004, 0x04321508}, {0xd1cc0000, 0x040a0502}, 2);
    check_gap(run, {0xd3ef0004, 0x04321508}, {0x08000502}, 2);
    // A read of the matrix result still requires the longer delay.
    check_gap(run, {0xd3ef0004, 0x04321508}, {0xd1cc0000, 0x040a0504}, 6);
  };

  for (const auto target :
       {ROCJITSU_CODE_TARGET_GFX900, ROCJITSU_CODE_TARGET_GFX906, ROCJITSU_CODE_TARGET_GFX90C,
        ROCJITSU_CODE_TARGET_GFX908, ROCJITSU_CODE_TARGET_GFX90A}) {
    const auto arch = target == ROCJITSU_CODE_TARGET_GFX90A ? IsaFamily::Cdna2 : IsaFamily::Cdna1;
    const auto run = [&](const std::vector<uint32_t> &words, unsigned slots) {
      check(arch, target, 64u, words, slots);
    };
    check_gap(run, {0x7e000287}, {0x7e0402fa, 0xff010100}, 2); // v0 to DPP
    check_gap(run, {0x7db40100}, {0x7e0402fa, 0xff010100}, 5); // EXEC to DPP
    check_gap(run, {0x7e0c0501}, {0xd2890007, 0x00000d00}, 4); // s6 selects the lane
    check_gap(run, {0x7d940100}, {0x7e0402fb}, 5);             // VCCZ
    // Mixed aliases in a 96-SGPR allocation. Using the same spelling
    // on these targets does not have the general gfx942/950 SGPR delay.
    check_gap(run, {0x7ebc0501}, {0x7e04026a}, 1);             // s94 to vcc_lo
    check_gap(run, {0x7ed60501}, {0x7e04025f}, 1);             // vcc_hi to s95
    run({0x7d940100, 0x7e04026b}, 0);                          // vcc to vcc_hi
    run({0x7ebe0501, 0x7e04026a}, 0);                          // s95 to vcc_lo
    run({0x7ebc0501, 0x7e04025e}, 0);                          // s94 to s94
    check_gap(run, {0xb9050801}, {0xb8830801}, 2);             // MODE write to read
    check_gap(run, {0xb9050801}, {0xba000881, 0}, 2);          // different field, same MODE
    check_gap(run, {0xe07c0000, 0x80000400}, {0x7e0e0287}, 1); // wide store, inline offset
    check_gap(run, {0xe07c0000, 0x08000400}, {0x7e0e0287}, 0); // SGPR offset
    check_gap(run, {0xbefc0080}, {0xe0511000, 0x80000000}, 1); // M0 to direct LDS load
    run({0x7e024f00, 0x02060501}, 0); // Old targets lack the CDNA3/4 TRANS restriction.
    // 16x16x4 FP32, D = 4:7, A = v0, B = v1, C = 8:11.
    constexpr uint32_t mfma = 0xd3c50004, src = 0x04220300;
    if (target == ROCJITSU_CODE_TARGET_GFX908) {
      // On gfx908 the result and C are implicitly AGPRs.
      check_gap(run, {0xd3d94004, 0x18000102}, {0xd3d84003, 0x18000104}, 3); // a4 to v3
      check_gap(run, {mfma, src}, {0xd3d84003, 0x18000104}, 10);             // read of a4
      check_gap(run, {mfma, src}, {0xd3d94004, 0x18000102}, 7);              // overwrite a4
      check_gap(run, {mfma, src}, {0xd3d94008, 0x18000102}, 5);              // overwrite a8
      check_gap(run, {mfma, src}, {mfma, 0x0c120304}, 4);                    // a4 as A and C
      check_gap(run, {mfma, src}, {mfma, 0x04120300}, 0);                    // exact C forwards
      check_gap(run, {0x7e040287}, {0xd3d94004, 0x18000102}, 2);             // v2 to accumulator
      check_gap(run, {mfma, src}, {mfma, 0x041a0300}, 2);              // partial overlap with C
      check_gap(run, {0xd3d94004, 0x18000102}, {mfma, 0x04120300}, 1); // write to C
      check_gap(run, {0xd3d94004, 0x18000102}, {mfma, 0x0c120304}, 3); // write to A
      check_gap(run, {0xd3d84004, 0x18000104}, {0xe07c0000, 0x80000400}, 2); // read to store
      run({mfma, src, 0x7e060304}, 0); // A read of v4 cannot alias a4.
    }
    if (target == ROCJITSU_CODE_TARGET_GFX90A) {
      check_fp64_issue(run);
      // v_mov_b32 v0, 7, independent DGEMM, ds_write_b32 v1, v0.
      check_gap(run, {0x7e000287, 0xd3ef0004, 0x04321508}, {0xd81a0000, 1}, 1);
      run({0x7e000287, 0xd3ef0004, 0x04321508, 0xd81a0000, 0x201}, 0); // unrelated data
      run({0x7e000287, 0xd81a0000, 1}, 0);           // hardware interlock without DGEMM
      check_gap(run, {mfma, src}, {0x7e060304}, 11); // v4 result
      check_gap(run, {mfma, src}, {0x7e100287}, 11); // overwrite v8
      check_gap(run, {mfma, src}, {mfma, 0x04120300}, 0);
      check_gap(run, {mfma | 0x8000, src}, {0xd3d84003, 0x18000104}, 11);
      check_gap(run, {mfma, src}, {mfma, 0x041a0300}, 8); // partial overlap with C
      // The younger exact D to C match does not clear the older
      // producer's partial overlap with v[2:5].
      check_gap(run, {mfma, src, mfma - 2, 0x04120300}, {mfma - 2, 0x040a0300}, 7);
      run({mfma | 0x8000, src, 0x7e060304}, 0);
    }
  }

  // Wave32 and wave64 both use the same issue rules. The GFX10 and
  // GFX11+ VOPC and VOP3 encodings differ.
  const auto modern = [&](IsaFamily arch, std::initializer_list<rj_code_target_id_t> targets) {
    const bool gfx10 = arch == IsaFamily::Rdna1 || arch == IsaFamily::Rdna2;
    const uint32_t cmpx = gfx10 ? 0x7da40100 : 0x7d940100;  // v_cmpx_eq_u32 v0, v0
    const uint32_t perm = gfx10 ? 0xd7770001 : 0xd65b0001;  // v_permlane16_b32 v1,v0,s2,s3
    constexpr uint32_t args = 0x000c0500, mov = 0x7e000300; // v_mov_b32 v0, v0
    const uint32_t dep = gfx10 ? 0xbfa30000 : 0xbf880000;
    for (auto target : targets) {
      const auto run = [&](const std::vector<uint32_t> &words, unsigned slots) {
        check(arch, target, 32u, words, slots);
      };
      run({cmpx, perm, args}, 1);
      run({cmpx, snop + 15, vnop, dep, perm, args}, 1);
      // The generated RDNA2 decoder has no S_WAIT_IDLE opcode.
      if (arch != IsaFamily::Rdna2) {
        const uint32_t idle = gfx10 ? 0xbfa20000 : 0xbf8a0000;
        run({cmpx, idle, perm, args}, 1);
        run({cmpx, idle, mov, perm, args}, 0);
      }
      run({cmpx, mov, perm, args}, 0);
      // An inactive consumer cannot observe a register hazard.
      run({cmpx, gfx10 ? 0xbefe0380u : 0xbefe0080u, perm, args}, 0);
      if (arch != IsaFamily::Cdna5) {
        check(arch, target, 64u, std::vector<uint32_t>{cmpx, perm, args}, 1);
        check(arch, target, 64u, std::vector<uint32_t>{cmpx, mov, perm, args}, 0);
      }
      if (target == ROCJITSU_CODE_TARGET_GFX1250) {
        // WMMA writes v[16:23]. PERMLANE reads v16 after CMPX on v26.
        constexpr uint32_t wmma = 0xcc600010, ab = 0x1c421100;
        constexpr uint32_t cmp26 = 0x7d94351a, perm25 = 0xd65b0019, v16 = 0x000c0510;
        run({wmma, ab, cmp26, perm25, v16}, 3);
        run({wmma, ab, cmp26, vnop, vnop, vnop, perm25, v16}, 1);
        run({wmma, ab, cmp26, vnop, vnop, 0x7e34031a, perm25, v16}, 0);
      }
      if (gfx10) {
        // global_atomic_fmax v[8:9], v4, off followed by s_denorm_mode 0.
        constexpr uint32_t atom = 0xdd008000, addr = 0x007d0408, mode = 0xbfa50000;
        check_gap(run, {atom, addr}, {mode}, 3);
        run({atom, addr, mov, mode}, 0);
        run({atom, addr, 0xb0800001, mode}, 3); // s_version 1
        run({0xbefe0380, atom, addr, mode}, 0); // inactive atomic
        run({atom, addr, 0xbf8c0000, mode}, 0); // s_waitcnt 0
        run({atom, addr, dep, mode}, 2);        // s_waitcnt_depctr only advances one state
      }
    }
  };
  modern(IsaFamily::Rdna1, {ROCJITSU_CODE_TARGET_GFX1010, ROCJITSU_CODE_TARGET_GFX1011,
                            ROCJITSU_CODE_TARGET_GFX1012});
  modern(IsaFamily::Rdna2,
         {ROCJITSU_CODE_TARGET_GFX1030, ROCJITSU_CODE_TARGET_GFX1031, ROCJITSU_CODE_TARGET_GFX1032,
          ROCJITSU_CODE_TARGET_GFX1033, ROCJITSU_CODE_TARGET_GFX1034, ROCJITSU_CODE_TARGET_GFX1035,
          ROCJITSU_CODE_TARGET_GFX1036});
  modern(IsaFamily::Rdna3, {ROCJITSU_CODE_TARGET_GFX1100, ROCJITSU_CODE_TARGET_GFX1101,
                            ROCJITSU_CODE_TARGET_GFX1102, ROCJITSU_CODE_TARGET_GFX1103});
  modern(IsaFamily::Rdna3_5, {ROCJITSU_CODE_TARGET_GFX1150, ROCJITSU_CODE_TARGET_GFX1151,
                              ROCJITSU_CODE_TARGET_GFX1152, ROCJITSU_CODE_TARGET_GFX1153});
  modern(IsaFamily::Rdna4, {ROCJITSU_CODE_TARGET_GFX1200, ROCJITSU_CODE_TARGET_GFX1201});
  modern(IsaFamily::Cdna5, {ROCJITSU_CODE_TARGET_GFX1250, ROCJITSU_CODE_TARGET_GFX1251});

  for (auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    const auto target =
        arch == IsaFamily::Cdna3 ? ROCJITSU_CODE_TARGET_GFX942 : ROCJITSU_CODE_TARGET_GFX950;
    const auto run = [&](std::vector<uint32_t> words, unsigned slots) {
      check(arch, target, 64u, words, slots);
    };
    check_fp64_issue(run);
    constexpr uint32_t sqrt = 0x7e024f00; // v_sqrt_f32 v1, v0
    constexpr uint32_t add = 0x02060501;  // v_add_f32 v3, v1, v2
    run({sqrt, add}, 1);
    run({sqrt, smov, add}, 0);
    run({sqrt, snop, add}, 0);
    run({sqrt, 0x7e040287, add}, 0); // v_mov_b32 v2, 7

    // MODE.GPR_IDX_EN indexes only the destination. The encoded v4
    // aliases the readlane source v5 at M0 offset 1.
    constexpr uint32_t idx = 0xbf110880; // s_set_gpr_idx_on 0, gpr_idx(DST)
    run({idx, 0x7e0802a5, 0xd2890001, 0x00010105}, 0);
    run({idx + 1, 0x7e0802a5, 0xd2890001, 0x00010105}, 1);
    run({idx + 1, 0x7e0802a5, snop, 0xd2890001, 0x00010105}, 0);

    // v_mov_b32 v0, 7 then v_mov_b32_dpp v2, v0 row_shl:1
    run({0x7e000287, 0x7e0402fa, 0xff010100}, 2);
    run({0x7e000287, snop, 0x7e0402fa, 0xff010100}, 1);
    run({0x7e000287, snop + 1, 0x7e0402fa, 0xff010100}, 0);

    // Reusing a DPP destination only preserves disabled lanes. A true
    // in-place DPP still reads the newly written VGPR.
    run({0x7e0402fa, 0xff00b100, snop, 0x7e0402fa, 0xff00b100}, 0);
    run({0x7e040287, snop, 0x7e0402fa, 0xff00b102}, 1);
    run({0x7e040287, snop, 0x760406fa, 0xff00b100}, 1); // FMAC reads its accumulator

    // v_cmpx_eq_u32 v0, v0 updates EXEC without changing the DPP source.
    run({0x7db40100, 0x7e0402fa, 0xff010100}, 5);
    run({0x7db40100, snop + 4, 0x7e0402fa, 0xff010100}, 0);

    // v_readfirstlane_b32 s4, v0 then global_load_dword v3, v2, s[4:5].
    run({0x7e080500, 0xdc508000, 0x03040002}, 5);
    run({0x7e080500, snop + 4, 0xdc508000, 0x03040002}, 0);

    // v_mfma_f32_16x16x4_f32 v[4:7], v0, v1, 0 followed by an
    // apparent self-copy. SRC0 indexing selects the last word of D.
    run({0xd3c50004, 0x02020300, 0x7e0e0287}, 10); // WAW on D[3]
    run({0xd3c50004, 0x02020300, snop + 9, 0x7e0e0287}, 0);
    run({0xd3c50004, 0x02020300, 0x7e100287}, 0); // Outside D
    // MFMA can write the accumulator bank. Its last word a7 is
    // distinct from v7 for both reads and overwrites.
    run({0xd3c58004, 0x02020300, 0xd3d84002, 0x18000107}, 10); // read a7
    run({0xd3c58004, 0x02020300, 0xd3d94007, 0x18000101}, 10); // write a7
    run({0xd3c58004, 0x02020300, snop + 9, 0xd3d94007, 0x18000101}, 0);
    run({0xd3c58004, 0x02020300, 0x7e0e0287}, 0); // write v7
    run({0xd3c50004, 0x02020300, 0xbf110187, 0x7e000300}, 9);
    run({0xd3c50004, 0x02020300, 0xbf110187, snop + 7, snop, 0x7e000300}, 0);

    // Four-pass XDL needs seven (gfx942) or eight (gfx950) states.
    // VALU reads and overwrites, VMEM and LDS reads share this window.
    const unsigned xdl = arch == IsaFamily::Cdna3 ? 7 : 8;
    constexpr uint32_t f16 = 0xd3cd0004; // v_mfma_f32_16x16x16_f16 v[4:7]
    constexpr uint32_t ab = 0x02020500;  // v[0:1], v[2:3], 0
    run({f16, ab, 0x7e0e0287}, xdl);
    run({f16, ab, snop + xdl - 2, 0x7e100307}, 1); // read v7
    run({f16, ab, snop + xdl - 1, 0x7e100307}, 0);
    run({f16, ab, 0xdc708000, 0x007f0700}, xdl); // global_store_dword v[0:1], v7
    run({f16, ab, 0xd81a0000, 0x00000700}, xdl); // ds_write_b32 v0, v7
    run({f16, ab, snop + xdl - 1, 0xd81a0000, 0x00000700}, 0);
    run({f16, ab, 0xbefe0180, 0xd81a0000, 0x00000700}, 0); // EXEC = 0
    run({0xd3ca0004, ab, 0x7e0e0287}, 5);                  // two-pass XDL
    run({0xd3e00000, ab, 0x7e1e0287}, xdl + 4);            // eight-pass BF16 XDL
    run({0xd3c40000, 0x02020300, 0x7e1e0287}, 18);         // sixteen-pass SGEMM
    run({0xd3c40000, 0x02020300, snop + 15, snop + 1, 0x7e1e0287}, 0);
    if (arch == IsaFamily::Cdna4)
      run({0xd3b50004, 0x02021908, 0x7e0e0287}, 8); // 16x16x32 BF16

    // CDNA3/4 ISA 4.5 and the VOP3P matrix wait table. Check back-to-back
    // issue, one state short, and the first legal schedule in both paths.
    const auto pair = [&](std::initializer_list<uint32_t> producer,
                          std::initializer_list<uint32_t> consumer,
                          unsigned states) { check_gap(run, producer, consumer, states); };
    constexpr uint32_t cmp = 0x7d940100, cmpx = 0x7db40100; // v0 == v0
    pair({cmp}, {0x7e0402fb}, 5);                           // src_vccz
    pair({cmpx}, {0x7e0402fc}, 5);                          // src_execz
    pair({cmp}, {0x7e04026a}, 1);                           // vcc_lo as data
    pair({cmpx}, {0x7e04027e}, 2);                          // exec_lo as data
    pair({cmp}, {0x7e04027e}, 0);                           // EXEC unchanged
    pair({cmp}, {0xd1e20003, 0x040a0502}, 4);               // v_div_fmas_f32
    pair({0x320400c1}, {0x38060680}, 0);                    // carry-in forwards
    pair({0x7e0c0501}, {0x7e040206}, 2);                    // s6 as data
    pair({0x7e0c0501}, {0xd2890007, 0x00000d00}, 4);        // s6 selects the lane
    pair({cmpx}, {0x7e0c0500}, 4);                          // v_readfirstlane
    pair({cmpx}, {f16, ab}, 4);
    if (arch == IsaFamily::Cdna4) {
      pair({cmpx}, {0x7e02b502}, 4); // v_permlane32_swap_b32 v1, v2
      pair({0x7e040287}, {0x7e02b502}, 2);
      pair({0x7e060287}, {0x7e02b502}, 0);
    }
    pair({0x7e0602f9, 0x00040502}, {0x7e080303}, 1); // SDWA dst_sel:WORD_1
    pair({0x7e0602f9, 0x00040402}, {0x7e080303}, 0); // WORD_0 leaves the result in place

    pair({0xbefc0080}, {0xd96c0000, 0x04000000}, 1); // M0, ds_read_addtid
    pair({0xbefc0080}, {0xbe882a06}, 1);             // M0, s_movrels
    pair({0xbf108081}, {0xb8860701}, 2);             // s_setvskip, s_getreg MODE[28]
    pair({0xbf108081}, {0xb8860001}, 0);             // MODE[0] only
    pair({0xba000701, 1}, {0x7e040287}, 2);          // MODE[28] skips the vector op
    pair({0xba000701, 0}, {0x7e040287}, 2);          // clearing it also needs spacing
    pair({0xba000001, 0}, {0x7e040287}, 0);          // another MODE field
    pair({0xdc7c8000, 0x00040201}, {0x7e0a0287}, 2); // overwrite last of v[2:5]
    pair({0xdc7c8000, 0x00040201}, {0x7e020287}, 0); // only the address
    pair({0xdc748000, 0x00040201}, {0x7e060287}, 0); // a two-word store

    constexpr uint32_t dot = 0xd3a94003, dot_ab = 0x1a020502; // v3 = dot(v2, v2, 0)
    pair({dot, dot_ab}, {dot + 1, dot_ab + 1}, 3);            // v3 as A
    pair({dot, dot_ab}, {dot, 0x1c0e0502}, 0);                // v3 as C only
    pair({dot, dot_ab}, {dot, 0x1c0e0503}, 3);                // v3 as A and C
    pair({dot, dot_ab}, {0x7e080303}, 3);                     // read v3
    pair({dot, dot_ab}, {0x7e060287}, 3);                     // overwrite v3

    pair({0x7e020287}, {f16, ab}, 2);                             // VALU writes last word of A
    pair({0xd3d94003, 0x18000101}, {0xd3c58004, 0x04020301}, 0);  // AGPR C
    pair({f16, ab}, {0xd3c20008, 0x02020907}, xdl);               // D feeds A/B
    pair({f16, ab}, {f16 + 8, 0x041a0502}, xdl - 2);              // C partially overlaps D
    pair({f16, ab}, {f16 + 8, 0x04120502}, 0);                    // exact D to C
    pair({f16, ab}, {f16 + 8, 0x04120504}, xdl);                  // exact C but A also reads D
    pair({0xd3ca0004, ab}, {0xd3ca0004, 0x04120502}, 2);          // two-pass C
    pair({0xd3c50004, 0x02020300}, {0xd3c20008, 0x02020907}, 10); // SGEMM A/B
    pair({0xd3c50004, 0x02020300}, {0xd3c20008, 0x041a0301}, 8);  // SGEMM C

    constexpr uint32_t small = 0xd3ef0004, large = 0xd3ee0008; // DGEMM 4x4 and 16x16
    const unsigned dgemm = arch == IsaFamily::Cdna3 ? 11 : 19;
    pair({small, ab}, {0x7e0e0305}, 6);             // VALU reads D
    pair({small, ab}, {0xdc748000, 0x00040401}, 9); // VMEM reads D
    pair({small, ab}, {small, 0x04120502}, 4);      // same C still needs four states
    pair({small, ab}, {large, 0x04120502}, 4);      // partial C
    pair({small, ab}, {small + 2, 0x02020504}, 6);  // D feeds A
    pair({large, ab}, {0x7e0e030f}, dgemm);
    pair({large, ab}, {0xdc7c8000, 0x00040c01}, 18);
    pair({large, ab}, {large, 0x04220502}, 0);
    pair({large, ab}, {small, 0x043a0502}, dgemm - 2);
    pair({large, ab}, {small, 0x0202110e}, dgemm);

    // Source roles, mask halves and explicit inputs matter more than the
    // numeric selector. The third VOP3 carry/condition operand forwards.
    pair({cmp}, {0xd11c6a02, 0x01aa0700}, 0);
    pair({cmp}, {0xd1000002, 0x01aa0700}, 0);
    pair({0x7ed60501}, {0x7e04026a}, 0);              // v_readfirstlane vcc_hi, then read vcc_lo
    pair({0x7ed60501}, {0x7e0402fb}, 5);              // VCCZ observes both halves
    pair({0x7e0c0501}, {0xd28a0000, 0x00000c80}, 4);  // v_writelane v0, 0, s6
    pair({0x7e0c0501}, {0xd28a0000, 0x00010006}, 2);  // v_writelane v0, s6, 0
    pair({0xd2a24003, 0x00020501}, {0x7e080303}, 1);  // v_cvt_pk_fp8_f32, high half
    pair({0xd2a20003, 0x00020501}, {0x7e080303}, 0);  // low half
    pair({dot, dot_ab}, {0xd3a84004, 0x1c0e0502}, 3); // different DOT opcode, same C
    pair({dot, dot_ab}, {0xdc708000, 0x00040301}, 3); // store the DOT result
    pair({0xd1370003, 0x00020902}, {0xd1370003, 0x00020902}, 0); // tied DOT2C
    pair({0xd1370003, 0x00020902}, {0xd1370004, 0x00020702}, 3); // v3 as B
    pair({f16, ab}, {0xd3e1000c, 0x04120502}, xdl - 2);          // F16 to BF16 on exact C
    // The newest producer forwards C, but an earlier partially overlapping
    // producer still has a live deadline. Keep each producer's own distance.
    run({f16, ab, f16 + 2, 0x04120502, f16 + 8, 0x041a0502}, xdl - 3);

    if (arch == IsaFamily::Cdna3)
      pair({0xbefc00ff, 0x10000}, {0xd9330000, 0x00000000}, 1); // M0 to ds_gws_init
    pair({0xbefc0080}, {0xdca86000, 0x007f0000}, 1);            // M0 to scratch_load_lds_dword
    pair({0xbefc0080}, {0xe0511000, 0x80000000}, 1);            // M0 to buffer_load_dword lds
    pair({0xbefc0080}, {0xe0501000, 0x80000001}, 0);            // regular buffer load
    pair({0xbefc0080}, {0xdca88000, 0x00020000}, 1);            // M0 to global_load_lds_dword
    pair({0x7ed60501}, {0xe0500000, 0x6a000200}, 0);            // vcc_hi then vcc_lo buffer offset
    pair({0x7ed60501}, {0xe0500000, 0x6b000200}, 5);            // vcc_hi buffer offset
    // With 96 allocated SGPRs, VCC also occupies s[94:95].
    pair({0x7ebc0501}, {0x7e04026a}, 1); // s94 to vcc_lo
    pair({0x7ebe0501}, {0x7e04026a}, 0); // s95 to vcc_lo
    pair({0x7ebe0501}, {0x7e0402fb}, 5); // s95 to VCCZ
    pair({0x7ed60501}, {0x7e04025f}, 2); // vcc_hi to numbered s95
    pair({0x7ed60501}, {0x7e04025e}, 0); // vcc_hi to numbered s94
    pair({0x7ebe0501}, {0xe0500000, 0x6b000200}, 5);
    pair({0x7ebe0501}, {0xe0500000, 0x6a000200}, 0);
    pair({0xd3d94003, 0x18000101}, {0xd3c58004, 0x0c020303}, 2);  // AGPR A and C
    pair({0xd3c50004, 0x02020300}, {0xd3c50008, 0x02020204}, 10); // unbiased VGPR A
    // CDNA3 forwards an SGEMM into XDL C only for an exact, equal-pass tuple.
    pair({0xd3c20004, 0x02020300}, {0xd3ca0008, 0x04120500}, 0); // equal
    pair({0xd3c20004, 0x02020300}, {0xd3ca0008, 0x041a0500},
         arch == IsaFamily::Cdna3 ? 2 : 0); // partial
    pair({0xd3c50004, 0x02020300}, {f16 + 4, 0x04120500},
         arch == IsaFamily::Cdna3 ? 8 : 0);      // different pass counts
    pair({small, ab}, {f16 + 4, 0x04120500}, 0); // DGEMM to XDL C
    // XDL reads C after it starts. Reusing C and D has different deadlines.
    pair({f16, 0x04220500}, {0x7e160287}, 3);        // overwrite v11, the last word of C
    pair({f16, 0x04220500}, {0x7e0e0287}, xdl);      // overwrite D
    pair({f16, 0x04220500}, {0x7e180287}, 0);        // outside C and D
    pair({f16, 0x04220500}, {0x7e18030b}, 0);        // read C
    pair({0xd3c50004, 0x04220300}, {0x7e160287}, 0); // SGEMM C
    pair({small, 0x04220500}, {0x7e100287}, 0);      // DGEMM C

    // The store completes at vmcnt(0). Neither a nonzero threshold nor
    // draining only LDS proves this. A load writes its VGPR on return.
    run({0xdc7c8000, 0x00040201, 0xbf8c0f70, 0x7e0a0287}, 0);
    run({0xdc7c8000, 0x00040201, 0xbf8c0f71, 0x7e0a0287}, 1);
    run({0xdc7c8000, 0x00040201, 0xbf8cc07f, 0x7e0a0287}, 1);
    pair({0xdc7c8000, 0x00040201}, {0xdc508000, 0x05040001}, 0);
    pair({0xdc7c8000, 0x00040201}, {0xd86c0000, 0x05000001}, 0);
    pair({0xe07c0000, 0x08000400}, {0x7e0e0287}, 1); // s8 offset
    pair({0xe07c0000, 0x80000400}, {0x7e0e0287}, 2); // constant offset
  }
  for (auto target : {ROCJITSU_CODE_TARGET_GFX1250, ROCJITSU_CODE_TARGET_GFX1251}) {
    const auto run = [&](std::vector<uint32_t> words, unsigned slots) {
      check(IsaFamily::Cdna5, target, 32u, words, slots);
    };
    constexpr uint32_t sqrt = 0x7e026700;
    constexpr uint32_t add = 0x06060501;
    run({sqrt, add}, 1);
    run({sqrt, smov, add}, 1);
    run({sqrt, vnop, add}, 0);
    run({sqrt, 0x7e000287}, 1); // overwrite source v0
    run({sqrt, 0x7e040287, add}, 0);
    // An int16 conversion can read a reciprocal's untouched half
    // immediately. Its result and source each protect just their own half.
    constexpr uint32_t low = 0x7e02a905;  // v_rcp_f16 v1.l, v5.l
    constexpr uint32_t high = 0x7f02a905; // v_rcp_f16 v1.h, v5.l
    constexpr uint32_t bf16 = 0x7e02f385; // v_rcp_bf16 v1.l, v5.h
    constexpr uint32_t cvt = 0x7e2cd701;  // v_cvt_u32_u16 v22, v1.l
    run({low, cvt}, 1);
    run({low, cvt | 0x80}, 0);
    run({high, cvt}, 0);
    run({high, cvt | 0x80}, 1);
    run({high, 0x7e040301}, 1); // full read
    run({bf16, 0x7e0a3903}, 0); // v_mov_b16 v5.l, v3.l
    run({bf16, 0x7f0a3903}, 1); // v_mov_b16 v5.h, v3.l
    run({low, 0x7e0a0287}, 1);  // full overwrite
    // Mask the only intervening VALU and restore active lanes before use.
    run({sqrt, 0xbefe0080, 0x7e040287, 0xbefe0081, add}, 1);
    run({sqrt, 0xbefe0080, 0x7e040287, 0xbefe0081, vnop, add}, 0);
    // Cover or skip the independent slot across a block boundary.
    run({sqrt, 0xbfa00001, vnop, add}, 1);

    // Branch on the actual mask. Only the edge with nonempty EXEC
    // can read v1. Cover both branch directions.
    run({sqrt, 0xbfa60001, add}, 0);
    run({sqrt, 0xbfa50001, add}, 1);
    run({sqrt, 0xbfa50001, 0xbfa00001, add}, 0);
    run({sqrt, 0xbfa60001, 0xbfa00001, add}, 1);
    // One edge has no producer. The other tests the same EXEC as
    // the masked TRANS, so an empty edge proves no TRANS issued.
    run({0xbf068003, 0xbfa10002, sqrt, 0xbfa60001, add}, 0);
    run({0xbf068003, 0xbfa10002, sqrt, 0xbfa50001, add}, 1);
    run({0xbf068003, 0xbfa10002, sqrt, 0xbfa60002, 0xbefe0081, add}, 0);
    // An EXEC restore invalidates the edge fact.
    run({sqrt, 0xbefe0080, 0xbfa60002, 0xbefe0081, add}, 1);

    // WMMA D=v[16:23], A=v[0:7], B=v[8:15].
    const unsigned required = target == ROCJITSU_CODE_TARGET_GFX1250 ? 4 : 8;
    // A=v[28:35] straddles the 32-register allocation, so the
    // whole tuple aliases v[0:7]. C=v[24:31] is not delayed.
    run({0xcc600010, 0x1c62111c, 0x7e0e0287}, required);
    run({0xcc600010, 0x1c62111c, 0x7e380287}, 0);
    run({0xcc600010, 0x1c621120, 0x7e000287}, required);
    // Unknown EXEC after s_and_saveexec_b32 s20, s6. If the masked
    // consumer issues, all intervening moves with this mask issue too.
    for (unsigned gap : {required - 1, required}) {
      std::vector<uint32_t> words{0x7e0c0500, 0xbe942006, 0xcc600010, 0x1c421100};
      words.insert(words.end(), gap, 0x7e340280); // v_mov_b32 v26, 0
      words.push_back(0x7e320317);
      run(words, required - gap);
      // Only the empty-EXEC edge skips the independent moves.
      words.insert(words.begin() + 4, 0xbfa50000u + gap);
      run(words, required - gap);
    }
    // gfx1250 int4 GEMM partitions the active lanes, saves the
    // complementary mask, then reunites them before WMMA. If the
    // saved subset is overwritten, the reunited mask may be empty.
    for (bool clobber : {false, true}) {
      std::vector<uint32_t> words{0x7e0002c1, 0x7e0c0500, // v0 = -1, readfirstlane s6
                                  0xbe942006, 0x8d14147e, // and_saveexec s20, s6. s20 ^= EXEC
                                  0xbe942214, 0x8d7e147e, // or_saveexec s20, s20. EXEC ^= s20
                                  0xbfa50001, snop}; // branch if the complementary subset is empty
      if (clobber)
        words.push_back(0xbe940080); // s20 = 0
      words.insert(words.end(), {0x8c7e147e, 0xcc600010, 0x1c421100});
      words.insert(words.end(), required, 0x7e340280);
      words.insert(words.end(), {0xbefe0081, 0x7e320317});
      run(words, clobber ? required : 0);
    }
    // A redundant EXEC test cannot erase proof of nonempty EXEC. Even
    // after rewriting the mask, the preceding moves supplied real slots.
    for (unsigned gap : {required - 1, required}) {
      std::vector<uint32_t> words{0xbefe0081, 0xbfa60001, 0xbf800000, 0xcc600010, 0x1c421100};
      words.insert(words.end(), gap, 0x7e340280);
      words.insert(words.end(), {0xbefe0081, 0x7e320317});
      run(words, required - gap);
    }
    // A known empty edge still carries the deficit for a lane read.
    run({0xbefe0080, 0xcc600010, 0x1c421100, 0xbfa50001, 0x7e340280, 0x7e140510}, required);
    // WMMA can issue with EXEC zero. An ordinary move cannot fill that
    // gap before an EXEC restore or an unmasked consumer.
    run({0xbefe0080, 0xcc600010, 0x1c421100, 0x7e340280, 0xbefe0081, 0x7e320317}, required);
    run({0xbefe0080, 0xcc600010, 0x1c421100, 0x7e340280, 0x7e140510}, required);
    for (auto tail : {0x7e320317u,    // read D
                      0x7e2e0287u,    // overwrite D
                      0x7e0e0287u}) { // overwrite A
      for (unsigned gap : {0u, required - 1, required}) {
        std::vector<uint32_t> words{0xcc620010, 0x1c421100};
        words.insert(words.end(), gap, vnop);
        words.push_back(tail);
        run(words, required - gap);
      }
    }
  }
}
// Compatibility S_WAITCNT drains both tracked SGPR and VCC dependencies.
template <typename Check> void check_rdna4_scalar_examples(Check check) {
  // A 16-bit scalar conversion preserves the high half of its destination.
  // Only the explicit source consumes an SGPR value.
  check(std::vector<uint32_t>{0x7e000201, 0xbe800087, 0xbe806804}, false);
  check(std::vector<uint32_t>{0x7e000201, 0xbe800087, 0xbe806800}, true);
  for (uint32_t wait : {0xbf890000u, 0xbf89ffffu, 0xbf8a0000u}) {
    check(std::vector<uint32_t>{0x7e000201, 0xbe800087, wait, 0xbe820000}, false);
    // Idle drains outstanding writes. It preserves prior VALU reads
    // of the SGPR pair or VCC that make a later SALU write hazardous.
    check(std::vector<uint32_t>{0x7e000201, wait, 0xbe800087, 0xbe820000}, true);
    check(std::vector<uint32_t>{0x02000280, wait, 0xbeea0081, 0xbfa40000}, true);
  }
  for (uint32_t branch : {0xbfa30000u, 0xbfa40000u}) {
    // v_cndmask reads VCC before s_mov writes it. Both SOPP branches
    // consume the new scalar result and need SA_SDST(0).
    check(std::vector<uint32_t>{0x02000280, 0xbeea0081, branch}, true);
    check(std::vector<uint32_t>{0x02000280, 0xbeea0081, 0xbf88fffe, branch}, false);
    check(std::vector<uint32_t>{0x02000280, 0xbeea0081, 0xbf890000, branch}, false);
  }
}

// The gfx1201 ROCr aligned-copy shader uses a second carry chain after
// the first add-with-carry has already read VCC.
inline std::vector<uint32_t> rdna4_carry_chain(bool guard) {
  std::vector<uint32_t> code{
      0xd7006a02, 0x02000900, // v_add_co_u32 v2, vcc_lo, v0, s4
      0xd5206a03, 0x01a90103, // v_add_co_ci_u32 v3, vcc_lo, v3, 0, vcc_lo
      0x7e0a0207,             // v_mov_b32 v5, s7
      0xd7006a04, 0x02000d00, // v_add_co_u32 v4, vcc_lo, v0, s6
  };
  if (guard)
    code.push_back(0xbf88fffd); // s_wait_alu depctr_va_vcc(0)
  code.insert(code.end(), {0xd5206a05, 0x01a90105});
  return code;
}

// Ordinary scheduling on gfx101x. Issued memory operations read EXEC
// even when the following scalar instruction writes the mask implicitly.
template <typename Check> void check_rdna1_exec_capture(Check check) {
  constexpr uint32_t load = 0xdc308000, address = 0x02180000; // global_load_dword v2, v0, s[24:25]
  constexpr uint32_t save = 0xbe853c00;                       // s_and_saveexec_b32 s5, s0
  constexpr uint32_t vm = 0xbf8c3f70, lgkm = 0xbf8cc07f, vs = 0xbbfd0000;
  constexpr uint32_t dep = 0xbfa3ff03; // depctr_vm_vsrc(0)
  auto probe = [&](std::vector<uint32_t> words, bool missing) {
    words.insert(words.begin(), 0xbefe0381); // s_mov_b32 exec_lo, 1
    check(words, missing);
  };
  probe({load, address, save}, true);
  probe({load, address, 0xbefe0380}, true);       // Explicit EXEC_LO write.
  probe({load, address, 0xbfa3ff07, save}, true); // Nonzero VM_VSRC.
  probe({load, address, lgkm, save}, true);       // Wrong completion counter.
  probe({load, address, dep, save}, false);
  probe({load, address, vm, save}, false);
  probe({load, address, 0x7e000000, save}, false); // v_nop
  probe({load, address, 0xbf8c0000, save}, false); // Packed wait for zero.
  probe({0xd8d80000, 0x03000001, vm, save}, true); // ds_read_b32 v3, v1
  probe({0xd8d80000, 0x03000001, lgkm, save}, false);
  probe({0xdc708000, 0x007d0300, vm, save}, true); // global_store_dword v[0:1], v3, off
  probe({0xdc708000, 0x007d0300, vs, save}, false);
  probe({0xe1c40000, 0, save}, false); // buffer_gl0_inv has no EXEC operand.
  probe({load, address, 0xe1c40000, 0, save}, true);
}

} // namespace rocjitsu::test
