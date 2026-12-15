// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "rocjitsu/code/analysis/waitcheck/target.h"

#include <vector>

namespace rocjitsu::test {

// The simulator and checker must agree on these straight-line programs
// with known register selectors and active lanes.
template <typename Check> void check_instruction_spacing_examples(Check check) {
  constexpr uint32_t snop = 0xbf800000;
  constexpr uint32_t vnop = 0x7e000000;
  constexpr uint32_t smov = 0xbe820087; // s_mov_b32 s2, 7
  for (auto arch : {IsaFamily::Cdna3, IsaFamily::Cdna4}) {
    const auto target =
        arch == IsaFamily::Cdna3 ? ROCJITSU_CODE_TARGET_GFX942 : ROCJITSU_CODE_TARGET_GFX950;
    const auto run = [&](std::vector<uint32_t> words, unsigned slots) {
      check(arch, target, 64u, words, slots);
    };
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
