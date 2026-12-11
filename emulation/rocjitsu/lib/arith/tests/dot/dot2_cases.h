// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Stored gfx11/gfx12 DOT2 results and FP-status expectations.

#pragma once

#include <stdint.h>

namespace rocjitsu::arith::test {

// Selected results from the inherited rocjitsu gfx11/gfx12 DOT2 models.
// Cover rounding/cancellation, NaN precedence, invalid products and subnormals.
// Raw result bits include empirical NaN payloads.
struct Dot2Case {
  uint32_t a, b, c, expected;
};

// clang-format off
inline const Dot2Case gfx11_f16_cases[] = {
  {0x48004200U, 0x44004800U, 0xbf800000U, 0x425c0001U},
  {0x3c00bc00U, 0x3c003c00U, 0x3f800000U, 0x3f7fffffU},
  {0x3c003c00U, 0x3c003c00U, 0xc0000000U, 0x34000000U},
  {0x3c003c00U, 0x3c000000U, 0x80000000U, 0x3f800001U},
  {0x3c003c00U, 0x3c003c00U, 0x7f812345U, 0x7fc12345U},
  {0x3c007e01U, 0x3c003c00U, 0x00000000U, 0xffc00a3dU},
  {0x3c007c00U, 0x3c000000U, 0x00000000U, 0xffc00000U},
  {0xfc007c00U, 0x3c003c00U, 0x00000000U, 0xffc00000U},
  {0x7c007e01U, 0x00003c00U, 0x7fc12345U, 0xffc00a3dU},
  {0x00000001U, 0x3c003c00U, 0x00000000U, 0x33800000U},
  {0x00000001U, 0x3c008001U, 0x00000000U, 0xa7880000U},
  {0x058ef3f3U, 0x2b241c4aU, 0xb8eed486U, 0xc2886106U},
  {0xcd6c4d6cU, 0x78af78afU, 0x00000000U, 0xbd000000U},
  {0xa4b824b8U, 0xdc7cdc7cU, 0x80000000U, 0x34800000U},
  {0x7c000401U, 0x80000401U, 0xff9a5ce2U, 0xffc00000U},
  {0x3c003c00U, 0x7bff7e5aU, 0xffa6c1feU, 0xffc00a3dU},
};
// clang-format on

// clang-format off
inline const Dot2Case gfx11_bf16_cases[] = {
  {0x41004040U, 0x40804100U, 0xbf800000U, 0x425c0001U},
  {0x3f80bf80U, 0x3f803f80U, 0x3f800000U, 0x3f7fffffU},
  {0x3f803f80U, 0x3f803f80U, 0xc0000000U, 0x34000000U},
  {0x3f803f80U, 0x3f800000U, 0x80000000U, 0x3f800001U},
  {0x3f803f80U, 0x3f803f80U, 0x7f812345U, 0x7fc12345U},
  {0x3f807fc1U, 0x3f803f80U, 0x00000000U, 0xffc00a3dU},
  {0x3f807f80U, 0x3f800000U, 0x00000000U, 0xffc00000U},
  {0xff807f80U, 0x3f803f80U, 0x00000000U, 0xffc00000U},
  {0x7f807fc1U, 0x00003f80U, 0x7fc12345U, 0xffc00a3dU},
  {0x00800000U, 0x3f808000U, 0x00000000U, 0x00000000U},
  {0x00000001U, 0x3f804980U, 0x00000000U, 0x00000000U},
  {0x49b3fce2U, 0x573a122bU, 0x246a3c33U, 0x61820e00U},
  {0x058ef3f3U, 0x2b241c4aU, 0xb8eed486U, 0xd0bfbe00U},
  {0x811e011eU, 0x3cfd3cfdU, 0x80000000U, 0x00000000U},
  {0x7f93ff80U, 0x7f7f7f84U, 0x7ffe1e99U, 0xffc00a3dU},
  {0x8000ff80U, 0x00813f80U, 0x00800000U, 0xff800000U},
};
// clang-format on

// clang-format off
inline const Dot2Case gfx12_f16_cases[] = {
  {0x48004200U, 0x44004800U, 0xbf800000U, 0x425c0000U},
  {0x3c00bc00U, 0x3c003c00U, 0x3f800000U, 0x3f800000U},
  {0x3c003c00U, 0x3c003c00U, 0xc0000000U, 0x00000000U},
  {0x3c003c00U, 0x3c000000U, 0x80000000U, 0x3f800000U},
  {0x3c003c00U, 0x3c003c00U, 0x7f812345U, 0x7fc12345U},
  {0x3c007e01U, 0x3c003c00U, 0x00000000U, 0xffc00a3dU},
  {0x3c007c00U, 0x3c000000U, 0x00000000U, 0xffc00000U},
  {0xfc007c00U, 0x3c003c00U, 0x00000000U, 0xffc00000U},
  {0x7c007e01U, 0x00003c00U, 0x7fc12345U, 0xffc00a3dU},
  {0x00000001U, 0x3c003c00U, 0x00000000U, 0x33800000U},
  {0x00000001U, 0x3c008001U, 0x00000000U, 0xa7800000U},
  {0x058ef3f3U, 0x2b241c4aU, 0xb8eed486U, 0xc2886106U},
  {0xcd6c4d6cU, 0x78af78afU, 0x00000000U, 0x00000000U},
  {0xa4b824b8U, 0xdc7cdc7cU, 0x80000000U, 0x00000000U},
  {0x7c000401U, 0x80000401U, 0xff9a5ce2U, 0xffc00000U},
  {0x3c003c00U, 0x7bff7e5aU, 0xffa6c1feU, 0xffc00a3dU},
};
// clang-format on

// clang-format off
inline const Dot2Case gfx12_bf16_cases[] = {
  {0x41004040U, 0x40804100U, 0xbf800000U, 0x425c0000U},
  {0x3f80bf80U, 0x3f803f80U, 0x3f800000U, 0x3f800000U},
  {0x3f803f80U, 0x3f803f80U, 0xc0000000U, 0x00000000U},
  {0x3f803f80U, 0x3f800000U, 0x80000000U, 0x3f800000U},
  {0x3f803f80U, 0x3f803f80U, 0x7f812345U, 0x7fc12345U},
  {0x3f807fc1U, 0x3f803f80U, 0x00000000U, 0xffc00a3dU},
  {0x3f807f80U, 0x3f800000U, 0x00000000U, 0xffc00000U},
  {0xff807f80U, 0x3f803f80U, 0x00000000U, 0xffc00000U},
  {0x7f807fc1U, 0x00003f80U, 0x7fc12345U, 0xffc00a3dU},
  {0x00800000U, 0x3f808000U, 0x00000000U, 0x00800000U},
  {0x00000001U, 0x3f804980U, 0x00000000U, 0x07000000U},
  {0x49b3fce2U, 0x573a122bU, 0x246a3c33U, 0x61820e00U},
  {0x058ef3f3U, 0x2b241c4aU, 0xb8eed486U, 0xd0bfbe00U},
  {0x2061bc39U, 0x96b40093U, 0x0056dd77U, 0x00553463U},
  {0x08e7393dU, 0xb7d307aaU, 0x80800005U, 0x8006c205U},
  {0x2dd81116U, 0x924aaedfU, 0x807ffffaU, 0x81568cfdU},
};
// clang-format on

// Empirical RX 6800 XT (gfx1030) V_DOT2_F32_F16 / V_DOT2C_F32_F16 capture vectors.
// Provenance: hw2-gfx1030/v_dot2_f32_f16__e64.{in,out} (MODE=0x0..0x8000ff, 84 modes, IEEE=0/1;
// outputs are identical across all 84 MODEs and both IEEE=0 and IEEE=1).
// Index 2 uses identical halves in A and B so check_exact_dot2 half-selector scenarios match.
// clang-format off
inline const Dot2Case gfx1030_f16_cases[] = {
  // lane 3268: diff_e=127 sticky bit breaks half-ULP tie (plain double gives 0x4004f50a).
  {0xa62c848cU, 0xd59063afU, 0x8090c2a7U, 0x4004f509U},
  // lane 3996: diff_e=115 sticky bit breaks half-ULP tie upward (plain double gives 0x4a4ace2c).
  {0xdd5557f6U, 0x5ef676a9U, 0x10e1957cU, 0x4a4ace2dU},
  // Equal halves (1*1 + 1*1 + (-2.0) = +0.0); verifies exact zero sign and half-selector invariance.
  {0x3c003c00U, 0x3c003c00U, 0xc0000000U, 0x00000000U},
  // lane 4159: diff_e=134 sticky bit breaks tie downward (plain double gives 0x43dbd9b0).
  {0x2c4c5a66U, 0x56e54039U, 0x80d73ebeU, 0x43dbd9afU},
  // lane 7677: diff_e=64 sticky bit breaks tie (plain double gives 0xbed5e058).
  {0x22b00128U, 0x31adf5d0U, 0x9ebb516cU, 0xbed5e059U},
  // lane 3050: subnormal FP32 c flushed to zero on input (unflushed exact gives 0x4293164f).
  {0xbcbad580U, 0xd3c910b3U, 0x8052bb49U, 0x42931650U},
  // lane 7734: positive subnormal FP32 c flushed to zero (unflushed exact gives 0x4070ced9).
  {0x51c8cf3eU, 0x2d159a5eU, 0x0063f4e4U, 0x4070ced8U},
  // lane 2893: single-rounded dot differs from pair-sum and 2-step FMA (both give 0xbddb795d).
  {0x8a7425cbU, 0x3fd2c4b8U, 0xb4fe165eU, 0xbddb795cU},
  // lane 2905: single-rounded dot differs from pair-sum and 2-step FMA (both give 0x42e14da0).
  {0x51602f28U, 0x4e62875bU, 0xc4764c4cU, 0x42e14d9eU},
  // lane 820: subnormal FP16 factor preserved (flushing FP16 subnormals gives 0x3f400000).
  {0x3e007bffU, 0x38000001U, 0x00800000U, 0x3f40ffe0U},
  // lane 5184: a0 QNaN payload widened and beats b1 SNaN.
  {0xd1147f91U, 0xfc6fbd9cU, 0x81026e88U, 0x7ff22000U},
  // lane 6319: b0 QNaN payload widened and beats b1 QNaN.
  {0x012cbebdU, 0xfe537ec4U, 0xfd44c538U, 0x7fd88000U},
  // lane 91: a1 SNaN widened/quieted and beats b1 QNaN.
  {0x7c013800U, 0x7e00bc00U, 0x00000000U, 0x7fc02000U},
  // lane 2254: b1 SNaN widened/quieted and beats c QNaN.
  {0x3c000000U, 0x7c013800U, 0x7fc00000U, 0x7fc02000U},
  // lane 2361: c SNaN quieted and beats invalid product 0 * Inf (a0=Inf, b0=0).
  {0x80017c00U, 0x3c000000U, 0x7f800001U, 0x7fc00001U},
  // lane 1802: (-Inf) + (+Inf) without NaN yields canonical -qNaN (0xffc00000).
  {0x03fffc00U, 0x38000001U, 0x7f800000U, 0xffc00000U},
};
// clang-format on

} // namespace rocjitsu::arith::test
