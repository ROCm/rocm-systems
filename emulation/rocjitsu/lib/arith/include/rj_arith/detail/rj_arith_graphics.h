// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// IWYU pragma: private, include "rj_arith/rj_arith.h"

#ifndef RJ_ARITH_GRAPHICS_H_
#define RJ_ARITH_GRAPHICS_H_

#include "image_footprint.h"
#include "rj_arith_common.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// IMAGE_GET_LOD uses absolute resource mip levels for first_level, last_level and resident_min_lod.
// Sampler limits min_lod and max_lod are relative to first_level. The caller handles
// memory addressing, descriptor decoding, unbound resources and destination DMASK.
typedef struct rj_internal_arith_image_lod_controls {
  uint32_t extents[3], dimensions, max_anisotropy;
  double bias, min_lod, max_lod, resident_min_lod;
  uint32_t first_level, last_level, mip_filter, perf_mip, perf_mod;
} rj_internal_arith_image_lod_controls;

// Return selected-mip and raw footprint LOD in two VGPRs. QUAD_INPUTS has one already-captured
// derivative pair per four lanes, including inactive helper-lane contributions. Each active quad
// produces one shared result. The caller captures source VGPRs before the call, permitting
// source/destination VGPR overlap. Decoded input/control records must not overlap D. Extents must
// be positive; dimensions=1..3, anisotropy=0 (isotropic) or a power of two <=16,
// first_level<=last_level, mip_filter=0..2. Other control fields have their decoded ISA ranges. No
// guest FP controls or status apply. In all bit-exact modes the unsuffixed entries take
// level-zero extents and subtract first_level after footprint quantization. Loose takes
// the extents of first_level. The _gfx10 entries always take level-zero extents.
// Pass floored limits for RDNA 1 MIP_POINT_PRECLAMP.
int rj_internal_arith_image_get_lod_w32(uint64_t flags, uint32_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const rj_internal_arith_image_gradients *quad_inputs,
                                        const rj_internal_arith_image_lod_controls *controls);
int rj_internal_arith_image_get_lod_w64(uint64_t flags, uint64_t exec_mask,
                                        uint64_t instruction_flags, uint32_t *const *d,
                                        const rj_internal_arith_image_gradients *quad_inputs,
                                        const rj_internal_arith_image_lod_controls *controls);
int rj_internal_arith_image_get_lod_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const rj_internal_arith_image_gradients *quad_inputs,
                                              const rj_internal_arith_image_lod_controls *controls);
int rj_internal_arith_image_get_lod_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *const *d,
                                              const rj_internal_arith_image_gradients *quad_inputs,
                                              const rj_internal_arith_image_lod_controls *controls);

// The _gfx1150 entries take level-zero extents in every mode. The same
// footprint and bias ordering apply to RDNA 3, 3.5 and 4 bit-exact queries.
int rj_internal_arith_image_get_lod_w32_gfx1150(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const rj_internal_arith_image_gradients *quad_inputs,
    const rj_internal_arith_image_lod_controls *controls);
int rj_internal_arith_image_get_lod_w64_gfx1150(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const rj_internal_arith_image_gradients *quad_inputs,
    const rj_internal_arith_image_lod_controls *controls);

// Prefetched ray/node operands for IMAGE_BVH_INTERSECT_RAY. Node types are
// tags 0..3 (triangles), 4 (FP16 or high-precision boxes), 5 (FP32 boxes), 6/7 (not intersected).
// Direction and inverse are separate ISA operands; do not recompute either.
typedef struct rj_internal_arith_bvh_ray {
  float origin[3], direction[3], inverse[3];
  float extent;
  uint32_t flags, node_type;
} rj_internal_arith_bvh_ray;

typedef struct rj_internal_arith_bvh_controls {
  uint32_t grow, sort, sort_enabled, barycentrics, pointer_flags;
  uint32_t gfx12, sort_triangles_first, box_node_64b;
} rj_internal_arith_bvh_controls;

// Compute IMAGE_BVH/IMAGE_BVH64 intersection arithmetic from already fetched nodes. Pointer-width
// differences are resolved during fetching, outside this function. NODES holds one NODE_STRIDE-byte
// record per lane (at least 64 bytes, or 128 for Box32). Unsupported node tags return invalid
// words. FETCH_MASK identifies successful fetches. On RDNA2 the node_type tag must be present
// for every active lane, including failed fetches. A failed triangle fetch returns a miss.
// All other failed fetches return four invalid words.
// EXEC selects destination writes. D uses four VGPRs and may overlap inputs; all operands are
// captured before writes. Controls are the decoded resource fields; grow is 0..255, sort is 0..3
// and other fields are 0/1. GFX12 selects the RDNA 4 pointer-flag and child sorting rules.
// With GFX12 clear, the unsuffixed entries use GFX1100 exceptional entry and sorting rules.
// Use _gfx1150 for GFX11.5. SORT_TRIANGLES_FIRST and BOX_NODE_64B require GFX12. Both wave widths
// support all bit-exact modes on RDNA 3, 3.5 and 4. No guest FP controls or status apply. Host
// controls must be default.
int rj_internal_arith_image_bvh_intersect_ray_w32(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const void *nodes, uint32_t node_stride,
                                                  uint32_t fetch_mask,
                                                  const rj_internal_arith_bvh_ray *rays,
                                                  const rj_internal_arith_bvh_controls *controls);
int rj_internal_arith_image_bvh_intersect_ray_w64(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *const *d,
                                                  const void *nodes, uint32_t node_stride,
                                                  uint64_t fetch_mask,
                                                  const rj_internal_arith_bvh_ray *rays,
                                                  const rj_internal_arith_bvh_controls *controls);

// RDNA 2 requires zero sort mode, pointer flags, ray flags and GFX12 controls.
int rj_internal_arith_image_bvh_intersect_ray_w32_gfx1030(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint32_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls);
int rj_internal_arith_image_bvh_intersect_ray_w64_gfx1030(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint64_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls);

int rj_internal_arith_image_bvh_intersect_ray_w32_gfx1150(
    uint64_t flags, uint32_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint32_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls);
int rj_internal_arith_image_bvh_intersect_ray_w64_gfx1150(
    uint64_t flags, uint64_t exec_mask, uint64_t instruction_flags, uint32_t *const *d,
    const void *nodes, uint32_t node_stride, uint64_t fetch_mask,
    const rj_internal_arith_bvh_ray *rays, const rj_internal_arith_bvh_controls *controls);

// GFX12 IMAGE_BVH_DUAL_INTERSECT_RAY and IMAGE_BVH8_INTERSECT_RAY.
// NODES contains two arrays of 128-byte records, one record per lane
// in each array. FETCH[0/1] mark the available records. Both pointers
// have already been resolved into four-child or single triangle tags.
// Instance transforms (tag 6) use the first slot. A missing second
// BVH8 node has tag 7. The inverse direction comes from the ray unit.
typedef struct rj_internal_arith_bvh_pair {
  uint64_t fetch[2];
  uint8_t second_type[64], instance_mask[64];
  uint32_t bvh8, wide_sort;
} rj_internal_arith_bvh_pair;

// A transformed lane returns WORDS 2, 3, 6 and 7 and replaces the
// source origin and direction. Other lanes return all ten WORDS.
typedef struct rj_internal_arith_bvh_pair_result {
  uint32_t words[10], origin[3], direction[3];
  uint32_t transformed;
} rj_internal_arith_bvh_pair_result;

// RESULT holds one record per lane. Only active lanes are published,
// after all active inputs have been consumed. GFX12 must be set. Use
// default host controls, as for the four-child intersection functions.
int rj_internal_arith_image_bvh_pair_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags,
                                               rj_internal_arith_bvh_pair_result *result,
                                               const void *nodes,
                                               const rj_internal_arith_bvh_ray *rays,
                                               const rj_internal_arith_bvh_controls *controls,
                                               const rj_internal_arith_bvh_pair *pair);
int rj_internal_arith_image_bvh_pair_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags,
                                               rj_internal_arith_bvh_pair_result *result,
                                               const void *nodes,
                                               const rj_internal_arith_bvh_ray *rays,
                                               const rj_internal_arith_bvh_controls *controls,
                                               const rj_internal_arith_bvh_pair *pair);

// Intersections with a valid instance update the source vectors even
// when the instance mask misses. Used before fetching to track writes.
uint64_t rj_internal_arith_gfx12_bvh_instance_lanes(uint64_t fetch,
                                                    const rj_internal_arith_bvh_ray *rays);

// gfx10 interpolation after LDS fetching: A contains the selected coefficient, B the coordinate,
// and C the origin/previous accumulator. Each is one VGPR. MOV consumes only A and applies ABS/NEG
// to its raw bits in every semantics mode (preserving denormals and signaling NaNs and ignoring
// OMOD/CLAMP). P1LL/P1LV decode FP16 A/C, P2_F16 decodes FP16 A and writes a selected FP16 half.
// All other inputs/results are FP32. HIGH_A/D select the shared FP16 source half and destination
// half respectively. ABS/NEG apply to all consumed sources, including the LDS coefficient and
// implicit addend. P2_F16 scales the selected half before CLAMP when OMOD is enabled.
// Guest rounding and flushing use destination precision, except FP32 input flushing and the
// independent FP16 input override. MOV, P1LL_F16, P1LV_F16, P2_F16 (_gfx10, bit-identical across
// gfx1010 and gfx1030), fused P1_F32/P2_F32 (_gfx1030), and unfused flush-always P1_F32/P2_F32
// (_gfx1010) are qualified against hardware captures. Mode 3 preserves status for MOV, all three
// gfx10 FP16 stages, and _gfx1010 FP32 P1/P2; fused _gfx1030 FP32 P1/P2 report causes (below).
// On _gfx1010, exact modes perform separately rounded A*B
// then +C while unconditionally flushing subnormal inputs, products, and sums regardless of guest
// FP denormal flags. Product tininess is judged after 24-bit rounding with an unbounded exponent,
// still honoring guest rounding mode, IEEE NaN quieting, and output modifiers. Loose _gfx1010
// retains fused arithmetic. Its OMOD, like exact modes, applies whenever IEEE is clear,
// independently of the guest output-denormal flag. Unqualified _gfx10 P1_F32/P2_F32 remain
// loose-only. Inactive lanes and the unselected destination half are
// preserved; inputs may overlap destinations.
int rj_internal_arith_v_interp_mov_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c);
int rj_internal_arith_v_interp_mov_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                 uint64_t instruction_flags, uint32_t *d,
                                                 const uint32_t *a, const uint32_t *b,
                                                 const uint32_t *c);
int rj_internal_arith_v_interp_p1_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c);
int rj_internal_arith_v_interp_p1_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c);
int rj_internal_arith_v_interp_p2_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c);
int rj_internal_arith_v_interp_p2_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c);
int rj_internal_arith_v_interp_p1_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p1_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p2_f32_w32_gfx1010(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p2_f32_w64_gfx1010(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
// Gfx1030 P1/P2 report fused-arithmetic causes of active lanes in
// bit_exact_strict_with_fp_status, which requires status storage. CLAMP,
// encoded OMOD and MODE.DX10_CLAMP suppress causes.
int rj_internal_arith_v_interp_p1_f32_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c, uint32_t *trapsts);
int rj_internal_arith_v_interp_p1_f32_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c, uint32_t *trapsts);
int rj_internal_arith_v_interp_p2_f32_w32_gfx1030(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c, uint32_t *trapsts);
int rj_internal_arith_v_interp_p2_f32_w64_gfx1030(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c, uint32_t *trapsts);
int rj_internal_arith_v_interp_p1ll_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p1ll_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p1lv_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p1lv_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);
int rj_internal_arith_v_interp_p2_f16_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c);
int rj_internal_arith_v_interp_p2_f16_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                                uint64_t instruction_flags, uint32_t *d,
                                                const uint32_t *a, const uint32_t *b,
                                                const uint32_t *c);

// Quad-local interpolation. For lane L and Q=L&~3, P10 computes fma(A[Q+1],B[L],C[Q]); P2 computes
// fma(A[Q+2],B[L],C[L]). Source lanes are read even if inactive in EXEC. Each operand uses one
// VGPR; whole VGPRs may alias. Supports NEG_A/B/C, CLAMP, with no ABS or OMOD. Loose uses native
// arithmetic, including NaN handling and intermediate rounding. All semantics assume default host
// FP controls; ordinary host exception flags may change. In exact modes a selected NaN retains its
// sign/payload and IEEE_MODE quiets it. DX10_CLAMP_OFF preserves NaNs under CLAMP. For RDNA4, set
// IEEE_MODE and leave DX10_CLAMP_OFF clear. Guest rounding and precision-specific denormal controls
// apply; Loose may differ in intermediate rounding. WAIT_EXP belongs to the scheduler and is not an
// arithmetic modifier. Both architectures specify that interpolation reports no GPU exceptions.
int rj_internal_arith_v_interp_p10_f32_w32(uint64_t flags, uint32_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c);
int rj_internal_arith_v_interp_p2_f32_w32(uint64_t flags, uint32_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *a, const uint32_t *b, const uint32_t *c);

// Wave64 retains the quad broadcasts, modifiers and semantics of the Wave32
// forms above. Source reads include inactive lanes within each quad.
int rj_internal_arith_v_interp_p10_f32_w64(uint64_t flags, uint64_t exec_mask,
                                           uint64_t instruction_flags, uint32_t *d,
                                           const uint32_t *a, const uint32_t *b, const uint32_t *c);
int rj_internal_arith_v_interp_p2_f32_w64(uint64_t flags, uint64_t exec_mask,
                                          uint64_t instruction_flags, uint32_t *d,
                                          const uint32_t *a, const uint32_t *b, const uint32_t *c);

// Mixed FP16 interpolation uses the same quad broadcasts as the FP32 forms. A is FP16, B is FP32.
// P10 reads FP16 C and writes FP32 D; P2 reads FP32 C and writes FP16 D, preserving the other
// destination half. Supports NEG_A/B/C, CLAMP and HIGH_A; also HIGH_C for P10 or HIGH_D for P2. No
// ABS/OMOD. RTZ P2 narrows toward zero; Loose may use a nearest-even FP32 intermediate. Guest
// denormal controls apply to both forms. RJ_INTERNAL_ARITH_FP16_OVFL saturates finite P2 overflow;
// RTZ P2 already saturates finite overflow. Input infinities remain infinite unless clamped.
// Semantics, including the default host FP environment requirement, follow the FP32 forms. Host
// rounding mode is preserved; host exception flags may change. P10 uses the FP32 NaN controls
// above. P2 always quiets a NaN when narrowing to FP16 and honors DX10_CLAMP_OFF. Guest rounding
// and precision-specific input/output denormal controls are honored. WAIT_EXP belongs to the
// scheduler and is not an arithmetic modifier. Both architectures specify that interpolation
// reports no GPU exceptions.
int rj_internal_arith_v_interp_p10_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c);
int rj_internal_arith_v_interp_p2_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *a, const uint32_t *b,
                                              const uint32_t *c);
int rj_internal_arith_v_interp_p10_rtz_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *d,
                                                   const uint32_t *a, const uint32_t *b,
                                                   const uint32_t *c);
int rj_internal_arith_v_interp_p2_rtz_f16_f32_w32(uint64_t flags, uint32_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);

// Wave64 retains the quad broadcasts, modifiers and semantics of the Wave32
// forms above. Source reads include inactive lanes within each quad.
int rj_internal_arith_v_interp_p10_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c);
int rj_internal_arith_v_interp_p2_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                              uint64_t instruction_flags, uint32_t *d,
                                              const uint32_t *a, const uint32_t *b,
                                              const uint32_t *c);
int rj_internal_arith_v_interp_p10_rtz_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                   uint64_t instruction_flags, uint32_t *d,
                                                   const uint32_t *a, const uint32_t *b,
                                                   const uint32_t *c);
int rj_internal_arith_v_interp_p2_rtz_f16_f32_w64(uint64_t flags, uint64_t exec_mask,
                                                  uint64_t instruction_flags, uint32_t *d,
                                                  const uint32_t *a, const uint32_t *b,
                                                  const uint32_t *c);

// Lighting multiply. After ABS/NEG source modifiers, return -FLT_MAX if B is -FLT_MAX, -infinity or
// NaN, or C is nonpositive or NaN. Otherwise return +0 if either factor is zero, or A*B. RDNA3 OMOD
// scales before flushing tiny results and signed zero to +0; it is disabled when output denormals
// are preserved or IEEE mode is set. RDNA4 OMOD flushes tiny unscaled values to +0 and tiny scaled
// values to signed zero. CLAMP maps to [0,1], including NaN/-0 to +0; RDNA3
// RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF instead preserves a NaN result. Each operand uses one VGPR.
// Guest input/output flushing applies to all inputs/final results. IEEE mode and guest rounding
// flags are accepted; loose arithmetic uses host rounding rather than implementing guest-directed
// rounding. Exact modes use the exact MUL backend for guest rounding, tininess, and OMOD after
// applying MULLIT source predicates; the gfx1100 and gfx1201 captures match this model. In strict
// status mode the unsuffixed entry preserves TRAPSTS and _gfx12 preserves EXCP_FLAG_USER. Supports
// all A/B/C ABS/NEG, OMOD and CLAMP modifiers. DPP8/DPP16 permute A before source modifiers. B and
// C retain their lanes; inactive or DPP-filtered destinations remain unchanged. Host nearest-even
// rounding with denormals enabled is required; exception flags may change. NaN payloads are
// unspecified. Loose may differ in intermediate flushing and signed zero under OMOD; exact modes
// retain the hardware-matching intermediate flush ordering.
int rj_internal_arith_v_mullit_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c, uint32_t *trapsts);

int rj_internal_arith_v_mullit_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *excp_flag_user);

// Wave64 retains the same operand layout, modifiers and numerical contract.
int rj_internal_arith_v_mullit_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c, uint32_t *trapsts);

int rj_internal_arith_v_mullit_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *excp_flag_user);

// gfx1250 shares the gfx12 MULLIT model; strict exact is unsupported pending gfx1250 captures.
int rj_internal_arith_v_mullit_f32_w32_gfx1250(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user);
int rj_internal_arith_v_mullit_f32_w64_gfx1250(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *excp_flag_user);

// Cube-map face ID, S/T coordinates and signed doubled major axis, respectively.
// A/B/C contain X/Y/Z in one VGPR each; D holds one VGPR. Z wins magnitude ties,
// then Y, then X. Comparisons flush subnormals; SC/TC copy selected source bits
// and preserve selected NaN bits on RDNA3 unless IEEE mode is enabled; RDNA4
// always quiets selected NaNs. A zero or unordered major axis is nonnegative.
// MA doubles the signed major axis with guest-directed overflow; round-down
// retains a negative zero major axis, while other rounding modes produce +0.
// DPP8/DPP16 permutes A before source modifiers; B/C retain their lanes.
// Supports all source ABS/NEG, OMOD and CLAMP. Nonzero OMOD flushes subnormal
// inputs/outputs, maps input zeros to +0 and preserves NaN sign/payload.
// Guest input/output denormal settings do not change those fixed rules.
// RDNA3 disables OMOD with IEEE enabled; RDNA4 applies OMOD independently.
// CLAMP converts NaNs to +0 by default. RDNA3 accepts RJ_INTERNAL_ARITH_FP_DX10_CLAMP_OFF
// to preserve their sign/payload after the IEEE quieting policy. RDNA4 rejects
// that flag and always converts clamped NaNs to +0.
// Supports loose and bit-exact semantics. RJ_INTERNAL_ARITH_FP_ROUND_MASK controls
// MA and OMOD overflow; neither modifies the host rounding mode.
// Full EXEC masking and all whole-register aliases are supported. Host FP state
// is preserved and does not affect results; RJ_INTERNAL_ARITH_FP16_OVFL has no effect.
int rj_internal_arith_v_cubeid_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubeid_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);

int rj_internal_arith_v_cubesc_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubesc_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);

int rj_internal_arith_v_cubetc_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubetc_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);

int rj_internal_arith_v_cubema_f32_w32(uint64_t flags, uint32_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubema_f32_w32_gfx12(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);

// Wave64 retains the same exact selection/modifier rules and supports four
// independent DPP rows. Y and Z retain their original lanes.
int rj_internal_arith_v_cubeid_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubeid_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);
int rj_internal_arith_v_cubesc_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubesc_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);
int rj_internal_arith_v_cubetc_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubetc_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);
int rj_internal_arith_v_cubema_f32_w64(uint64_t flags, uint64_t exec_mask,
                                       uint64_t instruction_flags, uint32_t *d, const uint32_t *a,
                                       const uint32_t *b, const uint32_t *c);

int rj_internal_arith_v_cubema_f32_w64_gfx12(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c);

// Plain gfx10 MULLIT preserves status, including when the product rounds or overflows.
// gfx1010 and gfx1030 use the pre-GFX12 model, with DPP limited to loose semantics.
int rj_internal_arith_v_mullit_f32_w32_gfx10(uint64_t flags, uint32_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *excp_flag_user);

int rj_internal_arith_v_mullit_f32_w64_gfx10(uint64_t flags, uint64_t exec_mask,
                                             uint64_t instruction_flags, uint32_t *d,
                                             const uint32_t *a, const uint32_t *b,
                                             const uint32_t *c, uint32_t *excp_flag_user);

// RDNA 3.5 uses the unsuffixed MULLIT entry. The gfx1151 tests cover guest rounding,
// DPP8/DPP16 and unchanged TRAPSTS with default sign, CLAMP and OMOD fields.
int rj_internal_arith_v_mullit_f32_w32_gfx1150(uint64_t flags, uint32_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *trapsts);

int rj_internal_arith_v_mullit_f32_w64_gfx1150(uint64_t flags, uint64_t exec_mask,
                                               uint64_t instruction_flags, uint32_t *d,
                                               const uint32_t *a, const uint32_t *b,
                                               const uint32_t *c, uint32_t *trapsts);

#ifdef __cplusplus
} // extern "C"
#endif

#endif
