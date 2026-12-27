// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// FP32 sine/cosine, modifiers, and exact/loose policy selection.
// Internal helpers shared by instruction implementations; not part of the public C API.

#ifndef RJ_ARITH_TRIG_H_
#define RJ_ARITH_TRIG_H_

#include <stdint.h>

namespace rocjitsu::arith {

// Evaluate an unmodified full wave using the empirical FP32 sine/cosine model.
void sin_exact_x86_64_v3(uint32_t *d, const uint32_t *a, unsigned denorm, bool quiet_snan);
void sin_exact_x86_64_v4(uint32_t *d, const uint32_t *a, unsigned denorm, bool quiet_snan);
void cos_exact_x86_64_v3(uint32_t *d, const uint32_t *a, unsigned denorm, bool quiet_snan);
void cos_exact_x86_64_v4(uint32_t *d, const uint32_t *a, unsigned denorm, bool quiet_snan);

// Evaluate FP32 sine/cosine. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void trig_x86_64_v3(bool cosine, uint64_t flags, uint32_t exec_mask, uint32_t mode, uint32_t *d,
                    const uint32_t *a);

// Native FP32 sine/cosine with guest denormal/NaN/output policy at AVX-512 width.
// Requires validated controls and v4; preserve aliases and inactive destination lanes.
void trig_loose_x86_64_v4(bool cosine, uint64_t flags, uint32_t exec_mask, uint32_t mode,
                          uint32_t *d, const uint32_t *a);

// Evaluate FP32 sine/cosine. Preserve destination lanes outside exec_mask.
// Requires the named CPU features and validated instruction controls.
void half_trig_x86_64_v3(bool cosine, uint64_t flags, uint32_t exec_mask, uint32_t mode,
                         uint32_t *d, const uint32_t *a);

// Same half policy using AVX-512 arithmetic and masked stores. Requires v4 and validated controls.
void half_trig_x86_64_v4(bool cosine, uint64_t flags, uint32_t exec_mask, uint32_t mode,
                         uint32_t *d, const uint32_t *a);

} // namespace rocjitsu::arith

#endif
