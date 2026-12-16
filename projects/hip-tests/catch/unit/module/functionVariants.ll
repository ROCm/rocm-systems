; Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
; SPDX-License-Identifier: MIT

target triple = "spir64-unknown-unknown"

define spir_kernel void @kernel() {
  ret void
}

; Reverse translation requires function variants to be specialized first.
!spirv.Extension = !{!0}
!0 = !{!"SPV_INTEL_function_variants"}
