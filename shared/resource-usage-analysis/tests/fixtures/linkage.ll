; IR for IRModel's linkage handling, before LLVM's norecurse inference: one
; leaf function per linkage, and an inline-asm function under internal and
; under private linkage, called only from a norecurse kernel. The tests run
; `opt -passes='cgscc(function-attrs),rpo-function-attrs'` on it and compare
; what LLVM inferred with IRModel.reasons().
target triple = "amdgcn-amd-amdhsa"

define float @ext_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define dso_local float @dso_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define linkonce_odr hidden float @lo_odr_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define weak_odr hidden float @wo_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define weak hidden float @w_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define linkonce hidden float @lo_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define available_externally float @ae_leaf(float %x) #0 {
  %r = fadd float %x, 1.0
  ret float %r
}

define internal fastcc float @int_asm(float %x) #0 {
  %r = call float asm sideeffect "v_mov_b32 $0, $1", "=v,v"(float %x)
  ret float %r
}

define private float @priv_asm(float %x) #0 {
  %r = call float asm sideeffect "v_mov_b32 $0, $1", "=v,v"(float %x)
  ret float %r
}

define hidden float @calls_lo_odr(float %x) #0 {
  %r = call float @lo_odr_leaf(float %x)
  ret float %r
}

declare extern_weak float @ew_decl(float) #0

define hidden float @calls_ew(float %x) #0 {
  %r = call float @ew_decl(float %x)
  ret float %r
}

define amdgpu_kernel void @k(ptr addrspace(1) %o, float %x) #1 {
  %a = call fastcc float @int_asm(float %x)
  %b = call float @priv_asm(float %a)
  store float %b, ptr addrspace(1) %o
  ret void
}

attributes #0 = { nounwind }
attributes #1 = { norecurse nounwind }
