; A call to a declaration that has norecurse: the backend still counts it as
; an indirect call (dynamic stack), but not as recursion.
declare float @ext_nr(float) #1

define amdgpu_kernel void @k_nr(ptr addrspace(1) %o, float %x) #0 {
  %r = call float @ext_nr(float %x)
  store float %r, ptr addrspace(1) %o
  ret void
}

attributes #0 = { norecurse nounwind }
attributes #1 = { norecurse nounwind }
