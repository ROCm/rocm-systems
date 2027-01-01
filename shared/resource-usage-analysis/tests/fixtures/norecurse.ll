; Hand-written IR for IRModel: one function per reason LLVM can fail to
; infer norecurse. Only the lines IRModel reads matter; it need not assemble.

define internal fastcc i32 @_Z4facti(i32 %n) #0 {
entry:
  %a = call fastcc i32 @_Z4facti(i32 %n)
  ret i32 %a
}

define linkonce_odr hidden float @weak_asm(float %x) #0 {
entry:
  %r = call float asm sideeffect "v_mov_b32 $0, $1", "=v,v"(float %x)
  ret float %r
}

define hidden float @viaptr(ptr %fp, float %x) #0 {
entry:
  %r = call float %fp(float %x)
  ret float %r
}

define hidden float @leaf(float %x) #1 {
entry:
  ret float %x
}

define internal float @calls_ext(float %x) #0 {
entry:
  %r = call float @ext(float %x)
  %s = call float @llvm.foo.f32(float %r)
  %t = call float @nocb(float %s)
  %u = call float @leaf(float %t)
  ret float %u
}

define internal float @only_good_callees(float %x) #0 {
entry:
  %r = call float @leaf(float %x)
  ret float %r
}

define amdgpu_kernel void @k(ptr addrspace(1) %p) #0 {
entry:
  %a = call fastcc i32 @_Z4facti(i32 1)
  %b = call float @calls_ext(float 1.0)
  %c = call float @only_good_callees(float 1.0)
  ret void
}

declare float @ext(float) #0
declare float @llvm.foo.f32(float) #2
declare float @nocb(float) #3

attributes #0 = { nounwind }
attributes #1 = { norecurse nounwind }
attributes #2 = { nounwind memory(none) }
attributes #3 = { nocallback nounwind }
