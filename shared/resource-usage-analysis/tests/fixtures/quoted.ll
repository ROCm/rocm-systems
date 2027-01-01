; Function names the assembler quotes: '-', ' ', ',' and non-ASCII letters
; are not among its identifier characters (letters, digits and _.$@), so the
; resource symbols are written ".Lh-1.num_vgpr" and the like. Inside the
; quotes it escapes '"' and '\' with a backslash: q"x\y is "q\"x\\y" (in
; IR, which writes '\' as \\ and '"' and each byte that is not printable
; ASCII as \XX, it is q\22x\\y). café (caf\C3\A9 in IR) is written as is,
; in UTF-8: ".Lcafé.num_vgpr".

define void @"h-1"(ptr addrspace(1) %p) #0 {
  store i32 1, ptr addrspace(1) %p
  ret void
}

define void @"q\22x\\y"(ptr addrspace(1) %p) #0 {
  store i32 2, ptr addrspace(1) %p
  ret void
}

define void @"caf\C3\A9"(ptr addrspace(1) %p) #0 {
  store i32 3, ptr addrspace(1) %p
  ret void
}

define void @"a b,c"(ptr addrspace(1) %p) #0 {
  call void @"h-1"(ptr addrspace(1) %p)
  call void @"q\22x\\y"(ptr addrspace(1) %p)
  ret void
}

define amdgpu_kernel void @"k-1"(ptr addrspace(1) %p) {
  call void @"a b,c"(ptr addrspace(1) %p)
  ret void
}

; A call to a declaration: k-2's kernel descriptor is written in terms of
; its (quoted) resource symbols, and its stack is dynamic because of that
; call alone (q"x\y and café are norecurse).
define amdgpu_kernel void @"k-2"(ptr addrspace(1) %p) {
  call void @"h-1"(ptr addrspace(1) %p)
  call void @"q\22x\\y"(ptr addrspace(1) %p)
  call void @"caf\C3\A9"(ptr addrspace(1) %p)
  call void @ext(ptr addrspace(1) %p)
  ret void
}

declare void @ext(ptr addrspace(1))

attributes #0 = { noinline norecurse }
