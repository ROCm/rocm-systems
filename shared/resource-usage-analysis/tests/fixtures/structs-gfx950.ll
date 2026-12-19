define hidden %struct.S @_Z5otherPKfi(ptr nofree noundef readonly captures(none) %0, i32 noundef %1) local_unnamed_addr #0 !guid !14 {
  %11 = tail call %struct.S @_Z2mkPKfi(ptr noundef nonnull %9, i32 noundef %10) #5
  %16 = tail call contract fastcc noundef float @_ZL5twicef(float noundef %15) #5
}
define hidden %struct.S @_Z2mkPKfi(ptr nofree noundef readonly captures(none) %0, i32 noundef %1) local_unnamed_addr #0 !guid !17 {
  %288 = tail call %struct.S @_Z5otherPKfi(ptr noundef nonnull %0, i32 noundef %287) #5
}
define internal fastcc noundef float @_ZL5twicef(float noundef %0) unnamed_addr #0 !guid !18 {
  tail call void asm sideeffect "s_nop 0", ""() #6, !srcloc !19
}
define hidden %struct.S @_Z3viaPF1SfEf(ptr nofree noundef readonly captures(none) %0, float noundef %1) local_unnamed_addr #0 !guid !20 {
  %3 = tail call %struct.S %0(float noundef %1) #5
}
define hidden %struct.S @_Z4triof(float noundef %0) #1 !guid !21 {
}
define protected amdgpu_kernel void @k_cycle(ptr addrspace(1) noundef %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1, i32 noundef %2) local_unnamed_addr #2 !guid !22 {
  %6 = tail call %struct.S @_Z2mkPKfi(ptr noundef %5, i32 noundef %2) #5
  %12 = tail call i32 @llvm.amdgcn.workitem.id.x()
}
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #3
define protected amdgpu_kernel void @k_decl(ptr addrspace(1) nofree noundef readonly captures(none) %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1) local_unnamed_addr #2 !guid !23 {
  %4 = tail call %struct.S @_Z5ext_sf(float noundef %3) #5
  %10 = tail call i32 @llvm.amdgcn.workitem.id.x()
}
declare hidden %struct.S @_Z5ext_sf(float noundef) local_unnamed_addr #4
define protected amdgpu_kernel void @k_ptr(ptr addrspace(1) nofree noundef readonly captures(none) %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1, i32 noundef %2) local_unnamed_addr #2 !guid !24 {
  %7 = tail call %struct.S @_Z3viaPF1SfEf(ptr noundef %5, float noundef %6) #5
  %13 = tail call i32 @llvm.amdgcn.workitem.id.x()
}
attributes #0 = { convergent mustprogress noinline nounwind uwtable "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #1 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none) uwtable "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #2 = { convergent mustprogress norecurse nounwind uwtable "amdgpu-flat-work-group-size"="1,1024" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #3 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { convergent nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #5 = { convergent nounwind "uniform-work-group-size" }
attributes #6 = { convergent nounwind }
