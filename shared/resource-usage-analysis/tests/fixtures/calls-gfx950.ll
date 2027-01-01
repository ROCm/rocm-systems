declare void @llvm.lifetime.start.p5(ptr addrspace(5) captures(none)) #0
declare void @llvm.lifetime.end.p5(ptr addrspace(5) captures(none)) #0
define internal fastcc noundef float @_Z3bigPKfi(ptr nofree noundef readonly captures(none) %0, i32 noundef %1) unnamed_addr #1 {
}
define internal fastcc noundef float @_Z6stackyi(i32 noundef %0) unnamed_addr #2 {
  call void @llvm.lifetime.start.p5(ptr addrspace(5) %2) #12
  call void @llvm.lifetime.end.p5(ptr addrspace(5) %2) #12
}
define internal noundef float @_Z2sqf(float noundef %0) #3 {
}
define internal fastcc noundef float @_Z5mixedPFffEPKfi(ptr nofree noundef readonly captures(none) %0, ptr nofree noundef readonly captures(none) %1, i32 noundef %2) unnamed_addr #4 {
  %5 = tail call contract noundef float %0(float noundef %4) #13, !callees !19
  %6 = tail call contract fastcc noundef float @_Z3bigPKfi(ptr noundef nonnull %1, i32 noundef %2) #14
  %8 = tail call contract fastcc noundef float @_Z6stackyi(i32 noundef %2) #14
}
define internal fastcc noundef float @_Z4pongPKfi(ptr nofree noundef readonly captures(none) %0, i32 noundef range(i32 -1, 2147483646) %1) unnamed_addr #5 {
  %290 = tail call contract fastcc noundef float @_Z4pingPKfi(ptr noundef nonnull %0, i32 noundef %289) #14
}
define internal fastcc noundef float @_Z4pingPKfi(ptr nofree noundef readonly captures(none) %0, i32 noundef %1) unnamed_addr #5 {
  %7 = tail call contract fastcc noundef float @_Z4pongPKfi(ptr noundef nonnull %6, i32 noundef %5) #14
}
define protected amdgpu_kernel void @k_mixed(ptr addrspace(1) noundef %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1, i32 noundef %2, i32 noundef %3) local_unnamed_addr #6 {
  %9 = tail call contract fastcc noundef float @_Z5mixedPFffEPKfi(ptr noundef %8, ptr noundef %6, i32 noundef %2) #13
  %10 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
}
define protected amdgpu_kernel void @k_mutual(ptr addrspace(1) noundef %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1, i32 noundef %2) local_unnamed_addr #7 {
  %6 = tail call contract fastcc noundef float @_Z4pingPKfi(ptr noundef %5, i32 noundef %2) #14
  %7 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
}
define protected amdgpu_kernel void @k_ext(ptr addrspace(1) nofree noundef readonly captures(none) %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1) local_unnamed_addr #8 {
  %4 = tail call contract noundef float @_Z6ext_fnf(float noundef %3) #13
  %5 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
}
declare hidden noundef float @_Z6ext_fnf(float noundef) local_unnamed_addr #9
define protected amdgpu_kernel void @k_leaf(ptr addrspace(1) nofree noundef readonly captures(none) %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1) local_unnamed_addr #8 {
  %4 = tail call contract noundef float @_Z8ext_leaff(float noundef %3) #15
  %5 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
}
declare hidden noundef float @_Z8ext_leaff(float noundef) local_unnamed_addr #10
define protected amdgpu_kernel void @k_big(ptr addrspace(1) noundef %0, ptr addrspace(1) nofree noundef writeonly captures(none) %1, i32 noundef %2) local_unnamed_addr #7 {
  %6 = tail call contract fastcc noundef float @_Z3bigPKfi(ptr noundef %5, i32 noundef %2) #14
  %7 = tail call noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x()
}
declare noundef range(i32 0, 1024) i32 @llvm.amdgcn.workitem.id.x() #11
attributes #0 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #1 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: read) uwtable "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #2 = { mustprogress nofree noinline norecurse nosync nounwind memory(inaccessiblemem: readwrite) uwtable "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #3 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(none) uwtable "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #4 = { convergent mustprogress noinline norecurse nounwind uwtable "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #5 = { mustprogress nofree noinline nosync nounwind willreturn memory(argmem: read) uwtable "amdgpu-agpr-alloc"="0" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #6 = { convergent mustprogress norecurse nounwind uwtable "amdgpu-agpr-alloc"="0" "amdgpu-flat-work-group-size"="1,1024" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #7 = { mustprogress nofree norecurse nosync nounwind willreturn memory(read, argmem: readwrite, inaccessiblemem: none, target_mem: none) uwtable "amdgpu-agpr-alloc"="0" "amdgpu-flat-work-group-size"="1,1024" "amdgpu-no-cluster-id-x" "amdgpu-no-cluster-id-y" "amdgpu-no-cluster-id-z" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-implicitarg-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workgroup-id-y" "amdgpu-no-workgroup-id-z" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-no-wwm" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #8 = { convergent mustprogress norecurse nounwind uwtable "amdgpu-flat-work-group-size"="1,1024" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #9 = { convergent nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #10 = { convergent nocallback nounwind "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="gfx950" "uniform-work-group-size" }
attributes #11 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #12 = { nounwind }
attributes #13 = { convergent nounwind "uniform-work-group-size" }
attributes #14 = { nounwind "uniform-work-group-size" }
attributes #15 = { convergent nocallback nounwind "uniform-work-group-size" }
