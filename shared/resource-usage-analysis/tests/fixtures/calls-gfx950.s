	.amdgcn_target "amdgpu9.50-amd-amdhsa-unknown-gfx950"
	.set .L_Z2sqf.num_vgpr, 1
	.set .L_Z2sqf.num_agpr, 0
	.set .L_Z2sqf.numbered_sgpr, 32
	.set .L_Z2sqf.num_named_barrier, 0
	.set .L_Z2sqf.private_seg_size, 0
	.set .L_Z2sqf.uses_vcc, 0
	.set .L_Z2sqf.uses_flat_scratch, 0
	.set .L_Z2sqf.has_dyn_sized_stack, 0
	.set .L_Z2sqf.has_recursion, 0
	.set .L_Z2sqf.has_indirect_call, 0
	.set .L_Z3bigPKfi.num_vgpr, 51
	.set .L_Z3bigPKfi.num_agpr, 0
	.set .L_Z3bigPKfi.numbered_sgpr, 32
	.set .L_Z3bigPKfi.num_named_barrier, 0
	.set .L_Z3bigPKfi.private_seg_size, 0
	.set .L_Z3bigPKfi.uses_vcc, 0
	.set .L_Z3bigPKfi.uses_flat_scratch, 0
	.set .L_Z3bigPKfi.has_dyn_sized_stack, 0
	.set .L_Z3bigPKfi.has_recursion, 0
	.set .L_Z3bigPKfi.has_indirect_call, 0
	.set .L_Z6stackyi.num_vgpr, 7
	.set .L_Z6stackyi.num_agpr, 0
	.set .L_Z6stackyi.numbered_sgpr, 44
	.set .L_Z6stackyi.num_named_barrier, 0
	.set .L_Z6stackyi.private_seg_size, 816
	.set .L_Z6stackyi.uses_vcc, 0
	.set .L_Z6stackyi.uses_flat_scratch, 0
	.set .L_Z6stackyi.has_dyn_sized_stack, 0
	.set .L_Z6stackyi.has_recursion, 0
	.set .L_Z6stackyi.has_indirect_call, 0
	.set .L_Z5mixedPFffEPKfi.num_vgpr, max(52, amdgpu.max_num_vgpr)
	.set .L_Z5mixedPFffEPKfi.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .L_Z5mixedPFffEPKfi.numbered_sgpr, max(66, amdgpu.max_num_sgpr)
	.set .L_Z5mixedPFffEPKfi.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .L_Z5mixedPFffEPKfi.private_seg_size, 32+max(.L_Z3bigPKfi.private_seg_size, .L_Z6stackyi.private_seg_size)
	.set .L_Z5mixedPFffEPKfi.uses_vcc, 1
	.set .L_Z5mixedPFffEPKfi.uses_flat_scratch, 1
	.set .L_Z5mixedPFffEPKfi.has_dyn_sized_stack, 1
	.set .L_Z5mixedPFffEPKfi.has_recursion, 1
	.set .L_Z5mixedPFffEPKfi.has_indirect_call, 1
	.amdhsa_kernel k_mixed
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_mixed.num_agpr, .Lk_mixed.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_mixed.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_mixed.num_vgpr, max(41, .L_Z5mixedPFffEPKfi.num_vgpr)
	.set .Lk_mixed.num_agpr, max(0, .L_Z5mixedPFffEPKfi.num_agpr)
	.set .Lk_mixed.numbered_sgpr, max(72, .L_Z5mixedPFffEPKfi.numbered_sgpr)
	.set .Lk_mixed.num_named_barrier, max(0, .L_Z5mixedPFffEPKfi.num_named_barrier)
	.set .Lk_mixed.private_seg_size, 0+max(.L_Z5mixedPFffEPKfi.private_seg_size)
	.set .Lk_mixed.uses_vcc, or(1, .L_Z5mixedPFffEPKfi.uses_vcc)
	.set .Lk_mixed.uses_flat_scratch, or(0, .L_Z5mixedPFffEPKfi.uses_flat_scratch)
	.set .Lk_mixed.has_dyn_sized_stack, or(0, .L_Z5mixedPFffEPKfi.has_dyn_sized_stack)
	.set .Lk_mixed.has_recursion, or(0, .L_Z5mixedPFffEPKfi.has_recursion)
	.set .Lk_mixed.has_indirect_call, or(0, .L_Z5mixedPFffEPKfi.has_indirect_call)
	.set .L_Z4pongPKfi.num_vgpr, max(88, .L_Z4pingPKfi.num_vgpr)
	.set .L_Z4pongPKfi.num_agpr, max(0, .L_Z4pingPKfi.num_agpr)
	.set .L_Z4pongPKfi.numbered_sgpr, max(34, .L_Z4pingPKfi.numbered_sgpr)
	.set .L_Z4pongPKfi.num_named_barrier, max(0, .L_Z4pingPKfi.num_named_barrier)
	.set .L_Z4pongPKfi.private_seg_size, 16+max(.L_Z4pingPKfi.private_seg_size)
	.set .L_Z4pongPKfi.uses_vcc, or(1, .L_Z4pingPKfi.uses_vcc)
	.set .L_Z4pongPKfi.uses_flat_scratch, or(0, .L_Z4pingPKfi.uses_flat_scratch)
	.set .L_Z4pongPKfi.has_dyn_sized_stack, or(0, .L_Z4pingPKfi.has_dyn_sized_stack)
	.set .L_Z4pongPKfi.has_recursion, or(1, .L_Z4pingPKfi.has_recursion)
	.set .L_Z4pongPKfi.has_indirect_call, or(0, .L_Z4pingPKfi.has_indirect_call)
	.set .L_Z4pingPKfi.num_vgpr, max(44, 88)
	.set .L_Z4pingPKfi.num_agpr, max(0, 0)
	.set .L_Z4pingPKfi.numbered_sgpr, max(34, 34)
	.set .L_Z4pingPKfi.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .L_Z4pingPKfi.private_seg_size, 32
	.set .L_Z4pingPKfi.uses_vcc, 1
	.set .L_Z4pingPKfi.uses_flat_scratch, 0
	.set .L_Z4pingPKfi.has_dyn_sized_stack, 0
	.set .L_Z4pingPKfi.has_recursion, 1
	.set .L_Z4pingPKfi.has_indirect_call, 0
	.amdhsa_kernel k_mutual
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr 88
		.amdhsa_accum_offset 88
	.end_amdhsa_kernel
	.set .Lk_mutual.num_vgpr, max(42, .L_Z4pingPKfi.num_vgpr)
	.set .Lk_mutual.num_agpr, max(0, .L_Z4pingPKfi.num_agpr)
	.set .Lk_mutual.numbered_sgpr, max(40, .L_Z4pingPKfi.numbered_sgpr)
	.set .Lk_mutual.num_named_barrier, max(0, .L_Z4pingPKfi.num_named_barrier)
	.set .Lk_mutual.private_seg_size, 0+max(.L_Z4pingPKfi.private_seg_size)
	.set .Lk_mutual.uses_vcc, or(1, .L_Z4pingPKfi.uses_vcc)
	.set .Lk_mutual.uses_flat_scratch, or(0, .L_Z4pingPKfi.uses_flat_scratch)
	.set .Lk_mutual.has_dyn_sized_stack, or(0, .L_Z4pingPKfi.has_dyn_sized_stack)
	.set .Lk_mutual.has_recursion, or(1, .L_Z4pingPKfi.has_recursion)
	.set .Lk_mutual.has_indirect_call, or(0, .L_Z4pingPKfi.has_indirect_call)
	.amdhsa_kernel k_ext
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_ext.num_agpr, .Lk_ext.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_ext.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_ext.num_vgpr, max(41, amdgpu.max_num_vgpr)
	.set .Lk_ext.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .Lk_ext.numbered_sgpr, max(40, amdgpu.max_num_sgpr)
	.set .Lk_ext.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .Lk_ext.private_seg_size, 0
	.set .Lk_ext.uses_vcc, 1
	.set .Lk_ext.uses_flat_scratch, 1
	.set .Lk_ext.has_dyn_sized_stack, 1
	.set .Lk_ext.has_recursion, 1
	.set .Lk_ext.has_indirect_call, 1
	.amdhsa_kernel k_leaf
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_leaf.num_agpr, .Lk_leaf.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_leaf.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_leaf.num_vgpr, max(41, amdgpu.max_num_vgpr)
	.set .Lk_leaf.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .Lk_leaf.numbered_sgpr, max(40, amdgpu.max_num_sgpr)
	.set .Lk_leaf.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .Lk_leaf.private_seg_size, 0
	.set .Lk_leaf.uses_vcc, 1
	.set .Lk_leaf.uses_flat_scratch, 1
	.set .Lk_leaf.has_dyn_sized_stack, 1
	.set .Lk_leaf.has_recursion, 1
	.set .Lk_leaf.has_indirect_call, 1
	.amdhsa_kernel k_big
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 51
		.amdhsa_accum_offset 52
	.end_amdhsa_kernel
	.set .Lk_big.num_vgpr, max(41, .L_Z3bigPKfi.num_vgpr)
	.set .Lk_big.num_agpr, max(0, .L_Z3bigPKfi.num_agpr)
	.set .Lk_big.numbered_sgpr, max(33, .L_Z3bigPKfi.numbered_sgpr)
	.set .Lk_big.num_named_barrier, max(0, .L_Z3bigPKfi.num_named_barrier)
	.set .Lk_big.private_seg_size, 0+max(.L_Z3bigPKfi.private_seg_size)
	.set .Lk_big.uses_vcc, or(0, .L_Z3bigPKfi.uses_vcc)
	.set .Lk_big.uses_flat_scratch, or(0, .L_Z3bigPKfi.uses_flat_scratch)
	.set .Lk_big.has_dyn_sized_stack, or(0, .L_Z3bigPKfi.has_dyn_sized_stack)
	.set .Lk_big.has_recursion, or(0, .L_Z3bigPKfi.has_recursion)
	.set .Lk_big.has_indirect_call, or(0, .L_Z3bigPKfi.has_indirect_call)
	.set amdgpu.max_num_vgpr, 88
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 66
	.set amdgpu.max_num_named_barrier, 0
