	.amdgcn_target "amdgpu9.50-amd-amdhsa-unknown-gfx950"
	.set ".Lh-1.num_vgpr", 3
	.set ".Lh-1.num_agpr", 0
	.set ".Lh-1.numbered_sgpr", 32
	.set ".Lh-1.num_named_barrier", 0
	.set ".Lh-1.private_seg_size", 0
	.set ".Lh-1.uses_vcc", 0
	.set ".Lh-1.uses_flat_scratch", 0
	.set ".Lh-1.has_dyn_sized_stack", 0
	.set ".Lh-1.has_recursion", 0
	.set ".Lh-1.has_indirect_call", 0
	.set ".Lq\"x\\y.num_vgpr", 3
	.set ".Lq\"x\\y.num_agpr", 0
	.set ".Lq\"x\\y.numbered_sgpr", 32
	.set ".Lq\"x\\y.num_named_barrier", 0
	.set ".Lq\"x\\y.private_seg_size", 0
	.set ".Lq\"x\\y.uses_vcc", 0
	.set ".Lq\"x\\y.uses_flat_scratch", 0
	.set ".Lq\"x\\y.has_dyn_sized_stack", 0
	.set ".Lq\"x\\y.has_recursion", 0
	.set ".Lq\"x\\y.has_indirect_call", 0
	.set ".Lcafé.num_vgpr", 3
	.set ".Lcafé.num_agpr", 0
	.set ".Lcafé.numbered_sgpr", 32
	.set ".Lcafé.num_named_barrier", 0
	.set ".Lcafé.private_seg_size", 0
	.set ".Lcafé.uses_vcc", 0
	.set ".Lcafé.uses_flat_scratch", 0
	.set ".Lcafé.has_dyn_sized_stack", 0
	.set ".Lcafé.has_recursion", 0
	.set ".Lcafé.has_indirect_call", 0
	.set ".La b,c.num_vgpr", max(4, ".Lh-1.num_vgpr", ".Lq\"x\\y.num_vgpr")
	.set ".La b,c.num_agpr", max(0, ".Lh-1.num_agpr", ".Lq\"x\\y.num_agpr")
	.set ".La b,c.numbered_sgpr", max(34, ".Lh-1.numbered_sgpr", ".Lq\"x\\y.numbered_sgpr")
	.set ".La b,c.num_named_barrier", max(0, ".Lh-1.num_named_barrier", ".Lq\"x\\y.num_named_barrier")
	.set ".La b,c.private_seg_size", 16+max(".Lh-1.private_seg_size", ".Lq\"x\\y.private_seg_size")
	.set ".La b,c.uses_vcc", or(0, ".Lh-1.uses_vcc", ".Lq\"x\\y.uses_vcc")
	.set ".La b,c.uses_flat_scratch", or(0, ".Lh-1.uses_flat_scratch", ".Lq\"x\\y.uses_flat_scratch")
	.set ".La b,c.has_dyn_sized_stack", or(0, ".Lh-1.has_dyn_sized_stack", ".Lq\"x\\y.has_dyn_sized_stack")
	.set ".La b,c.has_recursion", or(0, ".Lh-1.has_recursion", ".Lq\"x\\y.has_recursion")
	.set ".La b,c.has_indirect_call", or(0, ".Lh-1.has_indirect_call", ".Lq\"x\\y.has_indirect_call")
	.amdhsa_kernel k-1
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 4
		.amdhsa_accum_offset 4
	.end_amdhsa_kernel
	.set ".Lk-1.num_vgpr", max(2, ".La b,c.num_vgpr")
	.set ".Lk-1.num_agpr", max(0, ".La b,c.num_agpr")
	.set ".Lk-1.numbered_sgpr", max(33, ".La b,c.numbered_sgpr")
	.set ".Lk-1.num_named_barrier", max(0, ".La b,c.num_named_barrier")
	.set ".Lk-1.private_seg_size", 0+max(".La b,c.private_seg_size")
	.set ".Lk-1.uses_vcc", or(0, ".La b,c.uses_vcc")
	.set ".Lk-1.uses_flat_scratch", or(0, ".La b,c.uses_flat_scratch")
	.set ".Lk-1.has_dyn_sized_stack", or(0, ".La b,c.has_dyn_sized_stack")
	.set ".Lk-1.has_recursion", or(0, ".La b,c.has_recursion")
	.set ".Lk-1.has_indirect_call", or(0, ".La b,c.has_indirect_call")
	.amdhsa_kernel k-2
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(".Lk-2.num_agpr", ".Lk-2.num_vgpr"), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, ".Lk-2.num_vgpr"), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set ".Lk-2.num_vgpr", max(32, amdgpu.max_num_vgpr)
	.set ".Lk-2.num_agpr", max(0, amdgpu.max_num_agpr)
	.set ".Lk-2.numbered_sgpr", max(33, amdgpu.max_num_sgpr)
	.set ".Lk-2.num_named_barrier", max(0, amdgpu.max_num_named_barrier)
	.set ".Lk-2.private_seg_size", 0+max(".Lh-1.private_seg_size", ".Lq\"x\\y.private_seg_size", ".Lcafé.private_seg_size")
	.set ".Lk-2.uses_vcc", 1
	.set ".Lk-2.uses_flat_scratch", 1
	.set ".Lk-2.has_dyn_sized_stack", 1
	.set ".Lk-2.has_recursion", 1
	.set ".Lk-2.has_indirect_call", 1
	.set amdgpu.max_num_vgpr, 4
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 34
	.set amdgpu.max_num_named_barrier, 0
