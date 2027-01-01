	.amdgcn_target "amdgpu9.50-amd-amdhsa-unknown-gfx950"
	.amdhsa_kernel k_nr
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_nr.num_agpr, .Lk_nr.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_nr.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_nr.num_vgpr, max(41, amdgpu.max_num_vgpr)
	.set .Lk_nr.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .Lk_nr.numbered_sgpr, max(36, amdgpu.max_num_sgpr)
	.set .Lk_nr.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .Lk_nr.private_seg_size, 0
	.set .Lk_nr.uses_vcc, 1
	.set .Lk_nr.uses_flat_scratch, 1
	.set .Lk_nr.has_dyn_sized_stack, 1
	.set .Lk_nr.has_recursion, 0
	.set .Lk_nr.has_indirect_call, 1
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
	.set amdgpu.max_num_named_barrier, 0
