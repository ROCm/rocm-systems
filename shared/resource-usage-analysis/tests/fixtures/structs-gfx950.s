	.amdgcn_target "amdgpu9.50-amd-amdhsa-unknown-gfx950"
	.set .L_ZL5twicef.num_vgpr, 1
	.set .L_ZL5twicef.num_agpr, 0
	.set .L_ZL5twicef.numbered_sgpr, 32
	.set .L_ZL5twicef.num_named_barrier, 0
	.set .L_ZL5twicef.private_seg_size, 0
	.set .L_ZL5twicef.uses_vcc, 0
	.set .L_ZL5twicef.uses_flat_scratch, 0
	.set .L_ZL5twicef.has_dyn_sized_stack, 0
	.set .L_ZL5twicef.has_recursion, 0
	.set .L_ZL5twicef.has_indirect_call, 0
	.set .L_Z2mkPKfi.num_vgpr, max(57, .L_Z5otherPKfi.num_vgpr)
	.set .L_Z2mkPKfi.num_agpr, max(0, .L_Z5otherPKfi.num_agpr)
	.set .L_Z2mkPKfi.numbered_sgpr, max(34, .L_Z5otherPKfi.numbered_sgpr)
	.set .L_Z2mkPKfi.num_named_barrier, max(0, .L_Z5otherPKfi.num_named_barrier)
	.set .L_Z2mkPKfi.private_seg_size, 48+max(.L_Z5otherPKfi.private_seg_size)
	.set .L_Z2mkPKfi.uses_vcc, or(1, .L_Z5otherPKfi.uses_vcc)
	.set .L_Z2mkPKfi.uses_flat_scratch, or(0, .L_Z5otherPKfi.uses_flat_scratch)
	.set .L_Z2mkPKfi.has_dyn_sized_stack, or(0, .L_Z5otherPKfi.has_dyn_sized_stack)
	.set .L_Z2mkPKfi.has_recursion, or(1, .L_Z5otherPKfi.has_recursion)
	.set .L_Z2mkPKfi.has_indirect_call, or(0, .L_Z5otherPKfi.has_indirect_call)
	.set .L_Z5otherPKfi.num_vgpr, max(57, 57, .L_ZL5twicef.num_vgpr)
	.set .L_Z5otherPKfi.num_agpr, max(0, 0, .L_ZL5twicef.num_agpr)
	.set .L_Z5otherPKfi.numbered_sgpr, max(56, 34, .L_ZL5twicef.numbered_sgpr)
	.set .L_Z5otherPKfi.num_named_barrier, max(0, amdgpu.max_num_named_barrier, .L_ZL5twicef.num_named_barrier)
	.set .L_Z5otherPKfi.private_seg_size, 32+max(.L_ZL5twicef.private_seg_size)
	.set .L_Z5otherPKfi.uses_vcc, or(1, .L_ZL5twicef.uses_vcc)
	.set .L_Z5otherPKfi.uses_flat_scratch, or(0, .L_ZL5twicef.uses_flat_scratch)
	.set .L_Z5otherPKfi.has_dyn_sized_stack, or(0, .L_ZL5twicef.has_dyn_sized_stack)
	.set .L_Z5otherPKfi.has_recursion, or(1, .L_ZL5twicef.has_recursion)
	.set .L_Z5otherPKfi.has_indirect_call, or(0, .L_ZL5twicef.has_indirect_call)
	.set .L_Z3viaPF1SfEf.num_vgpr, max(41, amdgpu.max_num_vgpr)
	.set .L_Z3viaPF1SfEf.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .L_Z3viaPF1SfEf.numbered_sgpr, max(66, amdgpu.max_num_sgpr)
	.set .L_Z3viaPF1SfEf.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .L_Z3viaPF1SfEf.private_seg_size, 16
	.set .L_Z3viaPF1SfEf.uses_vcc, 1
	.set .L_Z3viaPF1SfEf.uses_flat_scratch, 1
	.set .L_Z3viaPF1SfEf.has_dyn_sized_stack, 1
	.set .L_Z3viaPF1SfEf.has_recursion, 1
	.set .L_Z3viaPF1SfEf.has_indirect_call, 1
	.set .L_Z4triof.num_vgpr, 3
	.set .L_Z4triof.num_agpr, 0
	.set .L_Z4triof.numbered_sgpr, 32
	.set .L_Z4triof.num_named_barrier, 0
	.set .L_Z4triof.private_seg_size, 0
	.set .L_Z4triof.uses_vcc, 0
	.set .L_Z4triof.uses_flat_scratch, 0
	.set .L_Z4triof.has_dyn_sized_stack, 0
	.set .L_Z4triof.has_recursion, 0
	.set .L_Z4triof.has_indirect_call, 0
	.amdhsa_kernel k_cycle
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr 57
		.amdhsa_accum_offset 60
	.end_amdhsa_kernel
	.set .Lk_cycle.num_vgpr, max(41, .L_Z2mkPKfi.num_vgpr)
	.set .Lk_cycle.num_agpr, max(0, .L_Z2mkPKfi.num_agpr)
	.set .Lk_cycle.numbered_sgpr, max(40, .L_Z2mkPKfi.numbered_sgpr)
	.set .Lk_cycle.num_named_barrier, max(0, .L_Z2mkPKfi.num_named_barrier)
	.set .Lk_cycle.private_seg_size, 0+max(.L_Z2mkPKfi.private_seg_size)
	.set .Lk_cycle.uses_vcc, or(1, .L_Z2mkPKfi.uses_vcc)
	.set .Lk_cycle.uses_flat_scratch, or(0, .L_Z2mkPKfi.uses_flat_scratch)
	.set .Lk_cycle.has_dyn_sized_stack, or(0, .L_Z2mkPKfi.has_dyn_sized_stack)
	.set .Lk_cycle.has_recursion, or(1, .L_Z2mkPKfi.has_recursion)
	.set .Lk_cycle.has_indirect_call, or(0, .L_Z2mkPKfi.has_indirect_call)
	.amdhsa_kernel k_decl
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_decl.num_agpr, .Lk_decl.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_decl.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_decl.num_vgpr, max(41, amdgpu.max_num_vgpr)
	.set .Lk_decl.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .Lk_decl.numbered_sgpr, max(40, amdgpu.max_num_sgpr)
	.set .Lk_decl.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .Lk_decl.private_seg_size, 0
	.set .Lk_decl.uses_vcc, 1
	.set .Lk_decl.uses_flat_scratch, 1
	.set .Lk_decl.has_dyn_sized_stack, 1
	.set .Lk_decl.has_recursion, 1
	.set .Lk_decl.has_indirect_call, 1
	.amdhsa_kernel k_ptr
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_ptr.num_agpr, .Lk_ptr.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_ptr.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_ptr.num_vgpr, max(42, .L_Z3viaPF1SfEf.num_vgpr)
	.set .Lk_ptr.num_agpr, max(0, .L_Z3viaPF1SfEf.num_agpr)
	.set .Lk_ptr.numbered_sgpr, max(72, .L_Z3viaPF1SfEf.numbered_sgpr)
	.set .Lk_ptr.num_named_barrier, max(0, .L_Z3viaPF1SfEf.num_named_barrier)
	.set .Lk_ptr.private_seg_size, 0+max(.L_Z3viaPF1SfEf.private_seg_size)
	.set .Lk_ptr.uses_vcc, or(1, .L_Z3viaPF1SfEf.uses_vcc)
	.set .Lk_ptr.uses_flat_scratch, or(0, .L_Z3viaPF1SfEf.uses_flat_scratch)
	.set .Lk_ptr.has_dyn_sized_stack, or(0, .L_Z3viaPF1SfEf.has_dyn_sized_stack)
	.set .Lk_ptr.has_recursion, or(1, .L_Z3viaPF1SfEf.has_recursion)
	.set .Lk_ptr.has_indirect_call, or(0, .L_Z3viaPF1SfEf.has_indirect_call)
	.set amdgpu.max_num_vgpr, 57
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 66
	.set amdgpu.max_num_named_barrier, 0
