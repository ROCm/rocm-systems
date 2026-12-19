	.amdgcn_target "amdgpu9.50-amd-amdhsa-unknown-gfx950"
	.set .L_Z5lightf.num_vgpr, 1
	.set .L_Z5lightf.num_agpr, 0
	.set .L_Z5lightf.numbered_sgpr, 32
	.set .L_Z5lightf.num_named_barrier, 0
	.set .L_Z5lightf.private_seg_size, 0
	.set .L_Z5lightf.uses_vcc, 0
	.set .L_Z5lightf.uses_flat_scratch, 0
	.set .L_Z5lightf.has_dyn_sized_stack, 0
	.set .L_Z5lightf.has_recursion, 0
	.set .L_Z5lightf.has_indirect_call, 0
	.set .L_Z5heavyPKfi.num_vgpr, 27
	.set .L_Z5heavyPKfi.num_agpr, 0
	.set .L_Z5heavyPKfi.numbered_sgpr, 32
	.set .L_Z5heavyPKfi.num_named_barrier, 0
	.set .L_Z5heavyPKfi.private_seg_size, 0
	.set .L_Z5heavyPKfi.uses_vcc, 0
	.set .L_Z5heavyPKfi.uses_flat_scratch, 0
	.set .L_Z5heavyPKfi.has_dyn_sized_stack, 0
	.set .L_Z5heavyPKfi.has_recursion, 0
	.set .L_Z5heavyPKfi.has_indirect_call, 0
	.amdhsa_kernel k_heavy
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 30
		.amdhsa_accum_offset 32
	.end_amdhsa_kernel
	.set .Lk_heavy.num_vgpr, max(30, .L_Z5heavyPKfi.num_vgpr, .L_Z5lightf.num_vgpr)
	.set .Lk_heavy.num_agpr, max(0, .L_Z5heavyPKfi.num_agpr, .L_Z5lightf.num_agpr)
	.set .Lk_heavy.numbered_sgpr, max(33, .L_Z5heavyPKfi.numbered_sgpr, .L_Z5lightf.numbered_sgpr)
	.set .Lk_heavy.num_named_barrier, max(0, .L_Z5heavyPKfi.num_named_barrier, .L_Z5lightf.num_named_barrier)
	.set .Lk_heavy.private_seg_size, 0+max(.L_Z5heavyPKfi.private_seg_size, .L_Z5lightf.private_seg_size)
	.set .Lk_heavy.uses_vcc, or(0, .L_Z5heavyPKfi.uses_vcc, .L_Z5lightf.uses_vcc)
	.set .Lk_heavy.uses_flat_scratch, or(0, .L_Z5heavyPKfi.uses_flat_scratch, .L_Z5lightf.uses_flat_scratch)
	.set .Lk_heavy.has_dyn_sized_stack, or(0, .L_Z5heavyPKfi.has_dyn_sized_stack, .L_Z5lightf.has_dyn_sized_stack)
	.set .Lk_heavy.has_recursion, or(0, .L_Z5heavyPKfi.has_recursion, .L_Z5lightf.has_recursion)
	.set .Lk_heavy.has_indirect_call, or(0, .L_Z5heavyPKfi.has_indirect_call, .L_Z5lightf.has_indirect_call)
	.amdhsa_kernel k_light
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 2
		.amdhsa_accum_offset 4
	.end_amdhsa_kernel
	.set .Lk_light.num_vgpr, max(2, .L_Z5lightf.num_vgpr)
	.set .Lk_light.num_agpr, max(0, .L_Z5lightf.num_agpr)
	.set .Lk_light.numbered_sgpr, max(33, .L_Z5lightf.numbered_sgpr)
	.set .Lk_light.num_named_barrier, max(0, .L_Z5lightf.num_named_barrier)
	.set .Lk_light.private_seg_size, 0+max(.L_Z5lightf.private_seg_size)
	.set .Lk_light.uses_vcc, or(0, .L_Z5lightf.uses_vcc)
	.set .Lk_light.uses_flat_scratch, or(0, .L_Z5lightf.uses_flat_scratch)
	.set .Lk_light.has_dyn_sized_stack, or(0, .L_Z5lightf.has_dyn_sized_stack)
	.set .Lk_light.has_recursion, or(0, .L_Z5lightf.has_recursion)
	.set .Lk_light.has_indirect_call, or(0, .L_Z5lightf.has_indirect_call)
	.set .L_Z4facti.num_vgpr, 45
	.set .L_Z4facti.num_agpr, 0
	.set .L_Z4facti.numbered_sgpr, 36
	.set .L_Z4facti.num_named_barrier, 0
	.set .L_Z4facti.private_seg_size, 32
	.set .L_Z4facti.uses_vcc, 1
	.set .L_Z4facti.uses_flat_scratch, 0
	.set .L_Z4facti.has_dyn_sized_stack, 0
	.set .L_Z4facti.has_recursion, 1
	.set .L_Z4facti.has_indirect_call, 0
	.amdhsa_kernel k_recursive
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr 45
		.amdhsa_accum_offset 48
	.end_amdhsa_kernel
	.set .Lk_recursive.num_vgpr, max(41, .L_Z4facti.num_vgpr)
	.set .Lk_recursive.num_agpr, max(0, .L_Z4facti.num_agpr)
	.set .Lk_recursive.numbered_sgpr, max(38, .L_Z4facti.numbered_sgpr)
	.set .Lk_recursive.num_named_barrier, max(0, .L_Z4facti.num_named_barrier)
	.set .Lk_recursive.private_seg_size, 0+max(.L_Z4facti.private_seg_size)
	.set .Lk_recursive.uses_vcc, or(1, .L_Z4facti.uses_vcc)
	.set .Lk_recursive.uses_flat_scratch, or(0, .L_Z4facti.uses_flat_scratch)
	.set .Lk_recursive.has_dyn_sized_stack, or(0, .L_Z4facti.has_dyn_sized_stack)
	.set .Lk_recursive.has_recursion, or(1, .L_Z4facti.has_recursion)
	.set .Lk_recursive.has_indirect_call, or(0, .L_Z4facti.has_indirect_call)
	.set .L_Z6viaptrPFffEf.num_vgpr, max(41, amdgpu.max_num_vgpr)
	.set .L_Z6viaptrPFffEf.num_agpr, max(0, amdgpu.max_num_agpr)
	.set .L_Z6viaptrPFffEf.numbered_sgpr, max(66, amdgpu.max_num_sgpr)
	.set .L_Z6viaptrPFffEf.num_named_barrier, max(0, amdgpu.max_num_named_barrier)
	.set .L_Z6viaptrPFffEf.private_seg_size, 16
	.set .L_Z6viaptrPFffEf.uses_vcc, 1
	.set .L_Z6viaptrPFffEf.uses_flat_scratch, 1
	.set .L_Z6viaptrPFffEf.has_dyn_sized_stack, 1
	.set .L_Z6viaptrPFffEf.has_recursion, 1
	.set .L_Z6viaptrPFffEf.has_indirect_call, 1
	.amdhsa_kernel k_indirect
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr max(totalnumvgprs(.Lk_indirect.num_agpr, .Lk_indirect.num_vgpr), 1, 0)
		.amdhsa_accum_offset (((((alignto(max(1, .Lk_indirect.num_vgpr), 4)/4)-1)&~65536)&63)+1)*4
	.end_amdhsa_kernel
	.set .Lk_indirect.num_vgpr, max(42, .L_Z6viaptrPFffEf.num_vgpr)
	.set .Lk_indirect.num_agpr, max(0, .L_Z6viaptrPFffEf.num_agpr)
	.set .Lk_indirect.numbered_sgpr, max(72, .L_Z6viaptrPFffEf.numbered_sgpr)
	.set .Lk_indirect.num_named_barrier, max(0, .L_Z6viaptrPFffEf.num_named_barrier)
	.set .Lk_indirect.private_seg_size, 0+max(.L_Z6viaptrPFffEf.private_seg_size)
	.set .Lk_indirect.uses_vcc, or(1, .L_Z6viaptrPFffEf.uses_vcc)
	.set .Lk_indirect.uses_flat_scratch, or(0, .L_Z6viaptrPFffEf.uses_flat_scratch)
	.set .Lk_indirect.has_dyn_sized_stack, or(0, .L_Z6viaptrPFffEf.has_dyn_sized_stack)
	.set .Lk_indirect.has_recursion, or(0, .L_Z6viaptrPFffEf.has_recursion)
	.set .Lk_indirect.has_indirect_call, or(0, .L_Z6viaptrPFffEf.has_indirect_call)
	.set .L_Z11with_allocaiPKf.num_vgpr, 10
	.set .L_Z11with_allocaiPKf.num_agpr, 0
	.set .L_Z11with_allocaiPKf.numbered_sgpr, 34
	.set .L_Z11with_allocaiPKf.num_named_barrier, 0
	.set .L_Z11with_allocaiPKf.private_seg_size, 16
	.set .L_Z11with_allocaiPKf.uses_vcc, 1
	.set .L_Z11with_allocaiPKf.uses_flat_scratch, 0
	.set .L_Z11with_allocaiPKf.has_dyn_sized_stack, 1
	.set .L_Z11with_allocaiPKf.has_recursion, 0
	.set .L_Z11with_allocaiPKf.has_indirect_call, 0
	.amdhsa_kernel k_alloca
		.amdhsa_uses_dynamic_stack 1
		.amdhsa_next_free_vgpr 11
		.amdhsa_accum_offset 12
	.end_amdhsa_kernel
	.set .Lk_alloca.num_vgpr, max(11, .L_Z11with_allocaiPKf.num_vgpr)
	.set .Lk_alloca.num_agpr, max(0, .L_Z11with_allocaiPKf.num_agpr)
	.set .Lk_alloca.numbered_sgpr, max(33, .L_Z11with_allocaiPKf.numbered_sgpr)
	.set .Lk_alloca.num_named_barrier, max(0, .L_Z11with_allocaiPKf.num_named_barrier)
	.set .Lk_alloca.private_seg_size, 0+max(.L_Z11with_allocaiPKf.private_seg_size)
	.set .Lk_alloca.uses_vcc, or(1, .L_Z11with_allocaiPKf.uses_vcc)
	.set .Lk_alloca.uses_flat_scratch, or(0, .L_Z11with_allocaiPKf.uses_flat_scratch)
	.set .Lk_alloca.has_dyn_sized_stack, or(0, .L_Z11with_allocaiPKf.has_dyn_sized_stack)
	.set .Lk_alloca.has_recursion, or(0, .L_Z11with_allocaiPKf.has_recursion)
	.set .Lk_alloca.has_indirect_call, or(0, .L_Z11with_allocaiPKf.has_indirect_call)
	.set .L_Z10mfma_chainffDv16_f.num_vgpr, 18
	.set .L_Z10mfma_chainffDv16_f.num_agpr, 0
	.set .L_Z10mfma_chainffDv16_f.numbered_sgpr, 32
	.set .L_Z10mfma_chainffDv16_f.num_named_barrier, 0
	.set .L_Z10mfma_chainffDv16_f.private_seg_size, 0
	.set .L_Z10mfma_chainffDv16_f.uses_vcc, 0
	.set .L_Z10mfma_chainffDv16_f.uses_flat_scratch, 0
	.set .L_Z10mfma_chainffDv16_f.has_dyn_sized_stack, 0
	.set .L_Z10mfma_chainffDv16_f.has_recursion, 0
	.set .L_Z10mfma_chainffDv16_f.has_indirect_call, 0
	.amdhsa_kernel k_mfma
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 19
		.amdhsa_accum_offset 20
	.end_amdhsa_kernel
	.set .Lk_mfma.num_vgpr, max(19, .L_Z10mfma_chainffDv16_f.num_vgpr)
	.set .Lk_mfma.num_agpr, max(0, .L_Z10mfma_chainffDv16_f.num_agpr)
	.set .Lk_mfma.numbered_sgpr, max(33, .L_Z10mfma_chainffDv16_f.numbered_sgpr)
	.set .Lk_mfma.num_named_barrier, max(0, .L_Z10mfma_chainffDv16_f.num_named_barrier)
	.set .Lk_mfma.private_seg_size, 0+max(.L_Z10mfma_chainffDv16_f.private_seg_size)
	.set .Lk_mfma.uses_vcc, or(0, .L_Z10mfma_chainffDv16_f.uses_vcc)
	.set .Lk_mfma.uses_flat_scratch, or(0, .L_Z10mfma_chainffDv16_f.uses_flat_scratch)
	.set .Lk_mfma.has_dyn_sized_stack, or(0, .L_Z10mfma_chainffDv16_f.has_dyn_sized_stack)
	.set .Lk_mfma.has_recursion, or(0, .L_Z10mfma_chainffDv16_f.has_recursion)
	.set .Lk_mfma.has_indirect_call, or(0, .L_Z10mfma_chainffDv16_f.has_indirect_call)
	.amdhsa_kernel _ZN12_GLOBAL__N_18k_internIfEEvPT_
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 2
		.amdhsa_accum_offset 4
	.end_amdhsa_kernel
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.num_vgpr, max(2, .L_Z5lightf.num_vgpr)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.num_agpr, max(0, .L_Z5lightf.num_agpr)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.numbered_sgpr, max(33, .L_Z5lightf.numbered_sgpr)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.num_named_barrier, max(0, .L_Z5lightf.num_named_barrier)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.private_seg_size, 0+max(.L_Z5lightf.private_seg_size)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.uses_vcc, or(0, .L_Z5lightf.uses_vcc)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.uses_flat_scratch, or(0, .L_Z5lightf.uses_flat_scratch)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.has_dyn_sized_stack, or(0, .L_Z5lightf.has_dyn_sized_stack)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.has_recursion, or(0, .L_Z5lightf.has_recursion)
	.set .L_ZN12_GLOBAL__N_18k_internIfEEvPT_.has_indirect_call, or(0, .L_Z5lightf.has_indirect_call)
	.amdhsa_kernel _Z7k_templIfEvPT_PKS0_
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 2
		.amdhsa_accum_offset 4
	.end_amdhsa_kernel
	.set .L_Z7k_templIfEvPT_PKS0_.num_vgpr, 2
	.set .L_Z7k_templIfEvPT_PKS0_.num_agpr, 0
	.set .L_Z7k_templIfEvPT_PKS0_.numbered_sgpr, 4
	.set .L_Z7k_templIfEvPT_PKS0_.num_named_barrier, 0
	.set .L_Z7k_templIfEvPT_PKS0_.private_seg_size, 0
	.set .L_Z7k_templIfEvPT_PKS0_.uses_vcc, 0
	.set .L_Z7k_templIfEvPT_PKS0_.uses_flat_scratch, 0
	.set .L_Z7k_templIfEvPT_PKS0_.has_dyn_sized_stack, 0
	.set .L_Z7k_templIfEvPT_PKS0_.has_recursion, 0
	.set .L_Z7k_templIfEvPT_PKS0_.has_indirect_call, 0
	.amdhsa_kernel _Z7k_templIiEvPT_PKS0_
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_next_free_vgpr 2
		.amdhsa_accum_offset 4
	.end_amdhsa_kernel
	.set .L_Z7k_templIiEvPT_PKS0_.num_vgpr, 2
	.set .L_Z7k_templIiEvPT_PKS0_.num_agpr, 0
	.set .L_Z7k_templIiEvPT_PKS0_.numbered_sgpr, 4
	.set .L_Z7k_templIiEvPT_PKS0_.num_named_barrier, 0
	.set .L_Z7k_templIiEvPT_PKS0_.private_seg_size, 0
	.set .L_Z7k_templIiEvPT_PKS0_.uses_vcc, 0
	.set .L_Z7k_templIiEvPT_PKS0_.uses_flat_scratch, 0
	.set .L_Z7k_templIiEvPT_PKS0_.has_dyn_sized_stack, 0
	.set .L_Z7k_templIiEvPT_PKS0_.has_recursion, 0
	.set .L_Z7k_templIiEvPT_PKS0_.has_indirect_call, 0
	.set amdgpu.max_num_vgpr, 45
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 66
	.set amdgpu.max_num_named_barrier, 0
