# Memory wait diagnostics

Memory-result diagnostics are enabled by default. Functional execution computes
memory results eagerly; a core, per-wave scoreboard separately tracks whether a
register result is known complete.
Reading or overwriting an outstanding destination prints a `memory-wait` warning
with the issuing PC, consuming PC, register, counter, and sufficient wait
threshold. Execution continues with the eager value. The first conflicting access
reports the producer and recovers its readiness to avoid cascading warnings. Each CU
prints at most 16 warnings during its lifetime, then one suppression notice.
This budget is per CU, so N active CUs can print up to 17 × N lines for the
same kernel. The budget stays local so a faulty kernel on one CU does not hide
diagnostics from another CU or device. Repeated sites can exhaust this budget
and hide distinct later hazards; the printed set is not exhaustive. Per-CU
diagnostic counts continue after printing is suppressed. Fix reported waits and
rerun to expose later sites. For an unfiltered investigation, a host debugger
breakpoint at `ComputeUnitCore::report_memory_wait` observes every reported
hazard before the output limit is applied.

Registers in diagnostics use the scoreboard's physical numbering. On targets
with an accumulator bank, `v256+n` names `aN` (for example, `v288` is `a32`).

If warnings appear incorrect or checking slows a workload, disable both ordinary
and XCNT checks for a launch without editing the config or rebuilding:

```sh
rocjitsu --config /path/to/config.json --wait-checking=off -- <command>
```

With Mirage, use `mirage run --wait-checking=off -- <command>`. The flag works
with profiles or `--config` and composes with `--cpu-thread-budget`.

Use `--wait-checking=on` for ordinary checks only, or `--wait-checking=all` to include
gfx1250 XCNT. These modes override both per-CU settings on every GPU. Omitting the
flag preserves JSON settings and defaults. See [configuration](configuration.md#memory-wait-diagnostics)
for persistent global overrides and launch-mode restrictions.

Without a global override, memory-result diagnostics default to
`memory_wait_diagnostics=warn`. To disable them per CU, add this entry to each
`compute_unit` node's `config` array:

```json
{"key": "memory_wait_diagnostics", "value": "off"}
```

`warn` and `off` are the accepted values. Invalid values reject the configuration.
This is a core simulator feature and requires no plugin. XCNT replay-source
diagnostics remain independently disabled by default, as described below.

## XCNT replay-source diagnostics

On gfx1250, the core also warns when a memory instruction's source register is
overwritten before address translation is known complete. Hardware may need that
original value for XNACK replay. This checks scalar address operands and VMEM
address/data operands, including EXEC and dynamically selected VGPR banks. Reading
a protected source again is allowed. `xcnt-wait` warnings have their own limit of
16 per CU and do not consume the ordinary `memory-wait` warning budget.

XCNT tracking and warnings default to `off`. Without a global `wait_checking`
override, enable them independently of memory-result checks by adding this entry
to each `compute_unit` node's `config` array:

```json
{"key": "xcnt_diagnostics", "value": "warn"}
```

The accepted values are `warn` and `off`; invalid values reject the configuration.
This setting has no effect on other architectures. It controls diagnostics, not
hardware XNACK support. A global `wait_checking` override takes precedence over
both per-CU keys. Without one, setting `memory_wait_diagnostics=off` leaves an
explicitly enabled XCNT check active. Use `--wait-checking=off` to disable both.

VMEM coverage is qualified for `MODE.REPLAY_MODE=1` (bit 25), the multi-group mode
selected by LLVM at kernel entry. VMEM replay sources in single-group mode are
not checked; scalar replay sources are checked in either mode. This is an explicit
coverage boundary, not a claim that single-group kernels are replay-safe.

Within the qualified model, X waits retire an ordered VMEM queue prefix. SMEM
translation is unordered and requires a zero wait. A zero KM wait also releases
SMEM sources. VMEM completion waits map completed instructions back to their X
queue positions and release the proven translation prefix, including mixed loads
and stores. Completion counters retain their independent positions.
The checker accounts for implicit drains at branches, register-control operations,
messages and barriers, SMEM/VMEM transitions, and ordered VMEM destination reuse.
It protects source dwords and executed vector lanes, without retaining payloads or
simulating faults. Warnings describe a possible replay failure, even when the eager
execution's numerical results are correct. Atomic replay ordering and memory
visibility are outside this register-source check.

## WMMA co-execution diagnostics

On gfx1250, the hardware does not detect register dependencies between an XDL
WMMA or SWMMAC and later instructions of the same wave that co-execute with it.
Section 7.12.1 of the
[CDNA5 ISA](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna5-instruction-set-architecture.pdf)
(27 July 2026) lists the number of V_NOPs or independent VALUs that must separate
them. The core can check this spacing in each wave. The check is off by default.
Enable it for one launch with

```sh
rocjitsu --config /path/to/config.json \
    --component-config compute_unit:wmma_hazard_diagnostics=warn -- <command>
```

or add `{"key": "wmma_hazard_diagnostics", "value": "warn"}` to each `compute_unit`
node's `config` array. The top-level `wait_checking` override does not change it.
gfx1251 uses different WMMA latencies, and the check stays off there.

| Earlier XDL instruction | VALU reads D, or writes D, A, B or index | XDL reads D as A, B or index |
|---|---|---|
| F16 or BF16 WMMA | 4 | 5 |
| 16x16x64 FP8/BF8 WMMA; F8F6F4 WMMA with F4 A and B | 1 | 2 |
| 16x16x128 FP8/BF8 WMMA; other F8F6F4 WMMA; 32x16x128 F4 WMMA | 3 | 4 |
| IU8 WMMA | 8 | 9 |
| F16, BF16, FP8 or BF8 SWMMAC | 2 | 3 |
| IU8 SWMMAC | 4 | 5 |

Scaled WMMAs use the row of their formats. Every issued VALU counts toward the
distance, including V_NOP, another WMMA and a VALU that depends on the earlier
WMMA. Scalar instructions, including `s_nop`, and memory instructions do not count.
A VALU skipped for an empty EXEC mask neither accesses registers nor counts, but
instructions that ignore EXEC, such as V_NOP and V_WRITELANE, do. A zero VA_VDST
wait, `s_wait_alu depctr_va_vdst(0)` or `s_wait_idle`, waits until every older VALU,
including each WMMA, has written its result and ends every window. A nonzero
VA_VDST wait does not, because the WMMA can complete after younger VALUs.

```asm
v_wmma_f32_16x16x128_fp8_fp8 v[64:71], v[0:15], v[16:31], v[64:71]
v_nop
v_xor_b32 v31, -1, v31   // wmma-hazard: overwrites B 1 VALU issue after the WMMA; 3 are required
```

Two more V_NOPs before the overwrite, or `s_wait_alu depctr_va_vdst(0)`, remove the
warning. Registers are physical, after VGPR-MSB bank selection and M0-relative
addressing, and partial overlaps report only the shared registers. Each warning
gives both PCs, the overlapping registers, the WMMA operand, the issued and required
distance, the table row and the wave's `DEP_MODE` and `DISABLE_XDL_ARB_STALL`
fields. The table applies in every scheduling mode. Each issue of an earlier WMMA
is reported at most once. Each CU prints a given producer and consumer PC pair once
and at most 16 pairs, while its count includes every hazard.

The table does not list the C operand of a dense WMMA or the scale operands of a
scaled WMMA, and its VALU rows do not describe later XDL instructions. The check
therefore does not report accesses to C or scale registers, an XDL read of an
earlier D as C, or an XDL write to an earlier WMMA's operands.
A warning means the ISA's spacing requirement is not met in that execution; it
does not show that hardware produced a wrong value. Emulation computes WMMA results
eagerly, so the emulated values do not change.

## Expert scheduling dependency diagnostics

A gfx1250 wave that sets `WAVE_SCHED_MODE.DEP_MODE` to 2 turns off the hardware
VA_VDST and VM_VSRC interlocks between VALUs and vector memory instructions. LLVM's
expert scheduling mode and hipBLASLt kernels scheduled by StinkyTofu use it. The
program must then wait with `s_wait_alu depctr_va_vdst(N)` before a memory
instruction reads a VGPR that an older VALU writes, or writes a VGPR that an older
VALU reads or writes. It must wait with `s_wait_alu depctr_vm_vsrc(N)` before a VALU
or memory instruction overwrites a VGPR that an older memory instruction may not
have read yet. The core can check these dependencies; the check is off by default.
Enable it with
`--component-config compute_unit:expert_wait_diagnostics=warn` or the
`expert_wait_diagnostics` key, as for the WMMA check above.

```asm
v_wmma_f32_16x16x128_fp8_fp8 v[64:71], v[0:15], v[16:31], v[64:71]
s_branch loop                    // loop: s_wait_alu depctr_va_vdst(12)
ds_load_b32 v31, v0              // expert-wait: overwrite of v31, read by the WMMA
```

VALUs complete in order within their pipe (core, transcendental, double precision
and XDL), and an XDL writing at least eight VGPRs completes after every older VALU.
A wait for N proves an older VALU complete when at least N younger VA_VDST positions
must complete after it. The warning gives both PCs, the shared registers, the
positions issued since the VALU, how many of them must complete after it, and the
largest `depctr_va_vdst` threshold that would prove it complete. A VALU skipped for
an empty EXEC mask takes no position. Dependencies between VALUs stay interlocked
and are not checked.

LDS instructions and the other vector memory instructions read their sources in two
separate orders, and FLAT belongs to both VM_VSRC groups. A wait for N proves a memory
instruction's sources read when at least N younger instructions of its group have
issued, whether or not they had active lanes. A wait on every completion counter the
instruction uses, such as `s_wait_dscnt 0` after an LDS store, proves the same. A
memory instruction that overwrites the source is checked even when it belongs to the
same group, and its own position does not count: nothing documents that its write
follows the older read, and LLVM and StinkyTofu both wait before such an overwrite. A
memory instruction without active lanes reads no VGPRs. A prefetch takes a position in
its groups, but its address only affects performance, so its VGPRs are not checked.

Counter capacity and instruction latency are not used as proofs, so a schedule that
relies on the time an instruction takes is reported. The 64 most recent VALUs of
each pipe and the 64 most recent memory instructions with unread sources are
tracked. Each CU prints a producer and consumer pair once. When any encodable
threshold would prove the producer (at least 15 younger VA_VDST or 7 younger
VM_VSRC positions), the schedule relies on latency alone. Those pairs have their own
limit of 16, so they cannot hide the pairs that need a specific threshold, which
also have a limit of 16.

## Coverage

The checker tracks scalar and vector register results from both memory pipelines and
inline producers, including DS permutations and message returns. Store operands are
checked when they consume a pending result. The issuer checks each instruction
before execution, using decoded register numbers and the wave's current EXEC,
register-bank and addressing state. Counter-only producers
contribute to partial waits even without a register result. Implicit SCC consumers and
overwrites (including HWREG aliases), M0 and EXEC message results, wave-sized VCC
accesses, and private address uses of FLAT_SCRATCH are checked too. Preserved scalar
halves and inactive vector lanes are not treated as consumed inputs. EXEC is consumed
even when its eagerly computed value disables all vector lanes.

MFMA wait checks use the lanes that the emulator reads from each source register.
For example, `blgp:4` broadcasts B from lanes 0–15 on a batched FP32 MFMA.
A pending load into B in lane 8 requires a wait. A load in lane 40 can still be
outstanding when the MFMA issues.

On gfx908, the emulator splits the wave into 2^CBSZ equal lane ranges and
broadcasts A from range ABID. AMD's matrix calculator instead groups adjacent
blocks of the instruction's M lanes. The two mappings differ for batched 4×4
and 16×16 forms when the group contains more than one block but fewer than the
instruction's block count. The checker follows the emulator, so a pending A
load in a lane that only the calculator selects passes without a warning. The
A grouping still needs verification on MI100 hardware.

For example, `v_mfma_f32_16x16x1f32` with `cbsz:1 abid:0` reads A lanes 0–31
in the emulator, while the calculator selects lanes 0–15 and 32–47. A pending
load in lane 40 therefore gets no warning. With `cbsz:2 abid:1`,
`v_mfma_f32_4x4x1f32` and packed `v_mfma_f32_4x4x4f16` read lanes 16–31 of
every A register. A pending load in lane 20 warns, while loads in lanes 4, 36
and 52, which the calculator also selects, do not.
[AMD matrix calculator, CBSZ and ABID](https://github.com/ROCm/amd_matrix_instruction_calculator/blob/2ef91896bcdc4d26624f952e5c905c787cd9bc9e/README.md#L653-L656)

The shared target model handles CDNA1 through CDNA5 and RDNA1 through RDNA4, including
RDNA3.5. Each ordered completion class retains the suffix requested by a wait.
Scalar memory results require a zero wait. A mixed counter can prove an ordered
result ready only using younger operations in that same completion class. On gfx1250,
`global_inv` shares the ordinary load completion order, including with EXEC zero. The
[counter coverage document](memory-wait-counter-coverage.md) details producer families, multi-counter operations,
instruction units, and exceptions.

Finite counter capacity also proves completion. For example, admitting a 64th
operation to a six-bit counter forces the oldest of 63 outstanding operations in
one ordered class to complete. The checker applies capacity constraints before
reading source operands, including both counter domains for generic FLAT. On
CDNA1–4 the generic FLAT constraints apply only when EXEC is nonzero.
Counter-only operations count, but unordered younger operations
cannot establish FIFO completion of an older result. RDNA1 and RDNA2 GDS returns form
their own ordered LGKM class. Scalar-memory results, GDS results on other
targets, and legacy CDNA FLAT results require a zero wait.

A gfx1250 buffer load with a mismatched resource TYPE returns no data, but
retains its ordered LOADcnt position for admission and partial waits. Its
destination remains unchanged and acquires no new register dependency.
EXEC-zero vector issues retain the counter positions guaranteed on gfx1250 and
RDNA. CDNA1–4 also retain ordinary VMEM and LDS positions behind pending
operations; an empty EXEC mask alone does not remove those positions.

Completion dependencies survive ordinary branches and CU scheduling; branches
implicitly drain XCNT. State is reset when a wave slot is freed and is not serialized
in checkpoints. The checker does not compare memory addresses or check overlapping
LDS accesses, including accesses from lanes of the same wave. It does not validate
store visibility or communication between waves. Source-lifetime checks cover
the qualified XCNT cases above and the RDNA1 and RDNA2 GDS source VGPRs and EXEC.
A warning describes a possible missing wait under
delayed completion or replay even though eager execution already has a value. The
feature does not model GPU latency.

## False negatives and false positives

A clean run does not prove that all required waits are present, even within one
wave. Memory effects execute eagerly, so a global or LDS write followed by a read
can appear correct even when a memory-ordering wait is missing. Direct/async LDS
transfers, tensor DMA footprints, cache coherence and accesses from other waves are
outside this register-dependency check. Not every store/read pair needs a wait:
ordinary same-wave DS accesses are ordered, and
CDNA5 VMEM stores and loads to the same global address stay ordered too.

Warnings can also be false positives. The checker does not model instruction
latency or distance: it cannot recognize a dependency made safe by
architecturally sufficient instruction spacing. Counter backpressure is modeled
only where the target's counter capacity and completion ordering prove readiness;
unqualified completion classes remain conservative. The checker does not simulate
hardware occupancy or select a latency at which memory becomes visible.

These are known limits, not an exhaustive list. Investigate warnings against the
target's ordering rules; use `--wait-checking=off` to suppress both warning classes
when needed. Plugins may overlap with these checks and additionally validate
hazards such as memory visibility and communication between waves.

## Access planning and cost

The scoreboard retains register dependencies, not memory payloads or cached access
plans. Ordinary elementwise instructions probe decoded register numbers directly.
A 1,280-byte shadow per wave covers physical VGPRs 0–1023 and scalar/special
registers. Separate result and replay bits share each byte. A negative probe skips
the detailed checker; a possible overlap checks the pending records' lane and byte
masks. The shadow is conservative across overlapping records and counter retirement.

The wave stores VGPR bank selection in one byte. An issued dependency records the
physical register number, so a later bank change cannot redirect that dependency.
VCC is wave state with separate low/high word identities. Unordered scalar memory
results require a zero wait; they cannot be made ready by an unrelated partial wait.

Exceptional instructions use shared addressing and lane-selection helpers before
execution. Relative registers and permutations can require M0 or selector values.
Resolving each FLAT lane's data route requires its address. Those control inputs are checked
before being read for planning. Planning does not fire execution-plugin callbacks.
The checks and producer registration precede execution lane loops and async MMA
publication. Only the issuing thread accesses the scoreboard: register accessors,
MMA workers, observer snapshots and memory writeback do not check it.

Lane masks distinguish divergent consumers and pending results across waterfall
iterations. Qualified sub-dword forms also distinguish consumed and written bytes,
without treating preservation of the other bytes as a read. Other sub-dword forms
can conservatively check a whole register. Encoded memory address/data sources keep
their dependencies even when an invalid descriptor or an out-of-bounds address
suppresses the memory effect.

Detailed records are allocated on the first tracked issue and reused across wave
slot activations. Retirement clears affected shadow bytes and restores overlapping
live records. Diagnostic formatting occurs only on a hazard. With both settings
disabled, the issuer skips the checker; execution-plugin callbacks remain independent.
