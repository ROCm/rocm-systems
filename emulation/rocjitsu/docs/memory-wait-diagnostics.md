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

### Export grants

GFX11 and RDNA4 exports read their enabled VGPR channels and EXEC when the export
is granted. The checker protects these registers against overwrites until their
export completes. A second read of an exported VGPR can proceed. Disabled export
channels and inactive VGPR lanes add no source lock. Changing EXEC can still
affect a pending DONE or POS0 export issued with an empty mask. Other GFX11/12
exports skip when EXEC is zero. Typed EXP counters preserve
the issue order within each target group. RDNA3 ISA §14.3 and RDNA4 ISA §5.7.1
describe the grant timing and source lifetime.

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

The simulator checks VMEM replay sources when `MODE.REPLAY_MODE=1` (bit 25).
LLVM's gfx1250 wait-insertion pass emits a mode write at kernel entry specifically
to select this multi-group behavior. The ISA describes bit 25 as selecting single
or multiple VMEM groups. It gives no exemption for overwriting an outstanding
source in single-group mode. The static checker consequently retains potential
source hazards there. The simulator checks scalar replay sources in both modes.
A runtime-clean single-group path cannot clear a static replay warning.
[LLVM mode setup](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/SIInsertWaitcnts.cpp#L3742-L3752)

CDNA5 ISA §8.5 requires a full XCNT drain before an enabled scalar instruction
or data prefetch. Bit 24 (`MODE.SCALAR_PREFETCH_EN`) clear makes the instruction
a NOP. A prefetch adds no KM completion credit. Global/cluster asynchronous LDS
transfers complete on ASYNCcnt. CDNA5 ISA §10.8 gives them global address
operands and separate load and store completion ordering. LLVM omits them from
its VMEM translation group. Their physical replay participation is unqualified.
The checker protects their address operands and EXEC until the transfer completes
or XCNT drains. An async transfer supplies no guaranteed younger X credit for
another VMEM operation. An X wait alone leaves the LDS transfer outstanding. [LLVM async transfer definitions](https://github.com/llvm/llvm-project/blob/254f05a4807997ae410e157f1673c8c26020a88c/llvm/lib/Target/AMDGPU/FLATInstructions.td#L393-L441)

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

On RDNA1, the runtime checker keeps VM_VSRC scalar-source locks for VMEM and DS
instructions until a source separator or a wait that proves capture. For an
issued native LDS instruction, the checker records its position in the LDS
queue. An LGKMCNT wait that retires this position also releases its scalar
sources. A partial wait uses only younger positions in that queue. LGKMCNT
alone leaves VMEM, GDS, generic FLAT and skipped DS source locks intact.

For a GLOBAL load, VMCNT zero releases the scalar inputs if the destination
is allocated and the simulator confirms a request and a result for every
active lane. A generic FLAT load meeting the same conditions needs both
VMCNT and LGKMCNT zero after that load. Separate waits can drain the two
domains in either order. VSCNT zero releases the inputs of
an issued GLOBAL store, a raw buffer store with a complete payload, or a
FLAT store routed entirely through VMEM. A counter position alone does not
prove that an instruction issued with active lanes.

On GFX11 and GFX12, a true16 VALU source selects one half of a VGPR.
If a pending D16 memory result occupies only the other half, that source
can proceed. A partial VALU destination also depends on the half it
preserves. A pending result in the written half conflicts with the write.
If an explicit source also reads it, the checker reports the read first.
SRAM ECC can widen a D16 memory result to the entire register.

Finite counter capacity also proves completion. For example, admitting a 64th
operation to a six-bit counter forces the oldest of 63 outstanding operations in
one ordered class to complete. The checker applies capacity constraints before
reading source operands, including both counter domains for generic FLAT. On
CDNA1–4 the generic FLAT constraints apply only when EXEC is nonzero.
Counter-only operations count, but unordered younger operations
cannot establish FIFO completion of an older result. RDNA1 and RDNA2 GDS returns form
their own ordered LGKM class. Scalar-memory results, GDS results on other
targets, and legacy CDNA FLAT results require a zero wait.

A modern buffer instruction with a known non-buffer descriptor has no memory
effect. The ISA does not specify whether such an ignored instruction occupies a
wait-counter slot. Except for ordinary CDNA5 buffer loads, the runtime checker does not use it
as a younger completion credit for partial waits or counter capacity. This can
leave an older result conservatively pending when hardware does count the ignored
instruction.

On gfx1250, the race detector uses the same rule. Both checkers count an
ordinary buffer load with a non-buffer descriptor toward LOADcnt even though
it leaves the destination unchanged. If a GLOBAL load is followed by such a
buffer load, `s_wait_loadcnt 1` suffices to prove the GLOBAL result ready.

On RDNA3 (gfx110x), the checker models LLVM's `VALUTransUseHazard` workaround.
A VALU reading a transcendental result needs `s_waitcnt_depctr depctr_va_vdst(0)`
when at most five VALUs and at most one transcendental intervene. The diagnostic
requires overlapping lanes and register bytes. A VMEM, native DS or export
instruction also ends the hazard window. Scalar instructions leave it open.
RDNA3.5 is outside this workaround.

On CDNA5 (gfx125x), the checker also models LLVM's
`TransF16ToPartialVGPRWriteHazard` workaround. After an FP16 or BF16
transcendental writes one half of a VGPR, a VALU write to the opposite
half needs four intervening VALUs or `s_wait_alu depctr_va_vdst(0)`.
This applies in normal and expert scheduling modes. The simulator checks
physical destinations and overlapping lanes. The separate expert-mode
co-execution rules still apply.

In GFX12 expert scheduling, a plain VALU with EXEC zero may be skipped and does
not supply a younger VA_VDST completion credit. Scalar or VCC writers, WMMA,
SWMMAC, and control VALUs that the ISA says must issue still supply their credit.
On RDNA3/3.5/4 wave64, V_CMPX cannot skip both passes and also supplies a
credit with EXEC zero. Wave32 V_CMPX has no such guaranteed issue.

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
iterations. On RDNA3 and RDNA3.5 a VALU access to a VGPR with a pending
VMEM or DS result can require a wait even when the load and the access use
different lanes. The checker follows [Mesa's GFX11 workaround](https://gitlab.freedesktop.org/mesa/mesa/-/commit/88f6d7f4bdf90bcfdb17e4aadddec3c855a12b13)
for data returned by the load. Conditional buffer and image status writes
retain their exact lane mask. An empty operand mask still means there is
no access.

Qualified sub-dword forms also distinguish consumed and written bytes,
without treating preservation of the other bytes as a read. Other sub-dword forms
can conservatively check a whole register. Encoded memory address/data sources keep
their dependencies even when an invalid descriptor or an out-of-bounds address
suppresses the memory effect.

Detailed records are allocated on the first tracked issue and reused across wave
slot activations. Retirement clears affected shadow bytes and restores overlapping
live records. Diagnostic formatting occurs only on a hazard. With both settings
disabled, the issuer skips the checker; execution-plugin callbacks remain independent.
