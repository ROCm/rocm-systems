<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# GFX1201 HSA hardware checks

After the [CMake build](../../../../README.md#build-with-cmake), run
`./run_gpu_smokes.sh /path/to/build/lib` on a machine with a GFX1201
GPU with host-visible local memory, accessible `/dev/kfd` and DRM render
node, C and C++17 compilers and GNU `timeout`. Expose only the intended GFX1201 to
the probes on a multi-GPU host. The script verifies with `ldd` that each
C probe resolves the staged image. The shutdown probe performs ten cycles where one async
signal handler shuts down HSA while another registration remains active,
then waits for successful reinitialization.

The discovery probe checks result widths and compares extension support,
ISA enumeration, wavefronts and queue limits against agent properties.
The agent probe also checks versioned table prefixes against their legacy
layouts. The signal probe reopens an IPC signal in a fresh process and
observes a GPU barrier completion through both handles.

The queue probe exercises counted handles, mixed descriptor outcomes,
priority, CU masks and SDMA queue controls. It verifies AQL barrier
completion through distinct counted handles sharing a ring.

The copy probe runs a synchronous copy between two words in a GPU-only
mapping from an HSA asynchronous function. It checks the copied data,
release of the mapping and shutdown. It also checks that public queue
destruction is rejected inside the callback and succeeds on the main thread.

The memory probes check imported and shared mappings, SVM policy, and
copies spanning GPU-only mappings. They run the copy cases with SDMA
enabled and disabled. The interop probe launches child processes through
`/proc/self/exe`. Checked migration and discard depend on kernel support
and the active XNACK mode.

The loader probe reads the bundled GFX1201 image transfer code object.
It compares loaded segments with the ELF program headers, checks copies
through GPU-only mappings and verifies that the legacy and executable
APIs report the same dispatch requirements for both kernels. It also
checks serialization, caller-supplied storage and program variable lookup.

The image probe checks pitched transfers, color conversion, mip views,
sampler versions and rejection of misaligned storage. Image limit queries
use the deployed provider's 32-bit element widths. The probe checks the
adjacent words and does not assume compatibility with wider elements.

The interception probe creates system and local MULTI rings through the
private tooling hook. It notifies each pair in reverse reservation order
and reuses every slot once. It checks both GPU completion and public ring
consumption before reusing a signal. A linked legacy tool also wraps the
standard queue creation slot. The probe counts forwarded packets and checks
that the runtime queue notifier never receives the public queue.

The PC sampling probe checks extension and configuration queries. On a
supported agent it needs an available sampling session. It checks creation,
repeated start and stop, flush, restart and destruction while active.
Run it on an idle GPU. On a busy machine pass `--skip-pc-sampling`
after the library directory. This retains configuration queries, early
callback exit and invalid request checks without acquiring a session.
With an available session, `--stopped-pc-sampling` also checks exclusive
ownership, flush, destruction and reacquisition. It temporarily installs
the handler in the probe process and never starts sampling.
None of these modes requires sample delivery. See the
[observed GFX1201 dispatch stall](../../README.md#debugger-and-trap-ownership)
before enabling sampling under load. When sampling is unsupported, the
probe checks that creation preserves the output handle.
Each probe has a 30-second subprocess watchdog.

The logging probe writes a queue creation record to a caller-owned C `FILE*`,
disables logging before closing that stream, and checks its contents. It then
enables stderr logging and checks a second queue creation record there.

Run `./run_kernel_comparison.sh /path/to/build/lib/libhsa_runtime64.so`
with `hipcc`, `clang-offload-bundler`, and installed ROCr to compare a real
GFX1201 HSA workload. The script compiles the checked-in HIP kernels to one
code object, then runs separate 40-second guarded processes against rocddi and
ROCr. Each process selects an allocatable fine-grained CPU kernarg pool, grants GPU
access to output and arguments, loads and freezes the code object, and
submits 16 increments on a queue created without scratch. Two further
dispatches require private storage on that same queue. Every completion
must increment the host-visible output exactly once and report ordered
profiling timestamps whose end advances on every reuse of the completion
signal. A second rocddi process lowers the reclaim threshold
to one byte to exercise the firmware's use-once scratch path.

The rocddi runs also check the legacy and
executable symbol queries against each other for the dispatch kernel and a
kernel with a 64-byte-aligned vector argument. Both must report a
multiple of 16 bytes for the allocation size. Some reference releases return
the raw descriptor size. The script logs that value and rounds it up to
compare allocation sizes. It also compares dispatch results and prints
library, code-object, and probe hashes.
Before dispatch, the probe also loads and freezes the modern code object under
both executable profiles and all three default floating-point rounding modes.
