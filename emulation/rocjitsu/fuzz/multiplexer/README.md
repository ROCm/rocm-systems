# Multiplexer fuzzing

`rj_fuzz` uses byte zero to select a harness and passes the remaining bytes
to it. The stable selector IDs are 0 for decode, 1 for wavefront/CU execution,
2 for code-object loading, 3 for concurrent dispatch, and 4 for waitcheck.
Unassigned selectors do no work.

The decode route accepts the focused harness's exact 16-byte payload and uses
gfx1250. The execution route accepts a nonempty execution-fuzzer input of at most
1024 bytes, including its target and mode header. The code-object route accepts the
remaining payload unchanged. The concurrent-dispatch route accepts a nonempty
input of at most 1024 bytes. For selectors 0–3, strip the selector byte to
replay a finding with the corresponding focused binary.

```sh
tail -c +2 multiplexer-input.bin > focused-input.bin
rj_decode_fuzz --input focused-input.bin --json --target gfx1250
rj_execution_fuzz --input focused-input.bin
rj_code_object_fuzz --input focused-input.bin
rj_concurrent_dispatch_fuzz --input focused-input.bin
```

The focused `rj_decode_fuzz`, `rj_execution_fuzz`, `rj_code_object_fuzz`, and
`rj_concurrent_dispatch_fuzz` binaries remain the preferred entry points for
dedicated campaigns and crash minimization.

Selector 4 feeds raw instructions to the analyzer behind `rj_waitcheck`.
The low nibble of the first payload byte selects one of the
[execution harness's GPU IDs](../execution/README.md). Bit 0 of the second
byte requests wave64 on RDNA. Otherwise the kernel uses the GPU's default
wave size. Bit 1 sets the initial scalar condition code (SCC) for execution.
The remaining bytes are little-endian 32-bit instruction words.
Unsupported GPUs and programs shorter than 4 bytes or longer than 128 bytes
do no work. A trailing partial word is ignored.

Replay a waitcheck input with `rj_fuzz --input FILE`, keeping the selector.
The harness wraps the program in a single-kernel AMDGPU ELF in memory.
Waitcheck builds a control-flow graph from byte zero of `.text` and analyzes
reachable instructions, including branches, loops and calls. The program
size limit bounds the number of call sites, and the analyzer has a 1 MiB
budget for pending events across blocks.

Work units count statically analyzed instructions. A malformed reachable
instruction can prevent the graph from being built. Decode errors, unresolved
successors and wait hazards are expected outcomes. When the analyzer encounters
a wait group, the harness checks that disabling counter parity preserves
the analysis status, instruction count and hazard count.

For a complete analysis with all hazard diagnostics retained, the harness
also runs one wave in the simulator for up to 64 CU steps. It uses the same
target, wave size and instruction bytes, with read-only code, a bounded data
region and full initial EXEC. An ordinary memory-wait observation requires
a static warning at the same consumer offset and counter. The smallest
static threshold there must be **less than or equal to** the runtime
threshold. For example, if the simulator requires `vmcnt(1)`, a static
`vmcnt(0)` is sufficient and `vmcnt(2)` is too weak.

This comparison covers the executed path. Extra static warnings are allowed.
The runtime register-hazard observer excludes XCNT replay checks. Ordinary
simulator warnings may appear on stderr during replay. An absent or too-weak
static requirement fails replay and makes AFL++ save the input.

The canonical [rocjitsu-fuzz workflow](../../../../.github/workflows/rocjitsu-fuzz.yml)
runs this target after relevant updates land on `ROCm/rocm-systems`'s `develop`
branch. It exercises sequential 32-worker ASan+UBSan and TSan campaigns and
reports the outcome on the merged pull request. Add the
`rocjitsu-presubmit-fuzz` label to a same-repository pull request to request the
same campaigns before merging. The workflow can also be started manually from
the Actions UI. A manual run on a pull request head updates the same presubmit
report when GitHub associates that commit with exactly one open pull request
targeting `develop`.

## Build and test

From this directory's project root (`emulation/rocjitsu`):

```sh
cmake -S . -B build-multiplexer -GNinja -DBUILD_TESTING=ON
ninja -C build-multiplexer rj_fuzz rj_multiplexer_fuzz_test
ctest --test-dir build-multiplexer -j4 \
  -R '^(MultiplexerFuzzTest\.|MultiplexerFuzzCliTest$)' --output-on-failure
```

## AFL++ with sanitizers

Build every simulator object with the AFL++ compiler wrappers, emit the
structured seeds, and start the multiplexer target:

```sh
AFL_ROOT=/path/to/AFLplusplus
export AFL_LLVM_THREADSAFE_INST=1
cmake -S . -B build-multiplexer-afl -GNinja \
  -DCMAKE_C_COMPILER="$AFL_ROOT/afl-clang-fast" \
  -DCMAKE_CXX_COMPILER="$AFL_ROOT/afl-clang-fast++" \
  -DBUILD_TESTING=ON \
  -DRJ_ENABLE_ASAN=ON -DRJ_ENABLE_UBSAN=ON
ninja -C build-multiplexer-afl rj_fuzz

build-multiplexer-afl/fuzz/multiplexer/rj_fuzz --emit-seeds multiplexer-seeds
"$AFL_ROOT/afl-fuzz" -i multiplexer-seeds -o multiplexer-findings -m none -- \
  build-multiplexer-afl/fuzz/multiplexer/rj_fuzz --afl
```

Keep every emitted seed. The harnesses accept different input sizes, so avoid
applying a single `-g`/`-G` size window to the multiplexer.

Set `AFL_LLVM_THREADSAFE_INST=1` while compiling every instrumented object.
Execution inputs can select concurrent issuers, so AFL++'s ordinary counters
would otherwise lose updates from worker threads and report additional coverage
variance.

The multiplexer target uses the AFL++ forkserver with one input per child so
lazy initialization, execution helpers, and target switches cannot make
coverage depend on an earlier input. The focused targets use persistent loops
when maximum throughput on one subsystem matters more than cross-target
isolation.

Replay a saved input with `rj_fuzz --input FILE`. The JSON result identifies
the selected harness and reports target-specific work completed before return.
For concurrent dispatch, work units are observed wave instructions rather than
the number of work-items submitted from the input header.
