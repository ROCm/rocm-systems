# remapper

Multi-SIMD thread trace (ATT) of one kernel dispatch on gfx1250.

ATT traces one SIMD of one WGP per run. To see every SIMD in the same execution, the remapper rewrites the
kernel's code object so that each workgroup picks its tile from a placement table keyed by where it landed,
then replays the dispatch with
[rocprofiler-sdk kernel replay](../rocprofiler-sdk/source/docs/how-to/using-kernel-replay.rst), so the traced WGP
runs the same work in every pass while each pass traces a different SIMD. The per-pass traces are then merged
into one view.

- `crates/remapper-rewrite`: code-object analysis and rewrite (remap prologue, workgroup-id operand
  patches), and the placement tables and their checks.
- `crates/remapper-runtime`: the pass schedule for one dispatch (record, table, checks, ATT sweeps, final
  application pass) and its device buffers, through the process's HSA runtime.
- `crates/remapper-ffi`: `libremapper.so`, the C ABI in [`include/remapper.h`](include/remapper.h).
- `crates/hsa-sys`: the HSA functions the runtime uses.
- `scripts/att_merge`: `layout.py` arranges rocprofv3's per-pass output; `run.py` merges and audits it.

`rocprofv3 --att-remap` drives the library. Each remapped dispatch writes `dispatch-<id>/`, which holds the
rewritten code object, `manifest.json`, `report.json` (stage results, or the reason a stage failed) and
`passes.json` (what each pass ran and traced).

## Building and testing

Use **Rust 1.85 or later** with Cargo, Clippy and rustfmt, CMake 3.20 or later, and the ROCm HSA
runtime. The rewrite tests and the remapper use ROCm LLVM's `llvm-mc` and `llvm-objdump` with
gfx1250 support. Tests also require `ld.lld` to link the assembly fixtures. Set
`REMAPPER_LLVM_BIN` if these tools are outside `$ROCM_PATH/llvm/bin`.

From the repository root, run the following with a Python 3 virtual environment active.

```bash
rustup component add clippy rustfmt
python -m pip install pytest numpy
cmake -S projects/remapper -B build/remapper -DROCM_PATH=/opt/rocm
cmake --build build/remapper
ctest --test-dir build/remapper --output-on-failure
```

[Remapper CI](../../.github/workflows/remapper-ci.yml) tests Rust 1.85.0 and stable without a GPU.
CTest runs the locked workspace tests, Clippy with warnings as errors, rustfmt and the Python
merge-script tests. Missing pytest or NumPy fails the Python test. For a build without tests,
configure with `-DBUILD_TESTING=OFF`.

## Test code objects

The [fixture helper](tests/fixtures/mod.rs) assembles and links each source in
[tests/fixtures](tests/fixtures/) in a temporary directory during `cargo test`.
The tests inspect and rewrite the resulting AMDGPU ELF code objects (`.hsaco`) on the CPU.
The runtime tests use a simulated device. None of these inputs are launched on a GPU
or installed with the library. Missing LLVM tools fail the tests.

| Source | Coverage |
| --- | --- |
| `preload.s` | Kernarg preload conversion, X operand patches and replay scheduling |
| `grid_2d.s` | Independent X and packed Y/Z reads, including dimensions fixed at zero |
| `cluster_pressure.s` | Register pressure, multicast masks, and 22 cluster and 72 workgroup marker sites |
| `cluster_preload.s` | Preloaded arguments and separate data and multicast rank reads |
| `cluster_2d.s` | Two-dimensional clusters, a zero-size function symbol and a tensor encoding for the fallback decoder |
| `tight_layout.s` | An allocated section after `.text` forces the prologue and marker stubs below the original body |
| `isa.s` | Individual instruction encodings for comparison with LLVM's disassembler |

To inspect the same inputs manually, run the following from the repository root.
The six kernels share the descriptor and barrier macros in [common.inc](tests/fixtures/common.inc).

```bash
llvm=${REMAPPER_LLVM_BIN:-${ROCM_PATH:-/opt/rocm}/llvm/bin}
src=projects/remapper/tests/fixtures
out=$(mktemp -d)
for file in "$src"/*.s; do
    name=$(basename "$file" .s)
    "$llvm/llvm-mc" -triple=amdgcn-amd-amdhsa -mcpu=gfx1250 -filetype=obj \
        -I "$src" "$file" -o "$out/$name.o"
    "$llvm/ld.lld" -shared "$out/$name.o" -o "$out/$name.hsaco"
done
"$llvm/llvm-objdump" -d --mcpu=gfx1250 "$out/preload.hsaco"
```

The [table rewrite regression test](crates/remapper-rewrite/src/tests.rs) hashes the rewritten
`.text` and `.rodata`, the prologue assembly and the serialized manifest. This excludes
linker version strings. After an intentional change, review the output of
`cargo test -p remapper-rewrite table_path_outputs_unchanged -- --nocapture` from
`projects/remapper` before updating `TABLE_PATH_HASHES`.

## Regenerating the gfx1250 ISA table

The library embeds [isa_gfx1250.json](crates/remapper-rewrite/src/isa_gfx1250.json) to decode
instructions LLVM cannot disassemble. Its `source` field records the architecture, XML filename
and SHA-256 digest. The repository includes the [CDNA 5 XML](../../shared/machine-readable-isa/isa/amdgpu_isa_cdna5.xml)
and the [GPUOpen archive URL](../../shared/machine-readable-isa/SOURCE).

From the repository root, regenerate the table with Python's standard library.

```bash
python3 projects/remapper/scripts/gen_isa_table.py \
    shared/machine-readable-isa/isa/amdgpu_isa_cdna5.xml \
    projects/remapper/crates/remapper-rewrite/src/isa_gfx1250.json
git diff -- projects/remapper/crates/remapper-rewrite/src/isa_gfx1250.json
```

## CI and SDK integration

The standalone CI job installs Rust 1.85.0 and stable in separate Ubuntu 24.04 jobs.
Each job installs pytest, NumPy and the ROCm SDK core wheel in a virtual environment.
The wheel supplies the HSA runtime, assembler, disassembler and linker. CMake passes
the wheel root to Cargo, and CI adds its `lib` directory to `LD_LIBRARY_PATH` for the
test executables. Set `REMAPPER_LOG=info` to see the resolved LLVM tool paths.

For SDK integration, install the remapper first. From the repository root after the
build above, run the following commands. The SDK loads the library at runtime.

```bash
cmake --install build/remapper --prefix "$PWD/build/remapper-install"
cmake -S projects/rocprofiler-sdk -B build/sdk -DROCPROFILER_BUILD_TESTS=ON \
    -Dremapper_ROOT="$PWD/build/remapper-install"
```

The SDK integration tests require a gfx1250 device and the ATT decoder.

## License and provenance

This project uses the [MIT license](LICENSE). The kernel analysis, prologue and
placement table code originated in the Aegis kernel-replayer workspace under
`crates/detr-cli/src/remap`. The crate inherits the workspace's
`MIT OR Apache-2.0` license. This port uses the MIT option. The remapper builds
and tests using the sources in this directory.
