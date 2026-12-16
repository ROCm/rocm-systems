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
gfx1250 support. Set `REMAPPER_LLVM_BIN` if they are outside `$ROCM_PATH/llvm/bin`.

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
