---
name: rocshmem-asm-analysis
description: Compare real per-arch GCN assembly for a rocSHMEM source file, confirm inlining in a linked binary, or census inlining across a whole build.
disable-model-invocation: true
---

# rocSHMEM assembly & inlining analysis

The normal build uses `-fgpu-rdc`, so `.o` files hold bitcode, not machine code. Run from the project root. Scripts: `S=.claude/skills/rocshmem-asm-analysis/scripts`.

| Need | Tool | Full build? |
|---|---|---|
| Compare instruction mix across archs for one function | A: `extract_asm.sh`, `list_functions.py`, `compare_asm.py` | No |
| Is this call really inlined in the linked artifact? | B: `extract_device_disasm.sh` | Yes |
| Did inlining change library-wide / commit-vs-commit? | C: `inline_census.sh`, `inline_census_compare.sh` | Yes |

A single-file recompile (A) does **not** see cross-TU LTO inlining; confirm inlining-dependent findings with B.

## Concepts

- **Archs**: `src/assembly.hpp` branches per family (`__gfx90a__`, `__gfx942__||__gfx950__`, `__GFX11__`, `__GFX12__`). One per family (e.g. `gfx950,gfx1201`) is usually enough.
- **Waits**: gfx9/gfx11 `s_waitcnt vmcnt/expcnt/lgkmcnt`; gfx12 (gfx1201, gfx1250) split `s_wait_loadcnt/storecnt/kmcnt/...`.
- **Cache modifiers**: `sc0/sc1/nt` (newer), `glc/slc` (older).
- **Divergence waterfall**: `v_readfirstlane_b32` + `v_cmp_eq_*` + `s_and_saveexec_*` + op + `s_xor_*`/`s_cbranch_execnz`, looped per distinct value when an operand isn't provably wave-uniform. Dynamic counterpart: `rocshmem-profile-analysis`.
- **Per-arch recompile is mandatory**: `#if __gfxNNN__` is resolved at the original compile target, so retargeting bitcode gives a near-empty `.s`. Use ROCm's `/opt/rocm/llvm/bin` tools, not a standalone `llc`.
- **Never `grep`/`Read` a raw `.s`** (thousands of template instantiations, ~1M lines per arch). Use `list_functions.py` first.

## A. Per-arch comparison (single file)

```bash
$S/extract_asm.sh src/rocshmem_gpu.cpp asm-runs/rocshmem_gpu gfx950,gfx1201     # <src> [outdir] [archs]
python3 $S/list_functions.py asm-runs/rocshmem_gpu --filter barrier_all_kernel
python3 $S/compare_asm.py asm-runs/rocshmem_gpu <mangled-or-unique-demangled-substring> [--archs ...] [--show <arch>]
```

- Needs a configured `build/` (uses `build/include/rocshmem/rocshmem_config.h`, so backends follow that build). Tool paths (`/opt/rocm`) and the OpenMPI include path (Debian/Ubuntu layout) are hardcoded in the script. Default archs: `GPU_TARGETS` in `build/CMakeCache.txt`, else the default list.
- `compare_asm.py` prints per arch: `wait`, `cache`, `mem`, `waterfall`, `barrier` counts plus SGPR/VGPR/AGPR/scratch/bytes. An outlier arch is the signal; then `--show <arch>`. "not found/inlined away" for an arch is not an error.
- Loop: locate the function (`AsmAccess`/`copy_bulk` in `src/assembly.hpp`, a profile hit) -> extract -> list -> compare -> `--show` -> edit -> re-extract -> re-compare.

## B. Confirm in a linked binary

```bash
$S/extract_device_disasm.sh build/tests/functional_tests/rocshmem_functional_tests gfx950 /tmp/disasm \
  --function 'rocshmem_ctx_getmem\b' --callee 'direct_ctx_getmem'
```

Args: `<binary> <arch> [outdir] [--function REGEX] [--callee REGEX]`. Needs an ELF with an embedded fatbin (functional-test binary, `librocshmem.a` member, `.so`), not a `.bc`. For the `.bc`: `clang++ -target amdgcn-amd-amdhsa -mcpu=<arch> -x ir -S <bc>`. With `--function`, every out-of-line call is resolved to a symbol; `--callee` reports whether that callee is still called out-of-line. No calls = fully inlined/leaf.

## C. Whole-library inline census

Classifies every device function (all template instantiations) for one arch. The roster is `build/bitcode/<arch>/librocshmem_device_<arch>_unopt.bc`, left by any build that includes the `rocshmem_device_bitcode` target (part of `ALL`).

| Status | Meaning |
|---|---|
| `not_inlined` | Out-of-line body and called at least once |
| `inlined` | No body, never called (inlined everywhere, or dead; indistinguishable) |
| `kept_uncalled` | Body but zero resolved calls: usually a kernel/`extern "C"` entry. Not "partly inlined" |
| `missing` | Anomaly (no body but a call target); likely a demangle mismatch |

```bash
# snapshot: <artifact_path> <arch> <library|bitcode> <build_dir> [outdir]
$S/inline_census.sh build/tests/functional_tests/rocshmem_functional_tests gfx950 library build /tmp/census
# commit vs commit
$S/inline_census_compare.sh --commit1 develop --commit2 HEAD --gpu-target gfx950 --artifact both --force-rebuild
```

`library` = production binary (cost-gated LTO); `bitcode` = `librocshmem_device_<arch>.bc` (ungated `-O3`). Output: `census_<arch>_<artifact>.csv` + `.log`. The compare script shares `projects/build-cache/` with `resource_usage_compare.sh`, **reuses a cached build unless `--force-rebuild`** (LTO inlining is non-deterministic across builds, so use it for a real before/after), and writes `projects/inline-census/<gpu>-<config>-<sha1>-vs-<sha2>/census_diff_<kind>.{csv,log}`. Defaults: `all_backends`, `gfx950`. `inlined -> not_inlined/kept_uncalled` is the regression signal.

`asm-runs/` is disposable.
