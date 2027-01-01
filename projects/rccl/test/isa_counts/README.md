# Kernel ISA counts

Static per-kernel instruction counts with golden files, to guard device codegen
regressions (a peer-pointer lookup that reads memory per peer, a lost wave of
occupancy, serialized LDS reads) without a GPU. Each TU is compiled device-only
(`-S`) as `cmake/DeviceLinker.cmake` compiles a fat object: the configure writes
its compiler and ROCm to `<build>/device_build/fat_object_toolchain.txt`, and its
flags (HIP, defines, include path, with Release optimization and no coverage
instrumentation) to `fat_object_flags.txt`, so the script adds only `-x hip`, the
arch, `--offload-device-only`, `-S` and the files. ROCm 7's clang writes IR
instead of asm for those flags (`-fgpu-rdc`); the script then codegens the IR,
as newer clang does for `-S`. The asm is counted in text order.
Nothing here counts executed instructions.

| File | What |
|------|------|
| `asm_metrics.py` | asm parser: `kernel_metrics()` and the `METRICS` it returns |
| `isa_counts.py` | compile, check and `--update` golden entries; CLI |
| `test_isa_counts.py` | parser and golden-logic tests, plus one test per golden entry |
| `goldens/*.json` | golden entries; `goldens/*.cpp` are small TUs they compile |

CI runs `test_isa_counts.py` in the `guards` phase of
`test/host/run_host_tests.sh` (after `hipify`), which builds
`copy_nccl_device_headers` first: the include path reads `<build>/include` before
the hipify tree, as the fat objects do.

## Running

```bash
export RCCL_BUILD_DIR=<configured build dir with copy_nccl_device_headers built>
python3 test/isa_counts/test_isa_counts.py            # the guards, as CI runs them
python3 test/isa_counts/isa_counts.py                 # print the checked metrics
python3 test/isa_counts/isa_counts.py <golden file | entry name> --arch gfx950
python3 test/isa_counts/isa_counts.py --tu symk_gensrc:reduce_scatter_sum_f32 \
    --kernel 'ncclSymkDevKernel_ReduceScatter_LD_*' --arch gfx950   # every metric
```

A golden file is a path, or a file name or stem in `goldens/` (`symk_peer_pointer`).
`--json` prints every metric of every kernel as one JSON document on stdout, and
the report on stderr. From Python, `isa_counts.measure(tu, kernels, arch)`
returns `{kernel: metrics}`.

## Golden entries

```json
{
  "name": "ld_occupancy",
  "about": "Why this is checked; printed when it fails.",
  "tu": [{"symk_gensrc": "reduce_scatter_sum_{ty}"}, {"symk_gensrc": "all_reduce_sum_{ty}"}],
  "matrix": {"ty": ["f32", "f16"]},
  "kernels": ["ncclSymkDevKernel_ReduceScatter_LD_sum_{ty}", "ncclSymkDevKernel_AllReduce_RSxLD_AGxST_sum_{ty}"],
  "arches": ["gfx942", "gfx950", "gfx1250"],
  "checks": {"occupancy": "floor", "calls": {"max": 0}},
  "golden": {
    "7.2": {
      "gfx942": {"ncclSymkDevKernel_ReduceScatter_LD_sum_f32": {"occupancy": 7}}
    }
  }
}
```

- `tu`: one TU or a list. `source` is a file next to the golden file,
  `symk_gensrc` a TU that `src/device/symmetric/generate.py` writes (the
  production symmetric kernels, for gfx942, gfx950 and gfx1250), `gensrc` a file
  in `<build>/hipify/gensrc` that defines kernels, e.g. `symmetric/all_gather.cpp`
  (generated for the build's GPU_TARGETS).
- `matrix`: optional; `{name}` in `tu` and `kernels` takes each combination.
- `kernels`: function names or globs (`fnmatch`); each must match at least one
  function, and each kernel recorded in `golden` must still be matched, so a
  kernel that is renamed or compiled out fails, even if its glob matches others.
- `toolchain`: `"tdm"` compiles with the TDM toolchain (below).
- `params`: optional; what the metrics assume, default in `PARAMS` (`isa_counts.py`):
  `min_loop_stores` (vector stores that make a loop a store loop: the LL peer
  unroll, 8), `serial_group` (LDS reads per wait that count as serialized, 2) and
  `symk_gpu_targets` (the GPU_TARGETS `symk_gensrc` TUs are generated for). When
  the code they mirror changes, edit them in the entry.
- `checks`: metric to policy. Metrics are `METRICS` in `asm_metrics.py`.
- `golden`: written by `--update`, per ROCm major.minor, arch and kernel.

## Policies: exact or bounded

| Policy | Passes when | Value |
|--------|-------------|-------|
| `"exact"` | measured == golden | recorded by `--update` |
| `"floor"` | measured >= golden | recorded by `--update` |
| `"ceiling"` | measured <= golden | recorded by `--update` |
| `{"min": N}` | measured >= N | fixed in `checks` |
| `{"max": N}` | measured <= N | fixed in `checks` |

Pick the policy that moves only for the regression you care about:

- A fixed `min`/`max` holds on every arch and ROCm and survives unrelated
  codegen changes. Pair a `max` with a `min` that proves the code under test is
  there (a store loop, a TDM load), or a compiled-out variant passes for free.
- `floor` and `ceiling` follow the codegen in one direction only: occupancy may
  rise, not fall.
- `exact` fails on any change. Use it only for counts that should never move.

## Adding a guard

1. Find the metric that moves, e.g. with `--tu ... --kernel ... --arch ...` on
   the code before and after the change you want to catch.
2. Add an entry to a file in `goldens/` (or a new `.json` there).
3. For recorded policies, run `isa_counts.py --update <file>` and commit the
   golden diff with the entry.

## Updating goldens

A failure names the entry, arch, ROCm, kernel and metric, the measured value and
the expected one, and for recorded values the command that rewrites them. When a
change is intended, run that command and commit the diff, so reviewers see each
kernel and metric that moved. `--update` rewrites only the toolchain and arches
it ran, and never a fixed limit: change those by hand. It names each recorded
kernel it drops because nothing measures it any more, warns when it lowers a
floor or raises a ceiling, keeps an arch's values when one of its compiles
fails, and writes nothing when a check fails. Two runs on one tree and
toolchain write identical files.

## Toolchains

Goldens are kept per ROCm major.minor, since codegen differs between ROCm
releases. An entry recorded for other ROCm versions only is skipped with the
command that records it, and fails with `RCCL_ISA_REQUIRE_RECORDED=1`, which
`test/host/run_host_tests.sh` sets, so CI on a new ROCm fails until its goldens
are recorded. An entry with recorded policies and no golden at all fails.

The default toolchain is the configure's: its compiler, and the ROCm version
CMake found (`EXPLICIT_ROCM_VERSION`, or `.info/version` under `ROCMCORE_PATH`).
`HIPCXX` and `ROCM_PATH` override it, and keep the compiler, flags and golden key
on one ROCm:

- `HIPCXX` alone brings the ROCm it is installed in, `ROCM_PATH` alone its
  `bin/amdclang++`. Both must name one ROCm, or every entry fails; `ROCM_PATH`
  also names the ROCm of a `HIPCXX` outside any.
- An override compiles with `--rocm-path`, the ROCM_VERSION of its
  `.info/version`, and the configure's other flags with paths under the
  configured ROCm moved under its own and no `--hip-path` or
  `--hip-device-lib-path`.

A build dir configured before `fat_object_toolchain.txt` existed fails every
entry until cmake is re-run there.

`"toolchain": "tdm"` entries need a ROCm with `hip/amd_detail/amd_gfx1250_TDM.h`
and the `tensor_load_to_lds` builtin (TDM_SUPPORTED in
`src/device/tdm/tdmCopy.h`); without them the Tma* kernels compile to LD and
the entries skip, with the reason. `RCCL_ISA_TDM_ROCM_PATH` points them at a TDM
ROCm, taken as an override is, and then a ROCm without TDM fails them, as does
`RCCL_ISA_TDM_REQUIRED=1`.
`RCCL_ISA_REQUIRE_RECORDED=1` does not fail a skip for a missing TDM toolchain,
only a TDM ROCm with no golden for its version.

The printed `--update` commands set `HIPCXX` and `ROCM_PATH` to the default
toolchain (the configure's too, so another shell's values cannot change it) and
`RCCL_ISA_TDM_ROCM_PATH` to the TDM one, so they record the same toolchains.
Re-recording is part of moving a ROCm: the PR that moves the CI image
(`.github/workflows/rccl-host-unit-tests.yml`) to a new ROCm major.minor fails its
own CI (`RCCL_ISA_REQUIRE_RECORDED=1`) until it runs the printed `--update`
commands with that ROCm and commits the golden diff. Sections for other ROCm
versions (e.g. nightlies) are refreshed the same way by whoever moves that ROCm;
a stale one fails only runs on it.

Environment: `RCCL_BUILD_DIR`, `HIPCXX`, `ROCM_PATH`, `RCCL_ISA_TDM_ROCM_PATH`,
`RCCL_ISA_TDM_REQUIRED`, `RCCL_ISA_REQUIRE_RECORDED`, `RCCL_ISA_JOBS` (parallel
compiles), `RCCL_ISA_TEST_KEEP_DIR` (keep sources and `.s` files) and
`RCCL_ISA_TEST_ALLOW_SKIP=1` (skip instead of fail without a compiler or tree).

## Guards

| File | Entry | Checks | Why bounded |
|------|-------|--------|-------------|
| `symk_peer_pointer.json` | `ll_probe_peer_loop` | `max` 0 vector loads and store-draining waits in the probe's LL peer loop | the probe isolates the peer-pointer lookup, so any load is the lookup |
| | `ll_store_loops` | `max` 7 vector loads per production LL store loop | user data costs up to 3; a lookup that reads memory costs 2 per peer, 16 for 8 unrolled peers |
| `symk_tdm_deep_loop.json` | `tdm_deep_loop_lds_overlap` | `max` 4 serialized LDS reads in the TmaLD deep loop (tdm) | a value cached across the loop serialized 16 or more; the code before it at most 4 |
| `symk_ld_occupancy.json` | `ld_occupancy`, `tdm_ld_occupancy` | occupancy `floor`, VGPR/SGPR spill and scratch `ceiling` of the LD kernels | occupancy may rise and spills fall; a lost wave or more spilling fails |
| `gin_anvil_ipc_copy.json` | `gin_anvil_ipc_put_loop` | at most 1 loop with `min` 8 vector stores in `ipcPut` and in its tail run in a loop, `max` 0 scratch | batched loads before stores need the chunks in registers; `__builtin_memcpy` stores 2 per loop, a byte loop adds a loop |
| | `gin_anvil_ipc_put_waits` | `max` 1 store-draining wait per probe loop, for the 128-byte loop and the tail, with global and flat pointers (gfx942, gfx950) | the previous iteration's stores cost one; load, store, load, store, or a wait before each tail store, costs one per store |

No guard uses `exact`: counts such as loads per loop or VGPRs move with
unrelated codegen changes, and exact values would fail on them.
