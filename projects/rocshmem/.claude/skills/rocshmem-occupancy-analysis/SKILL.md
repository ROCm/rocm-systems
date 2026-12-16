---
name: rocshmem-occupancy-analysis
description: Compare per-kernel VGPR/SGPR/AGPR/scratch/LDS/occupancy between commits, a PR, or the working tree for rocSHMEM changes.
disable-model-invocation: true
---

# rocSHMEM resource-usage comparison

`scripts/analysis/resource_usage_compare.sh` builds each commit in an isolated git worktree under `/tmp` with `-Rpass-analysis=kernel-resource-usage` and diffs per-kernel resources. It measures two artifacts: the production library (per-TU, cost-gated LTO) and `librocshmem_device_<arch>.bc` (whole-program `opt -O3`). A change can help one and hurt the other. Lower is better for VGPR/SGPR/AGPR/scratch/LDS; **higher is better for occupancy**.

Run from the project root.

```bash
R=./scripts/analysis/resource_usage_compare.sh
$R --commit1 develop --commit2 HEAD --build-config ipc_single --force-rebuild   # two commits
$R --pr 42 --build-config ipc_single --force-rebuild                           # PR vs merge-base with origin/develop
$R --commit1 HEAD --commit2 "$(git stash create)" --build-config ipc_single --force-rebuild   # uncommitted edits vs HEAD
```

- `git stash create` snapshots tracked changes (staged new files included; `git add` them first). It prints nothing if the tree is clean.
- Defaults: `--gpu-target gfx950`, `--build-config all_backends` (slow; `ipc_single` is enough unless the change is backend-specific).
- **Cached builds are reused by default**, and AMDGPU LTO codegen is non-deterministic build-to-build, so a stale cache can show spurious deltas. Use `--force-rebuild` for a real before/after.
- Other flags: `--match REGEX` (pin matching kernels to the top; use it when an unrelated kernel dominates), `--top N` (default 50), `--output-dir`, `--config-path`, `--commit{1,2}-extra-args "-D..."`. Full reference: `scripts/analysis/README.md`.
- Output (sibling of the project dir, i.e. `projects/`): `resource-usage/<gpu>-<config>-<sha1>-vs-<sha2>/` with `res_diff_<Column>.{csv,png}` per resource, `res_diff_bitcode_<Column>.*` for the bitcode artifact, and `resource_dashboard.html` (`_bitcode.html` for the bitcode artifact). The `.png` charts need `matplotlib`; without it they are skipped with a note, and the CSVs and dashboards are still written. Builds are cached in `projects/build-cache/`.

Then check correctness with `rocshmem-tests` (`ctest -L quick`). Lower pressure does not always mean lower latency; run perf for perf-sensitive changes.

## Which function sets a kernel's numbers (`resource_call_tree.py`)

Kernel totals are a max over every reachable function. To find the function responsible, or why `Dynamic Stack: True`, use `scripts/analysis/resource_call_tree.py` on an existing build (no GPU, no library rebuild). The full probe `link` takes several minutes (about 8 for gfx950 on 16 cores); a `--layers` link takes under a minute. Add `--call-tree` to `resource_usage_compare.sh` to get the same per commit in the report dir: `call_tree_diff.txt`, `call_tree-<sha>.{txt,csv,json}`, `dynstack-<sha>.txt`. It deletes `probe.hsaco` and `postlto.bc`, so for `hotspots` or `dynstack --ir` run `link` yourself.

```bash
T=scripts/analysis/resource_call_tree.py
python3 $T link --build-dir build --arch gfx950 --probe scripts/analysis/probes/device_api_probe.hip --save-ir --out /tmp/ct
python3 $T tree /tmp/ct/probe.s --kernel 'k_putmem\b' --min-vgpr 40     # own/total per function, '*' = peak chain
python3 $T dynstack /tmp/ct/probe.s --ir /tmp/ct/postlto.bc              # why has_recursion -> dynamic stack
python3 $T link --build-dir build --arch gfx950 --mode lto --export kernels \
    --layers 'rocshmem::(IPC|GDA|RO)Context::putmem\(' --out /tmp/layers  # fully-inlined cost per layer (layers.tsv names them)
python3 $T hotspots /tmp/ct/probe.hsaco --function IPCContext6putmem    # see the line-info note below
python3 $T diff /tmp/a/probe.s /tmp/b/probe.s --changed-only
```

- Always pass `--build-dir` (or matching `-I`): probes compiled against `/opt/rocm/include` may not match the bitcode.
- `.s` files are tens to hundreds of MB: use the subcommands, do not `Read`/`grep` them.
- `hotspots` needs line tables. The probe is compiled with them, but `librocshmem_device_<arch>.bc` is not, so library functions report `(no line info)`. `cmake/DeviceBitcode.cmake` has no hook to add `-gline-tables-only`: the `-DROCSHMEM_BITCODE_EXTRA_FLAGS` that the tool's hint and `scripts/analysis/README.md` mention does not exist, and setting it does nothing. Tell the user rather than editing the CMake file.
- Facts behind `dynstack` output: the backend sets `has_recursion` on any non-inlined call to a callee not marked `norecurse`, and that alone makes `uses_dynamic_stack` true. LLVM cannot infer `norecurse` bottom-up through inline asm or `llvm.trap` (`assert`, `abort`, `__builtin_trap`), so it relies on top-down inference, which needs every caller to be internal and `norecurse`; exported or `__attribute__((used))` functions break it.

`scripts/analysis/lto_inline_remarks_compare.sh` is the same pattern for LTO inliner decisions (no skill wraps it; see the README).
