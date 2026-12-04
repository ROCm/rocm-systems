---
name: rocshmem-resource-usage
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
- Output (sibling of the project dir, i.e. `projects/`): `resource-usage/<gpu>-<config>-<sha1>-vs-<sha2>/` with `res_diff_<Column>.{csv,png}` per resource, `res_diff_bitcode_<Column>.*` for the bitcode artifact, and `resource_dashboard.html`. Builds are cached in `projects/build-cache/`.

Then check correctness with `rocshmem-tests` (`ctest -L quick`). Lower pressure does not always mean lower latency; run perf for perf-sensitive changes.

`scripts/analysis/lto_inline_remarks_compare.sh` is the same pattern for LTO inliner decisions (no skill wraps it; see the README).
