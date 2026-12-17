---
name: rocshmem-asm-analysis
description: Static per-arch GCN assembly for one rocSHMEM device source file, linked-binary call checks, and whole-build inlining census/diff.
disable-model-invocation: true
---

# rocSHMEM assembly & inlining analysis

Run from the project root. `S=.claude/skills/rocshmem-asm-analysis/scripts`. Output goes to `build/asm-runs/` (`build/` is gitignored). `python3 $S/asm.py -h` and `python3 $S/inline.py -h` list all flags.

Tools come from `$ROCM_PATH/llvm/bin`. Tested with ROCm 7.2, 7.14, 10.0 and 10.2 on gfx942, gfx950, gfx1201 and gfx1250. The scripts parse `llvm-objdump` and `-S` text output. If a future LLVM changes that text, the symptoms are `?` counts or `<unresolved>` calls.

| Question | Command |
|---|---|
| Instruction mix of one function, per arch | `asm.py extract` -> `asm.py list` -> `asm.py compare` |
| Whole-TU totals, before vs after | `asm.py summary DIR_A DIR_B` |
| Does this call survive in the linked binary? | `inline.py calls ARTIFACT ARCH --function RE` |
| What is inlined across the library, or what changed? | `inline.py census BUILD ARCH` / `inline.py diff BUILD_A BUILD_B ARCH` |

```bash
python3 $S/asm.py extract rocshmem_gpu --archs gfx950,gfx1201        # -> build/asm-runs/rocshmem_gpu/
python3 $S/asm.py list build/asm-runs/rocshmem_gpu --filter barrier_all
python3 $S/asm.py compare build/asm-runs/rocshmem_gpu <mangled> --show gfx950 --show-limit 80
python3 $S/asm.py extract rocshmem_gpu --root /tmp/wt --out build/asm-runs/before   # a worktree, for before/after
python3 $S/inline.py calls build/tests/functional_tests/rocshmem_functional_tests gfx950 \
    --function 'rocshmem_ctx_getmem_nbi\b' --callee GDAContext
python3 $S/inline.py census build gfx950
```

## Rules

- **Compile per arch.** `#if __gfxNNN__` branches are resolved at compile time, so retargeting one arch's bitcode silently drops code paths. `extract` compiles each arch separately; do not reuse another arch's output.
- **Never `Read`/`grep` a `.s` file.** Each is 80-125 MB. Use `list` to find the mangled name, then `compare`. `compare` prints only the table; add `--show ARCH` for the body, capped by `--show-limit`.
- **Single-TU results miss cross-TU LTO inlining.** Confirm any inlining-dependent claim with `inline.py calls` or `census` on a real build.
- **`?` in `compare` means a symbolic register count.** `-S` output writes `NumVgprs: max(...)`, not a number, so VGPR/SGPR is unavailable for many functions (all kernels, in practice). For real register counts use `scripts/analysis/resource_usage_compare.sh`. `bytes` is the compiler's `codeLenInByte` estimate: exact for plain code, an overestimate for functions with inline asm.
- **Census statuses** (per template instantiation):
  - `not_inlined`: out-of-line body and called at least once.
  - `inlined`: no body, never called. Either inlined everywhere or dead; the two cannot be told apart.
  - `kept_uncalled`: body but no resolved call. Usually a kernel or `extern "C"` entry, or every caller was inlined.
  - `missing`: called but no body. Anomaly.
  - `inlined -> not_inlined` (or `kept_uncalled`) in `diff` is the regression signal.
- **Before/after needs fresh builds.** AMDGPU LTO inlining is non-deterministic across builds, so a cached build can show fake deltas. Commit vs commit, build both with the existing tool and then diff:

  ```bash
  scripts/analysis/resource_usage_compare.sh --commit1 A --commit2 B --build-config ipc_single --force-rebuild
  python3 $S/inline.py diff ../build-cache/gfx950-ipc_single-<shaA> \
      ../build-cache/gfx950-ipc_single-<shaB> gfx950
  ```

  `<shaA>`/`<shaB>` are the 12-character short SHAs in the cache directory names (`build-cache/` is a sibling of the project dir).
- `census` on the `library` artifact takes about 40 s. `bitcode` takes several minutes on first run; results are cached as CSV under `build/asm-runs/census/` and reused until the artifact changes (`--force` to override). CSVs from an older `inline.py` are reused too, so pass `--force` after updating the script. The bitcode disassembly cache (`build/asm-runs/disasm/`) is about 2.5 GB per build; delete it when done.
- **Call detection is per ISA generation.** `inline.py` recognizes the get-PC/add/swap-PC call idiom of gfx9/10/11 (`s_getpc_b64`, `s_add_u32`/`s_addc_u32`, `s_swappc_b64`), gfx12 (`s_add_co_u32`/`s_add_co_ci_u32`) and gfx1250 (`s_get_pc_i64`, `s_swap_pc_i64`, or one `s_add_nc_u64`). It follows the address through `s_mov` copies, VGPR-lane spills (`v_writelane`/`v_readlane`), reuse across calls, and GOT loads (calls to default-visibility functions in the `bitcode` artifact). A call whose target it cannot compute (e.g. through `vcc`) is printed as `<unresolved>`, never dropped; many of them on a new arch mean the idiom changed.
