---
name: rocshmem-att-profile-analysis
description: Capture and analyze ATT (rocprofv3 --att) instruction-level traces to find stall/idle hotspots in one rocSHMEM kernel.
disable-model-invocation: true
---

# rocSHMEM ATT profile analysis

ATT traces one kernel dispatch per instruction: hit count, latency, stall and idle cycles, attributed to a source call chain (`assembly.hpp:899 -> util.hpp:424`, innermost first). Use it once you know *which* kernel is slow. Capture, analyze and diff are independent, so old profiles can be re-analyzed. Run from the project root. Scripts: `S=.claude/skills/rocshmem-att-profile-analysis/scripts`. Write profiles under `build/profiles/` (`build/` is gitignored).

- **Stall** = cycles beyond baseline latency (e.g. waiting on `s_waitcnt`). **Idle** = wave descheduled or lanes masked (e.g. inside a divergence waterfall; see `rocshmem-asm-analysis`).
- **Dispatch** = one `ui_output_agent_<pid>_dispatch_<id>/` dir per (process, launch). Dirs for untraced CUs are ~130-byte shells; `code.json` is multi-MB, never `cat`/`Read` it.

## 1. Build with debug info

A Release build leaves `Source` as `<unknown>`:

```bash
cd build && BUILD_TYPE=RelWithDebInfo ../scripts/build_configs/ipc_single && cd ..
```

## 2. Capture

`./profile.sh` in the project root is a local, untracked wrapper (not part of the repo) and may not exist; if missing, ask the user or write a minimal `rocprofv3 --att -d build/profiles/logs-<name> ... -- mpirun ... rocshmem_functional_tests -a <test>`. **Read its `if [ -v att ]` block first**: test, workgroups, threads and sizes change per investigation, and check where it writes its output.

```bash
rm -rf build/profiles/logs-<name>-* && att=1 ./profile.sh
```

- Typical flags: `--att-target-cu 0 --att-shader-engine-mask 0xFFFFFFFF --att-simd-select 0xF`; add `--kernel-include-regex` to isolate a kernel.
- `HSA_CU_MASK` pinning serializes badly with large `-w`/`-z` (`-w 32 -z 1024` on one CU did not finish in 7+ min; `-w 2 -z 64` took <30 s). Start small.
- Set `ROCSHMEM_HEAP_SIZE` for the test's max size or the run faults mid-way.

## 3. Analyze and diff

```bash
$S/find-dispatch.sh build/profiles/logs-<name>                     # populated dispatches, largest first
python3 $S/analyze.py <dispatch_dir>/code.json --top 20 [--instr <substr>]...
python3 $S/diff.py <before>/code.json <after>/code.json --top 15 [--instr <substr>]...
```

`analyze.py`: totals, top-N chains by stall and by idle, mnemonic table (waterfall, buffer load/store, `s_waitcnt`). `diff.py`: total and per-mnemonic deltas, top-N locations by `|stall delta|`.

Loop: capture baseline -> `analyze.py` (waterfall vs memory stall) -> edit and rebuild (`rocshmem-tests`) -> recapture -> `diff.py` (if the target line didn't move, read the mnemonic table) -> confirm with `rocshmem-occupancy-analysis` and `rocshmem-tests`.

## Notes

- Chains differing only in the outermost caller count as distinct; post-filter on a substring to merge.
- Zero hits on an instruction that must run? Check `--kernel-include-regex`, `--att-target-cu`, `--kernel-iteration-range`, and the mnemonic spelling (cache-policy variants change opcode text, e.g. `flat_store_dwordx4 ... sc0 sc1` vs `buffer_store_dwordx4`).
