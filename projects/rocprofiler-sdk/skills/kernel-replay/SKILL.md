---
name: kernel-replay
description: Collects several hardware counter groups for the same GPU kernel dispatches in a single application run using rocprofv3 kernel replay (beta), then verifies the replay and analyzes the counters. Use when the user has a program that runs on an AMD GPU and needs more performance counters than fit in one hardware pass, wants all counters from the same dispatches, or cannot afford or trust re-running the whole application once per counter group because it is slow or non-deterministic.
---

# Kernel Replay

`rocprofv3 --replay-mode kernel` re-executes each targeted kernel dispatch once per `--pmc` group inside one application run. Between passes it restores the device memory the kernel could have changed, so every counter group sees identical inputs. The alternative, application replay, re-runs the whole program once per group.

Kernel replay is experimental. It trades application re-runs for host RAM and copy time, and it only works for programs whose kernels touch memory the profiler can snapshot. Decide that first, then collect, then verify that replay actually happened before trusting any numbers.

## Prerequisites

- The system must have a ROCm installation and an accessible AMD GPU; that is, `amd-smi` should return at least one valid device.
- The installed `rocprofv3` must have the feature: `rocprofv3 --help | grep -- --replay-mode`. If it is missing, tell the user their ROCm is too old and fall back to plain multi-group `--pmc` (application replay).
- The application must run correctly without the profiler and be deterministic enough that one dispatch can be re-executed from the same inputs.
- Python 3 for this skill's script (standard library only). Run it by absolute path: `python3 <this-skill-dir>/scripts/analyze_kernel_replay.py ...`.

## Decide whether kernel replay is the right tool

| Situation | Use |
| --- | --- |
| Every group needed fits in one hardware pass, or one `--pmc` group is enough | Plain `rocprofv3 --pmc ...` (see the rocprofv3 skill). Nothing to replay. |
| Several groups, deterministic app, short runtime | Application replay: multiple `--pmc` groups, no replay flags. Simpler and has no snapshot cost. |
| Several groups, the run is slow or the results differ from run to run, kernels write `hipMalloc` buffers | **Kernel replay** |
| Different dispatches may carry different groups | Counter group rotation with `pmc_groups` (see the rocprofv3 skill's counter-collection reference) |
| Thread trace, PC sampling, or SPM together with counters | Not combinable with `--replay-mode kernel` on the CLI; run them separately |

Check the application's memory and launch behavior before committing. Read `resources/eligibility.md` for the full list. The short version, since a dispatch that cannot be replayed safely silently runs once and reports only the first group:

- Replayable: coarse-grained `hipMalloc` buffers and module-scope `__device__` / `__constant__` variables.
- Not replayed or not restored: `hipMallocManaged` / unified memory, `hipMallocAsync` pool memory, host and fine-grained memory (usually detected when passed directly as a kernel argument, so the dispatch runs once; silently not restored when reached through a pointer the guard misses), HIP graph launches, multi-packet submissions, kernels that participate in inter-process collectives (MPI/RCCL across processes).
- Cost is about `dispatches x tracked device footprint x passes` bytes copied. Limit the dispatches replayed (see below) for large footprints.

If source is available, grep for `hipMallocManaged`, `hipMallocAsync`, `hipGraph`, and `hipHostMalloc` and tell the user what you found.

## How to collect

1. List and check counters. Each `--pmc` group must still fit in one hardware pass; replay does not split a group.

   ```bash
   rocprofv3-avail -d 0 list --pmc
   rocprofv3-avail -d 0 pmc-check SQ_WAVES SQ_INSTS_VALU GRBM_COUNT
   ```

2. Run with one `--pmc` per group. The number of passes equals the number of groups. Put one cheap, stable counter such as `SQ_WAVES` in every group: it lets the analysis script prove that the passes saw the same inputs.

   ```bash
   rocprofv3 \
     --kernel-include-regex '<kernel regex>' \
     --pmc SQ_WAVES SQ_INSTS_VALU GRBM_COUNT \
     --pmc SQ_WAVES FETCH_SIZE \
     --pmc SQ_WAVES WRITE_SIZE \
     --replay-mode kernel --kernel-replay-beta-enabled \
     --output-format json \
     -d rocprof_replay -o run -- <target app>
   ```

   - `--replay-mode kernel` and `--kernel-replay-beta-enabled` must be given together. The acknowledgement flag alone is rejected.
   - Add `--kernel-include-regex` (and `--kernel-iteration-range`) to replay only the kernels of interest. Kernels that do not match run once, without replay, and cost nothing extra.
   - Use `--output-format json`: it records `replay_pass` on every counter record. CSV has no pass column, and the default `rocpd` database needs conversion to see passes (the script reads it directly). You may add `rocpd` as a second format; the script then uses the JSON and ignores the database of the same run.
   - Do not add `--att`, PC sampling, or `--spm`; the CLI rejects them with `--replay-mode kernel`.
   - Use a short, representative input. Replay multiplies the work of every selected dispatch.

3. Check the command exited normally and wrote output. Data is lost if the process is killed with SIGKILL.

## Verify and analyze

```bash
python3 <this-skill-dir>/scripts/analyze_kernel_replay.py rocprof_replay --passes 3
```

Pass `--passes N` where N is the number of `--pmc` groups. The input can be a JSON file, a `*_results.db`, or a directory containing them. `--kernel NAME` filters kernels and `-o report.md` saves the report.

The report first states findings, then per-kernel counter means:

- **Replay did not engage**: every dispatch has one pass. The run fell back to one group. Look for `kernel replay` or `kernel-replay` warnings in the profiler's stderr and re-check the eligibility list.
- **Dispatches ran once without replay**: those dispatches only have the first group. Do not combine their counters with replayed ones. Common causes are HIP graphs, multi-packet submissions, and unsupported memory (kernels excluded by the filter have no counter records at all).
- **Fewer passes than expected**: an agent with fewer collectable groups than the `--pmc` list was replayed fewer times.
- **Counter agreement not verified**: no non-timing counter was collected in every pass of a replayed dispatch, so the passes were never compared. Add `SQ_WAVES` to every `--pmc` group and re-run.
- **Pass-to-pass drift**: a counter collected in several passes (your common `SQ_WAVES`, instruction counts) differs between passes. `SQ_WAVES` may differ by at most 8 waves; instruction counts by 0.5%, other counters by 10%. Passes should see identical inputs, so something was not restored, or another process shared the GPU. Counters from that kernel are unreliable; say so and consider application replay. Time-dependent counters (`GRBM_*`, busy and stall counters, cache hit counters) are expected to differ and are not flagged. A clean drift check does not prove memory was restored when a kernel's instruction counts do not depend on its data, so also compare the application's output with an unprofiled run (see Misc. Tips).

Only when the verification is clean, interpret the counters. Use the rocprofv3 skill's counter-collection reference (bandwidth, L2 hit rate, occupancy, instruction mix, thresholds and advice) to explain memory-bound, latency-bound, or compute-bound behavior, and its `analyze_counters.py` for derived metrics on the database. A counter repeated across groups is reported as the mean of the passes that collected it, not the sum.

Report to the user: how many passes ran, which dispatches (if any) were not replayed and why, whether the common counters agreed, and then the per-kernel diagnosis with the evidence numbers and a concrete code change.

## Procedure Checklist

1. ensure the prerequisites defined above are met
2. decide whether kernel replay fits the application; check its memory types, graph use, and process model
3. build the groups: validate each with `rocprofv3-avail pmc-check` and add a shared stable counter to every group
4. profile with `--replay-mode kernel --kernel-replay-beta-enabled --output-format json`, restricted to the kernels of interest
5. run this skill's analysis script with `--passes <number of groups>`
6. fix or explain anything under findings before using the numbers; re-run with a narrower kernel filter or switch to application replay if replay did not engage or drifted
7. if the application prints a result or checksum, confirm it matches an unprofiled run
8. use the counters to diagnose the kernels and give specific guidance

## Misc. Tips

- The last executed pass is not restored, so the application sees what the kernel really produced and its own output should be unchanged. Compare the profiled run's output with an unprofiled run when the app prints a result or checksum.
- The profiler aborts the process if queues fail to drain for roughly a minute. A hang with replay enabled is a reason to narrow the kernel filter or drop to application replay.
- Large device footprints make every replayed dispatch slow. If the run takes unreasonably long, replay fewer dispatches with `--kernel-include-regex` and `--kernel-iteration-range`.
- Replay is single-process. For MPI jobs profile one rank on its own or use application replay.
- Upcoming SDK changes may allow `--att` as an extra replay pass. Always trust `rocprofv3 --help` and the profiler's own error messages over this skill when they disagree.

The rocm-systems repository documents this feature in projects/rocprofiler-sdk/source/docs/how-to/using-kernel-replay-rocprofv3.rst and projects/rocprofiler-sdk/source/docs/conceptual/kernel_replay/. You may also access it here: https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-kernel-replay-rocprofv3.html
