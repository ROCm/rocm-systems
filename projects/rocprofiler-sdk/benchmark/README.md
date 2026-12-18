# Benchmark Suite

## Generate Data

From the current directory:

```shell
cmake -B build-benchmark .
cd build-benchmark
export PATH=${PWD}/bin:${PATH}
rocprofv3-benchmark -i ./example.yml -n 2
```

```shell
sqlite3 benchmark.db
```

```sql
SELECT * FROM benchmark_metrics;
SELECT * FROM benchmark_statistics;
```

## Measuring Kernel Replay Overhead

`kernel-replay.yaml` measures what kernel replay costs against the alternative it replaces.

Kernel replay collects N counter groups from one application run by re-executing each dispatch N
times, snapshotting and restoring device memory around each pass. Application replay runs the whole
application N times instead. Which is cheaper depends entirely on the workload, so this
configuration is built to find the crossover rather than to assert a number.

Passing several `--pmc` flags without kernel replay selects application replay: rocprofv3 runs the
application once per group. Counter rotation is a separate mode configured through an input file's
`pmc_groups` and `pmc_group_interval` fields; it runs the application once but no dispatch carries
every group, so it is not a like-for-like comparison.

The jobs vary the three terms of the cost model — `dispatches x tracked footprint x passes` —
independently, so a result can be attributed to one of them instead of to the workload as a whole.
A fourth sweep varies how many dispatches the application runs between synchronizations, which is
the axis range replay changes and `range-replay.yaml` measures.

A single rocprofv3 invocation can measure application replay directly: multiple `--pmc` groups
cause one full application run per group. The single-group configuration is retained as a reference,
and the `benchmark_replay_*` views multiply its additive metrics by the group count to project the
total. For the four-group measured and projected comparison:

```bash
rocprofv3-benchmark -i ./kernel-replay.yaml --filter-rocprofv3 replay_4_groups application_replay_4_groups counters_only
```

```sql
SELECT benchmark_label, counter_collection_mode, measured, application_replay_projected
FROM benchmark_replay_wall_time;
```

`scripts/replay_perf.py` measures application replay directly, input-file counter rotation, and
kernel replay, and also covers the cost replay imposes on dispatches that opt out. It drives rocprofv3
itself, so it needs no database and is run by hand rather than in CI.

One job is expected to show almost no overhead: `replay-hip-graph-declines`. A HIP graph launch is
not a single-packet single-dispatch submission, so replay declines it. That job exists to make the
absence visible here rather than in production, since a graph-capturing application gets no replay
at all.

See `docs/conceptual/kernel_replay/kernel_replay_performance.md` for what the numbers mean.

## Measuring Range Replay Overhead

`range-replay.yaml` is the range replay companion to `kernel-replay.yaml`. Kernel replay snapshots
once per replayed dispatch; range replay snapshots once per range, so the cost model moves from
`dispatches x tracked footprint x passes` to `ranges x tracked footprint x passes`. The jobs sweep
the pass count, the footprint, and the dispatches per range using the primary function-based ROCTx
frontend (`roctxRangePushA` / `roctxRangePop` / `roctxTrackHostMemory`), compare it against the
macro-based `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` side option, measure zero-replay no-tool
fast-path overhead, and rerun the dispatch sweep under kernel replay with no range so the two can
be compared on the same workload.

The workload is `range-replay-perf`, built here from `source/bin/range-replay-perf` and installed
next to `rocprofv3-benchmark`. It takes `ballast_mb dispatches ranges warmup` plus optional flags:

- `--frontend <roctx|macro|both>` (default `roctx`, or `RR_PERF_FRONTEND`): benchmarks the primary
  function-based `roctxRangePushA` / `roctxRangePop` / `roctxTrackHostMemory` path, the comparison
  `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` / `rocprofiler_range_replay_end` path (guarded by
  `ROCPROFILER_RANGE_REPLAY_NO_HOST_BEGIN_MACRO`), or `both` back-to-back with a `macro_vs_roctx`
  delta.
- `--mode <replay|notool-fastpath|all>` (default `replay`, or `RR_PERF_MODE`): `notool-fastpath`
  measures zero-replay overhead per push/pop pair for `roctxRangePushAReplayable` vs. plain
  `roctxRangePushA` (compiled with `ROCTX_DISABLE_RANGE_REPLAY`) vs. the macro path.
- `--output-json <path>` / `--output-csv <path>` (or `RR_PERF_OUTPUT_JSON` / `RR_PERF_OUTPUT_CSV`):
  exports per-pass overhead (`per_pass_ms`, `per_replayed_pass_ms`, `per_pass_overhead_ms`),
  `macro_vs_roctx` deltas, and `notool_fastpath` nanosecond measurements.

Range replay is not a rocprofv3 mode: the workload's tool, `librange-replay-perf-client.so`, asks
for the passes and is loaded through `ROCP_TOOL_LIBRARIES`, so it needs the build's `lib` directory
on `LD_LIBRARY_PATH`. The tool aborts the run if any target range was declined or the number of
replayed passes is not the number requested, so a decline cannot be recorded as replay overhead.

The workload is built only against a rocprofiler-sdk that ships range replay
(`rocprofiler-sdk/experimental/range_replay.h`); against an older install the build skips it and
`range-replay.yaml` has nothing to run. It compiles cleanly against both current and updated
`roctx.h` headers (enabling replayable `roctxRangePushA` + `roctxTrackHostMemory` automatically
when detected at configure time).

```bash
export PATH=${PWD}/bin:${PATH} LD_LIBRARY_PATH=${PWD}/lib:${LD_LIBRARY_PATH}
# Sweeps + kernel replay reference
rocprofv3-benchmark -i ./range-replay.yaml --filter-benchmark tool-runtime-overhead \
    --filter-rocprofv3 counters_1 kernel_replay_1_group

# Function-based roctx vs. macro comparison
rocprofv3-benchmark -i ./range-replay.yaml --filter-group frontend-comparison \
    --filter-benchmark baseline tool-runtime-overhead --filter-rocprofv3 counters_1

# Zero-replay no-tool fast-path overhead (roctxRangePushAReplayable vs. plain vs. macro)
rocprofv3-benchmark -i ./range-replay.yaml --filter-group notool-fastpath \
    --filter-benchmark baseline

# Standalone comparison with JSON and CSV export
ROCP_TOOL_LIBRARIES=librange-replay-perf-client.so RR_PERF_PASSES=4 \
    range-replay-perf 64 8 2 1 --frontend both --mode all \
    --output-json range-replay-comparison.json --output-csv range-replay-comparison.csv
```

`kernel_replay_1_group` selects the kernel replay reference jobs, which carry their own rocprofv3
configuration; `counters_1` selects the range jobs. The `baseline` mode runs the workload with no
rocprofv3, so it measures replay on its own (or the no-tool fast path for `range-notool-fastpath`)
with no counter collection.

## Running vLLM Workload

A vLLM benchmark configuration is provided in `vllm.yaml` to measure profiler overhead on LLM inference workloads.

**Note:** The model path is currently fixed to `/model/Qwen/Qwen3-30B-A3B` in the YAML file. To use a different model, edit the `--model` parameter in `vllm.yaml` before running.

### Prerequisites
- vLLM installed and in PATH
- Model weights available at the specified path (or update path in `vllm.yaml`)
- Sufficient GPU memory for the model with tensor parallelism
