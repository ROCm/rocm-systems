# LLD: One calculation and one output directory for analyze

**JIRA:** AIPROFCOMP-874 (epic AIPROFCOMP-867), with one sub-task per phase, listed in the
[PR plan](#pr-plan)

## Motivation

This LLD builds the design of [HLD: One calculation and one output directory for
analyze](hld-analyze-unified-output.md). It covers the three phases of the HLD, one stack of PRs
per phase.

The work starts after two stacks merge into `rocprofiler-compute-develop`:

- Phase B of the analysis config redesign (#16821, #16822). Analyze then reads the metric library
  and the views, and the panel config files are gone. Phase B's #15265 adds
  `compute_metric_value_definition` with the metric library id of each stored value, as schema
  2.6.0 and memory chart layout 2.0.0. AIPROFCOMP-1079 then removes positional metric ids from
  every option and output.
- The memory chart HTML (#16283). It adds `parser.evaluate_kernel_tables`, `write_report` in
  `utils/html_report/report_shell.py`, and the memory chart page.

### Prior work

This design builds on the work of Abhinab Paul Choudhury (abchoudh-amd):

- The first HLD for this ticket (#13021). It listed the divergences between the two backends and
  proposed one run folder.
- A draft implementation (#14648, #14649, #14670, AIPROFCOMP-787). PR 9 reuses the output-folder
  resolution of #14648.
- Merged work that the renderers and the analysis DB use:
  - the shared HTML report shell and kernel list (#12529, #12530, #12531);
  - the analyze and membw helpers (#12532);
  - the roofline tables of the analysis DB (#11621, #12788);
  - the PC-sampling tables and CSV exports.

### Measured baseline

Wall time in seconds of today's code on two synthetic gfx950 workloads. Each workload repeats the
dispatches of a vcopy profile under new kernel names. Phase B and the memory chart stack change
these times by less than 5%.

| Command | 20 kernels × 25 dispatches | 200 kernels × 5 dispatches |
|---|---|---|
| `analyze` (`stdout`) | 9.4 | 19.2 |
| `analyze -b 2` | 5.8 | 11.3 |
| `analyze --output-format db` | 57 | 488 |

A profile of the 200-kernel runs under `cProfile`, which slows each run down, shows where the
time goes:

- The `db` run spends about 75% of its time evaluating each formula once per kernel (1.35 million
  `eval` calls), and about 14% adding one ORM object per value.
- The `stdout` run spends about 23% reading the counter files, and about 37% in the roofline's
  second pass over the kernels.
- The `-b 2` run spends about 10% in the roofline step, which still runs and writes a roofline
  HTML with zeroed points.

### Prototype of grouped evaluation

A prototype evaluated each formula once over all dispatch rows, with `AVG`, `SUM`, `MIN` and the
other aggregation functions reducing per kernel. One evaluation then gives every kernel's value
and the workload value. Wall time on the 200-kernel workload, without a profiler:

| Step | Time |
|---|---|
| Read the inputs and set up evaluation, as today | 10.0 s |
| Evaluate every metric for 200 kernels and the workload | 2.2 s |
| Today's CLI evaluation of the workload only, for comparison | 2.3 s |
| Write all 1.33 million values into SQLite with one `executemany` | 1.0 s |

The same prototype, limited to the 66 metric values that `-b 2` selects:

| Step | 20 kernels | 200 kernels |
|---|---|---|
| Read the inputs and set up evaluation, as today | 5.1 s | 9.5 s |
| Evaluate the selected metrics for every kernel and the workload | 0.02 s | 0.03 s |
| Write the values and the dispatches into SQLite | under 0.01 s | 0.01 s |
| Print the report (today's `tty.show_all`) | 0.03 s | 0.03 s |
| Today's `analyze -b 2`, for comparison | 5.8 s | 11.3 s |

- Reading the inputs and setting up evaluation is almost all of a `-b 2` run, and it grows with
  the number of dispatches. Python start-up wasn't timed separately.
- The prototype's values equal today's analysis DB values for every kernel, and today's CLI values
  for the workload, except the known gfx950 F6F4 peak gap (D5).
- It ran only on synthetic gfx950 workloads, without filters, `--specs-correction` or iteration
  multiplexing. PR 1's benchmark adds the other architectures of `tests/workloads/`.

## Data flow

Each stage reads only the result of the stage before it, and changes nothing that an earlier
stage made.

```mermaid
flowchart LR
    IN["read inputs once<br/>• counter rows<br/>• typed system info<br/>• validated roofline.csv<br/>• PC samples"]
    F["filter stage<br/>• which dispatches: -k, --gpu-id, --dispatch<br/>• which metrics: -b, profile selection<br/>• ids checked, idle-GPU guard"]
    E["evaluation stage<br/>• each formula once<br/>• one value per dispatch group<br/>• derived results once"]
    DB[("in-memory analysis DB<br/>• values, unrounded<br/>• report layout<br/>• run options")]
    R["read layer"]
    O["renderers<br/>• CLI output, report.txt<br/>• roofline HTML<br/>• memory chart HTML<br/>• CSV files, analysis.db"]
    IN --> F --> E --> DB --> R --> O
```

## Data models and interfaces

### Workload inputs

`schema.Workload` keeps only inputs. They are read once, before the filter stage, and no stage
changes them afterwards.

```python
@dataclass(frozen=True)
class Workload:
    path: str
    sys_info: SystemInfo           # typed once, with --specs-correction applied
    roofline_peaks: RooflinePeaks  # validated once; empty when the file is missing or invalid
    raw_pmc: pd.DataFrame          # counter rows, one per dispatch, read once
    pass_tables: Dict[str, ChainMap]
    profiling_config: Dict[str, Any]
```

The fields that hold results today (`dfs`, `membw_result`, `roofline_metrics`, the HTML paths)
move out. The ML API trace fields stay as inputs.

### Filter stage

One function makes every selection. Its result is a new object.

```python
@dataclass(frozen=True)
class Selection:
    kernel_ids: List[int]                     # -k, ranks in the top-kernel table
    gpu_ids: List[int]                        # --gpu-id
    dispatch_ids: List[str]                   # --dispatch
    extra_dispatches: Optional[Set[int]]      # from another feature, such as --operator
    metrics: Optional[List[str]]              # -b, or the profile selection; None means all

@dataclass(frozen=True)
class FilteredWorkload:
    workload: Workload
    dispatches: pd.DataFrame   # every dispatch that passes --gpu-id and --dispatch,
                               # with "selected" for -k and extra_dispatches
    pmc: pd.DataFrame          # counter rows of the selected dispatches
    pass_tables: Dict[str, ChainMap]
    kernel_ranking: List[str]  # kernel names by total duration, longest first
    metrics: MetricSelection   # the selected rows of the report layout

def filter_workload(workload: Workload, selection: Selection) -> FilteredWorkload
```

- `filter_workload` replaces `parser.apply_filters`, `analysis_db.filter_dispatch_frame`, the filter
  code in `file_io.create_df_kernel_top_stats`, and the table filter in `parser.build_dfs`.
- `-k` ids are ranks in `kernel_ranking`, which is built before `-k` applies, as today.
- `extra_dispatches` is the entry point for features that select dispatches.
  `ml_api_tracing.analyze.orchestrator.select_operator_dispatches` returns this set instead of
  rewriting `Workload.filter_dispatch_ids`. Analyze `-k` by kernel name (AIPROFCOMP-906) would
  fill `Selection` the same way.
- The idle-GPU guard runs here, on the counter rows of the selected dispatches, as
  `evaluation_pipeline.eval_metric` checks them today.
- The top-kernel table's selection marker comes from `dispatches["selected"]`. The filter no
  longer writes a `Selected` column into a report table.

### Dispatch groups and grouped evaluation

A dispatch group is a set of selected dispatches that gets one value per metric. The workload and
each kernel are groups. Groups may overlap, as later operator groups will.

```python
@dataclass(frozen=True)
class DispatchGroups:
    kinds: List[str]          # "workload", "kernel"; later "operator"
    names: List[str]          # the kernel name, or "" for the workload
    members: List[np.ndarray] # row positions in FilteredWorkload.pmc

def eval_metric(
    templates: MetricTemplates,   # formula strings, never changed in place
    filtered: FilteredWorkload,
    groups: DispatchGroups,
) -> EvaluatedValues              # one value per (metric, statistic, group)
```

- Each row is repeated once per group that contains it, and each copy gets that group's code. The
  aggregation functions in `utils/metrics/aggregation.py` then reduce per code with numpy. They
  repeat each group's value on the group's rows, so row-level and aggregated values still
  combine. Their rules for NaN stay as today.
- `MetricEvaluator` compiles each formula once per run. No evaluation state carries from one
  group to another.
- Two-argument `MIN` and `MAX` become elementwise.
- `TO_INT` truncates each value, as `int()` does today for one kernel, also when it receives a
  group's value repeated on the group's rows.
- A formula without an aggregate keeps today's result. PR 3 counts these formulas on every
  architecture and shows that their output stays the same.
- From PR 5 on:
  - Formulas are evaluated without `ROUND()`, and each (library id, statistic) pair is evaluated
    once. A metric that several report rows show gets one value, copied to each row: 364 library
    ids serve 462 view rows on gfx950.
  - A division by zero gives no value for that dispatch. The formula translator
    (`utils/metrics/expression.py`) rewrites each `/` so that a zero denominator gives NaN instead
    of an infinity. The aggregation functions already skip NaN, and a group with no dispatches
    left has no value: empty in the analysis DB, `N/A` in text.
  - Formulas no longer contain `if ... else`. Its only use was to guard a denominator, which the
    rule above now does for every formula. The metric library validator rejects it, and the
    evaluator's translation of `if ... else` into `.where` is deleted.

The derived results run once, after the values, in the evaluation stage:

- Percent of Peak (`evaluation_pipeline.compute_pct_of_peak`);
- the roofline ceilings and each kernel's limiter (`roofline_calc.calc_ceilings`);
- the membw guidance of the workload and of each kernel (`membw_analysis.engine`);
- the dual-issue check.

### Analysis DB, schema 2.7.0

PR 7 adds every change of this section in one schema version, on top of Phase B's 2.6.0.

#### Principles

- **Additive.** Existing tables, columns and views keep their shape. Their contents change in ways
  that the release notes list:
  - values are unrounded;
  - roofline points (table 402) appear as metric values;
  - Percent of Peak values appear;
  - metric definitions exist for every row of the layout, selected or not;
  - kernels that `-k` didn't select appear in the kernel table.
- **One fact in one place:**
  - values live in the value tables;
  - facts about a value (its metric library id, its statistic, whether it was collected) live in
    a definition table;
  - facts that follow from stored rows, such as the top-kernel rank and percentage, are views.
- **Tables for anything that a query filters on.** JSON only for documents that a reader uses
  whole, as the memory chart layout already is. Each JSON document has its own `version`.
- **Run options per workload**, because `-k` and `--dispatch` can differ per `-p`. The `metadata`
  row keeps only what belongs to the run.
- **A written version policy:**
  - a major version removes, renames, or changes what something means;
  - a minor version adds a table, a column, a view column, a statistic or a JSON key;
  - a patch version changes no shape.

  Readers select columns by name and ignore JSON keys they don't know.

#### New tables

Phase B's `compute_metric_value_definition` has one row per value column of a metric definition,
with `metric_uuid`, `value_name` and `metric_library_id`. PR 7 adds two columns to it:

```sql
ALTER TABLE compute_metric_value_definition ADD COLUMN
    stat      VARCHAR;  -- value, avg, min, max, std, q1, median, q3,
                        -- peak, peak_empirical, pct_of_peak
ALTER TABLE compute_metric_value_definition ADD COLUMN
    collected BOOLEAN;  -- false when profile mode collected none of its counters
```

It also adds one new table:

```sql
-- The validated roofline ceilings of a workload.
CREATE TABLE compute_roofline_ceiling (
    roofline_ceiling_uuid INTEGER PRIMARY KEY,
    workload_id   INTEGER NOT NULL REFERENCES compute_workload,
    kind          VARCHAR NOT NULL,  -- "bandwidth" or "compute"
    memory_level  VARCHAR,           -- for a bandwidth ceiling: "HBM", "L2", "vL1D", "LDS", ...
    data_type     VARCHAR,           -- for a compute ceiling: "FP32", "F16", ...
    pipe          VARCHAR,           -- "VALU" or "MFMA"
    ai_metric_library_id VARCHAR,    -- the arithmetic-intensity metric this ceiling pairs with
    source_column VARCHAR NOT NULL,  -- the roofline.csv column, for example "HBMBw"
    value         FLOAT NOT NULL,
    unit          VARCHAR NOT NULL,  -- "bytes/s" or "FLOP/s"
    gpu_id        INTEGER            -- NULL until several GPUs are supported
);
```

#### New columns

| Table | Column | Meaning |
|---|---|---|
| `compute_metric_definition` | `selected` | The `-b` or profile selection includes this row |
| `compute_metric_definition` | `instance` | The channel index of an expanded per-channel row, or NULL |
| `compute_dispatch` | `pid` | The process id, for the dispatch list |
| `compute_dispatch` | `selected` | `-k`, or another feature's selection, keeps this dispatch |
| `compute_kernel` | `roofline_limiter_ceiling_uuid` | The ceiling that limits the kernel |
| `compute_kernel` | `membw_extdata` | The kernel's membw guidance state: availability, reason, node states, active guidance ids |
| `compute_workload` | `position` | The `-p` order of the workload |
| `compute_workload` | `report_layout_extdata` | The resolved report layout |
| `compute_workload` | `analysis_options_extdata` | The run options of this workload |
| `compute_workload` | `membw_extdata` | The workload's membw guidance state |
| `compute_workload` | `membw_spec_extdata` | The membw tree, thresholds and guidance texts, with metrics named by library id |
| `compute_metadata` | `created_at`, `command_line` | When and how the run started |

#### Meaning of rows

- A metric definition exists for every row of the report layout. `selected` tells whether `-b`
  kept it.
- A row in `compute_kernel_metric_value` or `compute_workload_metric_value` means that the value
  was evaluated. A NULL value means that evaluation failed. No row means that the value wasn't
  computed, because the metric wasn't selected or its counters weren't collected.
- `compute_dispatch` holds every dispatch that passes `--gpu-id` and `--dispatch`, so the top-kernel
  ranks match the `-k` ids. Only the selected dispatches have metric values.
- The roofline points of table 402 are ordinary metric values in base units.
  `compute_kernel_roofline_data` is still written from the same values, in its old units, as a
  deprecated copy. A test checks that the two agree, and the copy goes away in schema 3.0.
- `roofline_bench_extdata` stays the raw `roofline.csv` row. `compute_roofline_ceiling` is the
  validated result.

#### Views

| View | Change |
|---|---|
| `compute_kernel_view` | Adds `WHERE selected` to its query and to its median sub-query, so its rows stay as today |
| `compute_kernel_metric_view`, `compute_workload_metric_view` | Gain `stat`, next to the `metric_library_id` that Phase B adds |
| `compute_top_kernel_view` (new) | Rank, dispatch count, duration sum, mean and median, percentage, and whether `-k` selected the kernel |
| `compute_dispatch_view` (new) | The dispatch list: dispatch id, kernel name, GPU id, PID, and whether it was selected |
| `compute_metric_value_view` (new) | Values joined with their library id and statistic |

The CSV writer exports every view, so `top_kernel.csv` and `dispatch.csv` replace the top-kernel
and dispatch CSVs that analyze writes into the workload directory today.

An index on `(metric_uuid, value_name)` of `compute_kernel_metric_value` would speed up reading one
metric across all kernels, at the cost of a larger file. PR 7 measures both and adds the index only
if a renderer or Optiq needs it.

#### Report layout

```json
{"version": "1.0.0",
 "panels": [{"id": 1600, "title": "Vector L1 Data Cache", "alias": "vl1d", "render": "metric",
   "tables": [{"id": "16.1", "title": "Speed-of-Light (per kernel)", "columnwise": false,
     "columns": [{"stat": "avg", "label": "Avg"}, {"stat": "min", "label": "Min"}],
     "rows": [{"row_key": "...", "round": 2, "values": {}}]}]}]}
```

- Each row carries `row_key`, the key of its metric definition within the workload, its rounding,
  and the static text of its `values:` cells. Labels, units and library ids stay in the tables,
  so the layout and the definitions don't hold the same fact twice.
- Titles have the normalization unit filled in. Tables carry their render kind (metric, top
  kernels, dispatch list, system info, PC sampling) and their box-plot columns.

#### Run options

```json
{"version": "1.0.0", "kernel_ids": [0], "gpu_ids": [], "dispatch_ids": [],
 "metrics": ["2"], "normal_unit": "per_kernel", "specs_correction": {}}
```

A later feature adds its keys, for example `"operator_patterns"`. The JSON records inputs only.
Anything that a renderer reads is a column.

#### Maintenance guards

- A snapshot test compares the ORM and the view columns with a committed snapshot. It fails when
  types, nullability, constraints, indexes, view columns or a JSON `version` change without a new
  `SCHEMA_VERSION`.
- A compatibility test runs the queries of schema 2.6.0 on existing tables and views against a new
  analysis DB.
- A test fixture DB, built from a committed workload, checks row counts per statistic and per
  `collected` and `selected`.
- Tests run `PRAGMA foreign_key_check`.
- `tools/schema_visualizer.py` regenerates the schema diagrams, as `CONTRIBUTING.md` asks.

### Read layer

The read layer turns analysis DB rows into the dataframes that the renderers take today, so the
renderers change little.

```python
def report_tables(db: Database, workload_id: int, group: GroupRef) -> Dict[str, pd.DataFrame]
def top_kernels(db: Database, workload_id: int) -> pd.DataFrame
def roofline(db: Database, workload_id: int) -> RooflineData
def membw(db: Database, workload_id: int, group: GroupRef) -> MemBwAnalysisResult
```

A small registry lists each grouping as (kind, entity table, link from the value table, value
table). The writer and the read layer use it for every grouping, so a new grouping adds one
registry entry instead of new reading code.

### Pattern for a new grouping

A new grouping, such as operators of ML API tracing, follows the pattern of kernels and adds
tables only:

| Part | Kernels today | Operators later |
|---|---|---|
| Entity | `compute_kernel` | `compute_operator`: name, backend, file, line, and `parent_operator_uuid` for the call tree |
| Link to dispatches | `compute_dispatch.kernel_uuid` | `compute_dispatch.operator_uuid` for the direct operator; a recursive view gives every ancestor |
| Values | `compute_kernel_metric_value` | `compute_operator_metric_value`, with the same columns |
| Derived results | `compute_kernel.membw_extdata`, `roofline_limiter_ceiling_uuid` | The same columns on `compute_operator` |
| Filter stage | `-k` | `--operator` through `Selection.extra_dispatches` |
| Evaluation stage | one group per kernel | one group per operator; groups overlap |

No existing table changes. A view with `UNION ALL` over the value tables can later answer "metric X
in every grouping".

## Changes per layer

### Analyze mode: inputs and filter stage

- `utils_analysis.validate_workload` checks the counter files while `file_io.create_df_pmc` reads
  them, instead of reading them in full first.
- `sysinfo.csv` is read and typed once (`evaluation_pipeline.create_sys_vars`).
  `--specs-correction` applies once, to the typed system info that the evaluation stage reads (D3).
- `roofline.csv` is read and validated once (`utils_common.validate_roofline_csv`). Every column
  becomes a peak (D5).
- `load_views` and `MetricLibrary.load` are cached per architecture.
- `filter_workload` makes every selection once. In PR 2 it keeps today's checks; PR 6 adds:
  - unknown kernel, GPU and dispatch ids are errors in every backend (D2);
  - the PC samples go through the same kernel and GPU filters (D8);
  - kernels with the same total duration are ranked by name;
  - the second `-b` check in `tty.show_all` goes away.

### Analyze mode: evaluation stage

- One `eval_metric` call per workload evaluates every selected metric for every group. It replaces:
  - the roofline's per-kernel pass (`roofline_calc.calc_ai_analyze`);
  - the memory chart's pass (`parser.evaluate_kernel_tables`);
  - the analysis DB backend's `db_analysis.evaluate`, `calc_dataframe_expressions` and
    `calc_builtin_vars`.
- `load_options` builds the formula strings into new templates. It no longer changes
  `arch_config.dfs` in place.
- From PR 5 on, `analysis_views` no longer wraps formulas in `ROUND()`. The rounding of each row
  goes into the report layout.
- The copies of Percent of Peak in `analysis_db` and `tty.scale_bw_columns`, and the second
  dual-issue check, are deleted.
- The two formulas with `if ... else`, `l2.chan_fabric_atomic_lat_cycles` on gfx908 and gfx942,
  lose their guard. Today they show 0 for a channel without atomics, while their read and write
  siblings show `N/A`.

### Analyze mode: analysis DB

- Both backends build the same analysis DB. Until PR 9, `--output-format` decides only which
  outputs are written.
- `run_analysis_metrics` writes the values with one `executemany` per table.

### Analyze mode: display stage

- `tty.show_all`, `tty.show_kernel_stats`, the roofline section and the memory chart read through
  the read layer. They round values to the layout's `round`, or to `--debug-table-decimal` when
  it is given.
- Baseline mode works on copies, and no longer changes results. `tty.process_table_data` formats
  without `copy.deepcopy`.
- A page whose metrics aren't all selected isn't written: the roofline HTML needs the roofline
  metrics, the memory chart HTML needs the memory chart metrics, and the membw guidance needs both
  the memory chart and the membw metrics.
- The end of the run lists the pages that weren't written and why. Its last line is the output
  directory.

### Analyze mode: output directory

- `output_location.resolve_output_dir(name, now)` returns the output directory: the
  `--output-name` path, or `rocprof_compute_<YYYYMMDD_HHMMSS>`, with a numeric suffix if needed.
- `report_shell.write_report` takes the output directory instead of the workload directory.
  `file_io` no longer writes `pmc_kernel_top.csv` and `pmc_dispatch_info.csv`.
- `--output-format` uses `argparser.DeprecatedAction` and has no effect.

### Profile mode, native tool, packaging

No changes.

## Failure modes

| Situation | What the user sees |
|---|---|
| Unknown `-k`, `--gpu-id` or `--dispatch` id | An error naming the id, before any calculation; no output |
| Counters from an idle GPU | An error, as the CLI backend shows today; no output |
| `roofline.csv` missing or invalid | One warning naming the file or the missing column; roofline outputs are left out |
| A formula fails | The value is empty in the analysis DB and `N/A` in text; one warning per metric |
| A denominator is 0 for some dispatches | Those dispatches are left out of the metric's aggregate; with none left, the value is empty and shows `N/A` |
| A metric's counters weren't collected | The value is marked not collected, and the report leaves its table out, as today for blocks that weren't profiled |
| `-b` leaves out metrics that a page needs | The page isn't written; the end of the run says which page and why |
| Two `-p` paths end in the same two directory names | An error naming the path, as today |
| The output directory exists and isn't empty | An error before any calculation |
| Writing an output fails | An error naming the output directory, which stays in place |

## Testing

- **Unit tests**, added with the code they test:
  - the grouped aggregation functions against today's scalar functions, per group, including NaN,
    one-row groups and overlapping groups;
  - division by zero in a row-level and in an aggregated position;
  - `filter_workload` with valid and unknown ids, `-b` tokens, and the same kept kernels for the
    counter rows and the PC samples;
  - the new tables, columns, views and JSON versions, the schema snapshot, the 2.6.0 queries, and
    `PRAGMA foreign_key_check`;
  - the read layer returns the same dataframes that the evaluation stage built.
- **Integration tests**, on every architecture under `tests/workloads/`:
  - every committed workload analyzes, as `test_analyze_workloads.py` checks today;
  - from PR 4 on, every CLI value equals its analysis DB value;
  - from PR 6 on, a `-b` run holds values only for the selected metrics, and they equal the values
    of a full run;
  - from PR 8 on, the HTML pages show the analysis DB values, and a report rendered from a saved
    analysis DB equals the run's `report.txt`;
  - from PR 9 on, a read-only workload directory stays unchanged.
- **In every PR description:**
  - the benchmark of PR 1 against the PR before it;
  - the output comparison of PR 1 against the PR before it. It is identical for a `refactor` PR,
    and differs only as listed for a `fix` or `feat` PR.

## PR plan

There are three stacks on `rocprofiler-compute-develop`, one per phase of the HLD. Each PR merges on
its own and leaves analyze working. A PR that changes what users see updates its docs, skills and
CHANGELOG entry in its last commit.

### Phase 1 (AIPROFCOMP-1094): one linear pipeline, same output

1. test(rocprofiler-compute): Add an analyze benchmark and output comparison
    - Changes:
      - `tools/benchmark_analyze.py` builds a workload with many kernels from a committed one,
        without a GPU, and times `analyze` commands.
      - `tools/generate_metric_health_report.py` compares the CLI output and the analysis DB of two
        runs, value by value.
    - Depends on: none
    - Tests: unit tests for the workload builder and for a comparison with one known difference;
      the PR shows the baseline on every architecture under `tests/workloads/`.
2. refactor(rocprofiler-compute): Read inputs once and filter in one place
    - Changes:
      - `Workload` holds the inputs, read once;
      - `filter_workload` makes every dispatch and metric selection with today's checks and
        ranking, and writes nothing back to `Workload` or `args`;
      - `--operator` goes through `Selection.extra_dispatches`.
    - Depends on: PR 1
    - Tests: unit tests for `filter_workload`; output comparison identical; benchmark not slower,
      with reading and set-up timed on their own, since they are most of a `-b` run.
3. refactor(rocprofiler-compute): Evaluate each formula once for every kernel
    - Changes:
      - grouped evaluation over dispatch groups, with each formula compiled once;
      - the per-kernel tables, Percent of Peak, the roofline limiter and the membw guidance
        computed once;
      - the roofline's and the memory chart's own passes removed.
    - Depends on: PR 2
    - Tests: unit tests per aggregation function and for overlapping groups; a count of formulas
      without an aggregate per architecture; output comparison identical; benchmark shows the
      `stdout` run faster.

### Phase 2 (AIPROFCOMP-1095): one calculation fills the analysis DB

4. fix(rocprofiler-compute): Fill the analysis DB from the evaluation stage
    - Changes: the analysis DB backend uses the evaluation stage and writes in bulk. Its own
      evaluator, built-in variables, Percent of Peak and dual-issue check are deleted (D1, D3, D4,
      D5).
    - Depends on: PR 3
    - Tests: a new integration test that every CLI value equals its analysis DB value; benchmark
      shows the `db` run near the `stdout` run.
5. fix(rocprofiler-compute): Calculate unrounded values and handle division by zero once
    - Changes:
      - formulas lose `ROUND()`; each (library id, statistic) is evaluated once; renderers round;
      - one rule for division by zero; `if ... else` leaves the formula language and the two
        guarded formulas.
    - Depends on: PR 4
    - Tests: unit tests for division by zero; the PR lists the values that change, per
      architecture, from the output comparison.
6. fix(rocprofiler-compute): Apply every selection to every output
    - Changes:
      - unknown ids are errors in every backend (D2);
      - PC samples go through the same filters (D8);
      - kernels with the same total duration are ranked by name;
      - pages whose metrics aren't selected aren't written, which fixes the roofline HTML with
        zeroed points;
      - docs for `-b` and PC sampling.
    - Depends on: PR 5
    - Tests: integration tests with `-b 2`, `-b 16`, unknown ids and several `-k`.

### Phase 3 (AIPROFCOMP-1096): every output from the analysis DB, in one directory

7. feat(rocprofiler-compute): Store every result in the analysis DB and read it back
    - Changes:
      - schema 2.7.0 as listed above, with the report layout, the version policy, the snapshot
        test and the schema diagrams (D6, D7, D9);
      - the read layer with its grouping registry;
      - the CHANGELOG entry for the contents that change.
    - Depends on: PR 6
    - Tests: schema, compatibility, view and fixture DB tests; `compute_kernel_roofline_data`
      equals the 402 values; the read layer returns the dataframes that the evaluation stage built.
    - Before merge: share a sample analysis DB and the list of content changes with the Optiq team.
8. refactor(rocprofiler-compute): Render every output from the analysis DB
    - Changes: the CLI report, `report.txt`, the roofline HTML and the memory chart HTML read the
      read layer. `Workload.dfs` as results, `membw_result`, `roofline_metrics` and `KernelTables`
      are deleted.
    - Depends on: PR 7
    - Tests: output comparison identical; a report rendered from a saved analysis DB; `test_tty.py`,
      roofline and memory chart tests.
9. feat(rocprofiler-compute): Write every analyze output into one directory
    - Changes:
      - the output directory, with Abhinab Paul Choudhury as co-author for the resolution from
        #14648;
      - every run writes every output there, and nothing into the workload directory, which
        delivers the analyze half of AIPROFCOMP-787;
      - `--output-format` is deprecated;
      - docs, skills, and the CHANGELOG with the HLD's migration table.
    - Depends on: PR 8
    - Tests: the output directory layout, a read-only workload directory, the deprecation warning.

## Open questions

- **Row key:** AIPROFCOMP-1079 removes positional metric ids. The text of `row_key` follows its
  decision on how a report row is named once those ids are gone.
