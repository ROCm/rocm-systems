# HLD: One calculation and one output directory for analyze

**JIRA:** AIPROFCOMP-874 (epic AIPROFCOMP-867)

## System Context

Profile mode runs an application and records hardware counter values for every kernel
dispatch. A dispatch is one launch of a GPU kernel, so a workload that launches kernel A 100
times has 100 dispatches of A. Profile mode writes these counter values, the system info
(`sysinfo.csv`), and the measured peak rates of the roofline benchmark (`roofline.csv`) into
the workload directory.

`rocprof-compute analyze` reads the workload directory and turns the counter values into
metrics in three stages: the filter stage, the evaluation stage and the display stage.

```mermaid
flowchart LR
    subgraph PROFILE["Profile mode: rocprof-compute profile"]
        POPT["profile option<br/>• --set compute_thruput_util"] --> APP["run the application<br/>• read GPU counters<br/>• at every dispatch"] --> WL[("workload directory<br/>• counter rows<br/>• profiling config<br/>• sysinfo.csv<br/>• roofline.csv<br/>• PC samples")]
    end

    subgraph ANALYZE["Analyze mode: rocprof-compute analyze"]
        S1["filter stage<br/>• counter rows"] --> S2["evaluation stage<br/>• for the workload<br/>• for each kernel"] --> RES[("results<br/>• metric values<br/>• top kernels<br/>• roofline points")] --> S3["display stage<br/>• panels<br/>• tables"]
    end

    WL -->|counter rows| S1
    WL -->|config, system info, peaks| S2
    WL -->|PC samples| RES
    ROWS["which dispatches<br/>• -k 0<br/>• --gpu-id 1"] --> S1
    MET["which metrics<br/>• -b 2"] --> S2
    MET --> S3
    LIB["metric library<br/>• one formula per metric"] --> S2
    VIEWS["views<br/>• panels and tables"] --> S3
```

### Each output format grew its own calculation

Analyze gained its output formats one at a time, and each format brought its own code path:

- Version 3.3.0 replaced `-o` with `--output-format`. Its `csv` value replaced `--save-dfs`, which
  saved the tables of the CLI report. Its `db` value added an SQLite analysis DB with a
  calculation of its own.
- Version 3.7.0 moved `csv` onto the analysis DB path, so `csv` now writes the analysis DB as
  CSV files.

ROCm Optiq is a separate application that reads only the analysis DB. New features went into
the path that needed them. The CLI report got most of them. The analysis DB got a feature when
Optiq needed it. Nothing makes the two paths agree, so they drifted apart.

Today analyze has two backends, and `--output-format` chooses one of them. Both backends run
the three stages above, but each with its own code:

```mermaid
flowchart LR
    IN[("inputs<br/>• counter rows<br/>• sysinfo.csv<br/>• roofline.csv<br/>• PC samples")]
    SW{"--output-format"}

    subgraph CALC1["CLI backend: stdout, txt"]
        F1["filter stage<br/>• ids checked<br/>• idle-GPU guard"] --> E1["evaluation stage<br/>• workload only"] --> X1["extra results<br/>• Percent of Peak<br/>• memory bandwidth guidance<br/>• top-kernel percentage"]
        R1["roofline pass<br/>• each kernel again<br/>• ceilings"]
    end
    DF[("report tables<br/>• values<br/>• report layout")]

    subgraph CALC2["Analysis DB backend: db, csv"]
        F2["filter stage<br/>• dispatch ids not checked"] --> E2["evaluation stage<br/>• workload<br/>• each kernel"] --> X2["extra results<br/>• part of the peaks<br/>• roofline points"]
    end
    MDB[("in-memory analysis DB<br/>• values<br/>• memory chart layout")]

    subgraph OUT["Outputs"]
        CLIO["CLI output"]
        TXT["name.txt"]
        RH["roofline HTML<br/>• workload directory"]
        SCR["top-kernel CSVs<br/>• workload directory"]
        DBF["name.db"]
        CSV["CSV files"]
    end

    IN --> SW
    SW -->|stdout, txt| CALC1
    SW -->|db, csv| CALC2
    X1 --> DF
    X2 --> MDB
    DF -->|stdout| CLIO
    DF -->|txt| TXT
    DF --> SCR
    R1 --> RH
    MDB -->|db| DBF
    MDB -->|csv| CSV
```

The two backends hold different results and different layout information:

| | CLI backend | Analysis DB backend |
|---|---|---|
| Output formats | `stdout`: CLI output. `txt`: `<name>.txt` | `db`: `<name>.db`. `csv`: the analysis DB as CSV files in `<name>/` |
| `<name>` | `--output-name`, or `rocprof_compute_<random id>` | the same |
| Metric values | For the workload, and for each kernel only in the roofline section | For each kernel and for the workload |
| Peaks from `roofline.csv` | Every column | Part of the columns |
| Percent of Peak | Yes | No |
| Memory bandwidth guidance, top-kernel percentage | Yes | No |
| Roofline | Ceilings and kernel points, only in the roofline HTML | Kernel points in GFLOP/s, no ceilings |
| Report layout: panels and tables from the views | Yes | No |
| Memory chart layout | Yes, for the CLI chart | Since schema 2.4.0, added when Optiq asked for it |
| Files in the workload directory | Roofline HTML for one workload, and top-kernel CSVs, overwritten on each run | None |

### Prior work

Abhinab Paul Choudhury (abchoudh-amd) wrote the first HLD for this ticket (#13021), with the
divergence analysis and the run-folder idea, and a draft implementation (#14648, #14649,
#14670, AIPROFCOMP-787). This design builds on both.

## Problem statement

The drift between the two calculations causes the problems below. They are listed by priority, and the first one makes users doubt the results.

### 1. The outputs disagree

Users read results in the CLI output, in HTML pages and in Optiq. Each of them can show
values that another lacks, or behave differently for the same options.

The gaps are ordered by impact:

- **High:** users see missing or wrong values, or get no error for a mistake.
- **Medium:** a result exists in only one output.
- **Low:** the analysis DB lacks the record of how it was produced.

| ID | Priority | What differs | Effect on users |
|---|---|---|---|
| D1 | High | The analysis DB backend never stores Percent of Peak | Percent of Peak is missing from every analysis DB and CSV file. The CLI report of the gfx950 vcopy workload shows 42 of them |
| D2 | High | The analysis DB backend accepts dispatch and GPU ids that don't exist | A typo writes an empty analysis DB, with thousands of unrelated warnings and no error. The CLI backend reports the bad id, but checks GPU ids only when none of them match |
| D3 | High | The analysis DB backend treats a `--specs-correction` value as text | Metrics that use the corrected value are empty in the analysis DB. On gfx950, setting `cu_per_gpu` to its unchanged value leaves 97 more analysis DB values empty than without the option. The CLI backend applies the correction |
| D4 | High | Only the CLI backend stops on counters from an idle GPU | The analysis DB backend writes values from such counters without a warning. With one idle dispatch, 34 values changed and 18 became empty |
| D5 | High | The analysis DB backend reads only some `roofline.csv` columns, and doesn't check the file | The gfx950 MFMA F6F4 empirical peak is empty in the analysis DB. A missing column gives one error per metric instead of one clear message |
| D6 | Medium | Memory bandwidth guidance and the top-kernel percentage exist only in the CLI backend | The analysis DB and Optiq lack them |
| D7 | Medium | The analysis DB stores the raw benchmark peaks but no roofline ceilings. Its kernel points are in GFLOP/s, in a column named for FLOPs | The roofline HTML can't be drawn from the analysis DB, and Optiq has to work out the ceilings itself |
| D8 | Medium | The CLI backend's PC sampling ignores the GPU and dispatch filters, and drops the PC-sampling section when several `-k` are given. The analysis DB backend's PC sampling ignores the dispatch filter | PC samples cover dispatches that the counter values leave out |
| D9 | Low | The analysis DB doesn't record the normalization or the filters | An analysis DB can't say how its values were produced. Only unit text, such as "per second", hints at the normalization |

### 2. The stages aren't separate, and work is repeated

The three stages should run once and in order. Today they reach into each other:

- `-b` acts twice. Before the evaluation stage, it removes the tables outside the selection, so
  their formulas never run. In the display stage, some report sections, such as the
  roofline section, check `-b` again before they print.
- The filters exist in three places, and the CLI backend applies them twice. The PC samples
  skip some of them (D8).
- The roofline HTML evaluates each kernel during the display stage.
- The display stage calculates Percent of Peak again, and baseline mode changes the results
  before it shows them.

The same work also runs more than once in a single run:

- The counter files are read twice, `sysinfo.csv` four times and `roofline.csv` up to five
  times.
- Every metric formula is compiled again each time it is evaluated, and each kernel pays the
  full evaluation set-up.
- The CLI backend goes over the kernels up to three times: for the report, the roofline HTML and
  the memory chart HTML.

When an option acts in several places, each place can apply it differently, so the outputs can
disagree even inside one backend. Repeated work makes analysis slower than it needs to be.

### 3. One run can't produce every output

Getting the CLI report, an analysis DB for Optiq and the roofline HTML takes at least two runs.
Each run calculates everything again, through a different backend. `csv` and `db` exclude each
other, and neither writes an HTML page.

### 4. Output is scattered, and the workload gets modified

- Reports and analysis DBs land in the current directory. HTML pages and the top-kernel CSVs
  land in the workload directory.
- Analyze overwrites the files in the workload directory on every run. A read-only or shared
  workload breaks, and two analyses of one workload overwrite each other's HTML.

### 5. Each new output adds its own path

Outputs that came later didn't join either backend:

- The roofline HTML evaluates each kernel again, in a second pass.
- The memory chart HTML, in review, adds a third pass over each kernel.
- Operator reports (`--list-operators`, `--operator`) read the ML API trace directly. They work
  only with `stdout`, and their results reach neither a report file nor the analysis DB.

Each new path is one more place where results can differ, and one more output that Optiq can't
show.

## Requirements

### Functional

| ID | Requirement | Solves |
|---|---|---|
| FR-1 | Every run calculates once, into an in-memory analysis DB, and every output is rendered from that analysis DB alone. | 1, 5 |
| FR-2 | After the evaluation stage, the analysis DB is the only holder of results. Renderers calculate no values; they only format them. | 1, 2 |
| FR-3 | The analysis DB holds everything that any output shows, including the report layout, and the run options that produced it. | 1 |
| FR-4 | Unknown filter ids and counters from an idle GPU stop the run with an error. | 1 |
| FR-5 | The stages run once and in order. Each stage reads only the inputs and the result of the stage before it, and changes neither. | 2 |
| FR-6 | Each analyze option that selects data or changes values acts at one stage only, so every output sees the same effect of it. | 2 |
| FR-7 | Each piece of work happens once per run: each input file is read once, each formula is compiled once, each value is calculated once, and each filter is applied once. | 2 |
| FR-8 | Each rule, such as a filter, the kernel ranking, the peaks or Percent of Peak, has one implementation. | 1, 2 |
| FR-9 | `-b` selects the metrics that every output holds. An output that needs metrics outside the selection isn't written, and the run says why. | 2 |
| FR-10 | Every run writes every output: the CLI output, `report.txt`, the CSV files, the analysis DB, and the HTML pages when their data exists. | 3 |
| FR-11 | Every file goes into one output directory, new or empty, which `--output-name` names and may give as a path. | 4 |
| FR-12 | Analyze never writes into a workload directory, and never changes an existing file. | 4 |
| FR-13 | `--output-format` stays for one release as a deprecated option without effect. | 3 |

### Non-functional

| ID | Requirement |
|---|---|
| NFR-1 | Analysis DB schema changes are additive, so Optiq keeps reading new analysis DBs. |
| NFR-2 | The report layout in the analysis DB has its own format version. |
| NFR-3 | `report.txt` matches today's `stdout` report, except for the changes listed under [Divergence rulings and other visible changes](#divergence-rulings-and-other-visible-changes). |
| NFR-4 | Nothing is written until validation and calculation finish. |
| NFR-5 | A new feature, such as operator reports, joins through the same three points: a dispatch selection in the filter stage, dispatch groups in the evaluation stage, and its own analysis DB tables. No existing table or stage changes. |
| NFR-6 | A run that writes every output takes no longer than today's run of the same command with `--output-format stdout`. Each phase measures this on the benchmark workloads. |

### Non-goals

- Operator reports. They keep reading the ML API trace and printing to the CLI output, as
  today. Adding them to the analysis DB is the end goal, and NFR-5 keeps that open.
- Per-kernel folders, and new names for `--dispatch`, `-b` and the short options. AIPROFCOMP-920,
  AIPROFCOMP-964 and AIPROFCOMP-1013 cover these.
- Profile mode output options.
- Re-rendering a report from a saved analysis DB. The design makes it possible, but doesn't add
  a command for it.

## Design

### The analysis DB is the common parent

One evaluator calculates every selected metric once for the workload and once for each
filtered kernel. Its results, and the report layout of the workload's architecture, fill the in-memory
analysis DB. Every output reads only the analysis DB:

- the report renderer (the CLI output and `report.txt`);
- the roofline and memory chart HTML renderers;
- the CSV writer and the analysis DB file writer.

`-b` selects metrics in the filter stage. Display options, such as `--debug-table-decimal` and
`--time-unit`, apply only while rendering, and only renderers round values. The diagram has the
same columns as the diagram of today's backends:

```mermaid
flowchart LR
    IN[("inputs<br/>• counter rows<br/>• sysinfo.csv<br/>• roofline.csv<br/>• PC samples")]
    VIEWS["views<br/>• panels and tables"]

    subgraph CALC["One calculation"]
        F["filter stage<br/>• dispatches and metrics<br/>• ids checked<br/>• idle-GPU guard"] --> E["evaluation stage<br/>• workload<br/>• each kernel"] --> X["extra results<br/>• Percent of Peak<br/>• memory bandwidth guidance<br/>• roofline ceilings and points"]
    end
    MDB[("in-memory analysis DB<br/>• values<br/>• report layout<br/>• memory chart layout")]

    subgraph OUT["Outputs, in the output directory"]
        CLIO["CLI output"]
        TXT["report.txt"]
        RH["roofline HTML"]
        MH["memory chart HTML"]
        DBF["analysis.db"]
        CSV["CSV files"]
    end

    IN --> CALC
    X --> MDB
    VIEWS --> MDB
    MDB --> CLIO & TXT & RH & MH & DBF & CSV
```

What each renderer reads from the analysis DB:

| Renderer | Data |
|---|---|
| Report (CLI output, `report.txt`) | report layout, metric definitions, workload metric values, kernels and top stats, memory bandwidth guidance, system info, PC-sampling results |
| Roofline HTML | roofline ceilings and kernel points, kernels |
| Memory chart HTML | memory chart layout, workload and kernel metric values, memory bandwidth guidance |
| CSV writer | every analysis DB view |
| Analysis DB file writer | everything |

### Decisions

| Decision | Why | Alternative considered |
|---|---|---|
| Keep the CLI backend's evaluator, and evaluate it for every kernel | It is the evaluator that users see in the CLI report. It already types system info, reads every peak, calculates Percent of Peak and stops on an idle GPU (D1, D3, D4, D5). | The analysis DB backend's evaluator, which would need each of those fixes. |
| Every output reads only the analysis DB | An output can't show a value that the analysis DB lacks, so Optiq always gets what the HTML and the CLI report show. | Rendering the CLI report and HTML from in-memory results and writing the analysis DB alongside. A test would then have to catch every value that skips the analysis DB. |
| Store the resolved report layout | An analysis DB alone then reproduces `report.txt`, and Optiq can draw the same tables as the CLI output. The memory chart layout set this precedent and removed Optiq's own copy. | Reading the layout from the views of the running tool. An analysis DB would then depend on the tool version that reads it. |
| The layout is resolved per workload, with its own format version | The view files are still changing in Phase B. A resolved layout (panels, tables, rows by the key of their metric definition, headers, rounding) hides how the views are written, and its version tells readers when the format changes. | Storing the raw view files, which ties readers to the view syntax. |
| `--output-name` names the directory and accepts a path | One option places all output. Analyze's `-d` and `-n` already mean `--dispatch` and `--normal-unit`, so a separate directory option would need a long-only name. | A separate parent-directory option, as in profile mode. |
| An existing, non-empty directory is an error | A rerun can't overwrite or mix with earlier results, and analyze needs no cleanup step. | Overwriting with an `--overwrite` option, which needs rules for deleting old files safely. |
| Default name with a timestamp | Runs sort by time. A numeric suffix keeps two runs in the same second apart. | Today's random id, which says nothing about the run. |
| Evaluate every selected metric for every kernel on every run | Every output then has every result. Reading each input once, compiling each formula once, setting up evaluation once for all kernels and writing in bulk save time. That time must cover the per-kernel values (NFR-6), and the benchmark measures both. | Evaluating per kernel only the tables that a page shows, as today, which keeps separate passes. |
| `-b` selects metrics in the filter stage, for every output | Users, the docs and the skills use `-b` to focus on one block. Every output then holds the same metrics, and a narrow selection runs faster. | Hiding blocks only in the CLI output, which makes every file hold metrics outside the selection. |
| A page that needs metrics outside the `-b` selection isn't written | `-b` keeps one meaning in every output, and the run names the pages it skipped. | Evaluating the page's metrics anyway, so the analysis DB would hold metrics outside the selection. |
| A division by zero is handled by one rule in the evaluation stage, not in formulas | A dispatch with a zero denominator has no value, and aggregates skip it. Every metric then treats the case the same way. Today the only two guarded formulas show 0 for a channel without atomics, while their unguarded siblings show `N/A`. | Letting each formula guard its own denominator with `if ... else`, as today. |
| Values are stored unrounded, and only renderers round | A metric shown in several rows has one value, and each reader chooses its precision. | Storing each row's rounded value, as today, which stores one metric at several precisions. |
| Deprecate `--output-format` for one release | Scripts keep working while they migrate, as with the profile `--path` option. | Removing it at once, which breaks every script that passes it. |

### Adding a feature to the flow

A new feature joins through the same three points as the existing outputs (NFR-5). Operator
reports are the next one:

| Point | What operator reports add |
|---|---|
| Filter stage | A dispatch selection. `--operator` already selects dispatches this way |
| Evaluation stage | One dispatch group per operator. Groups may overlap, because a parent operator includes its children's dispatches |
| Analysis DB | Their own tables: operators with a parent link, the operator of each dispatch, and values with the same shape as kernel values |
| Display stage | An operator section in the CLI output and `report.txt`, read from the analysis DB |

No existing table or stage changes. The LLD writes down the table pattern that a new grouping
follows.

### Option stages

Each option that selects data or changes values acts at exactly one stage (FR-6):

| Stage | Options | What the options act on |
|---|---|---|
| Filter | `-k`, `--gpu-id`, `--dispatch` | The counter rows and the PC samples alike. PC samples aren't linked to dispatches today, so `--dispatch` doesn't apply to them yet |
| Filter | `--operator` | The dispatches of the matching operators, through the same dispatch selection |
| Filter | `-b`, and its short forms `--speed-of-light`, `--memory-chart` and `--roofline` | Which metrics are evaluated, for every output |
| Evaluation | the normalization unit (`-n`), `--specs-correction` | Every formula, and the system info that formulas read. The analysis DB records the values of these options |
| Display | `--debug-table-decimal`, `--time-unit`, `--max-stat-num`, `--pc-sampling-rows` | The CLI output and `report.txt` |

Options that only print, such as `--list-stats`, `--list-metrics` and `--list-operators`, run no
stage and write no output.

### Metrics without collected counters

Profile mode's `--set` and `-b` still decide which counters exist. Analyze can't evaluate a
metric whose counters weren't collected. The analysis DB marks such a value as not collected,
and a metric that `-b` left out as not selected.
A metric that has its counters but no value, for example after a division by zero, stays empty.
The outputs can then tell "not profiled" apart from "no value". The report leaves out the
tables of metrics that weren't collected, as it does today for blocks that weren't profiled.

### Report layout in the analysis DB

The workload table gets one JSON column with the resolved report layout of the workload's
architecture and its format version, as for the memory chart layout. The layout lists the
panels and tables in report order. Each table has its title and column headers, and each row
has the key of its metric definition and its rounding. Each value names its metric by the stable metric library id,
which doesn't change between versions the way positional ids do.

- Rules that depend on values, such as hiding empty rows, run while rendering.
- With several `-p`, each workload stores its own layout. The comparison report uses the first
  workload's layout, as the CLI backend does today.
- The layout of one architecture holds about as much data as its view files, which are 26 KB of
  YAML for gfx942. The size of the JSON is measured when it is built.

### Analysis DB changes

All changes are additive (NFR-1). Phase B already moves the schema to 2.6.0, and adds the metric
library id of each stored value. These changes move it to 2.7.0.

| Change | Requirement |
|---|---|
| The statistic of each stored value, next to the metric library id that Phase B adds | FR-3 |
| Report layout column with its format version | FR-3, NFR-2 |
| Every dispatch that passes the GPU and dispatch filters, with its PID and whether `-k` selected it. The top-kernel rank and percentage are derived from these rows, in a view that the CSV writer exports | FR-3 |
| Roofline ceiling table, and each kernel's limiter | FR-2, FR-3 |
| Roofline points stored as ordinary metric values, in base units | FR-3 |
| Memory bandwidth guidance state, per workload and per kernel | FR-3 |
| Percent of Peak values, and every value unrounded | FR-2 |
| Not-collected and not-selected marks | FR-3, FR-9 |
| The run options of each workload: filters, `-b`, normalization unit and specs correction | FR-3 |
| A written version policy, and a test that fails when the shape changes without a version change | NFR-1 |

### Divergence rulings and other visible changes

| ID | Ruling | Visible change |
|---|---|---|
| D1, D3, D5 | One evaluator, typed system info, every `roofline.csv` column validated and read | The analysis DB and the CSV files gain Percent of Peak and the missing peaks |
| D2 | Unknown `-k`, GPU and dispatch ids are errors, reported before any calculation | A typo is an error instead of an empty analysis DB |
| D4 | The idle-GPU guard stops every run, before the output directory is created | No output is written from an idle GPU |
| D6 | Memory bandwidth guidance is stored, and the top-kernel percentage is derived from the stored dispatches | The analysis DB gains them |
| D7 | Ceilings, points in base units and each kernel's limiter stored | The roofline HTML is drawn from the analysis DB, for every workload |
| D8 | PC samples go through the same kernel and GPU filters as the counter rows, for every `-k` | Several `-k` give a PC-sampling result for each kernel |
| D9 | The run options of each workload are recorded | The analysis DB says how its values were produced |
| Rounding | Values are stored unrounded, and Percent of Peak is calculated from unrounded values | Some values differ from today in the last shown digit |
| Division by zero | One rule for every formula, as in Decisions | Dispatches with a zero denominator no longer make a whole metric `N/A`; the guarded atomic latency of gfx908 and gfx942 shows `N/A` instead of 0 |
| Kernel ranking | Kernels with the same total duration are ranked by name | `-k` ids are stable when two kernels tie |

### Output directory

Without `--output-name`, the directory is `rocprof_compute_<YYYYMMDD_HHMMSS>` in the current
directory, with `_1`, `_2` and so on appended if that name exists. An existing, non-empty
directory is an error. Runs that only print, such as `--list-stats` and `--list-metrics`,
create no directory.

```text
<output-name>/
├── analysis.db                 every workload of the run
├── report.txt                  full report of the selected metrics; comparison report with several -p
├── kernel.csv, kernel_metric.csv, workload_metric.csv, ...
│                               one CSV file per analysis DB view, as csv output today
├── per_kernel_pc_sampling/     PC-sampling ISA and source CSVs, when sampled
├── roofline.html               roofline_<workload>.html for each -p with several -p
└── memory_chart.html           memory_chart_<workload>.html for each -p with several -p
```

Migration for existing scripts:

| Today | After |
|---|---|
| `analyze -p wl` prints the CLI report | Prints the same CLI report, and writes `./rocprof_compute_<timestamp>/` |
| `--output-format txt --output-name X` writes `./X.txt` | `--output-name X` writes `./X/report.txt` |
| `--output-format db --output-name X` writes `./X.db` | `--output-name X` writes `./X/analysis.db` |
| `--output-format csv --output-name X` writes `./X/*.csv` | `--output-name X` writes the same files in `./X/` |
| Roofline HTML in the workload directory | `<output-name>/roofline.html` |
| Top-kernel and dispatch CSVs in the workload directory | `<output-name>/top_kernel.csv` and `<output-name>/dispatch.csv` |
| `-b 2` writes a roofline HTML with every point at 0 | `-b` narrows every output; pages that need other metrics aren't written, and the run says so |
| A rerun with the same `--output-name` writes beside the old files | Error; choose a new name |

## Implementation phases

Implementation starts after Phase B of the analysis config redesign lands, because Phase B
changes how both backends read metrics.

1. **One linear pipeline, same output.** Each input is read once, one filter stage makes every
   selection, and one grouped evaluation gives every kernel's and the workload's values. The
   roofline and the memory chart stop evaluating on their own.
   - *User value:* analysis is faster, with the same output; this makes room for NFR-6.
2. **One calculation fills the analysis DB.** The analysis DB backend uses the same evaluation.
   Values are unrounded, division by zero follows one rule, and every selection applies to every
   output.
   - *User value:* `csv` and `db` output agrees with the CLI report (D1 to D5, D8), and `-b` means
     the same in every output.
3. **Every output from the analysis DB, in one directory.** The analysis DB stores every result
   and the report layout (D6, D7, D9). Every renderer reads it, and every run writes every
   output into one directory. `--output-format` is deprecated.
   - *User value:* the CLI output, the HTML pages and Optiq can't disagree, one run gives every
     output in one known place, and workloads stay unchanged.

## Validation, security and debuggability

### Validation

| Check | Pass criteria | Type |
|---|---|---|
| Outputs agree | On the committed workloads of every architecture, every value in `report.txt`, the CSV files and both HTML pages equals its analysis DB value after rounding | integration |
| Render from an analysis DB file | The report rendered from a saved analysis DB equals the run's `report.txt` | unit |
| Report unchanged | `report.txt` differs from today's `stdout` report only as listed under the divergence rulings and other visible changes | integration |
| Option stages | A `-b` run's outputs hold values only for the selected metrics, and they equal the values of a full run. The kernel and GPU filters remove the same kernels from the counter rows and the PC samples | integration |
| Divergence rulings | One test per ruling, for example Percent of Peak present for every metric with a peak | unit |
| Output directory | Default name, path names, missing parent directories, an error for an existing non-empty directory, no directory for print-only runs | unit + CLI |
| Workload untouched | A read-only workload analyzes successfully, and its files are unchanged afterwards | integration |
| Schema and layout versions | Schema 2.7.0; 2.6.0 queries on existing tables and views still work; layout version stored; schema diagrams regenerated | unit |
| Deprecation | `--output-format` warns and has no effect | CLI |
| Evaluation time | On the benchmark workloads, each PR is no slower than the PR before it, and each phase meets NFR-6 | benchmark |

### Security

- Analyze writes only into its output directory, and changes no existing file.
- Workload directories are only read.

### Debuggability

- The metadata records the tool and schema versions. Each workload records its run options and
  its layout version.
- The last line of the run prints the absolute output directory.
- A failed write names the output directory and leaves it in place.

## Open questions

- **Optiq:** Optiq needs to read the new tables and the report layout. Older Optiq builds keep
  working, because the changes are additive.
- **`-b` after AIPROFCOMP-964 and AIPROFCOMP-1013:** these tickets may rename `-b` and decide how
  pages show a partial selection. The rule that `-b` selects metrics for every output stays.
- **Dispatch filter for PC samples:** the analysis DB doesn't link PC samples to dispatches
  today. Linking them would let `--dispatch` apply to PC samples too, if the sample data holds
  the dispatch.
