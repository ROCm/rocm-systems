# Phase B -- Display / View (Stages 5-8)

Parent: [LLD index](lld-index.md)

Stage dependencies: [Stage dependencies and parallelism](lld-index.md#stage-dependencies-and-parallelism).


## Stage 5 -- Layer 3 schema

Package `src/rocprof_compute_soc/metric_views/`: the view files of each arch, `loader.py`,
which reads them, and `analysis_views.py`, which turns them into panel configs.
A view is one panel of one arch; it holds metric ids and how each row is shown, never a
formula, unit, peak or description.

View fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `view` | str | yes | View title, e.g. `"Compute Units - Compute Pipeline"` |
| `alias` | str | no | The panel's `-b` alias, e.g. `cu_pipe` |
| `tables` | list | yes | The panel's tables, in order |

The panel ID comes from the file name (`1100_compute_units_compute_pipeline.yaml` is
panel 1100). The top stats and system info panels are built-in views defined in
`metric_views/loader.py`, not files.

Table fields: `title`, `header` (ordered column names), and optionally `render`
(`metric_table` by default, `raw_csv_table`), `placeholder_range`,
`source`, `columnwise`, and `metrics` (the rows of a metric table). A table has no ID or
CLI style field: its ID is its position in the panel, and the CLI derives its style from
its header and panel.

Row fields:

| Field | Type | Required | Notes |
|---|---|---|---|
| `metric` | str | one of `metric`, `columns` | Metric library id |
| `columns` | dict[str, str] | one of `metric`, `columns` | Column -> metric id, for per-channel rows |
| `label` | str | with `columns` | Display name where it differs from the metric's `name` |
| `round` | int | no | Decimal places the main column rounds to |
| `peak` | `empirical` | no | Show the metric's `peak_empirical` instead of its `peak` |
| `pct_of_peak` | bool | no | `false` to show no percent of peak |
| `values` | dict[str, str] | no | Literal values of typed columns such as `xfer` and `coherency` |

### Validation

A view file name without a panel id, or a metric id that the arch's library lacks, fails
when analyze reads the views. `tools/validate_metric_library.py` checks that a view of
the arch shows each library metric.


## Stage 6 -- Layer 3 reader

`load_views(arch)` reads `metric_views/<arch>/*.yaml` (the arch's metric library arch, e.g.
`gfx115x` for gfx1151) in file name order.
`views_to_panel_configs(views, metrics, collectables)` translates them into the
`OrderedDict[int, dict]` that `build_dfs()` consumes:

- Panel IDs from the file names, table IDs from the table's position in the panel, and a
  row's numeric id from its position in the table.
- Row name: the `label`, else the metric's `name`.
- Main column: the metric's `formula`, wrapped in `ROUND()` when the row asks; `min`,
  `max` and `std dev`: `MIN`/`MAX`/`STD` of the formula per kernel (each `SUM(x)` and
  `AVG(x)` becomes `(x)`, and a collectable with a
  [`<name>_per_dispatch` collectable](../../../src/rocprof_compute_soc/metric_library/README.md#collectables) reads that one).
- `unit`, `peak` (or `peak_empirical`) and the panel's descriptions from the metric.


## Stage 7 -- View file authoring

### Directory

```
src/rocprof_compute_soc/metric_views/
  gfx908/  gfx90a/  gfx942/  gfx950/  gfx115x/  gfx120x/  gfx1250/
    0200_system_speed_of_light.yaml
    ...                       # one file per panel file of the arch
```

Each metric library arch has its own directory with one view per panel file. Views
are per arch rather than shared files with per-row arch filters: each view mirrors one
panel file of its arch (see the constraint below), the archs' libraries and panels
differ, and one directory shows everything an arch displays without merging files.

### Constraint: preserve current panel structure in Stage 7

Per reviewer feedback: the Stage 7 migration preserves the current panel structure,
grouping, and ordering: the same panels, tables, headers and rows in order. Rows that
show no equation are left out. Values, units, peaks and descriptions come from the
metric library, so they can differ from the panel files' own texts.

### View consolidation (post Stage 7, requires customer approval)

After Stage 7 validates the 1:1 migration, the view layer should be tightened. The
current 18 CDNA panels were inherited from the original tool design without formal
requirements -- there is no evidence that customers use or need all of them.

**Principle:** Views that lack customer evidence of usage should be cut. Views that
customers do use should be refined in collaboration with them. The goal is fewer,
more purposeful views -- not a 1:1 carry-forward of legacy structure.

**Process:**

1. After Stage 7 completes, gather customer input on which views they actively use
   and what workflows they support.
2. Propose a reduced view set based on that input.
3. Each view change is a separate PR requiring customer sign-off.

### Example view file

```yaml
# metric_views/gfx942/1100_compute_units_compute_pipeline.yaml
view: Compute Units - Compute Pipeline
alias: cu_pipe
tables:
- title: Compute Speed-of-Light
  header:
    metric: Metric
    value: Avg
    unit: Unit
    peak: Peak
    pct_of_peak: Percent of Peak
  metrics:
  - metric: compute.valu_flops
  - metric: compute.mfma_flops_f8
  - metric: compute.mfma_flops_bf16
- title: Pipeline Statistics
  header:
    metric: Metric
    avg: Avg
    min: Min
    max: Max
    unit: Unit
  metrics:
  - metric: compute.ipc
  - metric: compute.ipc_issued
```

View files contain no formulas, units, peaks, or descriptions -- those live in Layer 2.
The view declares which metrics to show, in what order, and how to render them.


## Stage 8 -- Cutover

Stage 8 lands as one stack ([#17682](https://github.com/ROCm/rocm-systems/stack/17682)):

1. Analyze, profile and the tools read the views and the metric library, and the panel
   files and their tooling are removed
   ([#15060](https://github.com/ROCm/rocm-systems/pull/15060),
   [#16268](https://github.com/ROCm/rocm-systems/pull/16268),
   [#15923](https://github.com/ROCm/rocm-systems/pull/15923),
   [#15924](https://github.com/ROCm/rocm-systems/pull/15924)). Numeric `-b` and `--set`
   ids select the metrics of the views by position.
2. `-b` takes string metric ids, with a deprecation warning for numeric ids
   ([#15265](https://github.com/ROCm/rocm-systems/pull/15265)), and `--set` reads the
   library sets ([#15266](https://github.com/ROCm/rocm-systems/pull/15266)).

### Modifications

Analyze, its listings, the memory chart, the `-b` panel aliases and profile's counter
selection read the views, with each metric from the metric library:

| Reader | Where | Source |
|---|---|---|
| Analyze panel configs | `generate_configs()`, `rocprof_compute_analyze/analysis_base.py` | `arch_panel_configs()`, `metric_views/analysis_views.py`: `views_to_panel_configs()` of the arch's views |
| `--list-metrics` | `_build_arch_metric_details()`, `rocprof_compute_base.py` | `arch_panel_configs()` |
| Memory chart | The memory chart panel of the analyze panel configs, `utils/tty.py` | `arch_panel_configs()` |
| `-b` panel aliases (analyze, profile, `--list-metrics`, `--list-blocks`) | `get_arch_panel_id_to_alias()`, `utils/utils_common.py` | The `alias` of each view |
| Profile counters (no filter, `-b`, `--set`) and metric-aware counter grouping | `detect_counters()` and `_default_metric_ids()`, `rocprof_compute_soc/soc_base.py` | The metric ids that the selection shows (`load_views()` and `view_metric_ids()`, `metric_views/loader.py`), with their counters from `MetricLibrary.get_counters_for_metrics()` |
| Collectables and built-in variables | `Collectables.of_arch()`, `rocprof_compute_soc/metric_library/loader.py` | The formulas of `MetricLibrary.collectables` |
| Counter grouping inspector, membw tree spec check | `tools/` | The metrics of the views (`load_views()`, `metric_views/loader.py`) and the metric library |
| Metric health report | `tools/` | `arch_panel_configs()` |

A numeric `-b` id or numeric set id selects the row at that position in the views, the
id analyze shows.

**No fallback release:** the cutover release makes the new path the only path and removes
the old one: `analysis_configs/` (the panel files, the config templates and
`collectables/`), `load_panel_configs()` and the tooling listed below
([cutover timeline](lld-index.md#cutover-timeline)).

**`generate_configs()` in `analysis_base.py`** -- reads the panel configs from the views
through `arch_panel_configs()` in `metric_views/analysis_views.py`:

```python
library = MetricLibrary.load(default_metric_library_dir(), arch)
views_to_panel_configs(load_views(arch), library.metrics, library.collectables)
```


**`detect_counters()` in `soc_base.py`** -- turns the selection into the metric ids of
the view rows it selects and collects their counters from the metric library, so a
row's counters are its library metric's. Profile builds no panel configs and does not
import `metric_views/analysis_views.py`.

**`Collectables.of_arch()` in the metric library loader** -- returns the formulas of
`MetricLibrary.collectables`; `analysis_configs/collectables/` is removed.

**`-b` / `--filter-blocks`** (step 2) -- string metric IDs are the primary format. A
numeric ID still selects the row at its position and prints a deprecation warning that
names the row's string IDs:

```
WARNING Numeric metric id '11.2.2' is deprecated. Use 'compute.salu_util' instead.
```

`convert_metric_id_to_panel_info()` remains during the deprecation window for
backward compatibility.

### Tooling cleanup

| Tool | What changes |
|---|---|
| `validate_sets_metric_ids.py` | Checks the numeric set files against the views, and the library sets against the numeric set files, until `--set` reads the library sets; deleted with the numeric set files. `tools/validate_metric_library.py` checks the string-ID sets. |
| `verify_against_config_template.py`, `parse_config_template.py` | Deleted with the config templates. `tools/validate_metric_library.py` checks the library, and that the views show each of its metrics. |
| `metric_description_manager.py` | Reads the views and the library. It writes a staging file per arch with `plain`, `rst` and `unit` (`tools/config_management/metric_descriptions/<arch>.yaml`), and a docs file per arch with `rst` and `unit` (`docs/data/metrics/<arch>_metrics.yaml`). A dict per arch gives the docs section of each table. |
| `hash_manager.py`, `hash_checker.py`, `master_config_workflow_script.py` | `sync_metric_config.py` replaces `hash_manager.py` and `master_config_workflow_script.py`. It syncs the description files and writes `.config_hashes.json`, the MD5 hash of each library, view and description file. `hash_checker.py` (the `hash-check` pre-commit hook) compares the hashes. |
| `format_yaml.py` | Checks the metric library's equations (`formula`, `peak`, `peak_empirical`) only. |

### Validation

- Full regression: entire test suite (`ctest` + Python tests) with the new path as
  the default. Zero failures.
- Min, Max and Std Dev come from the main formula per kernel (Stage 6), so they can
  differ from the panel files' own equations.
- Output comparison (local captures, not committed): for every architecture, analyze
  text output, the listings and `detect_counters()` output of each PR are compared with
  its base ([Risk mitigation](lld-index.md#risk-mitigation-metric-value-validation)).
  Every difference is an intended change of the views or the library, reviewed in the
  PR.
- Pre-commit hooks: all pass with the new file structure.
- Documentation pipeline: the Sphinx build passes. The metric reference follows the
  views and the library: one section per view table, with the library's names and
  descriptions.


## Set display

Sets are defined in Layer 2 (see [Sets migration](lld-phase-a-metric-library.md#sets-migration)). What Layer 3 decides is how a
set's results are shown:

- **Which panels analyze shows after `profile --set`.** Today the set's numeric IDs are
  saved as `filter_blocks` and select panels. A string ID such as `compute.salu_util`
  appears in several panels (e.g. 2 and 11), so the views must decide. This is HLD OQ2.
- **What `--list-sets` prints.** Today it prints numeric IDs.

When `--set` switches to the Layer 2 sets, these display rules are in place.
