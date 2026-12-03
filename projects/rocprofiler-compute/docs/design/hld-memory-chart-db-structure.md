# HLD: Memory chart layout in the analysis database

## System Context

- `rocprof-compute analyze` draws a memory chart (panel 3) in the terminal. The chart has
  boxes, such as Compute Units, the caches, and HBM, with arrows between them. Each box
  and arrow shows a panel 3 metric.
- A JSON layout file for each GPU family (`src/memory_chart/layouts/`) states everything
  needed to draw the chart: where each box goes, which boxes sit inside others, the
  metric each box and arrow shows, which way each arrow points, and how each part is
  drawn. `src/memory_chart/README.md` documents the format.
- `analyze --output-format db` writes an SQLite analysis database. Each workload has its
  own metric definitions. Data that a reader uses all at once is stored as JSON in
  columns of the workload table, such as `sys_info_extdata` and
  `profiling_config_extdata`.
- ROCm Optiq is a separate application that reads only the database. It draws the memory
  chart from layouts built into Optiq, which find metrics by fixed `metric_id` values.

## Problem statement

- Optiq's built-in layouts use fixed `metric_id` values, such as `3.1.24`. These ids come
  from each metric's position in the panel configuration, so they change between
  rocprof-compute versions and GPU families. A database from a different
  rocprof-compute version can show one metric's value under another metric's label, so
  Optiq turned the feature off in its release.
- Optiq also has to keep its own copy of every layout in step with rocprof-compute.

## Requirements

### Functional

1. Store each workload's memory chart layout in the database, so a reader draws the
   same boxes, nesting, order, and arrows as rocprof-compute from the database alone.
2. The stored layout is the layout file with its format version. There is one memory
   chart format, and readers need no converter or parsing script.
3. Each metric in the layout has an id that finds its definition in the same database.
4. Keep the full chart when `--block` leaves out some of its metrics. Those metrics have
   no values.

### Non-functional

- Readers of the database values keep working: the change only adds a table and a
  view column. A layout reader must read format 2.0.0, in which each `metric_id` is a
  metric library id.
- Follow the existing conventions of the database.

## Design

The workload table gets one JSON column, `memory_chart_layout_extdata`. It holds the
layout file of the workload's GPU family with its format version added, or null when
the family has no layout.

- **Metrics are found by metric library id.** Each metric in the layout has its
  metric library id, such as `l2.hit_rate`. The table `metric_value_definition` gives
  each value column of a metric definition the metric library id of the metric in it.
  The views `compute_kernel_metric_view` and `compute_workload_metric_view` (exported
  as `kernel_metric.csv` and `workload_metric.csv`) show that id as
  `metric_library_id`, so a reader finds each layout metric's values and unit in the
  same database. Authors set the ids by hand. The layout format check and a unit test
  make sure that the memory chart view of each architecture shows the same metrics as
  the layout, each in one row of the view.
- **Everything is stated in the file.** Each block has its `column`, its `row` (-1 above
  the grid, 0 in it, 1 below it), its `order` in a stack of row 0, and its `parent`.
  Each arrow has its `direction`. Drawing hints are also in the file: a block's `style`
  (`panel`, or `list` for the compact compute side), whether a metric has a progress
  `bar`, and an arrow's `style` (`inline` or `stacked`). The terminal chart reads the
  same fields, so both charts always match.
- **A format version.** `LAYOUT_VERSION` in the loader follows semantic versioning, and
  `analyze` adds it to each stored layout as `version`.

### Decisions

| Decision | Why | Alternative considered |
|---|---|---|
| Store the layout file with its version | One format for the terminal chart, the database, and Optiq. Nothing to convert, and nothing to keep in step. | Converting the layout into a separate format for Optiq, which is a second format to maintain and document. |
| Metric library ids only | A metric library id names the metric, not its place in a view, so it stays the same when a view moves a metric. | Numeric row ids, such as `3.1.24`, which change when a view moves a metric. Metric names, which repeat in other panels, such as "LDS Utilization". |
| A `metric_value_definition` table | A per-channel metric row shows a different metric in each column, so the id belongs to a value column of a metric definition. One table row per value column keeps the id out of each kernel's values. | A `metric_library_id` column in each kernel and workload value, which repeats the id for every kernel. A column in the metric definition, which holds one id for all columns. |
| Rows -1, 0, and 1 | One box above the grid and one below covers every shipped layout. More rows can come with a new format version. | `above` or `below` with a host box. |
| Placement, direction, and drawing hints stated in the file | A reader draws the chart by reading fields, without working anything out from where an entry sits in the file, from units, or from categories. | Deriving them in each reader, which is what the terminal renderer did before. |
| One JSON column, not new tables | A reader uses the whole layout at once, which is what the JSON columns of the workload table are for. | Tables for blocks, block metrics, and arrows. These add table links the schema doesn't use anywhere else. |
| Named `memory_chart_layout_extdata` | Says what it holds, and follows the `*_extdata` convention. | `memory_chart_extdata`, the name Optiq's development branch reads in its older format, which an older Optiq build would misread. |
| Null when a GPU family has no layout | The column also covers a layout file that was skipped as broken. Readers then use their own fallback. | Failing the database output. |
| A semantic version kept in the loader | The layout format is a contract with readers outside rocprof-compute. One constant in the loader versions it, as `SCHEMA_VERSION` versions the database, and `analyze` adds it to each stored layout. | A version in each layout file, which can drift from the code that reads it. |
| Schema version 2.4.0 | Adding the column. The layout's `version` tracks changes to the JSON in it. | — |
| Schema version 2.6.0 and layout version 2.0.0 | The schema adds the `metric_value_definition` table and the `metric_library_id` view column. A layout `metric_id` changes its meaning from a numeric row id to a metric library id. | — |

### Out of scope

- Memory bandwidth stall notes: the database doesn't store memory bandwidth analysis
  results. Only rocprof-compute reads the layout's `stall_level`.
- How to show values (units, decimal places, colors, box sizes, where an arrow sits
  along its boxes): each reader decides.
- CSV output: the column isn't part of any view.

## Implementation phases

1. The layout format states placement, arrow direction, and drawing hints
   (#12548).
2. Store the layout file in the database (this change).
3. Metric ids, a format version, and row numbers in the layout (AIPROFCOMP-1004).
4. Layouts and database values name metrics by metric library id (#15265).
5. Optiq draws the chart from the column, and finds metrics by metric library id.

## Validation, security and debuggability

- Unit tests check that the stored column equals the layout file with its version, and
  that a GPU family without a layout stores null.
- The layout tests check every layout against the memory chart view of each of its
  architectures: the layout shows every metric library id of the view and no other,
  each view row shows one metric, and the drawing hints fit each metric's unit.
- A unit test checks that each value in the database gets the metric library id of
  its column, in a per-channel row too.
- On a real gfx950 workload, every layout `metric_id` finds its values by
  `metric_library_id` in both metric views of the database.

## Open questions

- Optiq needs to read the new column and the layout format documented in
  `src/memory_chart/README.md`, and to find each value by its `metric_library_id`.
