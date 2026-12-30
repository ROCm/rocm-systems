# Metric library

Each directory here defines one GPU architecture's metrics, once each, keyed by a stable
id such as `compute.salu_util`. The files hold what a metric is (its formula, unit and
peaks), not how a panel shows it. `loader.py` loads them.

`analyze` and `profile` read the metrics from here. The metric views in
[`metric_views/`](../metric_views/) say which metrics each panel shows.

## Layout

```
metric_library/
  loader.py         loads the library of an arch (MetricLibrary)
  gfx908/           a base arch: every file
    compute.yaml    the compute.* metrics
    l2.yaml         the l2.* metrics
    ...
    collectables.yaml  the named formulas used as $name, such as GRBM_GUI_ACTIVE_PER_XCD
    sets.yaml       the profiling sets (--set)
  gfx90a/           a child arch: only the files that change
    compute.yaml    merged onto gfx908/compute.yaml
```

- **One file per id category**, named after it: `l2.yaml` holds every `l2.*` metric.
  Categories name hardware blocks (`compute`, `l2`, `vl1d`, `fabric`, ...), never a view.
- **Keys are sorted** in every file, apart from a `remove:` list.
- **Plain ASCII** text only.

## Adding a metric

- Check first whether the arch already computes the same quantity, even with a formula
  written another way. If it does, reuse that metric's id.
- A formula has one id on every arch. A later arch reuses the id from the first arch
  with that quantity.

## Removing a metric

Every library metric must be shown in a metric view, and every set metric must be a
library metric. The `metric-library-check` pre-commit hook checks both
(`tools/validate_metric_library.py`). When no metric view shows a metric any more,
remove it from the library and from every set in the same change. A workload saved with
the removed id still analyzes, and analyze skips the id.

## A metric

```yaml
compute.salu_util:
  name: SALU Utilization
  formula: 100 * SUM(SQ_ACTIVE_INST_SCA) / SUM($GRBM_GUI_ACTIVE_PER_XCD * $cu_per_gpu)
  unit: Percent
  description: >-
    Percentage of the kernel's duration the SALU was busy executing instructions. ...
  peak: 100
```

| Field | Meaning |
|---|---|
| `name` | A name specific to the hardware that says what its counters count, in title case, unique on the arch. An id has one name and one unit on every arch. |
| `formula` | The one equation of the metric on this arch. |
| `unit` | One spelling per unit, such as `GB/s` or `Percent`. |
| `description` | What the metric counts, following [Descriptions](#descriptions). May be empty. |
| `peak` | Optional. The theoretical peak. |
| `peak_empirical` | Optional. The roofline benchmark's ceiling, as `$<ceiling>_empirical_peak`. |

## Formulas

Formulas and peaks are written in one form:

- One space on each side of `+`, `-`, `*` and `/`, as in `SUM(x) / SUM(y)`.
- A constant factor of `SUM`, `AVG`, `MIN` or `MAX` goes in front of the call, so
  `SUM(x * 128)` is written `128 * SUM(x)`.
- Only the parentheses that the order of evaluation needs: `(a + b) + c` is written
  `a + b + c`, while `a - (b - c)`, `a + (b + c)`, `(a + b) * c` and `-(a + b)` keep
  theirs.
- A per-channel template such as `TCC_HIT[::_1]` stays as written.

The `yaml-format-fix` pre-commit hook runs `tools/format_yaml.py --fix`, which rewrites
a formula into this form.

## Descriptions

A description says what the metric counts. It follows the
[writing style rules](../../../CONTRIBUTING.md#writing-style) and these rules:

1. **Accuracy.** It matches the formula, the unit and the event definitions of the
   counters.
2. **Content.** What is counted, how it is counted where that helps (for example per
   wavefront), and optionally how to read the value, for example "High VALU counts
   indicate compute-intensive kernels."
3. **One description per id.** An id has the same description on every arch where its
   formula means the same. An arch keeps its own description only when it is short and
   says what differs on that arch.
4. **Rates.** A rate says "per second". A peak bandwidth says which peak it gives.
5. **Percentages.** A percentage starts with "Percentage of".
6. **Terms.** "wavefront", not "wave"; "for example", not "e.g." or "for instance";
   "Graphics Level Arbiter", not "Graphic Level Arbiter"; "Scalable Data Port (SDP)".
   Spell out an abbreviation unless it is a well-known GPU profiling term.
7. **Library text only.** Say what the metric measures, with no counter names and no
   explanation of the arithmetic. No see-reference, no `Equation:` sentence (`formula`
   holds the equation) and no TODO note. A note about the formula goes in the
   performance model documentation.
8. **Spelling and grammar.** Correct English spelling and grammar.
9. **Characters.** Plain ASCII (`->` for an arrow, no trademark mark), ending with a
   period.
10. **Length.** At most 300 characters, and as short as the description can be while
    staying clear. A longer description means the wording or the metric needs rework.
    `tools/validate_metric_library.py` checks the length.

## Sets

`sets.yaml` lists each profiling set by metric id. A set's counters must fit in one
profiling pass.

```yaml
compute_thruput_util:
  title: Compute Throughput Utilization
  metrics:
  - compute.salu_util
  - compute.valu_util
```

## Collectables

`collectables.yaml` names formulas that metric formulas use as `$name`.
Analyze computes a collectable on the first pass that holds all of its counters, so a
metric whose counters do not fit one pass is written with collectables:

- Split the metric into parts whose counters each fit one pass. Make each part a
  collectable and combine them with ordinary operators, such as
  `$hbm_read_bandwidth + $hbm_write_bandwidth`.
- Write a count without SUM; the metric sums it.
- Keep a ratio's numerator and denominator in one collectable with SUM, such as
  `100 * SUM(A) / SUM(B)`, so both come from one pass. For a min or max, add the same
  ratio without SUM as `<name>_per_dispatch`.
- Make a single counter a collectable only when it is one part of a split metric,
  such as `td_load_wavefronts`. Do not add a collectable that only renames a counter.
- A collectable may use other collectables.

`tools/counter_grouping_inspector.py --arch <arch>` lists the metrics that no pass holds.
`test_every_metric_reads_one_pass` in `tests/unit/rocprof_compute_soc/test_soc_base.py`
fails until each of them is split.

## Inheritance

A child arch lists only what differs from its parent. `METRIC_LIBRARY_PARENT_ARCH` in
`loader.py` names the parent of each arch. A new arch adds its entry there and its
directory here; the validator reports one without the other.

A child file merges onto the parent arch's file of the same name:

- a mapping merges key by key, so a changed metric lists only its changed fields;
- a scalar or a list replaces the parent's value, but a mapping, a list and a scalar
  cannot replace one another;
- a top-level `remove:` list drops parent metrics by id:

```yaml
remove:
  - fabric.rd_bw_norm
```

A file missing from the child comes from its nearest ancestor.

## Checks

The `metric-library-check` pre-commit hook runs `tools/validate_metric_library.py` on
changes here. It checks:

- The fields, the ids and their files, the names, the units and the key order.
- That every formula parses, and that a formula has one id on every arch.
- The roofline ceilings.
- That each set fits in one profiling pass.
- That a metric view of the arch shows each metric.

Its module docstring lists every check. The `check-yaml` hook rejects duplicate keys.

After a change here, run `tools/config_management/sync_metric_config.py`. It updates the
metric descriptions that the docs show, as the
[metric config management README](../../../tools/config_management/README.md) explains.

Only metric values show that a formula is correct. For a new or changed formula, add a
value case to `tests/integration/test_metric_validation.py`. Don't add checks that read
the formula text to judge whether it is correct.
