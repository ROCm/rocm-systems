# Metric configuration tools

These tools keep the metric description files in step with the metric library and the
metric views.

- The metric library (`src/rocprof_compute_soc/metric_library/`) defines each metric:
  its name, formula, unit and description.
- The metric views (`src/rocprof_compute_soc/metric_views/`) list the metrics that each
  analysis table shows.
- The docs show a description and a unit for each metric. They read them from
  `docs/data/metrics/<arch>_metrics.yaml`.

## How the files connect

```text
metric library + metric views
        |
        v   sync_metric_config.py
metric_descriptions/<arch>.yaml          plain, rst and unit of each metric (staging)
        |
        v   sync_metric_config.py
docs/data/metrics/<arch>_metrics.yaml    rst and unit of each metric (docs)

.config_hashes.json                      MD5 hash of each file above
```

## Files

| File | What it holds or does |
|---|---|
| `sync_metric_config.py` | Writes the staging files, the docs files and `.config_hashes.json`. |
| `metric_description_manager.py` | Builds the descriptions of one arch. It groups the metrics by view title, table title and metric name. |
| `metric_descriptions/<arch>.yaml` | The staging files. Each metric has `plain` (the library text), `rst` (the text the docs show) and `unit`. |
| `hash_checker.py` | The `hash-check` pre-commit hook. |
| `.config_hashes.json` | The MD5 hash of each metric library, metric view, staging and docs file. |

## After you edit a metric or a view

1. Edit the metric library or a metric view.
2. Run `python3 tools/config_management/sync_metric_config.py`.
3. Review the diff of the staging and docs files. A changed `plain` next to an unchanged
   hand-edited `rst` means that the `rst` may need the same change.
4. Stage the staging and docs files with `.config_hashes.json`.

The sync finds a hand-edited `rst` by view title, table title and metric name. If you
rename one of them, rename it in the staging file too before you run the sync.
`docs/conf.py` looks up each docs table by view title and table title, so update it too.

## Editing the text the docs show

- Edit `rst` in `metric_descriptions/<arch>.yaml`, never in `docs/data/metrics/`. Then
  run the sync.
- An `rst` that differs from `plain` is a hand edit, and the sync keeps it.
- To drop a hand edit, make `rst` equal to `plain`. The next sync then follows the
  library text.
- The sync drops the metrics that no view shows.

## The hash check

The `hash-check` pre-commit hook compares each file with its hash in
`.config_hashes.json`. It fails when a file changed without a sync, for example:

- A metric library or view edit without a sync.
- A hand edit of a docs file or of `.config_hashes.json`.
- A merge that keeps an old staging or docs file next to newer library files.

Run the sync to fix it.

## Rules

- Never edit `docs/data/metrics/` or `.config_hashes.json` by hand. The sync writes them.
- In a merge, take the newer `rst` of each metric in the staging files, then run the
  sync. Don't keep one side's docs files or hashes.
