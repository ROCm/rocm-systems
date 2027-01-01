# Developer tools

`src/` holds production code: the code that `rocprof-compute` runs. `tools/` holds
developer tools only: scripts that contributors and pre-commit hooks run, and their
tests. Code that only a tool uses lives in `tools/`, never in `src/`.

A tool's tests are `tools/test_<tool>.py`. CMake registers them outside the install
tree, and `tests/test_categories.yaml` keeps them out of CI.

| Tool | What it does | Pre-commit hook |
|---|---|---|
| `copyright_header_check.py` | Checks the copyright header of committed files. | `copyright-header-check` |
| `counter_grouping_inspector.py` | Shows how counters group into profiling passes, and lists the metrics that no pass holds. | |
| `format_yaml.py` | Writes metric equations in the form the [metric library README](../src/rocprof_compute_soc/metric_library/README.md#formulas) describes. | `yaml-format-fix` |
| `generate_metric_health_report.py` | Writes an HTML report on the metric values of one or two runs. | |
| `instruction_pipeline_generator.py` | Generates the instruction pipeline table that PC sampling analysis reads. | |
| `memory_chart_layout_format.py` | Checks the memory chart layouts and writes them in one style. | `memory-chart-layout-format` |
| `memory_chart_preview.py` | Draws a memory chart layout in the terminal, without a GPU. | |
| `run-ci.py` | Builds the project and runs CTest for the CI dashboard. | |
| `schema_visualizer.py` | Draws the analysis database schema diagrams. | |
| `validate_membw_tree_spec.py` | Checks the metric names of the memory bandwidth analysis tree. | `membw-tree-spec-check` |
| `validate_metric_library.py` | Checks the metric library files, and that the metric views show each metric. | `metric-library-check` |
| `validate_workload_versions.py` | Checks that each stored test workload holds the version in `VERSION`. | `workload-version-check` |
| `vllm_sglang_common.py` | Profiles a vLLM or SGLang sample and analyzes the workload, for the scripts in `vllm_framework/` and `sglang_framework/`. | |
| `config_management/` | Writes the metric description files and their hashes, and checks the hashes. See its [README](config_management/README.md). | `hash-check` |
| `sglang_framework/` | Profiles the SGLang samples, offline and online. See its [README](sglang_framework/README.md). | |
| `vllm_framework/` | Profiles the vLLM samples, offline and online. See its [README](vllm_framework/README.md). | |
