# Plan: Implement roofline_detailed.csv output

## Context

Upstream commit `ROCm/rocprofiler-compute@5f6c5a2` added per-kernel `roofline_detailed_<dtype>.csv` output showing each kernel's performance, limiter, arithmetic intensity, and bandwidth at every memory level. This codebase has been restructured, so the implementation adapts to the current architecture using `PlotPoints`, `GraphPoints`, and `_determine_kernel_limiter`.

## Files to modify

1. **`src/utils/roofline_calc.py`** — Add `detailed_csv_rows()` and `write_detailed_csv()`
2. **`src/roofline/roofline_main.py`** — Add `_write_detailed_csv()` method, call it per-dtype inside `construct_plotly_figures`
3. **`tests/unit/utils/test_roofline_calc.py`** — Add tests for `detailed_csv_rows` and `write_detailed_csv`

## Implementation

### 1. `src/utils/roofline_calc.py` — New functions (after `construct_roof`, ~line 607)

**`detailed_csv_rows(ai_data, ceiling_data, cache_hierarchy, determine_limiter)`**:
- `ai_data`: the `PlotPoints.__dict__` returned by `calc_ai_analyze`
- `ceiling_data`: the `GraphPoints.__dict__` returned by `construct_roof` for a specific dtype
- `cache_hierarchy`: list of memory levels from `roofline_mem_levels()` (uses ALL levels present for the arch, not a hardcoded subset)
- `determine_limiter`: callable matching the signature of `Roofline._determine_kernel_limiter` (reuse that exact logic, passed in to avoid coupling roofline_calc to roofline_main)

For each kernel `i` in `ai_data["kernelNames"]`, build a row dict:

| Column | Source | Dtype-dependent? |
|---|---|---|
| Kernel | `ai_data["kernelNames"][i]` | No |
| Total FLOPs | `performance * avg_duration` (derived: perf in GFLOP/s × duration in ns = FLOPs) — or from kernel time if available | No |
| Limiter Category | From `determine_limiter()` → category | **Yes** |
| Limiter Detail | From `determine_limiter()` → label | **Yes** |
| Performance (GFLOPs/s) | `ai_data["ai_hbm"][1][i]` (y-axis = perf, same across all levels) | No |
| Performance (%) | perf / roofline_peak × 100 | **Yes** |
| Roofline Peak (GFLOPs/s) | roof_value from `determine_limiter()` | **Yes** |
| *For each level in cache_hierarchy:* | | |
| {Level} AI | `ai_data["ai_{level}"][0][i]` | No |
| {Level} Bandwidth Used (%) | (achieved_bw / peak_bw) × 100 | No |
| {Level} Bandwidth Used (GB/s) | perf / AI (= bytes/ns = GB/s) | No |
| {Level} Bandwidth Peak (GB/s) | `ceiling_data[level.lower()][2]` | No |
| Dispatch Count (%) | count / total × 100 | No |
| Dispatch Count | `ai_data["counts"][i]` | No |
| Dispatch Count Total | `ai_data["totalAppDispatches"]` | No |
| Duration (%) | `ai_data["kernelPctRuntime"][i]` | No |
| Duration (ns) | `ai_data["kernelTime"][i]` | No |
| Duration Total (ns) | `ai_data["totalAppTime"]` | No |

Only 4 columns (Limiter Category, Limiter Detail, Performance %, Roofline Peak) change per dtype because they depend on the compute ceiling, which varies by precision. All other columns are identical across dtype files.

Returns empty list if `ai_data` has no kernelNames or ceiling_data has no valid peaks.

**`write_detailed_csv(output_path, rows)`**: Write rows via `csv.DictWriter` (module already imported).

### 2. `src/roofline/roofline_main.py` — Integration

Add `_write_detailed_csv(self, dtype, workload_dir)` method to `Roofline`:
- Get ceiling data via `self._ceiling_for_dtype(dtype)` (already cached)
- **Skip if ceiling data has no valid peaks** (this is the dtype filter — only write for dtypes with non-empty ceilings, so unused dtypes produce no file)
- Skip if `self.__ai_data` is None or has no kernelNames
- Get `cache_hierarchy` from `roofline_mem_levels()`
- Get `compute_peaks` from `self._figure_compute_peaks()`
- Call `detailed_csv_rows()`, passing `self._determine_kernel_limiter` as the limiter callable
- Write to `{workload_dir}/roofline_detailed_{dtype}.csv`
- Skip if the file already exists (log and return)

**Call site**: Inside `construct_plotly_figures`, after each dtype's plot is generated (after line 623 in the `for dt in selected_datatypes` loop). The workload_dir comes from `self.__run_parameters["workload_dir"]`.

### 3. Tests — `tests/unit/utils/test_roofline_calc.py`

**Test `detailed_csv_rows`:**
- Build mock `ai_data` dict with 2 kernels, known AI values and performance at each level
- Build mock `ceiling_data` dict with known peak bandwidths
- Provide a mock `determine_limiter` that returns a known limiter
- Assert the returned rows have correct columns, correct number of rows, correct AI/BW/perf values
- Assert Total FLOPs column is present and correctly computed

**Test `detailed_csv_rows` with empty inputs:**
- Empty kernelNames → returns []
- Empty ceiling data → returns []

**Test `write_detailed_csv`:**
- Write to a tmp_path, read back, assert header and row count match
- Assert CSV is valid (parseable by csv.DictReader)

**Test `write_detailed_csv` skips empty rows:**
- Pass empty list → file is not created

## Verification

1. `pytest tests/unit/utils/test_roofline_calc.py -v` — new tests pass
2. `pytest tests/unit/roofline/ -v` — existing roofline tests still pass
3. If a workload with roofline data is available: run `rocprof-compute analyze -p <workload>` and inspect `roofline_detailed_*.csv` files
4. Verify existing HTML output is unchanged
