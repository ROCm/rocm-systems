# Roofline benchmarks

`run_benchmark.bench_class` finds `benchmark_<arch>.py` in any package and loads `Bench_<arch>` from it.

- `benchmark_base.py` launches and times the kernels, locks the GPU, and writes `roofline.csv`.
- Each package has a `benchmark_<package>_base.py` with the setup and kernels its archs share.
- `benchmark_gfx12_base.py` holds what the `gfx120` and `gfx125` packages share.
- The `roofline` block of an arch in `src/utils/mi_gpu_spec.yaml` turns the benchmark on for that arch and decides which benchmarks run.
