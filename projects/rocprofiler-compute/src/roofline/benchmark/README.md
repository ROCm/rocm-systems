# Roofline benchmarks

`benchmark_base.py` owns kernel launches, timing, locking and CSV output.
`benchmark_gfx12_base.py` shares wave32 setup and the device-memory kernel.

The `gfx120` package contains the kernels shared by Navi 44 (gfx1200)
and Navi 48 (gfx1201). The `gfx125` package contains the gfx1250 kernels.
Each architecture module supplies the class loaded by `run_benchmark.py`.
The gfx120 and gfx125 classes need no extra setup in those modules because
their family bases configure the listed architectures.
The `gfx9` and `gfx11` packages contain their existing family implementations.
