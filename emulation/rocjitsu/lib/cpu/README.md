# Host CPU capabilities

Link the `rj_cpu` CMake target and include
[`rj_cpu/rj_cpu.h`](include/rj_cpu/rj_cpu.h). Call `rj_internal_cpu_init_flags(nullptr)`
during initialization and cache the result. `rj_internal_cpu_name(flags)` returns
a printable level name. In a rocjitsu test build, `lib/cpu/tests/rj_cpuinfo`
prints the detected flags and name.

See [rocjitsu/docs/cpu-design.md](../../docs/cpu-design.md) for the flag
layout, CPU and OS detection, and how consumers dispatch safely.
