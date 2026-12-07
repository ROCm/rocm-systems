# Host CPU capabilities

`rj_cpu` reports host CPU/OS capabilities for rocjitsu's runtime-dispatched
libraries. Include [`rj_cpu/rj_cpu.h`](include/rj_cpu/rj_cpu.h), query
`rj_cpu_init_flags()` during initialization, and cache the result. The CPU level
occupies the low four bits; the next twelve bits are reserved for future features.

Detection checks OS vector-state support as well as instruction features. It is
independent of the backends linked into any consumer. The arithmetic library caps the detected level to the backends
available in its build. This library has no rocjitsu VM or utility-library dependency.

`rj_cpuinfo` prints the detected flags and their stable name. Unit tests exercise
synthetic CPUID/XCR0 states, and standalone checks compile the public header as
C++ and, when supported by the toolchain, C23.
