# RCCL Tests

These tests check both the performance and the correctness of RCCL operations. They can be compiled against [RCCL](https://github.com/ROCm/rocm-systems/tree/develop/projects/rccl).

## Build

To build the tests, just type `make` or `make -j`

If HIP is not installed in `/opt/rocm`, you may specify `HIP_HOME`. Similarly, if RCCL (`librccl.so`) is not installed in `/opt/rocm/lib/`, you may specify `NCCL_HOME` and `CUSTOM_RCCL_LIB`.

```shell
$ make HIP_HOME=/path/to/hip NCCL_HOME=/path/to/rccl
```

RCCL Tests rely on MPI to work on multiple processes, hence multiple nodes.

> [!TIP]
> To compile RCCL tests with MPI support, you need to set `MPI=1` and set `MPI_HOME` to the path where MPI is installed.

```shell
$ make MPI=1 MPI_HOME=/path/to/mpi HIP_HOME=/path/to/hip NCCL_HOME=/path/to/rccl
```

You can also add a suffix to the name of the generated binaries with `NAME_SUFFIX`. For example when compiling with the MPI versions you could use:

```shell
$ make MPI=1 NAME_SUFFIX=_mpi MPI_HOME=/path/to/mpi HIP_HOME=/path/to/hip NCCL_HOME=/path/to/rccl
```

This will generate test binaries with names such as `all_reduce_perf_mpi`.

Set `DSO=1` to build and dynamically link `libverifiable.so` instead of
statically linking the verification implementation:

```shell
$ make -j DSO=1 NCCL_HOME=/path/to/rccl
```

RCCL Tests can also be built using cmake. A typical sequence will be:

```shell
$ mkdir build
$ cd build
$ cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/rocm ..
$ make
```

When using the cmake build procedure for building RCCL-Tests with custom/user-built `librccl.so`, please make sure that RCCL has been installed (i.e. using `make install`) and not pointing to the RCCL `build` directory, since cmake will check for cmake target and config files. This is not necessary as one can modify `LD_LIBRARY_PATH` to point to the custom/user-built `librccl.so` when running RCCL Tests.

Using the cmake method also has the advantage that it automatically checks for MPI installation during the build. The tests can be compiled with MPI support by adding the `-DUSE_MPI=ON` flag to the cmake command line.

> [!TIP]
> Users can choose to link against a particular MPI library by using one of these options:
> * setting the environment variable `MPI_HOME`.
> * by adding the path to the MPI library to the cmake prefix path with `-DCMAKE_PREFIX_PATH`.
> * including the paths to MPI `bin` and `lib` in the `PATH` and `LD_LIBRARY_PATH` environment variables, respectively.

e.g.,
```shell
$ mkdir build
$ cd build
$ cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/path/to/mpi;/path/to/rocm" -DUSE_MPI=ON ..
$ make
```

By default, for both Makefile and `cmake` based builds, RCCL Tests will link against all supported GPU targets (defined in `src/Makefile` and as `DEFAULT_GPUS` in `CMakeLists.txt`).

To target specific GPU(s), and potentially reduce build time, use:
* `GPU_TARGETS` as a `,` separated string listing GPU(s) to target for Makefile based build.
e.g. build RCCL-Tests using Makefile only for `gfx942` and `gfx950`. e.g.,
    ```shell
    $ GPU_TARGETS="gfx942,gfx950" make MPI=1 MPI_HOME=/path/to/mpi NCCL_HOME=/opt/rocm
    ```
* `-DGPU_TARGETS` as a `;` separated string listing GPU(s) to target for `cmake` based build.
e.g. build RCCL-Tests using CMake for `gfx90a`, `gfx942` and `gfx1200`. e.g.,
    ```shell
    $ cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/path/to/mpi;/path/to/rocm" -DUSE_MPI=ON -DGPU_TARGETS="gfx90a;gfx942;gfx1200;" ..
    ```
* For CMake builds, we also have another flag `DBUILD_LOCAL_GPU_TARGET_ONLY` that queries and builds for the local GPU target only (similar to RCCL).
    ```shell
    $ cmake -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="/path/to/mpi;/path/to/rocm" -DUSE_MPI=ON -DBUILD_LOCAL_GPU_TARGET_ONLY=ON ..
    ```
* `LOCAL_GPU_ONLY=1` is the Makefile equivalent, and `install.sh` exposes it as `-l|--local_gpu_only`. e.g.,
    ```shell
    $ make LOCAL_GPU_ONLY=1 MPI=1 MPI_HOME=/path/to/mpi NCCL_HOME=/opt/rocm
    $ ./install.sh -l -m --mpi_home /path/to/mpi
    ```
    An explicitly specified `GPU_TARGETS` takes precedence over `LOCAL_GPU_ONLY=1`.

`-DBUILD_LOCAL_GPU_TARGET_ONLY` and `LOCAL_GPU_ONLY=1` will not work with `docker build`-based setups, as the docker build engine is unable to query the local GPU architecture. Please use `-DGPU_TARGETS` for CMake-based builds or `GPU_TARGETS` for Makefile-based builds when building RCCL-Tests using a Dockerfile and `docker build`.

## Usage

RCCL Tests can run on multiple processes, multiple threads, and multiple HIP devices per thread. The number of process is managed by MPI and is therefore not passed to the tests as argument. The total number of ranks (=HIP devices) will be equal to (number of processes)\*(number of threads)\*(number of GPUs per thread).

### Quick examples

Run on single node with 8 GPUs (`-g 8`), scanning from 8 Bytes to 128MiB (Mebibytes), doubling between each test (`-f 2`) :

```shell
$ ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
```

Run 64 MPI processes on nodes with 8 GPUs each, for a total of 64 GPUs spread across 8 nodes.
Scanning from 8 Bytes to 8GiB (Gibibytes), doubling between each test (`-f 2`).
(NB: The rccl-tests binaries must be compiled with `MPI=1` for this case)

```shell
$ mpirun -np 64 -N 8 ./build/all_reduce_perf -b 8 -e 8G -f 2 -g 1
```

> [!TIP]
> For performance-oriented runs, on both single-node and multi-node, we suggest using 1 MPI process per GPU and `-g 1`. So, a run on 8 GPUs looks like :
> ```shell
> $ mpirun -np 8 --bind-to numa ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 1
> ```
> Running with 1 MPI process per GPU ensures a 1:1 mapping for CPUs and GPUs, which can be beneficial for smaller message sizes and better represents the real-world use of RCCL in Deep Learning frameworks like Pytorch and TensorFlow.

### Performance

See the [Performance](doc/PERFORMANCE.md) page for explanation about numbers, and in particular the "busbw" column.

#### Environment variables
On some earlier versions of ROCm (before ROCm 6.4.0), setting `HSA_NO_SCRATCH_RECLAIM=1` as part of the environment is necessary to achieve better performance on MI300 GPUs. When running without MPI, a command similar to the following one should be sufficient:
```shell
HSA_NO_SCRATCH_RECLAIM=1 ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8
```

For MPI (using MPICH), you need to use a command similar to the following:
```shell
mpirun.mpich -np 8 -env NCCL_DEBUG=VERSION -env HSA_NO_SCRATCH_RECLAIM=1 ./build/all_reduce_perf -b 8M -e 128M -i 8388608 -g 1 -d bfloat16
```

#### Socket encryption (TLS)

`NCCL_TESTS_TLS_PSK=<key>` makes every process call `ncclSetEncryption()` with this pre-shared key
before the communicator is created, so RCCL's bootstrap, proxy and socket-transport TCP traffic is
TLS-encrypted. The key must be at least 32 bytes and identical on all ranks, and RCCL must be
built with `-DTLS_BACKEND=OPENSSL3` (otherwise communicator creation fails instead of falling back
to plaintext). Requires RCCL 2.32 or newer, both at build time and at run time; with older
headers or an older library the test exits with an error. The variable must reach every rank:
if only some ranks have the key, bootstrap hangs instead of failing.

```shell
NCCL_TESTS_TLS_PSK=<key> mpirun -np 8 -x NCCL_TESTS_TLS_PSK ./build/all_reduce_perf -b 8 -e 128M -f 2
```

#### Grouped-broadcast (AllGatherV) mode

`RCCL_TESTS_ALLGATHERV_ENABLE=1` makes `broadcast_perf` issue `nranks` broadcasts with distinct
roots inside one `ncclGroupStart`/`ncclGroupEnd`, which RCCL fuses into a single AllGatherV ring
kernel when `NCCL_ALLGATHERV_ENABLE=1` is also set. Each rank contributes `count/nranks` elements,
receives the full `count`, and every receiver is validated.

AllGatherV fusion requires RCCL 2.30.7 or newer; on older versions the grouped broadcasts simply
run as individual broadcasts.

```shell
mpirun -np 8 -x RCCL_TESTS_ALLGATHERV_ENABLE=1 -x NCCL_ALLGATHERV_ENABLE=1 \
  ./build/broadcast_perf -b 16K -e 1G -f 2
```

### Arguments

All tests support the same set of arguments :

* Number of GPUs
  * `-t,--nthreads <num threads>` number of threads per process. Default : 1.
  * `-g,--ngpus <GPUs per thread>` number of gpus per thread. Default : 1.
* Sizes to scan
  * `-b,--minbytes <min size in bytes>` minimum size to start with. Default : 32M (Mebibytes).
  * `-e,--maxbytes <max size in bytes>` maximum size to end at. Default : 32M (Mebibytes).
  * Increments can be either fixed or a multiplication factor. Only one of those should be used.
    * `-i,--stepbytes <increment size>` fixed increment between sizes. Default : 1M (Mebibytes).
    * `-f,--stepfactor <increment factor>` multiplication factor between sizes. Default : disabled.
* RCCL operations arguments
  * `-o,--op <sum/prod/min/max/avg/all>` Specify which reduction operation to perform. Only relevant for reduction operations like Allreduce, Reduce or ReduceScatter. Default : Sum.
  * `-d,--datatype <nccltype/all>` Specify which datatype to use. Default : Float.
  * `-r,--root <root/all>` Specify which root to use. Only for operations with a root like broadcast or reduce. Default : 0.
  * `-Y,--memory_type <coarse/fine/host/managed>` Specify memory type for buffer allocation. Default: Coarse
  * `-U,--cumask <d0,d1,d2,d3>` CU mask for GPU selection (hexadecimal values). Default: None
* Performance
  * `-n,--iters <iteration count>` number of iterations. Default : 20.
  * `-w,--warmup_iters <warmup iteration count>` number of warmup iterations (not timed). Default : 1.
  * `-m,--agg_iters <aggregation count>` number of operations to aggregate together in each iteration. Default : 1.
  * `-N,--run_cycles <cycle count>` run & print each cycle. Default : 1; 0=infinite.
  * `-a,--average <0/1/2/3>` Report performance as an average across all ranks (MPI=1 only). <0=Rank0,1=Avg,2=Min,3=Max>. Default : 1.
  * `-I,--per_iter_timing <0/1>` collect per-iteration HIP event timings and print summary columns.
    `i_p99` uses nearest-rank percentile and may equal `i_max` with fewer than 100 samples.
    Incompatible with HIP graph capture (`-G`). Default : 0.
  * `-K,--per_iter_skip <count>` exclude leading samples from `-I` summary statistics.
    Raw per-iteration JSON data remains complete. Default : 0.
  * `--timer <0/1/2/3>` how the reported time is measured. `0` host timer. `1` GPU events around the measured batch:
    drops the host completion/sync overhead, but the first collective's launch latency stays in the interval.
    `2` GPU events after an untimed small all-reduce lead-in on the same stream, so ranks leaving the pre-timing
    barrier at different times do not count in the measured interval. `3` host timer, started once the lead-in has
    completed on each rank: it keeps the host-timer definition of `0` and is the recommended mode. Modes 2 and 3
    remove MPI barrier exit skew, but ranks still start at slightly different times, by the lead-in all-reduce's
    completion skew, and that residual stays in the reported time. With `-z 1` every iteration ends with a barrier,
    so all modes include that wait, and modes 2/3 only remove the skew of the pre-timing barrier. Modes 2/3 set up
    the lead-in's connections once, so `-M` Collective memory can be higher than with `0` (for all-reduce, the
    lead-in's own small-message connections). Ignored with `-G`, `-z 3`, `-I` or `-D`; modes 1/2 also with `-C 1`,
    whose time column is host CPU time. Default : 0.
* Test operation
  * `-p,--parallel_init <0/1>` use threads to initialize NCCL in parallel. Default : 0.
  * `-c,--check <check iteration count>` perform count iterations, checking correctness of results on each iteration. This can be quite slow on large numbers of GPUs. Default : 1.
  * `-z,--blocking <0/1/2/3>` collective blocking mode. Default: 0.
    * `0` : non-blocking (default)
    * `1` : wait and barrier after each inner iteration (`-m`)
    * `2` : wait after each inner iteration, no barrier
    * `3` : wait and barrier after each outer iteration (`-n`); reported time excludes barrier. Incompatible with HIP graph capture (`-G`).
  * `-y,--stream_null <0/1>` Use NULL stream instead of creating a new stream. Default : 0.
  * `-G,--cudagraph <num graph launches>` Capture iterations as a HIP graph and then replay specified number of times. Default : 0.
  * `-C,--report_cputime <0/1>` Report CPU time instead of latency. Default : 0.
  * `-R,--local_register <0/1/2>` enable local (1) or symmetric (2) buffer registration on send/recv buffers. Default : 0.
  * `--buffer_layout <default|multiseg|elastic>` send/recv layout. `default` keeps the existing single allocation. `multiseg` is a contiguous device VMM range of `--nsegments` physical segments (default 2). `elastic` is the same range with the last `--host_segments` segments backed by host memory (default 1 host segment). Expected and bias buffers stay on the existing allocator. Requires the default coarse memory type and cannot be combined with `-E`. Each size in the sweep gets its own send and recv range (and, with `-R 1` or `-R 2`, its own registration), so memory grows with the sum of the sweep sizes; a sweep that does not fit is rejected before any allocation, and a larger `-f` or a smaller `-e` brings it down. The host segments of `elastic` are pinned host memory, counted for every GPU the job drives on the node and checked the same way against the node's physical memory. `RCCL_TESTS_LAYOUT_HOST_MEM_BYTES` replaces that memory figure, for tests. Each range is split evenly into segments of at least the minimum allocation granularity, so a message shorter than the leading segments together does not reach the last segment, and with `elastic` small messages stay in device memory. A layout run sends every iteration of a size from the same address, while the `default` layout slides through its `-e`-sized buffer between iterations, so a busBw difference between the two can come from cache residency as well as from the layout.
  * `--nsegments <count>` segment count for `multiseg` and `elastic`. Default : 2. Requires `--buffer_layout multiseg` or `elastic`; rejected otherwise.
  * `--host_segments <count>` trailing host segments for `elastic`. Default : 1. Requires `--buffer_layout elastic` (`multiseg` accepts only 0); rejected otherwise. `elastic` with `-R 1` is rejected; use `-R 0` or `-R 2`.

    Device multi-segment window, registered symmetrically:

    `./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8 -R 2 --buffer_layout multiseg --nsegments 4`

    Elastic window, one GPU segment and one host segment:

    `./build/all_reduce_perf -b 8 -e 128M -f 2 -g 8 -R 2 --buffer_layout elastic --nsegments 2 --host_segments 1`

    Runs without `--buffer_layout` keep the existing single-allocation path, including `-R 0/1/2`.

    RCCL registers these layouts one memory region per segment only with `NCCL_MULTI_SEGMENT_REGISTER=1`, which selects the `IB-MSEG` network plugin in place of IB. Without it, a `multiseg` buffer under `-R 1` stages over the network, and a `-R 2` window gets no RMA or GIN registration. `-R 2` with either layout needs cuMem, which RCCL turns on by itself only on gfx1250; set `NCCL_CUMEM_ENABLE=1` elsewhere, or the window falls back to legacy IPC and fails to register. `elastic` with `-R 2` needs `NCCL_ELASTIC_BUFFER_REGISTER=1` (the default). An `elastic` window gets its RMA and GIN registration only with `NCCL_SYM_REUSE_SYSMEM_HANDLES=1`, because each host segment registers with the fd of the rank that owns it. Host segments are always shared as POSIX fds. Device segments use FABRIC handles only when `NCCL_MNNVL_ENABLE=1` is set on a non-gfx9 GPU that supports them, and POSIX fds otherwise. RCCL can also choose FABRIC through MNNVL auto-detection, so its own allocations may use a different type; registration reads the type of each buffer, so either works.

    Multi-node device window over `IB-MSEG`:

    `NCCL_MULTI_SEGMENT_REGISTER=1 mpirun -np 16 ./build/all_reduce_perf -b 8 -e 128M -f 2 -g 1 -R 2 --buffer_layout multiseg --nsegments 4`
  * `-S,--report_timestamps <0/1>` Add timestamp (`"%Y-%m-%d %H:%M:%S"`) to each performance report line. Default : 0.
  * `-J,--output_file <file>` Write JSON output to filepath. Infer type from suffix (only `json` supported presently).
  * `-T,--timeout <time in seconds>` timeout each test after specified number of seconds. Default : disabled.
  * `-M,--memory <0/1>` enable memory usage report. Default : 0.
  * `-F,--cache_flush <number of iterations between instruction cache flush>` Enable cache flush after specified number of iterations. Default : 0 (No cache flush).
  * `-O,--out_of_place <0/1>` 0=in-place only, 1=out-of-place only. Default: both.
  * `-q,--delay_inout_place <delay in microseconds>` Delay between out-of-place and in-place runs (in microseconds). Default: 10.
  * `-E,--rotating_tensor <0/1>` Enable rotating tensor pattern. Default : 0.
  * `-A,--output_algo_proto_channels <0/1>` Report Algorithm/Protocol/Channels for each message size. Default : 0.
  * `-u,--unalign <index of first element>` Misalign source and destination buffers. Default : 0.
* Device API (RCCL 2.28+)
  * `-D,--device_implementation <implementation number>` Enable device implementation (default: 0, use NCCL implementation; requires -R 2 if > 0).
  * `-V,--device_cta_count <number>` Set number of CTAs for device implementation (default: 16). Without `-V`, Reduce `-D 3` picks the count from the message size.
  * `-x,--cta_policy <0/1/2>` Set CTA policy (NCCL_CTA_POLICY_DEFAULT (0), NCCL_CTA_POLICY_EFFICIENCY (1), NCCL_CTA_POLICY_ZERO (2)) (default: do not set).
  * `reduce_perf` (single node only):
    * `-D 3` reads every rank's input through LSA pointers and reduces it into the root's buffer.
* RCCL Reporter output
  * `-X,--rccl_output_file <file>` RCCL Reporter output file for csv/json (used with -Z). Default : disabled.
  * `-Z,--rccl_output_format <csv|json>` Set RCCL Reporter output format (csv or json). Default : disabled.

### Running multiple operations in parallel

RCCL Tests allow to partition the set of GPUs into smaller sets, each executing the same operation in parallel.
To split the GPUs, RCCL will compute a "color" for each rank, based on the `NCCL_TESTS_SPLIT` environment variable, then all ranks
with the same color will end up in the same group. The resulting group is printed next to each GPU at the beginning of the test.

`NCCL_TESTS_SPLIT` takes the following syntax: `<operation><value>`. Operation can be `AND`, `OR`, `MOD` or `DIV`. The `&`, `|`, `%`, and `/` symbols are also supported. The value can be either decimal, hexadecimal (prefixed by `0x`) or binary (prefixed by `0b`).

`NCCL_TESTS_SPLIT_MASK="<value>"` is equivalent to `NCCL_TESTS_SPLIT="&<value>"`.

Here are a few examples:

 - `NCCL_TESTS_SPLIT="AND 0x7"` or `NCCL_TESTS_SPLIT="MOD 8"`: On systems with 8 GPUs, run 8 parallel operations, each with 1 GPU per node (purely communicating over the inter-node network)

- `NCCL_TESTS_SPLIT="OR 0x7"` or `NCCL_TESTS_SPLIT="DIV 8"`: On systems with 8 GPUs, run one operation per node, purely intra-node.

- `NCCL_TESTS_SPLIT="AND 0x1"` or `NCCL_TESTS_SPLIT="MOD 2"`: Run two operations, each operation using every other rank.

Note that the reported bandwidth is per group, hence to get the total bandwidth used by all groups, one must multiply by the number of groups.

### Hierarchical alltoall over two GIN backends

`alltoall_perf -R 2 -D 5` creates two DevComms on the same communicator: one on the Anvil SDMA GIN backend for intra-node (LSA) peers, and one on a network GIN backend for all other peers. CTA 0 drives the network DevComm and the remaining `-V` − 1 CTAs drive Anvil SDMA, so `-V` must be at least 2. `--gin_resource_sharing` applies to the network DevComm only; the SDMA DevComm stays GPU-locked, because every SDMA CTA flushes every peer. It needs a CMake build with `-DENABLE_DEVICE_API=ON -DENABLE_ROCSHMEM_GIN=ON`, and both backends active on the communicator: leave `NCCL_GIN_TYPE` unset. When either backend is not active on the communicator, the test prints `# SKIP` and exits successfully.

- `RCCL_TESTS_A2A_HIER_NET_GIN_TYPE=<type>` selects the network backend (default: `2`, PROXY).
- `RCCL_TESTS_A2A_HIER_GROUP_SIZE=<n>` splits each node's ranks into groups of `n` consecutive local ranks and sends to local peers in other groups over the network backend, so a single node moves data on both backends. Default: `0` (all local peers use Anvil SDMA).

```shell
mpirun -np 8 -x RCCL_TESTS_A2A_HIER_GROUP_SIZE=4 ./build/alltoall_perf -b 1M -e 1G -f 2 -g 1 -R 2 -D 5 -V 16 -c 1
```

### LSA lane for device-API alltoall

`alltoall_perf -D 3` sends every peer with `gin.put`. When one LSA team covers every rank (a single node, or an MNNVL clique), it can instead send sizes up to a threshold with a load/store kernel that writes straight into each peer's receive window and signals with LL flags (`ncclLLA2ASession`). Sizes above the threshold stay on `gin.put`. It needs a CMake build with `-DENABLE_DEVICE_API=ON` against RCCL 2.29 or newer.

- `RCCL_TESTS_A2A_LSA_LANE=1` opts in. Default: off.
- `RCCL_TESTS_A2A_LSA_THRESHOLD=<bytes>` overrides the total-size threshold (ranks × bytes per peer). Default: nRanks² MiB, at most 64 MiB. `0` keeps every size on `gin.put`.
- `RCCL_TESTS_A2A_LANE_LOG=1` prints `#[a2a-lane] lsa` or `#[a2a-lane] gin-put` once for each lane a run takes.

Every rank must opt in, be in a full LSA team, and set the same threshold; otherwise every rank stays on `gin.put`, because the two lanes do not wait on each other. So that every rank asks `ncclDevCommCreate` for the same resources, a `-D 3` communicator with a full LSA team reserves the lane's flags even without the opt-in: 33 KiB of device-communicator memory at 16 ranks, 129 KiB at most.

```shell
mpirun -np 4 -x NCCL_GIN_TYPE=7 -x RCCL_TESTS_A2A_LSA_LANE=1 ./build/alltoall_perf -b 64K -e 64M -f 2 -g 1 -R 2 -D 3 -c 1
```

### Timing diagnostics

- `RCCL_TESTS_TIMING_DIAG=<dir>` writes per-rank pre-timing barrier and timer timestamps to `<dir>/rankNNNN.csv`, and per-rank clock offsets to `<dir>/clock.csv`, at exit. Set it on every rank (`mpirun -x`); otherwise it is disabled.
- `RCCL_TESTS_INJECT_RANK=<rank>` and `RCCL_TESTS_INJECT_DELAY_US=<us>` busy-wait that communicator rank for the given time right after the pre-timing barrier. With `-t`/`-g`, the rank is that of a thread's first GPU, so one thread of a process can be delayed. With `NCCL_TESTS_SPLIT`, the rank is delayed in every split communicator. Only active with `RCCL_TESTS_TIMING_DIAG` set, so the delay is always recorded.

## Unit tests

Unit tests for rccl-tests are implemented with pytest (python3 is also required). Several notes for the unit tests:

1. The `LD_LIBRARY_PATH` environment variable will need to be set to include `/path/to/rccl-install/lib/` in order to run the unit tests.
2. The `HSA_FORCE_FINE_GRAIN_PCIE` environment variable will need to be set to 1 in order to run the unit tests which use fine-grained memory type.

The unit tests can be invoked within the rccl-tests root, or in the test subfolder. An example call to the unit tests:
```shell
$ LD_LIBRARY_PATH=/path/to/rccl-install/lib/ HSA_FORCE_FINE_GRAIN_PCIE=1 python3 -m pytest
```

## Copyright

NCCL tests are provided under the BSD license. All source code and accompanying documentation is copyright (c) 2016-2026, NVIDIA CORPORATION. All rights reserved.

All modifications are copyright (c) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
