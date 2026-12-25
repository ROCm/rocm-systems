<!-- Copyright (c) 2026 Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# AMDF validation

Run these checks from `runtimes`.

```sh
cargo test --workspace --all-targets --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all --check
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
python3 ddi/libamdf/tests/abi/check_layout.py
```

The ABI probe compares layouts and constants from the mirrored C headers
and the checked-in Rust bindings. To check the mirror itself, use the
[pinned HRX System checkout](../../../api-headers/README.md#source-authority).

```sh
python3 ddi/libamdf/tests/abi/check_layout.py --hrx-system /path/to/hrx-system
```

This verifies the entire header set byte for byte after replacing just the
copyright and license notice. It then compiles the C probe against HRX
System's headers. To include this check in CTest, configure with
`-DROCM_RUNTIMES_HRX_SYSTEM=/path/to/hrx-system`. With no checkout
specified, `amdf.layout` compares the bundled C headers with the Rust bindings.

CTest compiles the Rust probe from the `runtimes/` workspace so relative linker
arguments resolve as they do in Cargo. The layout executables run from the
CTest source directory, `runtimes/ddi/libamdf/`.
For an LLVM-instrumented CTest build, set `LLVM_PROFILE_FILE` to an absolute
path such as `/path/to/build/%m-%p.profraw`. Each instrumented layout executable
writes a separate raw profile. The
[runtime coverage runner](../../../docs/testing/runtime-coverage.md) uses this
filename pattern and instruments Rust by default.

After a [CMake build](../../../README.md) with testing enabled, run the
[native C probes](abi/) for core v20, GPU v1–v6, memory and queue operations.
The first command needs no GPU. The second requires Linux GPU access and adds
memory and empty-queue checks. On a single GPU, the combined library
also checks that a shared HSA host lock prevents AMDF backing release
until unlock.

```sh
ctest --test-dir /tmp/rocddi-cmake -R '^amdf\.' --output-on-failure
AMDF_REQUIRE_GPU=1 ctest --test-dir /tmp/rocddi-cmake \
  -R '^amdf\.smoke\.(memory|queue)$' --output-on-failure
```

The queue probe normally leaves every queue empty. On a GFX1201 GPU, the
following opt-in mode also submits two SDMA buffers containing only NOPs
through the kernel queue. It checks each returned completion point before
releasing command memory. The environment variable requires at least one
matching family.

```sh
AMDF_REQUIRE_GPU=1 AMDF_REQUIRE_KERNEL_SDMA=1 ctest --test-dir /tmp/rocddi-cmake \
  -R '^amdf\.smoke\.queue$' --output-on-failure
```

On Linux x86-64 with a GFX1201 GPU, the opt-in
[cross-frontend queue fault probes](../../rocddi/tests/gpu/README.md)
exercise native error handling.

```sh
ddi/rocddi/tests/gpu/run_queue_faults.sh /tmp/rocddi-cmake/lib
```

The [GPU examples](../examples/README.md) provide build commands and checked
workloads for memory, PM4, AQL, and SDMA. Cargo tests do not execute those
GPU workloads or the upstream CTS. The [API support map](../docs/api-support.md)
lists the implemented requests and their hardware limits.
