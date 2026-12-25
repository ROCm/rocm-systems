# `testv2` Integration Tool

This directory contains the `aqlprofile` v2 integration tool, historically called `testv2`.

It is an internal validation tool for the in-tree `aqlprofile` implementation. It is
not a public end-user profiler like `rocprofv3`.

## Purpose

`testv2` exercises the in-tree `aqlprofile` v2 PMC and SPM APIs directly against a HIP
workload. It is useful for:

- validating packet generation and stop behavior before exposing a change through the SDK
- checking architecture-specific counter definitions
- running focused PMC or SPM smoke tests on live hardware
- validating YAML-defined counter groups without rebuilding the whole SDK test tree

The tool consists of two parts:

- `testv2`: a HIP executable that runs the selected workload and collects PMC/SPM data
- `libintercept.so`: an HSA tool loaded through `HSA_TOOLS_LIB` that enables profiling on
  created queues and publishes the HSA API table used by the in-tree `aqlprofile` code

## Build

The targets are built under `source/lib/aqlprofile/tests/integration`:

- `aqlprofile-v2-test` -> `testv2`
- `aqlprofile-v2-intercept` -> `libintercept.so`

These are usually rebuilt with a targeted command such as:

```bash
cmake --build <build-dir> --target aqlprofile-v2-test aqlprofile-v2-intercept -j
```

## Environment

`testv2` requires:

- `HSA_TOOLS_LIB=<path-to-libintercept.so>`

`testv2` assumes ROCm is already runnable on the system. If a normal HIP application needs ROCm
environment setup on your machine, `testv2` needs the same setup.

Optional environment variables:

- `AQLPROFILE_TESTV2_MODE=all|pmc|spm`
  - selects which job types from the YAML input are executed
  - default: infer from the YAML input; run both PMC and SPM jobs when both are present

## Command Line

`testv2` currently supports two command-line options:

```text
--input, -i           Input YAML file
--extra-counters, -E  Counter-definition YAML file
```

If `--input` is not provided, the tool uses `input.yaml` from the same directory as
`testv2`.

If `--extra-counters` is not provided, the tool uses `counter-defs.yaml` from the same
directory as `testv2`. That default file is the simplified shared set used by the default
`input.yaml` jobs. More specialized counter-definition files can still be passed explicitly with
`--extra-counters`.

## Typical Commands

Run the default SPM jobs:

```bash
export TESTV2_DIR=<build-dir>/source/lib/aqlprofile/tests/integration
export AQLPROFILE_TESTV2_MODE=spm
export HSA_TOOLS_LIB=$TESTV2_DIR/libintercept.so
$TESTV2_DIR/testv2
```

Run with explicit YAML input and explicit counter definitions:

```bash
export TESTV2_DIR=<build-dir>/source/lib/aqlprofile/tests/integration
export AQLPROFILE_TESTV2_MODE=spm
export HSA_TOOLS_LIB=$TESTV2_DIR/libintercept.so
$TESTV2_DIR/testv2 \
    --input <input-yaml> \
    --extra-counters <counter-defs-yaml>
```

Example ROCm environment setup for an unpacked/TheRock-style install:

```bash
export ROCM_PATH=/opt/rocm
export PATH=$ROCM_PATH/bin:$PATH
export LD_LIBRARY_PATH=$ROCM_PATH/lib:$LD_LIBRARY_PATH
export HIP_DEVICE_LIB_PATH=$ROCM_PATH/lib/llvm/amdgcn/bitcode
```

## Input YAML Format

The input file is a YAML map with a top-level `jobs` sequence.

Each job may define:

- `workloads`: a sequence of workload names
- `architectures`: a sequence of architecture selectors
- `pmc`: a sequence of PMC counter names
- `spm`: a sequence of SPM counter names
- `options`: optional per-job knobs

Supported workload names today:

- `copy`
- `atomic`
- `iops1`
- `iops2`
- `iops3`
- `gmi`

Supported `options` fields today:

- `data_size`: workload size
- `spm_interval`: SPM sample interval
- `spm_sample_mode`: `SCLK` or `REFCLK`
- `spm_timeout`: SPM timeout value
- `spm_dump_segments`: enable first-segment dumping on failure or when requested

Example:

```yaml
jobs:
  - architectures: [gfx1201, gfx12]
    workloads: [copy]
    pmc: ["SQ_WAVES"]
    spm: ["CPC_CYCLES", "SPI_BUSY", "SQG_WAVES", "SQ_WAVES.16", "SQ_CYCLES.16"]
    options:
      spm_interval: 512
      spm_sample_mode: REFCLK
      spm_timeout: 100
      spm_dump_segments: false
```

Notes:

- `architectures` is matched by prefix. For example, `gfx12` matches `gfx1200`, `gfx1201`, and
  `gfx1250`.
- When multiple jobs have the same effective workload/counter/options shape, the tool keeps the
  best architecture match.
- For architecture-specific runs, it is best to provide an explicit `architectures` list.
- Use at most one `pmc` key and one `spm` key per job. If multiple counters are needed, put them
  in the same sequence.

## Counter Definition YAML Format

The counter-definition file is a YAML sequence. Each entry names one logical counter and provides
one or more architecture-specific definitions.

Each entry contains:

- `name`: logical counter name used by the input YAML
- `definitions`: sequence of architecture-specific definitions

Each definition may contain:

- `architectures`: sequence of architecture selectors
- `block`: hardware block name such as `CPC`, `CPF`, `SPI`, `SQ`, `SQG`, `TCP`, `TCC`
- `event`: event id
- `block_index`: optional explicit block instance index
- `block_count`: optional number of block instances to expand

Depth suffixes for SPM counters are supported through the logical counter name in the input YAML:

- `.16` -> `AQLPROFILE_SPM_DEPTH_16_BITS`
- `.32` -> `AQLPROFILE_SPM_DEPTH_32_BITS`

Example:

```yaml
- name: CPC_CYCLES
  definitions:
    - architectures: [gfx1201, gfx12]
      block: CPC
      event: 0

- name: SQ_WAVES
  definitions:
    - architectures: [gfx1201, gfx12]
      block: SQ
      event: 4

- name: SQ_CYCLES
  definitions:
    - architectures: [gfx1201, gfx12]
      block: SQ
      event: 2
```

## Output and Failure Behavior

For each SPM smoke job, the tool prints:

```text
Name: SPM smoke
 - <counter>: <value>
 ...
```

Current behavior:

- any SPM counter value `<= 0` is treated as failure
- the tool exits non-zero on invalid input, missing tool setup, unsupported counters, or failed
  workload validation

## Relationship to `rocprofv3`

`rocprofv3` is the public command-line tool and should be the default choice for end-user
profiling, tracing, and validation.

Use `testv2` when you specifically need:

- direct in-tree `aqlprofile` validation
- small focused PMC/SPM smoke tests
- rapid architecture-specific packet/counter bring-up
- YAML-driven internal validation without going through the full SDK tool stack

## Relationship to `ctrl` Test

For lower-level bring-up there is also the older `ctrl` test lineage. Unlike `testv2`, `ctrl`
does not depend on HIP, so it is very useful before HIP is ready and stable at the early stage
of profiler validation on a new GPU. The legacy `ctrl` test is based on `aqlprofile` v1, and it
is being ported to `aqlprofile` v2 as a separate effort.
