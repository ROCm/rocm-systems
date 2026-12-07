# RCCL Test Suite

Testing infrastructure for ROCm Communication Collectives Library (RCCL).

## Table of Contents
- [Overview](#overview)
- [Testing Frameworks](#testing-frameworks)
- [LL Cleanup Coverage](#ll-cleanup-coverage)

---

## Overview

The RCCL test suite provides following frameworks along with the existing rccl-UnitTests TestBed framework:

## Testing Frameworks

Following is a new testing framework for running single node & single process test in isolation:

### 1. Process Isolated Test Framework
Run tests in isolated processes with clean environment settings.

📄 **[Full Documentation](common/ProcessIsolatedTestFramework.md)**

### 2. MPI Test Framework
Base class for multi-process distributed tests using MPI. Logging: environment-driven **per-rank log files** (`RCCL_MPI_LOG_ALL_RANKS`), **`TEST_*` macros** with `NCCL_DEBUG`, and scoped **`MPIHelpers::TestLogAssertionContext`** for asserting NCCL lines (see the summary tables in the doc).

📄 **[Full Documentation](common/MPITestFramework.md)**

## LL Cleanup Coverage

The normal LL cleanup boundary requires about 2^31 steps on one connection.
Measure the runtime before scheduling a full wrap run. If it exceeds the test
budget, configure a separate Debug test build with `-DBUILD_TESTS=ON` and
`-DRCCL_TEST_LL_CLEANUP=ON`. This enables the existing `TEST_LL_CLEANUP` variant:
the cleanup mask is `0x78` and the flag period is `0x100`. The option is off by
default and rejects non-Debug builds or builds without tests.

This changes the LL wire flags. Every rank must load the same test-only library.
Never mix it with a normal RCCL build or deploy it for production. Keep its
build, profiles, and coverage report separate from the ordinary coverage build.

On two nodes with eight GPU ranks each, run `all_reduce_perf` against that
library with `NCCL_ALGO=Ring NCCL_PROTO=LL` and
`-d int8 -o sum -b 8 -e 8 -n 500 -w 0 -c 1 -g 1`. Require correct data, Ring/LL
selection, a clean exit, and positive matching device counters for the cleanup
write in `incSend` and cleanup-size publication in `waitSend`. A short-mask run
does not prove that the normal 32-bit flag period was crossed.
