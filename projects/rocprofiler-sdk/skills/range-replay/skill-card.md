# Skill Card

## Description

Uses ROCprofiler-SDK / `rocprofv3` experimental range replay (`--replay-mode range-host`) to collect multiple hardware counter groups over a marked phase of a GPU application in one run — prioritizing the function-based ROCTx API (`roctxRangePushA`, `roctxRangePop`, `roctxTrackHostMemory`) with the removable `ROCPROFILER_RANGE_REPLAY_HOST_BEGIN` macro as a side option — verifies pass consistency, and diagnoses declines and divergence.

## Owner

rocprofiler-sdk (a project in [rocm-systems](https://github.com/ROCm/rocm-systems/))

## License

MIT
