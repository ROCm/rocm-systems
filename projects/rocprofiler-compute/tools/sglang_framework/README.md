# SGLang profiling scripts

These scripts profile the SGLang samples in [`sample/sglang_framework/`](../../sample/sglang_framework/README.md) with ROCm Compute Profiler, then analyze the workload. They take no options.

- `profile_sglang_offline.py`: profiles the System Speed-of-Light block for a whole run of `sglang_inference.py`, with `--iteration-multiplexing`.
- `profile_sglang_online.py`: starts `sglang_server.py` and runs `sglang_client.py` once to warm up the server. Then it attaches to the server with `--set compute_thruput_util`, runs the client again, detaches, and stops the server.

Each script writes its workload to `workloads/sglang_offline_<timestamp>` or `workloads/sglang_online_<timestamp>` in the current folder. Then it runs `rocprof-compute analyze` on that workload.

## Run

From `projects/rocprofiler-compute`, in an SGLang image from [`docker/README.md`](../../docker/README.md):

```shell
python tools/sglang_framework/profile_sglang_offline.py
python tools/sglang_framework/profile_sglang_online.py
```

## Known issue: no counter data with `sgl.Engine`

rocprof-compute collects no counter data from a workload that uses `sgl.Engine`. The profile ends with "No GPU kernel data collected", and analyze then fails with `KeyError: 'Kernel_Name'`. `sgl.Engine` runs the GPU kernels in a scheduler child process, and rocprof-compute collects no counters from that process.

Run the model in the profiled process instead, as `sglang_inference.py` does. [Profile SGLang workloads](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/how-to/profile/mode.html#profile-sglang-workloads) has the details.

## Known issue: online profiling is not supported

`profile_sglang_online.py` fails to attach, with `Cannot find librocprofiler-sdk-tool.so in the ROCm installation of process <pid>`, when the image's PyTorch defines `rocprofiler_configure` in `libtorch_cpu.so`. `profile_sglang_offline.py` does not attach, so it is not affected.

- To attach, rocprofiler-register must load `librocprofiler-sdk-attach.so` into the target. It skips that library when it can see the symbol `rocprofiler_configure`.
- `libtorch_cpu.so` defines `rocprofiler_configure` in recent ROCm PyTorch builds. It is how Kineto, the PyTorch profiler, registers with rocprofiler-sdk.
- SGLang runs the GPU kernels in a scheduler child process, not in the server process that the script attaches to.
