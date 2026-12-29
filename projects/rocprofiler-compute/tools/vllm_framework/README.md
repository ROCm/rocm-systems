# vLLM profiling scripts

These scripts profile the vLLM samples in [`sample/vllm_framework/`](../../sample/vllm_framework/README.md) with ROCm Compute Profiler, then analyze the workload. They take no options.

- `profile_vllm_offline.py`: profiles the System Speed-of-Light block for a whole run of `vllm_inference.py`, with `--iteration-multiplexing`.
- `profile_vllm_online.py`: starts `vllm_server.py` and runs `vllm_client.py` once to warm up the server. Then it attaches to the server with `--set compute_thruput_util`, runs the client again, detaches, and stops the server.

Each script writes its workload to `workloads/vllm_offline_<timestamp>` or `workloads/vllm_online_<timestamp>` in the current folder. Then it runs `rocprof-compute analyze` on that workload.

`profile_vllm_offline.py` sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` when the variable is unset. It stops when the variable has another value. [Profile vLLM workloads](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/how-to/profile/mode.html#profile-vllm-workloads) explains why.

## Run

From `projects/rocprofiler-compute`, in a vLLM image from [`docker/README.md`](../../docker/README.md):

```shell
python tools/vllm_framework/profile_vllm_offline.py
python tools/vllm_framework/profile_vllm_online.py
```

## Known issue: online profiling is not supported

`profile_vllm_online.py` fails to attach, with `Cannot find librocprofiler-sdk-tool.so in the ROCm installation of process <pid>`. `profile_vllm_offline.py` does not attach, so it is not affected.

- To attach, rocprofiler-register must load `librocprofiler-sdk-attach.so` into the target. It skips that library when it can see the symbol `rocprofiler_configure`.
- `libtorch_cpu.so` defines `rocprofiler_configure` in recent ROCm PyTorch builds. It is how Kineto, the PyTorch profiler, registers with rocprofiler-sdk.
- vLLM loads `libtorch_cpu.so` with `RTLD_GLOBAL` before it imports PyTorch, so that `torch.profiler` can trace the GPU. This makes the symbol visible to rocprofiler-register.
- vLLM runs the GPU kernels in a child process, `VLLM::EngineCore`, not in the server process that the script attaches to.
