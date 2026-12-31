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
