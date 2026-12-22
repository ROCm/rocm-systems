# SGLang profiling scripts

These scripts profile the SGLang samples in [`sample/sglang_framework/`](../../sample/sglang_framework/README.md) with ROCm Compute Profiler, then analyze the workload. They take no options.

- `profile_sglang_offline.py`: profiles the System Speed-of-Light block for a whole run of `sglang_inference.py`, with `--iteration-multiplexing`.
- `profile_sglang_online.py`: starts `sglang_server.py` and runs `sglang_client.py` once to warm up the server. Then it attaches to the server with `--set compute_thruput_util`, runs the client again, detaches, and stops the server.

Each script writes its workload to `workloads/sglang_offline_<timestamp>` or `workloads/sglang_online_<timestamp>` in the current folder. Then it runs `rocprof-compute analyze` on that workload.

## Run

From `projects/rocprofiler-compute`, in an image with SGLang:

```shell
python tools/sglang_framework/profile_sglang_offline.py
python tools/sglang_framework/profile_sglang_online.py
```
