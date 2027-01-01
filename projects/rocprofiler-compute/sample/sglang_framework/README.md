# SGLang samples

These samples run SGLang inference on one GPU. The SGLang images in [`docker/README.md`](../../docker/README.md) can run them.

- `sglang_inference.py`: offline inference in a single process, without `sgl.Engine`, so that a profiler can collect its counters. It loads the model, runs one warmup prompt, then runs the sample prompts and prints the answers.
- `sglang_server.py`: starts an SGLang server. The server replaces the sample's process, so it keeps the same process ID.
- `sglang_client.py`: waits until the server is ready, then sends the sample prompts and prints the answers.
- `sglang_common.py`: the settings that the other samples share, such as the model, the port, and the prompts. Edit them here.

The first run downloads the model, which is about 60 GB.

## Run

From `projects/rocprofiler-compute`, run offline inference:

```shell
python sample/sglang_framework/sglang_inference.py
```

For online inference, start the server in one shell and run the client in another:

```shell
python sample/sglang_framework/sglang_server.py
python sample/sglang_framework/sglang_client.py
```

To profile the samples, use the scripts in [`tools/sglang_framework/`](../../tools/sglang_framework/README.md).
