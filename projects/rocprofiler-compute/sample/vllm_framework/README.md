# vLLM samples

These samples run vLLM inference on one GPU. The vLLM images in [`docker/README.md`](../../docker/README.md) can run them.

- `vllm_inference.py`: offline inference. It loads the model, runs one warmup prompt, then runs the sample prompts and prints the answers.
- `vllm_server.py`: starts a vLLM server. The server replaces the sample's process, so it keeps the same process ID.
- `vllm_client.py`: waits until the server is ready, then sends the sample prompts and prints the answers.
- `vllm_common.py`: the settings that the other samples share, such as the model, the port, and the prompts. Edit them here.

The first run downloads the model, which is about 60 GB.

## Run

From `projects/rocprofiler-compute`, run offline inference:

```shell
python sample/vllm_framework/vllm_inference.py
```

For online inference, start the server in one shell and run the client in another:

```shell
python sample/vllm_framework/vllm_server.py
python sample/vllm_framework/vllm_client.py
```

To profile the samples, use the scripts in [`tools/vllm_framework/`](../../tools/vllm_framework/README.md).
