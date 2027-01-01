# LLM inference sample

`torch_llm_inference.py` runs text generation with the Qwen2.5-7B-Instruct model from Hugging Face. It loads the model in BF16 and answers four short prompts in one batch. Each answer is at most 30 new tokens. Generation runs twice: once to warm up, and once to measure the time.

## Install

Install PyTorch and ROCm as described in the [PyTorch requirements](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/how-to/profile/mode.html#torch-trace-requirements). Then install the other dependencies:

```bash
pip install -r requirements.txt
```

## Profile

```bash
rocprof-compute profile -n torch_llm_inference -- python3 ./torch_llm_inference.py
```

## Model download

The first run downloads the model from Hugging Face. The model weights take about 15 GB, both on disk and in GPU memory. Hugging Face saves the model in `~/.cache/huggingface/hub`. To save it in another directory, set `HF_HOME`.
