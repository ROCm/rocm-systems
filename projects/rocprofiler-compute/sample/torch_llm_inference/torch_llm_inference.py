#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""
PyTorch Qwen2.5 7B Inference Example
Usage:
    python torch_llm_inference.py

Prerequisites:
    pip install -r requirements.txt
"""

import sys
import time
import warnings

import torch

# Suppress some warnings for cleaner output
warnings.filterwarnings("ignore", category=UserWarning)

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError:
    print("Error: transformers library not installed")
    print("Install with: pip install -r requirements.txt")
    sys.exit(1)


# Sample prompts for realistic inference (short answers)
SAMPLE_PROMPTS = [
    "What is 2+2?",
    "Name three colors.",
    "What is the capital of France?",
    "How many days in a week?",
]


def get_model_size(model):
    """Calculate total model parameters."""
    total_params = sum(p.numel() for p in model.parameters())
    if total_params > 1e9:
        return f"{total_params / 1e9:.1f}B parameters"
    elif total_params > 1e6:
        return f"{total_params / 1e6:.1f}M parameters"
    else:
        return f"{total_params:,} parameters"


def main():
    print("=" * 60)
    print("PyTorch Qwen2.5 7B Inference Example")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("GPU is required for this sample. Exiting.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch version: {torch.__version__}")

    # Sensible defaults
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    batch_size = 4
    max_new_tokens = 30

    print("\nConfiguration:")
    print(f"  Model: {model_name}")
    print("  Precision: BF16")
    print(f"  Batch size: {batch_size}")
    print(f"  Max new tokens: {max_new_tokens}")

    # Load model with BF16
    print("\nLoading model (this may take a minute on first run)...")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
        )
    except Exception as e:
        print(f"\nError loading model: {e}")
        print("\nTroubleshooting:")
        print("  1. Check internet connection")
        print("  2. Verify enough GPU memory available")
        print("  3. Try: pip install --upgrade transformers accelerate")
        sys.exit(1)

    model.eval()

    print(f"Model loaded: {get_model_size(model)}")
    print(f"Model device: {model.device}")

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Fix padding warning for decoder-only models

    # Pre-tokenize inputs (industry standard: exclude from benchmark)
    print("\nPre-tokenizing sample prompts...")
    prompts_batch = SAMPLE_PROMPTS[:batch_size]

    # Tokenize once and cache
    tokenized = tokenizer(
        prompts_batch,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    )
    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)

    print(f"Input shape: {input_ids.shape}")
    print("Prompts:")
    for i, prompt in enumerate(prompts_batch):
        print(f"  [{i + 1}] {prompt[:60]}...")

    # Warmup runs
    print("\nWarmup runs...")
    with torch.no_grad():
        for _ in range(1):
            _ = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,  # Greedy decoding for consistency
                use_cache=True,  # Enable KV-cache
            )
    torch.cuda.synchronize()

    # Benchmark inference (timing only model.generate)
    print("\nRunning inference benchmark...")
    num_iterations = 1

    torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        for i in range(num_iterations):
            output_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
            )

    torch.cuda.synchronize()
    end_time = time.time()

    # Calculate metrics
    total_time = end_time - start_time
    avg_time = total_time / num_iterations

    # Count only answer tokens, without the prompt, padding or end-of-sequence tokens.
    generated = output_ids[:, input_ids.shape[1] :].cpu()
    special_ids = torch.tensor(tokenizer.all_special_ids)
    total_output_tokens = (
        int((~torch.isin(generated, special_ids)).sum()) * num_iterations
    )
    throughput = total_output_tokens / total_time

    # Memory stats
    peak_memory_gb = torch.cuda.max_memory_allocated() / 1e9

    print("\nResults:")
    print(f"  Total time: {total_time:.3f} seconds")
    print(f"  Average inference time: {avg_time * 1000:.2f} ms")
    print(f"  Throughput: {throughput:.1f} tokens/second")
    print(f"  Output shape: {output_ids.shape}")
    print(f"  Peak GPU memory: {peak_memory_gb:.2f} GB")

    # Show all generated outputs
    print("\n" + "=" * 60)
    print("Generated Outputs:")
    print("=" * 60)
    for i, (prompt, output) in enumerate(zip(prompts_batch, output_ids)):
        generated_text = tokenizer.decode(output, skip_special_tokens=True)
        # Extract only the generated part (remove prompt)
        response = generated_text[len(prompt) :].strip()
        print(f"\n[{i + 1}] Prompt: {prompt}")
        print(f"    Response: {response}\n")

    print("Done!")


if __name__ == "__main__":
    main()
