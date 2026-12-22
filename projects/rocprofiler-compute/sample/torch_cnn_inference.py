#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""
PyTorch GPU Inference Example for Profiling

    rocprof-compute profile -n torch_cnn_inference -- python3 ./torch_cnn_inference.py
"""

import sys
import time

import torch
import torch.nn as nn


# Simple CNN model for inference
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def main():
    print("=" * 60)
    print("PyTorch GPU Inference Example")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("GPU is required for this sample. Exiting.")
        sys.exit(1)
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch version: {torch.__version__}")

    # Create model
    print("\nCreating model...")
    model = SimpleCNN(num_classes=1000).to(device)
    model.eval()

    # Create dummy input (batch of 16 images, 224x224)
    batch_size = 16
    input_tensor = torch.randn(batch_size, 3, 224, 224, device=device)

    # Warmup runs
    print("\nWarmup runs...")
    with torch.no_grad():
        for _ in range(10):
            _ = model(input_tensor)
    torch.cuda.synchronize()

    # Benchmark inference
    print("\nRunning inference benchmark...")
    num_iterations = 100

    torch.cuda.synchronize()
    start_time = time.time()

    with torch.no_grad():
        for i in range(num_iterations):
            output = model(input_tensor)

    torch.cuda.synchronize()
    end_time = time.time()

    total_time = end_time - start_time
    avg_time = total_time / num_iterations
    throughput = (batch_size * num_iterations) / total_time

    print("\nResults:")
    print(f"  Total time: {total_time:.3f} seconds")
    print(f"  Average inference time: {avg_time * 1000:.2f} ms")
    print(f"  Throughput: {throughput:.1f} images/second")
    print(f"  Output shape: {output.shape}")

    print("\nDone!")


if __name__ == "__main__":
    main()
