# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run one original hipBLASLt Tensile GEMM with a complete CPU oracle."""

import argparse
import ctypes
import json
import os
from pathlib import Path

TORCH_VERSION = '2.14.0a0+rocm10.1.0a20260812'


def select_target_device(torch):
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        if properties.gcnArchName.split(':')[0] == 'gfx1250':
            torch.cuda.set_device(index)
            return properties
    raise ValueError('required gfx1250 target is not visible to Torch')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plugin', type=Path)
    args = parser.parse_args()

    # The evidence validators remain importable without a Torch installation.
    import numpy as np
    import torch

    assert torch.__version__ == TORCH_VERSION, torch.__version__
    torch.set_num_threads(1)
    dtype = torch.float32
    # Binary fractions avoid frontend random state and rounding ambiguities.
    left = (
        ((torch.arange(33 * 65, dtype=torch.float64) % 17 - 8) / 8)
        .reshape(33, 65)
        .to(dtype)
    )
    # A period of 37 is coprime to the row width and gives 33 distinct rows.
    right = (
        ((torch.arange(33 * 65, dtype=torch.float64) % 37 - 18) / 32)
        .reshape(33, 65)
        .to(dtype)
    )
    bias = (
        ((torch.arange(33 * 33, dtype=torch.float64) % 7 - 3) / 16)
        .reshape(33, 33)
        .to(dtype)
    )
    expected = (left.double() @ right.double().T + bias.double()).to(dtype)
    # Reusing right[0] must change every column after the first, including the tail.
    reused = ((left.double() @ right[0].double())[:, None] + bias.double()).to(dtype)
    if (expected[:, 1:] == reused[:, 1:]).all(dim=0).any():
        raise ValueError('GEMM oracle cannot distinguish reuse of right[0]')
    properties = select_target_device(torch)
    plugin = None
    if args.plugin:
        plugin = ctypes.CDLL(str(args.plugin), mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        plugin.rj_consan_finish.restype = ctypes.c_int
    torch.backends.cuda.preferred_blas_library('hipblaslt')
    actual = torch.addmm(bias.cuda(), left.cuda(), right.cuda().T)
    torch.cuda.synchronize()
    actual = actual.cpu()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, tensor in (
        ('left', left),
        ('right', right),
        ('bias', bias),
        ('expected', expected),
        ('actual', actual),
    ):
        np.save(args.output / (name + '.npy'), tensor.numpy())
    result = {
        'torch': torch.__version__,
        'hip': torch.version.hip,
        'arch': properties.gcnArchName,
        'backend': str(torch.backends.cuda.preferred_blas_library()),
        'shape': [33, 33, 65],
        'dtype': str(actual.dtype),
        'elements': actual.numel(),
        'finite': bool(torch.isfinite(actual).all()),
        'max_abs_error': (actual.double() - expected.double()).abs().max().item(),
        'byte_equal': actual.numpy().tobytes() == expected.numpy().tobytes(),
        'passed': torch.equal(actual, expected),
        'tool_loaded': plugin is not None,
    }
    if plugin:
        result['finish'] = plugin.rj_consan_finish()
    (args.output / 'oracle.json').write_text(json.dumps(result, indent=2) + '\n')
    assert result['passed'] and result['finite'] and result['byte_equal'], result
    assert result.get('finish', 0) == 0, result
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
