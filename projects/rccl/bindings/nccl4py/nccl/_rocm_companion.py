# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refuse an nccl-extensions beside this nccl4py that is not its match.

The same check lives in ``nccl/_extensions/_rocm_check.py`` in the nccl-extensions port, which
is the other half of the pair. It is duplicated rather than shared because the two are separate
distributions and nccl4py is the lower one: it has to work installed on its own.

The generated ``nccl/_rocm_init.py`` passes the versions, which only the build knows.
"""

from __future__ import annotations


def check_companion(
    companion: str, required: str, this: str, this_version: str, reinstall: str,
    targets: tuple[str, ...] = ("gfx90a", "gfx942", "gfx950"),
) -> None:
    """Raise ImportError when the installed ``companion`` is not the one ``this`` needs.

    ``nccl-extensions`` and ``nccl4py`` are both names NVIDIA publishes on PyPI, at higher
    versions than this port's, and both distributions unpack into the same ``nccl`` namespace.
    So a bare ``pip install`` of either replaces one half of the pair with CUDA code, which then
    fails several imports later with something that names neither package. Say it here instead.

    ``reinstall`` is the nccl-extensions local version the fix should name, which puts both
    halves back whichever one is wrong, and ``targets`` the architectures this build
    actually shipped a device extra for, since a run may select any subset.

    The companion being absent is not an error: it is either a plain missing dependency, which
    reports itself, or nccl4py installed on its own, which is supported.
    """
    import importlib.metadata as metadata

    try:
        found = metadata.version(companion)
    except metadata.PackageNotFoundError:
        return
    if found == required:
        return
    raise ImportError(
        f"{companion} {found} is installed, but {this} {this_version} needs "
        f"{companion} {required}. PyPI carries NVIDIA's CUDA {companion} under the same name at "
        f"a higher version, so a bare `pip install {companion}` replaces the ROCm port with it. "
        "Reinstall the pair by its exact local version, from the directory the two wheels "
        "are in, with the ROCm index for the SDK they pin:\n"
        f'    pip install --find-links <wheel directory> --extra-index-url <ROCm index> '
        f'--pre "nccl-extensions[device-{targets[0]}]=={reinstall}"\n'
        f"({', '.join('device-' + t for t in targets)}, for the GPUs in this machine. "
        "No index serves these wheels yet, so they come from a RCCL M2N wheels run.)"
    )


__all__ = ["check_companion"]
