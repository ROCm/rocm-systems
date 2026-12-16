# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

import os
import sys


def _is_snapshot_directory(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json"))


def resolve_model(model, weights=""):
    if weights:
        if _is_snapshot_directory(weights):
            return weights
        sys.stderr.write(
            "model-weights is not a snapshot directory with config.json: {}\n".format(
                weights
            )
        )
        raise SystemExit(2)
    if _is_snapshot_directory(model):
        return model
    name = os.path.basename(model.rstrip("/"))
    local_dir = os.path.join(os.environ.get("HF_HOME", "/models"), name)
    if name != "hub" and _is_snapshot_directory(local_dir):
        return local_dir
    return model
