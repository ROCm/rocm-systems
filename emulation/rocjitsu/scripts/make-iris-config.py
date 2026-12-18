#!/usr/bin/env python3

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Create a local peer-connected GPU configuration for the Iris corpus."""

import argparse
import itertools
import json
from pathlib import Path

PROFILES = {
    "gfx942": "gfx942_cdna3_kmd.json",
    "gfx950": "gfx950_mi350x_kmd.json",
    "gfx1250": "gfx1250_mi455x.json",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, choices=PROFILES)
    parser.add_argument("--ranks", required=True, type=int, choices=(2, 8))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    profiles = Path(__file__).resolve().parents[1] / "configs"
    config = json.loads((profiles / PROFILES[args.target]).read_text())
    gpu = config["vm"]["gpu"]
    device = gpu["device"]
    gpu_id = device["gpu_id"]
    unique_id = device.get("unique_id") or gpu_id
    gpus = [
        {
            "id": f"g{rank}",
            "gpu_id": gpu_id + rank,
            "unique_id": unique_id + rank,
            "location_id": (3 + rank) << 8,
            "drm_render_minor": 128 + rank,
        }
        for rank in range(args.ranks)
    ]
    gpu["pci"] = {"vram_aperture_bytes": 4 << 30}
    config["max_ticks"] = 0
    config["local_node"] = "node0"
    config["system"] = {
        "nodes": [{"id": "node0", "gpus": gpus}],
        "endpoints": [
            {"id": f"e{index}", "kind": "gpu", "gpu": instance["id"]}
            for index, instance in enumerate(gpus)
        ],
        "links": [
            {"src": f"e{src}", "dst": f"e{dst}", "link_class": "infinity_fabric"}
            for src, dst in itertools.combinations(range(args.ranks), 2)
        ],
        "coherence_domains": [
            {"id": "local", "gpus": [instance["id"] for instance in gpus]}
        ],
        "advertise_sdma_peer_links": True,
    }
    args.output.write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
