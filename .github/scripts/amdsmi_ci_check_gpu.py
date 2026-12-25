#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fail an AMDSMI CI job early if its runner has no GPU of the gfx target the job was routed for.

A job is routed by the runner label lstt-<gfx> (for example lstt-gfx1201). Some hosts own more
than one GPU model, so this reads the KFD topology and checks that a GPU of the target is there,
and prints every GPU it finds so the log shows what the job ran next to.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional

# Runs under the container's own python3, which is 3.6 on RHEL8: keep the syntax old.

KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def gfx_name(version: int) -> str:
    """KFD gfx_target_version (for example 90010) to a gfx name (gfx90a)."""
    return f"gfx{version // 10000}{(version // 100) % 100}{version % 100:x}"


def gpu_targets(nodes_dir: Path) -> List[str]:
    """The gfx target of every GPU node, in node order. CPU nodes have no target."""
    targets = []
    for node in sorted(nodes_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else -1):
        props_file = node / "properties"
        if not props_file.is_file():
            continue
        version = 0
        for line in props_file.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "gfx_target_version":
                version = int(parts[1])
        if version:
            targets.append(gfx_name(version))
    return targets


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gfx", required=True, help="gfx target this job is routed for")
    parser.add_argument("--kfd-nodes", type=Path, default=KFD_NODES, help="KFD topology nodes dir")
    args = parser.parse_args(argv)

    if not args.kfd_nodes.is_dir():
        print(f"::error::No KFD topology at {args.kfd_nodes}: the amdgpu driver is not loaded here")
        return 1
    found = gpu_targets(args.kfd_nodes)
    print(f"GPUs on this host: {' '.join(found) if found else 'none'}")
    if args.gfx not in found:
        print(f"::error::This job is for {args.gfx}, but this runner's GPUs are: {found or 'none'}")
        return 1
    print(f"Found a {args.gfx} GPU")
    return 0


if __name__ == "__main__":
    sys.exit(main())
