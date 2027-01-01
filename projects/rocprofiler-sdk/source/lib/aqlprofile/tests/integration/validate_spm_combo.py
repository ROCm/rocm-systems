# MIT License
#
# Copyright (c) 2023-2025 Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _parse_blocks(text: str) -> list[dict[str, int]]:
    blocks: list[dict[str, int]] = []
    current_name: str | None = None
    current_map: dict[str, int] = {}

    header_re = re.compile(r"^Name:\s+(.*)$")
    kv_re = re.compile(r"^\s*-\s*([^:]+):\s*(-?\d+)\s*$")

    for line in text.splitlines():
        header = header_re.match(line)
        if header:
            if current_name == "SPM smoke" and current_map:
                blocks.append(current_map)
            current_name = header.group(1)
            current_map = {}
            continue

        kv = kv_re.match(line)
        if kv and current_name == "SPM smoke":
            current_map[kv.group(1).strip()] = int(kv.group(2))

    if current_name == "SPM smoke" and current_map:
        blocks.append(current_map)

    return blocks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    text = Path(args.input).read_text(encoding="utf-8")
    blocks = _parse_blocks(text)
    assert blocks, "No SPM smoke block found"

    for idx, block in enumerate(blocks):
        assert block["CPC_CPC_STAT_BUSY"] != 0, f"SPM block {idx}: CPC_CPC_STAT_BUSY == 0"
        assert (
            block["CPF_CPF_STAT_BUSY.32"] != 0
        ), f"SPM block {idx}: CPF_CPF_STAT_BUSY.32 == 0"
        assert block["SQ_WAVES"] != 0, f"SPM block {idx}: SQ_WAVES == 0"
        assert block["TCP_TOTAL_READ"] != 0, f"SPM block {idx}: TCP_TOTAL_READ == 0"
        assert (
            block["TCP_TOTAL_READ.32"] == block["TCP_TOTAL_READ"]
        ), f"SPM block {idx}: TCP_TOTAL_READ.32 != TCP_TOTAL_READ"

    pairs: list[tuple[dict[str, int], dict[str, int]]] = []
    current_name: str | None = None
    current_map: dict[str, int] = {}
    pending_pmc: dict[str, int] | None = None
    header_re = re.compile(r"^Name:\s+(.*)$")
    kv_re = re.compile(r"^\s*-\s*([^:]+):\s*(-?\d+)\s*$")

    def finalize_block(name: str | None, block: dict[str, int]) -> None:
        nonlocal pending_pmc
        if not name or not block:
            return
        if name == "CopyWorkload" and "SQ_WAVES" in block and "TCP_TOTAL_READ" in block:
            pending_pmc = dict(block)
            return
        if name == "SPM smoke" and pending_pmc is not None:
            pairs.append((pending_pmc, dict(block)))
            pending_pmc = None

    for line in text.splitlines():
        header = header_re.match(line)
        if header:
            finalize_block(current_name, current_map)
            current_name = header.group(1)
            current_map = {}
            continue
        kv = kv_re.match(line)
        if kv:
            current_map[kv.group(1).strip()] = int(kv.group(2))

    finalize_block(current_name, current_map)

    assert pairs, "No PMC/SPM combo blocks found"

    for idx, (pmc_block, spm_block) in enumerate(pairs):
        assert pmc_block["SQ_WAVES"] == spm_block["SQ_WAVES"] != 0, (
            f"Block {idx}: SQ_WAVES PMC={pmc_block['SQ_WAVES']} "
            f"SPM={spm_block['SQ_WAVES']}"
        )
        assert pmc_block["TCP_TOTAL_READ"] == spm_block["TCP_TOTAL_READ"] != 0, (
            f"Block {idx}: TCP_TOTAL_READ PMC={pmc_block['TCP_TOTAL_READ']} "
            f"SPM={spm_block['TCP_TOTAL_READ']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
