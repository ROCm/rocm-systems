#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Check memory chart layouts and rewrite them in the canonical style.

The loader checks each file first, and the memory chart metric view of each arch
of the file must show the same metrics. The file is then written with keys in the
loader's order, blocks column by column (each block followed by its nested
blocks, then the column's blocks above and below the grid), one block, metric, or
arrow per line, and a blank line between columns and between arrows of different
block pairs.

Usage:
    tools/memory_chart_layout_format.py           # rewrite every layout
    tools/memory_chart_layout_format.py --check   # report unformatted layouts and
                                                  # exit 1 without changing them
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from memory_chart.loader import (
    ARROW_KEYS,
    BLOCK_KEYS,
    ITEM_KEYS,
    LAYOUT_KEYS,
    SCOPE_KEYS,
    Keys,
    Layout,
    LayoutError,
    layout_files,
    layout_from_json,
    load_layout,
)
from rocprof_compute_soc.metric_views.loader import iter_view_metrics, load_views
from utils.utils_common import MEMORY_CHART_PANEL_ID


def _inline(obj: dict[str, Any], keys: Keys) -> str:
    return ", ".join(
        f"{json.dumps(k)}: {json.dumps(obj[k])}" for k in keys.order if k in obj
    )


def _block(block: dict[str, Any]) -> list[str]:
    header = _inline({k: v for k, v in block.items() if k != "content"}, BLOCK_KEYS)
    content = block.get("content") or []
    if not content:
        return [f"    {{{header}}}"]
    lines = [f'    {{{header}, "content": [']
    for i, item in enumerate(content):
        sep = "," if i < len(content) - 1 else ""
        lines.append(f"      {{{_inline(item, ITEM_KEYS)}}}{sep}")
    lines.append("    ]}")
    return lines


def _blocks(data: dict[str, Any]) -> list[str]:
    by_id = {block["id"]: block for block in data["blocks"]}
    layout = layout_from_json(Path("layout"), data)
    ordered = list(layout.blocks())
    # A blank line before the first block of every column after the first
    column_starts = {column[0].id for column in layout.columns[1:]}
    lines = ['  "blocks": [']
    for i, block in enumerate(ordered):
        if block.id in column_starts:
            lines.append("")
        sub = _block(by_id[block.id])
        sub[-1] += "," if i < len(ordered) - 1 else ""
        lines.extend(sub)
    lines.append("  ],")
    return lines


def _arrows(arrows: list[dict[str, Any]]) -> list[str]:
    lines = ['  "arrows": [']
    for i, arrow in enumerate(arrows):
        pair = (arrow["from"], arrow["to"])
        if i and pair != (arrows[i - 1]["from"], arrows[i - 1]["to"]):
            lines.append("")
        sep = "," if i < len(arrows) - 1 else ""
        lines.append(f"    {{{_inline(arrow, ARROW_KEYS)}}}{sep}")
    lines.append("  ]")
    return lines


def layout_view_errors(layout: Layout, arch: str) -> List[str]:
    """Return how the memory chart metric view of arch and the layout disagree: a
    metric that only one of them shows, or a metric that the metric view shows
    twice."""
    memory_chart_view = {MEMORY_CHART_PANEL_ID: load_views(arch)[MEMORY_CHART_PANEL_ID]}
    view_metrics = Counter(
        entry["metric"] for _, entry in iter_view_metrics(memory_chart_view)
    )
    errors = [
        f"the {arch} memory chart metric view shows {metric_id} twice"
        for metric_id, count in view_metrics.items()
        if count > 1
    ]
    unshown = sorted(layout.metrics() - set(view_metrics))
    if unshown:
        errors.append(f"the {arch} memory chart metric view does not show {unshown}")
    missing = sorted(set(view_metrics) - layout.metrics())
    if missing:
        errors.append(f"the layout does not show these {arch} metrics: {missing}")
    return errors


def layout_errors(path: Path) -> List[str]:
    """Return the errors of a layout file: why the loader rejects it, or how the
    memory chart metric view of one of its archs disagrees with it."""
    try:
        layout = load_layout(path)
    except LayoutError as error:
        return [str(error)]
    return [
        f"{path.name}: {error}"
        for arch in layout.archs
        for error in layout_view_errors(layout, arch)
    ]


def format_layout(data: dict[str, Any]) -> str:
    """The canonical text of a layout."""
    lines = ["{"]
    for key in LAYOUT_KEYS.order:
        if key == "blocks":
            lines += _blocks(data)
        elif key == "arrows":
            lines += _arrows(data["arrows"])
        elif key == "scope":
            lines.append(f'  "scope": {{{_inline(data["scope"], SCOPE_KEYS)}}},')
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(data[key])},")
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help="report unformatted layouts and exit 1 without changing them",
    )
    args = parser.parse_args()
    stale = []
    for path in layout_files():
        errors = layout_errors(path)
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        if errors:
            return 1
        text = path.read_text(encoding="utf-8")
        canonical = format_layout(json.loads(text))
        if text != canonical:
            stale.append(path.name)
            if not args.check:
                path.write_text(canonical, encoding="utf-8")
    for name in stale:
        print(f"{'needs formatting' if args.check else 'formatted'}: {name}")
    return 1 if stale and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
