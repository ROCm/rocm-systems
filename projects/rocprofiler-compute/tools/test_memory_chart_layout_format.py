#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for the memory chart layout formatter."""

import json

import memory_chart_layout_format
from memory_chart_layout_format import format_layout, layout_view_errors

from memory_chart.loader import Layouts, layout_files


def reversed_keys(value):
    """*value* with the key order of every object reversed."""
    if isinstance(value, dict):
        return {k: reversed_keys(value[k]) for k in reversed(list(value))}
    if isinstance(value, list):
        return [reversed_keys(v) for v in value]
    return value


def test_keys_and_blocks_are_written_in_canonical_order():
    for path in layout_files():
        text = path.read_text(encoding="utf-8")
        data = reversed_keys(json.loads(text))
        data["blocks"].reverse()
        assert format_layout(data) == text, path.name


def test_layout_view_errors_name_the_metrics_that_one_side_lacks(monkeypatch):
    layout = Layouts.for_arch("gfx950")
    dropped, *kept = sorted(layout.metrics())
    view = {
        "view": "Memory Chart",
        "tables": [
            {
                "title": "Memory Chart",
                "header": {"metric": "Metric", "value": "Value"},
                "metrics": [{"metric": metric} for metric in [*kept, "toy.extra"]],
            }
        ],
    }
    monkeypatch.setattr(
        memory_chart_layout_format, "load_views", lambda arch: {300: view}
    )
    assert layout_view_errors(layout, "gfx950") == [
        f"the gfx950 memory chart metric view does not show ['{dropped}']",
        "the layout does not show these gfx950 metrics: ['toy.extra']",
    ]
