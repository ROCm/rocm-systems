# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for tools/config_management/metric_description_manager.py.

Run from the project directory:
    python3 -m pytest tools/test_metric_description_manager.py
"""

from config_management.metric_description_manager import describe_metrics

SECTIONS = {"1.1": "Busy metrics"}
# metric_details() of a made-up view: block 1 shows table 1.1, which the docs list,
# and table 1.2, which they leave out.
DETAILS = {
    "1": ("Block", "", ""),
    "1.1": ("Busy", "", ""),
    "1.1.0": ("Busy Cycles", "(Cycles + $normUnit)", "Cycles the block is busy."),
    "1.2": ("Stalls", "", ""),
    "1.2.0": ("Stall Cycles", "Cycles", "Cycles the block is stalled."),
}
HAND_EDITED_RST = "Cycles the :ref:`block <desc-block>` is busy."


def test_the_docs_get_the_library_text_of_each_listed_table():
    staged = {"Busy metrics": {"Removed Metric": {"plain": "Old.", "rst": "Old."}}}

    descriptions = describe_metrics(SECTIONS, DETAILS, staged)

    assert descriptions == {
        "Busy metrics": {
            "Busy Cycles": {
                "plain": "Cycles the block is busy.",
                "rst": "Cycles the block is busy.",
                "unit": "Cycles per Normalization Unit",
            }
        }
    }


def test_a_hand_edited_rst_is_kept():
    staged = {
        "Busy metrics": {
            "Busy Cycles": {
                "plain": "Cycles the block is busy.",
                "rst": HAND_EDITED_RST,
            }
        }
    }

    descriptions = describe_metrics(SECTIONS, DETAILS, staged)

    assert descriptions["Busy metrics"]["Busy Cycles"]["rst"] == HAND_EDITED_RST
