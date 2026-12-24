# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Tests for tools/config_management/metric_description_manager.py.

Run from the project directory:
    python3 -m pytest tools/test_metric_description_manager.py
"""

from config_management.metric_description_manager import describe_metrics

# metric_details() of a made-up view: block 1 shows tables 1.1 and 1.2.
DETAILS = {
    "1": ("Block", "", ""),
    "1.1": ("Busy", "", ""),
    "1.1.0": ("Busy Cycles", "Cycles", "Cycles the block is busy."),
    "1.2": ("Stalls", "", ""),
    "1.2.0": ("Stall Cycles", "Cycles", "Cycles the block is stalled."),
}
HAND_EDITED_RST = "Cycles the :ref:`block <desc-block>` is busy."


def test_the_library_text_is_grouped_by_view_and_table_title():
    staged = {"Block": {"Busy": {"Removed Metric": {"plain": "Old.", "rst": "Old."}}}}

    descriptions = describe_metrics(DETAILS, staged)

    assert descriptions == {
        "Block": {
            "Busy": {
                "Busy Cycles": {
                    "plain": "Cycles the block is busy.",
                    "rst": "Cycles the block is busy.",
                    "unit": "Cycles",
                }
            },
            "Stalls": {
                "Stall Cycles": {
                    "plain": "Cycles the block is stalled.",
                    "rst": "Cycles the block is stalled.",
                    "unit": "Cycles",
                }
            },
        }
    }


def test_a_hand_edited_rst_is_kept():
    staged = {
        "Block": {
            "Busy": {
                "Busy Cycles": {
                    "plain": "Cycles the block is busy.",
                    "rst": HAND_EDITED_RST,
                }
            }
        }
    }

    descriptions = describe_metrics(DETAILS, staged)

    assert descriptions["Block"]["Busy"]["Busy Cycles"]["rst"] == HAND_EDITED_RST
