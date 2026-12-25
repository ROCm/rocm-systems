# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier:  MIT

"""Shared counter definitions for HW performance counter parsing.

Imported by both the main runtime code and lightweight tooling such as
tools/validate_metric_library.py.
"""

import re
from typing import Any, Dict, List, Set, Tuple

# ---------------------------------------------------------------------------
# Regex patterns for HW counter and variable extraction
# ---------------------------------------------------------------------------

# HW counter name must start with an IP block prefix, followed by an
# underscore-separated suffix of uppercase letters/digits, optionally
# ending with '[' or an aggregation suffix (_sum, _avr, _max, _min).
# IP block prefixes for PMC-style names (aligned with analysis YAML / tooling).
HW_COUNTER_BLK = (
    r"(?:CHA|CHC|CPC|CPF|GCEA|GC_CANE|GC_EA_SE|GCR|"
    r"GL1A|GL1C|GL2A|GL2C|GLARBA|GLARBC|GRBM|SDMA|SPI|"
    r"SQ|SQC|SP|SQG|TA|TD|TCP|TCC|TX|UTCL1)"
)
HW_COUNTER_SFX = r"_[0-9A-Z_]*[0-9A-Z](?:\[|_sum|_avr|_max|_min)*"
HW_COUNTER_RE = re.compile(HW_COUNTER_BLK + HW_COUNTER_SFX)

# Captures the variable name after '$'.
VARIABLE_RE = re.compile(r"\$([0-9A-Za-z_]*[0-9A-Za-z])")
AMMOLITE_VAR_RE = re.compile(r"ammolite__([0-9A-Za-z_]+)")


# ---------------------------------------------------------------------------
# Block remapping: SQC and SP counters belong to the SQ IP block
# ---------------------------------------------------------------------------

BLOCK_REMAP: Dict[str, str] = {"SQC": "SQ", "SP": "SQ"}


# ---------------------------------------------------------------------------
# Stateless counter-parsing helpers
# ---------------------------------------------------------------------------


def metric_value_keys(table: Dict[str, Any]) -> Set[str]:
    """Metric keys whose values are columns of a metric_table: the header's
    keys except metric and expr."""
    return set(table["header"]) - {"metric", "expr"}


def is_simple_box_table(table: Dict[str, Any]) -> bool:
    """True when a metric_table is drawn as a simple box: its header holds only
    metric and expr, and each expr expands into Min, Q1, Median, Q3 and Max."""
    return set(table["header"]) == {"metric", "expr"}


def metric_expressions(table: Dict[str, Any], metric: Dict[str, Any]) -> List[str]:
    """Return the expressions of one metric of a metric_table.

    simple_box tables keep their one expression in expr; other tables use
    metric_value_keys. Empty and "None" values are left out.
    """
    if is_simple_box_table(table):
        keys = {"expr"}
    else:
        keys = metric_value_keys(table)
    return [
        value
        for key, value in metric.items()
        if key in keys and isinstance(value, str) and value and value != "None"
    ]


def parse_counters_text(text: str) -> Tuple[Set[str], Set[str]]:
    """Extract HW counter names and $variable names from formula text.

    Returns (hw_counters, variables) where variables are the names without
    the leading $. Matches that look like variables are removed from the HW
    counter set.
    """
    hw_counter_matches = set(HW_COUNTER_RE.findall(text))
    variable_matches = set(VARIABLE_RE.findall(text))
    # variable matches cannot be counters
    hw_counter_matches -= variable_matches
    return hw_counter_matches, variable_matches


def extract_counters_and_variables(
    text: str, collectables: Dict[str, str]
) -> Tuple[Set[str], Set[str]]:
    """Return (hw_counters, collectable names) referenced by text, with the
    counters of the collectables it names. Recognizes both $var and
    ammolite__var forms."""
    hw, variables = parse_counters_text(text)
    variables.update(AMMOLITE_VAR_RE.findall(text))

    collectable_names: set[str] = set()
    seen: set[str] = set()
    while variables - seen:
        new_vars: set[str] = set()
        for var in variables - seen:
            seen.add(var)
            if var in collectables:
                collectable_names.add(var)
                hw_v, var_v = parse_counters_text(collectables[var])
                hw.update(hw_v)
                new_vars.update(var_v)
        variables.update(new_vars)

    return hw, collectable_names


def counter_to_block(counter: str) -> str:
    """Map a counter name to its IP block, applying the BLOCK_REMAP table."""
    if counter.startswith("GC_CANE_"):
        return "GC_CANE"
    if counter.startswith("GC_EA_SE_"):
        return "GC_EA_SE"
    block = counter.split("_")[0]
    if block == "TX":
        return "TCP"
    return BLOCK_REMAP.get(block, block)
