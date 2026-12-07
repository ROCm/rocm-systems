.. Copyright Advanced Micro Devices, Inc., or its affiliates.
.. SPDX-License-Identifier: MIT

gfx1100 capture scope and original values
========================================

The profiler records ``metric_capture.json`` from the configured backend
service. An absent service flag is recorded as unknown, rather than inferred
to be dispatch collection. Legacy workloads without a sidecar remain readable
and do not gain fabricated capture provenance.

gfx1100 agent or unknown windows cannot claim kernel analysis scope. An agent
capture remains available for capture-scope interpretation. Different contexts
cannot share one output directory.

The reader preserves original native and rocpd values. In the analysis view,
unwindowed TA busy and ``MemUnitBusy`` are unavailable as kernel metrics. Their
original numbers remain in ``Capture_*`` auxiliary columns, including after
merging and CSV or database serialization. These columns are not new hardware
counters. A missing value is not converted to zero.

``Metric_Capture_Mode``, ``Metric_Analysis_Scope``, ``Metric_Capture_Origin`` and
``Metric_Labels`` survive the wide-table merge. Labels retain the compatibility
counter keys while describing active-WGP waves, WGP busy fraction and VALU
execution-cycle demand. They do not reconstruct physical active-CU or true
SIMD busy integrals.

Reviewer tests cover original-file byte preservation, merged and per-pass
analysis views, labels, CSV and SQLite serialization, and invalid scope
rejection. Default gfx1100 SoC/profile routing and native full CLI output
acceptance remain separate gates. This change does not certify all counters.
