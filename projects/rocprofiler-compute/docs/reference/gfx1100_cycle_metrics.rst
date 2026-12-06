.. Copyright Advanced Micro Devices, Inc., or its affiliates.
.. SPDX-License-Identifier: MIT

gfx1100 cycle metric corrections
================================

The restored historical contract in :doc:`gfx1100_counter_reference` records
the old definitions. The current effective contract adds three explicit
gfx1100 corrections without rewriting that historical fixture.

``ALUStalledByLDS`` uses 100 instead of 400 for full-cycle SQ/29 wave
issue-wait. ``VALUBusy`` and ``ValuPipeIssueUtil`` use the full ``SIMD_NUM``
instead of ``SIMD_NUM/4`` for SQ/103 execution-cycle demand. The two VALU
names remain compatibility aliases. Their quantity is cycle-demand density,
not elapsed busy time or FLOP utilization. Other architectures retain their
existing expressions and event selectors.

The test data contains 18 native captures from scalar VALU, paired VOPD and
LDS controls on Navi31/gfx1100, using ROCm 10 and SDK 1.5.2 private V3 on
2026-12-01. Every corrected expression is checked against its own capture's
raw inputs. Replaying the old expression on those same inputs gives exactly
four times the corrected result. Independent before/after capture means
can differ because their GUI-cycle denominators vary.

Reviewer reproduction
---------------------

Initialize ``projects/rocprofiler-compute/src/vendored/pyyaml``, then build
from the repository root::

    docker build -f projects/rocprofiler-compute/docker/Dockerfile.gfx1100-cycles \
        -t gfx1100-compute-cycle-review .
    docker run --rm gfx1100-compute-cycle-review

This CPU image runs the normal project conftest and the historical/effective
configuration tests. The immutable historical fixture, all raw selectors,
derived dependencies and existing-architecture cases remain checked.
``gfx1100_cycle_inputs.json`` keeps the recorded inputs at full precision.
Original native and workload logs are preserved in the companion SDK cycle
metrics review data, with SHA-256 values in both components' input fixtures.

These tests do not replace a native SDK build or a new hardware capture.
They also do not certify true SIMD busy time, physical active-CU occupancy,
all instruction pipelines, clock gating, or default gfx1100 profile routing.
