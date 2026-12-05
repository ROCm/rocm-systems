# gfx1100 cycle metrics: reproducible review

The correction changes only gfx1100. `ALUStalledByLDS` uses a factor of 100
for full-cycle wave issue-wait. The two VALU compatibility names normalize
SQ/103 execution-cycle demand by the full SIMD count. This quantity is not
a busy-time union or FLOP utilization.

From the repository root:

```bash
docker build -f projects/rocprofiler-sdk/tests/gfx1100-cycle-metrics/Dockerfile \
  -t gfx1100-cycle-review .
docker run --rm gfx1100-cycle-review
```

To reproduce the old formula failures, provide the baseline SDK YAML:

```bash
git show 427bfd460436bc6d0d0f3995ff62db73d340ab44:projects/rocprofiler-sdk/source/share/rocprofiler-sdk/config.yaml > baseline.yaml
docker run --rm -v "$PWD/baseline.yaml:/review/baseline.yaml:ro" \
  gfx1100-cycle-review --sdk-counter-config=/review/baseline.yaml
```

`data/recorded-inputs.json` preserves 18 before/after captures at full
recorded precision. Each capture includes the original native PMC and
workload log, with a SHA-256 check. Inputs were collected on Navi31/gfx1100
using ROCm 10 and SDK 1.5.2 private V3 on 2026-12-01. This CPU image verifies
configuration, source integrity and same-input formula replay. It does not
claim to rebuild the SDK or perform a new GPU capture.

The old formula on identical inputs is exactly four times the corrected
formula. Independently collected before/after means need not have an exact
fourfold ratio because their GUI-cycle denominators can differ.

Native SDK build/installation validation and calibration of other
instruction pipelines remain separate gates. No raw event selector or
firmware restriction is changed.
