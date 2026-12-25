---
description: Build with the coverage preset, run unit tests, generate a gcovr report
argument-hint: [label]
---

Label: `${1:-all}` — should describe the current work (feature/bugfix name),
not left as the default.

1. Configure: `cmake --preset coverage` (requires `gcovr==8.5`:
   `pip install 'gcovr==8.5'`). CI adds `-D` options for its container; see
   `.github/workflows/rocprofiler-systems-code-coverage.yml`, step `Configure`.
2. Build the whole project: `cmake --build build/coverage -j$(nproc)` —
   never `--target`.
3. Unit coverage: delete old counters
   (`find build/coverage -name '*.gcda' -delete`), then run
   `./build/coverage/bin/rocprof-sys-unit-tests` directly (not `ctest`).
4. Generate the report:
   `python3 scripts/generate-coverage.py --build-dir build/coverage --source-dir . --dir source --output-dir .codecov --label ${1:-all}`
   E2E coverage, only if asked: delete the counters again, run
   `ctest --test-dir build/coverage --output-on-failure -LE "network|gpu|slow|unit_tests" --repeat until-pass:3 after-timeout:2`
   (never with `-j`), then repeat this step with another label.
5. Report the summary from `.codecov/${1:-all}-summary.json` (coverage_pct,
   covered_lines, total_lines, function_pct, file_count).

See the `testing-conventions` rule for test-suite distinctions.
