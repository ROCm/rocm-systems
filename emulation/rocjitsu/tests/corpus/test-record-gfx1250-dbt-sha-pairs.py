#!/usr/bin/env python3

# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

TOOL_PATH = Path(__file__).with_name("record-gfx1250-dbt-sha-pairs.py")
SPEC = importlib.util.spec_from_file_location("gfx1250_dbt_sha_pairs", TOOL_PATH)
assert SPEC is not None and SPEC.loader is not None
TOOL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TOOL)


class ManifestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.fragments = self.root / "fragments"
        self.fragments.mkdir()
        self.success_input = "1" * 64
        self.failed_input = "2" * 64
        self.output_digest = "3" * 64
        self._write_fragment(self.success_input, self.output_digest)

        self.input_manifest = self.root / "SHA256SUMS"
        self.input_manifest.write_text(
            f"{self.success_input}  objects/{self.success_input}.hsaco\n"
            f"{self.failed_input}  objects/{self.failed_input}.hsaco\n",
            encoding="ascii",
        )
        self.expected_failures = self.root / "expected-failures.json"
        self.expected_failures.write_text(
            json.dumps(
                {
                    "expected_failures": {
                        self.failed_input: {
                            "kind": "memory-limit",
                            "reason": "fixture",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        self.expected_rewrites = self.root / "expected-rewrites.json"
        self.expected_rewrites.write_text(
            json.dumps({"expected_rewrites": {}}), encoding="utf-8"
        )
        self.package_lock = self.root / "package-lock.json"
        self.package_lock.write_text(
            json.dumps({"schema_version": 1}), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_finalize_is_deterministic_and_complete(self) -> None:
        first = self.root / "first.json"
        second = self.root / "second.json"

        self.assertEqual(TOOL.main(self._finalize_args(first)), 0)
        self.assertEqual(TOOL.main(self._finalize_args(second)), 0)

        self.assertEqual(first.read_bytes(), second.read_bytes())
        manifest = json.loads(first.read_text(encoding="utf-8"))
        self.assertEqual(manifest["excluded_inputs"], [self.failed_input])
        self.assertEqual(len(manifest["pairs"]), 1)
        self.assertEqual(manifest["profile"], TOOL.PROFILE)
        self.assertTrue(manifest["profile"]["verify_idempotence"])
        self.assertEqual(manifest["provenance"]["rocm_systems_commit"], "a" * 40)

    def test_finalize_rejects_missing_successful_input(self) -> None:
        (self.fragments / f"{self.success_input}.json").unlink()

        diagnostics = io.StringIO()
        with contextlib.redirect_stderr(diagnostics):
            status = TOOL.main(self._finalize_args(self.root / "bad.json"))
        self.assertEqual(status, TOOL.ERROR)
        self.assertIn("missing=1", diagnostics.getvalue())

    def test_finalize_rejects_extra_input(self) -> None:
        self._write_fragment("4" * 64, "5" * 64)

        diagnostics = io.StringIO()
        with contextlib.redirect_stderr(diagnostics):
            status = TOOL.main(self._finalize_args(self.root / "bad.json"))

        self.assertEqual(status, TOOL.ERROR)
        self.assertIn("extra=1", diagnostics.getvalue())

    def test_finalize_rejects_intermediate_git_sha_length(self) -> None:
        arguments = self._finalize_args(self.root / "bad.json")
        source_index = arguments.index("--source-commit") + 1
        arguments[source_index] = "a" * 41

        diagnostics = io.StringIO()
        with contextlib.redirect_stderr(diagnostics):
            status = TOOL.main(arguments)

        self.assertEqual(status, TOOL.ERROR)
        self.assertIn("full lowercase Git SHA", diagnostics.getvalue())

    def test_finalize_rejects_unsafe_sdk_version(self) -> None:
        arguments = self._finalize_args(self.root / "bad.json")
        version_index = arguments.index("--rocm-sdk-version") + 1
        arguments[version_index] = "7.15.0 | @reviewers"

        diagnostics = io.StringIO()
        with contextlib.redirect_stderr(diagnostics):
            status = TOOL.main(arguments)

        self.assertEqual(status, TOOL.ERROR)
        self.assertIn("unsupported characters", diagnostics.getvalue())

    def test_compare_reports_changed_outputs(self) -> None:
        baseline = self.root / "baseline.json"
        candidate = self.root / "candidate.json"
        report = self.root / "report.md"
        self.assertEqual(TOOL.main(self._finalize_args(baseline)), 0)

        self._write_fragment(self.success_input, "4" * 64, output_bytes=128)
        candidate_args = self._finalize_args(candidate)
        source_index = candidate_args.index("--source-commit") + 1
        candidate_args[source_index] = "c" * 40
        self.assertEqual(TOOL.main(candidate_args), 0)

        status = TOOL.main(
            [
                "compare",
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--markdown",
                str(report),
            ]
        )

        self.assertEqual(status, TOOL.COMPARE_CHANGED)
        rendered = report.read_text(encoding="utf-8")
        self.assertIn("changes 1 translated output", rendered)
        self.assertIn("| Input SHA-256 | Input bytes |", rendered)
        self.assertIn("| 64 |", rendered)
        self.assertIn("| 96 |", rendered)
        self.assertIn("| 128 |", rendered)

    def test_compare_accepts_unchanged_outputs(self) -> None:
        baseline = self.root / "baseline.json"
        candidate = self.root / "candidate.json"
        report = self.root / "report.md"
        self.assertEqual(TOOL.main(self._finalize_args(baseline)), 0)
        candidate_args = self._finalize_args(candidate)
        source_index = candidate_args.index("--source-commit") + 1
        candidate_args[source_index] = "c" * 40
        self.assertEqual(TOOL.main(candidate_args), 0)

        status = TOOL.main(
            [
                "compare",
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--markdown",
                str(report),
            ]
        )

        self.assertEqual(status, TOOL.COMPARE_UNCHANGED)
        self.assertIn("No translated output", report.read_text(encoding="utf-8"))

    def test_compare_rejects_incompatible_provenance(self) -> None:
        baseline = self.root / "baseline.json"
        candidate = self.root / "candidate.json"
        report = self.root / "report.md"
        self.assertEqual(TOOL.main(self._finalize_args(baseline)), 0)
        candidate_args = self._finalize_args(candidate)
        corpus_index = candidate_args.index("--corpus-commit") + 1
        candidate_args[corpus_index] = "d" * 40
        self.assertEqual(TOOL.main(candidate_args), 0)

        status = TOOL.main(
            [
                "compare",
                "--baseline",
                str(baseline),
                "--candidate",
                str(candidate),
                "--markdown",
                str(report),
            ]
        )

        self.assertEqual(status, TOOL.COMPARE_INCOMPATIBLE)
        self.assertIn("not directly comparable", report.read_text(encoding="utf-8"))

    def _write_fragment(
        self,
        input_digest: str,
        output_digest: str,
        *,
        output_bytes: int = 96,
    ) -> None:
        path = self.fragments / f"{input_digest}.json"
        path.write_text(
            json.dumps(
                {
                    "input_bytes": 64,
                    "input_sha256": input_digest,
                    "output_bytes": output_bytes,
                    "output_sha256": output_digest,
                }
            ),
            encoding="utf-8",
        )

    def _finalize_args(self, output: Path) -> list[str]:
        return [
            "finalize",
            "--fragments",
            str(self.fragments),
            "--output",
            str(output),
            "--input-manifest",
            str(self.input_manifest),
            "--expected-failures",
            str(self.expected_failures),
            "--expected-rewrites",
            str(self.expected_rewrites),
            "--package-lock",
            str(self.package_lock),
            "--source-commit",
            "a" * 40,
            "--corpus-commit",
            "b" * 40,
            "--rocm-sdk-version",
            "7.15.0a20260728",
        ]


if __name__ == "__main__":
    unittest.main()
