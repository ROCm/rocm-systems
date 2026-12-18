# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Regression tests for the production line denominator and device selection."""

import contextlib
import csv
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import runtime_coverage as coverage


class CoverageTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.source = self.root / "ddi/libhsa/src/api.rs"
        self.source.parent.mkdir(parents=True)
        self.source.write_text("\n" * 12)
        self.native = self.root / "native.lcov"
        self.unit = self.root / "test-1.lcov"

    def summarize(self):
        with contextlib.redirect_stdout(io.StringIO()):
            coverage.summarize(self.root, self.root)

    def test_shared_image_defines_denominator(self):
        self.native.write_text(
            f"SF:{self.source}\nDA:1,0\nDA:2,2,checksum\nDA:3,0\nDA:4,0\nDA:6,0\n"
            f"end_of_record\nSF:{self.source}\nDA:2,0\nend_of_record\n"
            f"SF:{self.root}-other/ddi/src/lib.rs\nDA:7,1\nend_of_record\n"
            f"SF:{self.root}/ddi/../external/lib.rs\nDA:8,1\nend_of_record\n"
            f"SF:{self.root}/ddi/foo.c\nDA:9,1\nend_of_record\n"
        )
        self.unit.write_text(
            f"SF:{self.source}\nDA:1,1\nDA:2,3\nDA:3,0\nDA:11,7\nend_of_record\n"
        )
        self.summarize()
        with (self.root / "files.csv").open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(
            rows[1:], [["ddi/libhsa/src/api.rs", "5", "1", "2", "3", "3-4 6"]]
        )
        with (self.root / "components.csv").open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(
            rows[1:], [["libhsa", "5", "1", "2", "3"], ["total", "5", "1", "2", "3"]]
        )

    def test_native_implementation_hits_are_distinct_from_exports(self):
        self.native.write_text(
            "FNDA:1,hsa_init\nFNDA:0,__hsa_impl_hsa_init\n"
            "FNDA:3,__hsa_impl_hsa_init\nFNDA:0,__hsa_impl_hsa_init\n"
            "FNDA:0,__hsa_impl_hsa_shut_down\n"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            coverage.report_hsa_entries(self.root)
        with (self.root / "hsa-entries.csv").open() as stream:
            self.assertEqual(
                list(csv.reader(stream)),
                [
                    ["implementation", "reached"],
                    ["__hsa_impl_hsa_init", "1"],
                    ["__hsa_impl_hsa_shut_down", "0"],
                ],
            )
        self.native.write_text("FNDA:1,hsa_init\n")
        with self.assertRaisesRegex(ValueError, "Missing HSA"):
            coverage.report_hsa_entries(self.root)

    def test_missing_or_empty_report_fails(self):
        self.native.write_text(f"SF:{self.source}\nDA:1,0\n")
        with self.assertRaisesRegex(ValueError, "No runtime hits"):
            self.summarize()
        self.native.write_text(f"SF:{self.source}\nDA:1,1\n")
        with self.assertRaisesRegex(ValueError, "Missing Rust"):
            self.summarize()
        self.unit.write_text("")
        with self.assertRaisesRegex(ValueError, "No runtime hits"):
            self.summarize()
        self.unit.write_text(f"SF:{self.source.with_name('stale.rs')}\nDA:1,1\n")
        with self.assertRaisesRegex(ValueError, "Missing source"):
            self.summarize()

    def test_missing_raw_profiles_fail(self):
        with self.assertRaisesRegex(ValueError, "No profiles"):
            coverage.export(Path("binary"), self.root, self.native)

    def test_individual_profiles_are_checked_then_merged(self):
        binary = Path("image")
        base = self.root / "ctest.profraw"
        base.touch()
        merges = []

        def run(command, *args, **kwargs):
            if command == "llvm-profdata":
                merges.append({p for p in args if str(p).endswith(".profraw")})
            elif command == "llvm-cov":
                kwargs["stdout"].write(f"SF:{self.source}\nDA:1,1\n")

        with patch.object(coverage, "ROOT", self.root), patch.object(
            coverage, "run", side_effect=run
        ):
            with coverage.individual_profile(binary, self.root, {}, "custom") as env:
                custom = Path(env["LLVM_PROFILE_FILE"])
                custom.touch()
            coverage.export(binary, self.root, self.native)
        self.assertEqual(merges, [{custom}, {base, custom}])

    def test_custom_workload_cannot_reuse_ctest_profiles(self):
        output = self.root / "output"
        lib = output / "build/lib"
        paths = {}

        def run(command, *args, env):
            if command == "cmake" and "--build" not in args:
                self.assertEqual(args[args.index("-G") + 1], "Ninja")
            if command == "ctest":
                Path(env["LLVM_PROFILE_FILE"]).touch()
            key = args[0] if command == "bash" else command
            paths[key] = env["LD_LIBRARY_PATH"]

        with patch.dict(os.environ, LD_LIBRARY_PATH="/installed"), patch.object(
            coverage, "run", side_effect=run
        ):
            with self.assertRaisesRegex(ValueError, "No profiles from empty"):
                coverage.collect(output, True, True, False, None, [Path("empty")])
        self.assertEqual(paths["ctest"], f"{lib}:/installed")
        self.assertEqual(paths[Path("empty")], f"{lib}:/installed")
        self.assertEqual(
            paths["ddi/libhsa/tests/gpu/run_kernel_comparison.sh"], "/installed"
        )

    def test_device_test_must_hit_a_line_mapped_in_the_shared_image(self):
        self.native.write_text(f"SF:{self.source}\nDA:1,1\n")
        artifact = {
            "reason": "compiler-artifact",
            "profile": {"test": True},
            "executable": "binary",
            "manifest_path": "Cargo.toml",
            "target": {"name": "cts"},
        }

        def run(command, *args, **kwargs):
            if command == "cargo":
                output = json.dumps(artifact)
            elif command == "llvm-profdata":
                return
            elif command == "llvm-cov":
                # Only the test body ran. A successful libtest result alone
                # cannot establish that the runtime was exercised.
                kwargs["stdout"].write(f"SF:{self.source}\nDA:1,0\nDA:2,1\n")
                return
            elif "--list" in args:
                output = "device_case: test"
            else:
                Path(kwargs["env"]["LLVM_PROFILE_FILE"]).touch()
                output = "test result: ok. 1 passed; 0 failed;"
            return subprocess.CompletedProcess([], 0, stdout=output)

        with (
            patch.object(coverage, "ROOT", self.root),
            patch.object(coverage, "run", side_effect=run),
            contextlib.redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "No runtime hits from device_case"),
        ):
            coverage.rust_tests(self.root, {}, {("cts", "device_case")})

    def test_zero_matching_tests_fail_even_if_libtest_succeeds(self):
        result = subprocess.CompletedProcess(
            [], 0, stdout="test result: ok. 0 passed; 0 failed;"
        )
        with patch.object(
            coverage, "run", return_value=result
        ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Expected 1"):
                coverage.run_tests("binary", self.root, {}, 1)

    def test_device_and_storage_are_separate_opt_ins(self):
        self.assertEqual(coverage.device_cases(False, False), set())
        normal = coverage.device_cases(True, False)
        self.assertTrue(normal)
        self.assertNotIn(coverage.AIS_CASE, normal)
        self.assertEqual(
            coverage.device_cases(True, True), normal | {coverage.AIS_CASE}
        )


if __name__ == "__main__":
    unittest.main()
