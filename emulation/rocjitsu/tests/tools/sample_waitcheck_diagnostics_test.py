#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Test waitcheck sample metadata and protection of existing files."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(sys.argv.pop(1))


class SampleWaitcheckDiagnosticsTest(unittest.TestCase):
    @staticmethod
    def record() -> dict:
        return {
            "schema": "rj-waitcheck-diagnostic-v1",
            "input": "kernel.hsaco",
            "target": "gfx1201",
            "code_object_index": 0,
            "kernel_name": "kernel",
            "kernel_entry": 0,
            "kernel_entry_hex": "0x0",
            "counter": "km",
            "access": "use",
            "register": {"class": "vgpr", "index": 0, "width": 1},
            "section": ".text",
            "section_offset": 8,
            "section_offset_hex": "0x8",
            "file_offset": 264,
            "producer_section_offset": 0,
            "producer_section_offset_hex": "0x0",
            "producer_file_offset": 256,
            "required_count": 0,
            "instruction": "v_mov_b32 v1, v0",
            "producer_instruction": "s_load_b32 s0, s[0:1], 0",
            "message": "missing wait",
            "repro_command": "rj_waitcheck kernel.hsaco",
        }

    def test_code_object_indices_are_local_to_each_input(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            population = root / "population.jsonl"
            sample = root / "sample.jsonl"
            first = dict(self.record(), input="a/kernel.hsaco")
            second = dict(first, input="b/kernel.hsaco")
            population.write_text(
                "".join(json.dumps(row) + "\n" for row in (first, second, first))
            )
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(population),
                    str(sample),
                    "--count",
                    "2",
                ],
                capture_output=True,
                check=True,
            )
            metadata = json.loads((root / "sample.jsonl.metadata.json").read_text())
            self.assertEqual(metadata["duplicate_count"], 1)
            for key in ("population_distribution", "sample_distribution"):
                self.assertEqual(
                    metadata[key]["code_object"],
                    {"gfx1201:0:a/kernel.hsaco": 1, "gfx1201:0:b/kernel.hsaco": 1},
                )

    def test_preserves_edited_triage_on_reruns(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            population = root / "population.jsonl"
            population.write_text(json.dumps(self.record()) + "\n")
            sample = root / "sample.jsonl"
            metadata = root / "sample.jsonl.metadata.json"
            triage = root / "sample.triage.md"
            unique = root / "unique.jsonl"
            command = [
                sys.executable,
                str(SCRIPT),
                str(population),
                str(sample),
                "--count",
                "1",
                "--unique-output",
                str(unique),
            ]
            subprocess.run(command, capture_output=True, check=True)
            template = triage.read_bytes()
            subprocess.run(command, capture_output=True, check=True)

            edited = template.replace(b"- TODO", b"- Reviewed the producer", 1)
            triage.write_bytes(edited)
            sample.write_text("saved sample")
            unique.write_text("saved population")
            previous = {p: p.read_bytes() for p in (sample, unique, metadata, triage)}
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stdout)
            self.assertIn("--replace-triage", result.stderr)
            for path, contents in previous.items():
                self.assertEqual(path.read_bytes(), contents)

            other = root / "new.triage.md"
            subprocess.run(
                [*command, "--triage-markdown", str(other)],
                capture_output=True,
                check=True,
            )
            self.assertEqual(other.read_bytes(), template)
            self.assertEqual(triage.read_bytes(), edited)
            subprocess.run(
                [*command, "--replace-triage"], capture_output=True, check=True
            )
            self.assertEqual(triage.read_bytes(), template)

    def test_rejects_input_and_output_aliases_before_writing(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            population = root / "population.jsonl"
            population.write_text((json.dumps(self.record()) + "\n") * 2)
            original_hash = hashlib.sha256(population.read_bytes()).hexdigest()
            sample = root / "sample.jsonl"
            hardlink = root / "hardlink.jsonl"
            hardlink.hardlink_to(population)
            for output, extra in [
                (population, []),
                (sample, ["--unique-output", str(hardlink)]),
                (sample, ["--metadata", str(population)]),
                (sample, ["--triage-markdown", str(population)]),
            ]:
                result = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPT),
                        str(population),
                        str(output),
                        "--count",
                        "1",
                        *extra,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("aliases", result.stderr)
                self.assertEqual(
                    hashlib.sha256(population.read_bytes()).hexdigest(), original_hash
                )


if __name__ == "__main__":
    unittest.main()
