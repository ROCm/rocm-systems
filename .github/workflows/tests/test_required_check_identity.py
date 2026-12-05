# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Exercise the production formatting summary and central code pin."""

import os
from pathlib import Path
import subprocess
import unittest

import yaml

WORKFLOWS = Path(__file__).resolve().parents[1]


def load_workflow(name):
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


class RequiredCheckIdentityTests(unittest.TestCase):
    def test_summary_requires_the_complete_matrix(self):
        workflow = load_workflow("scoped-formatting.yml")
        summary = workflow["jobs"]["formatting-summary"]
        self.assertEqual(summary["needs"], "pre-commit")
        step = summary["steps"][0]
        self.assertEqual(
            step["env"]["FORMATTING_RESULT"], "${{ needs.pre-commit.result }}"
        )
        for result in ("success", "failure", "cancelled", "skipped", "", "queued"):
            with self.subTest(result=result):
                executed = subprocess.run(
                    ["sh", "-eu", "-c", step["run"]],
                    env={**os.environ, "FORMATTING_RESULT": result},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(executed.returncode == 0, result == "success")

    def test_central_policy_code_matches_the_reusable_workflow_pin(self):
        caller = load_workflow("rocm-pr-bot-scan.yml")
        job = caller["jobs"]["rocm-pr-bot"]
        self.assertNotIn("required_check_runs", job["with"])
        self.assertEqual(
            job["with"]["bot_ref"], job["uses"].split("@", 1)[1].split()[0]
        )
        self.assertNotIn("checkout", str(job))


if __name__ == "__main__":
    unittest.main()
