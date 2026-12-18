# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for compute_build_stages.py.

These cover the rocm-systems-owned logic (project parsing, the presubmit-only
guard, full-build policy, and the fail-safe branches) without requiring a real
TheRock checkout. Stage narrowing itself is delegated to TheRock's build
topology, and project scoping to TheRock's path filters; both are exercised
against stubs so the test has no external dependency.

The script emits an *allowlist* of stages to build; an empty list means "build
everything" (the safe default).
"""

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import compute_build_stages as cbs


class ParseProjectsTest(unittest.TestCase):
    def test_strips_prefix_and_whitespace(self):
        self.assertEqual(
            cbs._parse_projects("projects/clr, projects/rdc"),
            ["clr", "rdc"],
        )

    def test_empty(self):
        self.assertEqual(cbs._parse_projects(""), [])

    def test_cuid_uses_amdsmi_build_and_test_selection(self):
        for projects in ("shared/cuid", "projects/amdsmi,shared/cuid"):
            with self.subTest(projects=projects), patch.object(
                cbs, "resolve_changed_projects", return_value=projects
            ), patch.object(
                cbs, "compute_windows_families", return_value="none"
            ) as windows, patch.object(
                cbs, "set_github_output"
            ) as output:
                self.assertEqual(cbs.main([]), 0)
                windows.assert_called_once_with(
                    changed_projects="projects/amdsmi",
                    therock_path="_therock",
                )
                output.assert_called_once_with([], "none", "projects/amdsmi")

    def test_cuid_selection_preserves_other_projects(self):
        with patch.object(
            cbs, "resolve_changed_projects", return_value="projects/rdc, shared/cuid"
        ), patch.object(
            cbs, "compute_windows_families", return_value=""
        ), patch.object(
            cbs, "set_github_output"
        ) as output:
            cbs.main([])
            output.assert_called_once_with([], "", "projects/amdsmi,projects/rdc")


class ResolveChangedProjectsTest(unittest.TestCase):
    def _resolve(self, event_name, therock_path="_therock"):
        return cbs.resolve_changed_projects(
            therock_path=therock_path,
            event_name=event_name,
            github_repo="ROCm/rocm-systems",
            base_sha="base",
            head_sha="head",
            pr_number="1234",
            skip_ci_config=".github/skip-ci-config.toml",
        )

    def test_non_pull_request_events_scope_every_project(self):
        # Postsubmit and manual runs are the baselines presubmits reuse from,
        # so they always build everything.
        for event_name in ("push", "workflow_dispatch", "schedule"):
            with self.subTest(event_name=event_name):
                self.assertEqual(self._resolve(event_name), "")

    def test_push_does_not_consult_therock(self):
        # The guard short-circuits before any import or API call.
        with patch.object(cbs, "_add_therock_to_path") as add_path:
            self.assertEqual(self._resolve("push"), "")
            add_path.assert_not_called()

    def test_missing_therock_helpers_scope_every_project(self):
        # Nonexistent TheRock path -> import fails -> fail safe (every project).
        self.assertEqual(
            self._resolve("pull_request", therock_path="/no/such/therock"), ""
        )


class ComputeBuildStagesTest(unittest.TestCase):
    def test_empty_changed_projects_builds_everything(self):
        self.assertEqual(cbs.compute_build_stages("", "_therock"), [])

    def test_full_build_project_builds_everything(self):
        # ABI-sensitive projects fan out to consumers -> build all (full-build).
        self.assertEqual(cbs.compute_build_stages("projects/hip", "_therock"), [])
        self.assertEqual(cbs.compute_build_stages("projects/amdsmi", "_therock"), [])
        self.assertEqual(
            cbs.compute_build_stages("projects/clr,projects/rdc", "_therock"), []
        )

    def test_legacy_profiler_projects_build_everything(self):
        # Legacy profiler bucket used THEROCK_ENABLE_ALL=ON, so preserve
        # that coverage by falling back to a full build.
        profiler_projects = [
            "aqlprofile",
            "rocprofiler",
            "rocprofiler-register",
            "rocprofiler-sdk",
            "roctracer",
        ]

        for project in profiler_projects:
            with self.subTest(project=project):
                self.assertEqual(
                    cbs.compute_build_stages(f"projects/{project}", "_therock"),
                    [],
                )

    def test_topology_load_failure_builds_everything(self):
        # Nonexistent TheRock path -> import fails -> fail safe (build all).
        self.assertEqual(
            cbs.compute_build_stages("projects/rdc", "/no/such/therock"), []
        )

    def _install_fake_topology(
        self, all_stages=(), required=(), known=None, windows_disabled=()
    ):
        """Install a fake _therock_utils.build_topology module on sys.path.

        known: set of resolvable project names. Any project not in `known`
        resolves to None (mirrors BuildTopology.resolve_alias_to_artifact).
        windows_disabled: artifacts with "windows" in disable_platforms.
        """
        known = set(known) if known is not None else None
        mod = types.ModuleType("_therock_utils.build_topology")

        class _Artifacts(dict):
            def __missing__(self, name):
                platforms = ["windows"] if name in windows_disabled else []
                return types.SimpleNamespace(disable_platforms=platforms)

        class _Topo:
            artifacts = _Artifacts()

            def get_all_stage_names(self):
                return set(all_stages)

            def get_stages_for_artifacts(self, artifacts):
                return set(required)

            def resolve_alias_to_artifact(self, project):
                if known is None:
                    return project  # everything resolves
                return project if project in known else None

        mod.get_topology = lambda: _Topo()
        pkg = types.ModuleType("_therock_utils")
        pkg.__path__ = []  # mark as package
        patcher = patch.dict(
            sys.modules,
            {"_therock_utils": pkg, "_therock_utils.build_topology": mod},
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_allowlist_is_required_stages(self):
        self._install_fake_topology(
            all_stages=["compiler-runtime", "dctools-core", "math-libs", "comm-libs"],
            required=["compiler-runtime", "dctools-core"],
        )
        self.assertEqual(
            cbs.compute_build_stages("projects/rdc", "_therock"),
            ["compiler-runtime", "dctools-core"],
        )

    def test_mixed_known_and_unknown_builds_everything(self):
        # rdc is known, but the unknown project is silently dropped by
        # get_stages_for_artifacts; we must NOT narrow in that case.
        self._install_fake_topology(
            all_stages=["compiler-runtime", "dctools-core", "math-libs"],
            required=["compiler-runtime", "dctools-core"],
            known={"rdc"},
        )
        self.assertEqual(
            cbs.compute_build_stages("projects/rdc,projects/unknown", "_therock"),
            [],
        )

    def test_all_stages_required_emits_empty(self):
        # When everything is required, emit empty (== build all) not a full list.
        self._install_fake_topology(
            all_stages=["compiler-runtime", "math-libs"],
            required=["compiler-runtime", "math-libs"],
            known={"widelib"},
        )
        self.assertEqual(cbs.compute_build_stages("projects/widelib", "_therock"), [])

    def test_no_required_stages_builds_everything(self):
        self._install_fake_topology(
            all_stages=["compiler-runtime", "math-libs"],
            required=[],
            known={"mystery"},
        )
        self.assertEqual(cbs.compute_build_stages("projects/mystery", "_therock"), [])

    def test_windows_all_linux_only_skips_windows(self):
        self._install_fake_topology(windows_disabled={"rocprofiler-compute", "rdc"})
        self.assertEqual(
            cbs.compute_windows_families(
                "projects/rocprofiler-compute,projects/rdc", "_therock"
            ),
            "none",
        )

    def test_windows_any_windows_project_keeps_windows(self):
        self._install_fake_topology(windows_disabled={"rocprofiler-compute"})
        self.assertEqual(
            cbs.compute_windows_families(
                "projects/rocprofiler-compute,projects/clr", "_therock"
            ),
            "",
        )

    def test_windows_unknown_project_keeps_windows(self):
        self._install_fake_topology(
            known={"rocprofiler-compute"}, windows_disabled={"rocprofiler-compute"}
        )
        self.assertEqual(
            cbs.compute_windows_families(
                "projects/rocprofiler-compute,projects/unknown", "_therock"
            ),
            "",
        )

    def test_windows_empty_changed_projects_keeps_windows(self):
        self.assertEqual(cbs.compute_windows_families("", "_therock"), "")

    def test_windows_topology_load_failure_keeps_windows(self):
        self.assertEqual(
            cbs.compute_windows_families("projects/rdc", "/no/such/therock"), ""
        )


if __name__ == "__main__":
    unittest.main()
