# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compute the build-stage allowlist for a rocm-systems PR.

This is the rocm-systems half of per-PR selective builds. It maps the changed
projects to the minimal set of TheRock build stages needed to build them and
emits that set as ``build_stages`` -- an *allowlist* consumed by TheRock's
``setup_multi_arch.yml`` (added in ROCm/TheRock#7600). Every stage outside the
allowlist is skipped by TheRock outright: no build, no artifact copy. An empty
allowlist means "build every stage" (the safe default).

The changed projects are resolved here too, by calling the same TheRock helpers
``setup_multi_arch.yml`` uses, over the same diff and the same ``.github``
checkout. setup resolves that scope itself and reports it as an output, but
``build_stages`` is a setup *input* and so cannot be computed from one -- hence
this second caller of the same functions. The resolved scope is passed back as
setup's ``changed_projects`` input, pinning it: one derivation decides both
which stages get built and which projects get tested, so the two cannot
disagree.

Why an allowlist (not a skip list): callers declare the stages they *want*, so
adding a new stage to BUILD_TOPOLOGY.toml never silently widens a narrow PR's
scope -- the new stage is simply not requested. TheRock computes the skip
complement and validates the names on its side.

Stage selection is delegated to TheRock's build topology (the single source of
truth), imported from the TheRock checkout so this script owns no dependency
math and cannot drift from the actual build graph:

    BuildTopology.resolve_alias_to_artifact(project)  # project -> artifact
    BuildTopology.get_stages_for_artifacts(artifacts)
        -> the minimal set of stages needed to BUILD the changed projects
           (impacted stages plus their upstream build dependencies).

Narrowing is presubmit-only. A push to develop resolves to the empty (build
everything) scope, because those runs are the baselines presubmits reuse stages
from, and a baseline only offers what it actually built. TheRock verifies
artifact availability before reusing a stage and rebuilds whatever is missing,
so a partial baseline is safe -- just wasteful, since every presubmit that
would have reused those stages has to rebuild them instead.

Fail-safe: whenever the change set cannot be confidently narrowed, this prints
an empty ``build_stages`` so TheRock builds everything. That happens for: a
non-pull_request event, no changed projects (which covers a CI-plumbing diff),
a full-build project (see FULL_BUILD_PROJECTS), an unknown/unmapped project, or
any topology-load error.

Usage:
    python compute_build_stages.py \
        --event-name pull_request \
        --github-repo ROCm/rocm-systems \
        --base-sha "$BASE_SHA" \
        --head-sha "$HEAD_SHA" \
        --pr-number 1234 \
        --therock-path _therock

It also emits ``windows_amdgpu_families=none`` when every changed project is
disabled on Windows in the topology, so TheRock skips the Windows build. Any
other case emits an empty value, which keeps the workflow's default families.

Output (to $GITHUB_OUTPUT):
    build_stages=<value>: a comma-separated allowlist of stages to build
        (empty string = build all)
    windows_amdgpu_families=<value>: "none" to skip Windows, else empty
    changed_projects=<value>: the resolved project scope (empty = every project)
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Projects whose changes ripple into downstream consumers. For these we build
# everything (empty allowlist) to preserve coverage, mirroring the pre-multi-arch
# CI where clr/hip/rocr-runtime, amdsmi, and profiler mapped to
# -DTHEROCK_ENABLE_ALL=ON. This set is now where that mapping lives; every other
# project is mapped to stages by TheRock's BUILD_TOPOLOGY.toml.
FULL_BUILD_PROJECTS = {
    "clr",
    "hip",
    "hipother",
    "hip-tests",
    "rocr-runtime",
    "amdsmi",
    # Legacy profiler bucket used THEROCK_ENABLE_ALL=ON.
    "aqlprofile",
    "rocprofiler",
    "rocprofiler-register",
    "rocprofiler-sdk",
    "roctracer",
}


def _parse_projects(changed_projects: str) -> List[str]:
    """Normalize 'projects/clr,projects/hip' -> ['clr', 'hip']."""
    projects = []
    for raw in changed_projects.split(","):
        name = raw.strip().rstrip("/").split("/")[-1]
        if name:
            projects.append(name)
    return projects


def _add_therock_to_path(therock_path: str) -> None:
    """Make a TheRock checkout's build_tools modules importable."""
    build_tools = (Path(therock_path) / "build_tools").resolve()
    for entry in (build_tools, build_tools / "github_actions"):
        entry_str = os.fspath(entry)
        if entry_str not in sys.path:
            sys.path.insert(0, entry_str)


def resolve_changed_projects(
    therock_path: str,
    event_name: str,
    github_repo: str,
    base_sha: str,
    head_sha: str,
    pr_number: str,
    skip_ci_config: str,
) -> str:
    """Return this run's project scope, as a comma-separated string.

    Delegates to the same TheRock helpers setup_multi_arch.yml calls, reading
    the same diff and the same sparse `.github` checkout, so the scope resolved
    here is the scope setup would resolve on its own.

    Returns "" (every project) for non-pull_request events and whenever the
    diff cannot be attributed.
    """
    # Postsubmit and manual runs produce the baselines presubmits reuse from,
    # so they are never narrowed. Skipping the diff entirely also avoids an API
    # call whose answer could not change the outcome.
    if event_name != "pull_request":
        logger.info(f"{event_name} event -> every project")
        return ""

    _add_therock_to_path(therock_path)
    try:
        from _therock_utils.external_repo_config import (
            REPOS_CONFIG_PATH,
            load_repos_config,
            subtree_prefixes,
        )
        from configure_ci_path_filters import (
            EXTERNAL_REPO_CONFIG_DIR,
            determine_changed_projects,
            get_changed_files_for_external_repo,
            load_skip_ci_patterns_for_external_repo,
        )

        changed_files = get_changed_files_for_external_repo(
            {
                "repository": github_repo,
                "event_name": event_name,
                "base_sha": base_sha,
                "head_sha": head_sha,
                "pr_number": int(pr_number) if pr_number else None,
            }
        )
        prefixes = subtree_prefixes(
            load_repos_config(Path(EXTERNAL_REPO_CONFIG_DIR) / REPOS_CONFIG_PATH)
        )
        skip_patterns = load_skip_ci_patterns_for_external_repo(skip_ci_config)
        projects = determine_changed_projects(changed_files, prefixes, skip_patterns)
    except Exception as e:  # noqa: BLE001 - never let this analysis break CI
        logger.warning(f"Project scoping failed ({e}) -> every project")
        return ""

    logger.info(f"resolved changed projects: {projects}")
    return ",".join(projects)


def compute_build_stages(
    changed_projects: str,
    therock_path: str,
) -> List[str]:
    """Return the allowlist of build stages required for this change set.

    Returns [] (build everything) whenever narrowing is not safe.
    """
    projects = _parse_projects(changed_projects)
    if not projects:
        logger.info("No changed projects -> build all stages")
        return []

    # Fan-out projects ripple into consumers: build everything.
    if FULL_BUILD_PROJECTS.intersection(projects):
        logger.info("Full-build project changed -> build all stages")
        return []

    # Import TheRock's build topology from the checkout. TheRock is the source of
    # truth for the build graph; we only read it.
    _add_therock_to_path(therock_path)

    try:
        from _therock_utils.build_topology import get_topology

        topology = get_topology()
        all_stages = set(topology.get_all_stage_names())
    except Exception as e:  # noqa: BLE001 - never let this analysis break CI
        logger.warning(f"Topology load failed ({e}) -> build all stages")
        return []

    # Fail safe on ANY unrecognized project. get_stages_for_artifacts() silently
    # ignores names it cannot resolve, so a mixed input like "rdc,unknown" would
    # otherwise return only rdc's stages and wrongly narrow the build. Require
    # every changed project to resolve to an artifact before narrowing.
    #
    # NOTE: TheRock removed get_stages_for_projects()/resolve_project_to_artifact()
    # after the previously pinned ref. We resolve projects -> artifacts with
    # resolve_alias_to_artifact() (which understands artifact names, subproject
    # aliases from artifact_subprojects.json, split_databases, and BUILD_TOPOLOGY
    # source_paths) and then map artifacts -> stages with get_stages_for_artifacts().
    resolved = {p: topology.resolve_alias_to_artifact(p) for p in projects}
    unknown = [p for p, art in resolved.items() if art is None]
    if unknown:
        logger.info(f"Unrecognized project(s) {sorted(unknown)} -> build all stages")
        return []

    required = set(topology.get_stages_for_artifacts(list(resolved.values())))
    if not required:
        logger.info("No stages mapped for changed projects -> build all stages")
        return []

    # If everything is required, emit empty (build all) rather than a redundant
    # full list -- semantically identical to TheRock and easier to read in logs.
    if required == all_stages:
        logger.info("All stages required -> build all stages")
        return []

    build_stages = sorted(required)
    logger.info(f"changed projects: {sorted(projects)}")
    logger.info(f"build stages (allowlist): {build_stages}")
    return build_stages


def compute_windows_families(
    changed_projects: str,
    therock_path: str,
) -> str:
    """Return "none" when every changed project is disabled on Windows, else "".

    An empty value keeps the workflow's default Windows families.
    """
    projects = _parse_projects(changed_projects)
    if not projects:
        return ""

    _add_therock_to_path(therock_path)

    try:
        from _therock_utils.build_topology import get_topology

        topology = get_topology()
    except Exception as e:  # noqa: BLE001 - never let this analysis break CI
        logger.warning(f"Topology load failed ({e}) -> keep Windows")
        return ""

    for project in projects:
        artifact = topology.resolve_alias_to_artifact(project)
        if artifact is None:
            logger.info(f"Unrecognized project {project} -> keep Windows")
            return ""
        if "windows" not in topology.artifacts[artifact].disable_platforms:
            logger.info(f"{project} builds on Windows -> keep Windows")
            return ""

    logger.info(
        f"All changed projects are Linux-only {sorted(projects)} -> skip Windows"
    )
    return "none"


def set_github_output(
    build_stages: List[str], windows_families: str, changed_projects: str
) -> None:
    lines = [
        f"build_stages={','.join(build_stages)}",
        f"windows_amdgpu_families={windows_families}",
        f"changed_projects={changed_projects}",
    ]
    output_file = os.environ.get("GITHUB_OUTPUT", "")
    if not output_file:
        print("\n".join(lines))
        return
    with open(output_file, "a") as f:
        f.write("".join(f"{line}\n" for line in lines))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute the build-stage allowlist")
    parser.add_argument(
        "--therock-path",
        default="_therock",
        help="Path to the TheRock checkout (contains BUILD_TOPOLOGY.toml)",
    )
    parser.add_argument("--event-name", default="", help="Triggering GitHub event")
    parser.add_argument(
        "--github-repo", default="", help="Calling repository, e.g. ROCm/rocm-systems"
    )
    parser.add_argument("--base-sha", default="", help="Base commit of the diff")
    parser.add_argument("--head-sha", default="", help="Head commit of the diff")
    parser.add_argument(
        "--pr-number",
        default="",
        help="Pull request number, so the diff comes from the merge base",
    )
    parser.add_argument(
        "--skip-ci-config",
        default=".github/skip-ci-config.toml",
        help="Skip-CI config path, relative to the sparse .github checkout",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    resolved = resolve_changed_projects(
        therock_path=args.therock_path,
        event_name=args.event_name,
        github_repo=args.github_repo,
        base_sha=args.base_sha,
        head_sha=args.head_sha,
        pr_number=args.pr_number,
        skip_ci_config=args.skip_ci_config,
    )
    changed_projects = ",".join(
        sorted(
            {
                (
                    "projects/amdsmi"
                    if project.strip() == "shared/cuid"
                    else project.strip()
                )
                for project in resolved.split(",")
                if project.strip()
            }
        )
    )
    build_stages = compute_build_stages(
        changed_projects=changed_projects,
        therock_path=args.therock_path,
    )
    windows_families = compute_windows_families(
        changed_projects=changed_projects,
        therock_path=args.therock_path,
    )
    set_github_output(build_stages, windows_families, changed_projects)
    return 0


if __name__ == "__main__":
    sys.exit(main())
