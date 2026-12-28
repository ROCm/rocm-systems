#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# The file name uses hyphens, as STYLEGUIDE.md asks, so it isn't a valid
# Python module name. The tests load it with importlib.
# pylint: disable=invalid-name

"""Take hipFile from one release to the next, in two steps.

ROCm makes its release branches at a snap, whose date can move by about a
week, so a release's changelog has to be finished on develop before the snap,
and the next version can only start after it.

``ready --rocm-version R`` marks the release in development as ready. It
changes the newest release's heading in CHANGELOG.md from
``## (Unreleased) hipFile X.Y.Z`` to ``## hipFile X.Y.Z for ROCm R``, and folds
the changelog fragments into it. Run it about a week before the snap. It can
be run again, to fold new fragments or change the ROCm version; until the
next version starts, the fold workflow also folds fragments into the ready
release.

``start --release-ref REF --next-version N`` starts the next version, after
the snap. REF is the release branch made at the snap. It adds an
``## (Unreleased) hipFile N`` heading to CHANGELOG.md, sets the
HIPFILE_VERSION_* macros in hipfile.h to N, sets the Python bindings' version
in python/pyproject.toml, and adds a heading for that version to
python/CHANGELOG.md. If the release wasn't marked ready before the snap,
``--rocm-version R`` marks it ready at the same time. It also sorts the
release's entries on develop by what REF has:

- An entry that REF has neither as an entry nor as a fragment was merged
  after the snap, so it moves to the same section of N. An entry that's
  like one in the same section on REF, though not the same, is probably that
  entry reworded after the snap, so it stays, and is listed to check by
  hand.
- A fragment on develop whose file REF has too is folded into the release on
  develop before the entries are sorted, so that each of its entries is
  sorted by itself. An entry on develop that REF has only as a fragment stays
  in the release, so that develop's changelog is complete, and is reported.
  REF keeps it as a fragment: nothing changes a release branch after the
  snap.

Both steps only change files; the release workflows commit them and open the
PRs. ``--report FILE`` writes a Markdown summary for the PR's description. Run
the script in a clone with full history, since folding fragments reads the
order they were merged in from it.
"""

import argparse
import importlib.util
import re
import sys
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path


def _load_assemble():
    path = Path(__file__).resolve().with_name("assemble-changelog.py")
    spec = importlib.util.spec_from_file_location("assemble_changelog", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"can't load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assemble = _load_assemble()

CHANGELOG = assemble.CHANGELOG
FRAGMENTS = assemble.FRAGMENTS
HEADER = assemble.HEADER
PYPROJECT = Path("python/pyproject.toml")
PYTHON_CHANGELOG = Path("python/CHANGELOG.md")

Version = assemble.Version
format_version = assemble.format_version

_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)")
_ROCM_VERSION_RE = re.compile(r"\d+\.\d+(\.\d+)?")
# A version in PEP 440's normalized form, with a three-part release and no
# epoch or local version, such as 0.8.0, 0.8.0rc1, or 0.8.0.dev0.
_NUMBER = r"(?:0|[1-9]\d*)"
_PYTHON_VERSION_RE = re.compile(
    rf"({_NUMBER})\.({_NUMBER})\.({_NUMBER})"
    rf"(?:(?:a|b|rc){_NUMBER})?(?:\.post{_NUMBER})?(?:\.dev{_NUMBER})?"
)
# A heading at column 0, where CHANGELOG.md's release and section headings are.
# An indented # line, such as a comment in a code block, is part of an entry.
_HEADING_RE = re.compile(r"#{1,6}(\s|$)")
# Two entries in the same section whose texts are at least this similar, by
# difflib's ratio of matching characters, are taken to be one entry reworded.
SIMILAR = 0.6


@dataclass
class Release:
    """The files a step changes, and what its PR's description reports."""

    files: dict[Path, str] = field(default_factory=dict)
    # assemble.Fragment objects. assemble is loaded at run time, so a type
    # checker can't resolve list["assemble.Fragment"].
    folded: list = field(default_factory=list)
    summary: str = ""
    moved: list[str] = field(default_factory=list)
    unfolded: list[str] = field(default_factory=list)
    # Entries kept in the release to check by hand, each with the release
    # branch's entry that it looks like a rewording of, if any.
    check: list[tuple[str, str | None]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_version(text: str) -> Version:
    """Return the version ``text`` names, as in 0.8.0."""
    match = _VERSION_RE.fullmatch(text)
    if not match:
        raise ValueError(f"'{text}' isn't a version such as 0.8.0")
    major, minor, patch = (int(part) for part in match.groups())
    return (major, minor, patch)


def _join(lines: list[str], like: str) -> str:
    """Join ``lines`` into text that ends the way ``like`` does."""
    return "\n".join(lines) + ("\n" if like.endswith("\n") else "")


def _newest(lines: list[str]) -> int:
    """Return the index of the newest release's heading."""
    span = assemble.newest_release(lines)
    if span is None:
        raise ValueError(f"{CHANGELOG} has no release.")
    return span[0]


@dataclass
class _Entry:
    section: str | None
    heading: int | None  # The index of the section's heading.
    start: int
    end: int
    text: str


def _entries(lines: list[str], start: int = 0, end: int | None = None) -> list[_Entry]:
    """Return the entries in lines[start:end], with the sections they're in.

    An entry is a bullet that isn't indented, and the lines after it, up to
    the next such bullet or heading at column 0, without the blank lines at
    its end.
    """
    end = len(lines) if end is None else end
    entries: list[_Entry] = []
    section, heading = None, None
    i = start
    while i < end:
        match = assemble.SECTION_RE.match(lines[i])
        if match:
            section, heading = match.group(1), i
        if not assemble.ENTRY_RE.match(lines[i]):
            i += 1
            continue
        last = i + 1
        while (
            last < end
            and not assemble.ENTRY_RE.match(lines[last])
            and not _HEADING_RE.match(lines[last])
        ):
            last += 1
        while not lines[last - 1].strip():
            last -= 1
        entries.append(_Entry(section, heading, i, last, "\n".join(lines[i:last])))
        i = last
    return entries


def _remove(lines: list[str], entries: list[_Entry]) -> list[str]:
    """Return ``lines`` without ``entries``, and without sections they empty."""
    drop = {i for entry in entries for i in range(entry.start, entry.end)}
    for heading in {entry.heading for entry in entries if entry.heading is not None}:
        after = heading + 1
        while after < len(lines) and (after in drop or not lines[after].strip()):
            after += 1
        if after == len(lines) or _HEADING_RE.match(lines[after]):
            drop.update(range(heading, after))
    return [line for i, line in enumerate(lines) if i not in drop]


def _rename_newest(changelog: str, heading: str) -> str:
    lines = changelog.splitlines()
    lines[_newest(lines)] = heading
    return _join(lines, changelog)


def _add_heading(changelog: str, heading: str) -> str:
    """Return ``changelog`` with a new, empty release above its newest one."""
    lines = changelog.splitlines()
    at = _newest(lines)
    lines[at:at] = [heading, ""]
    return _join(lines, changelog)


def _fold_fragments(root: Path, changelog: str, fragments: list) -> str:
    if not fragments:
        return changelog
    return assemble.merge(changelog, assemble.in_merge_order(root, fragments))


def _ready_heading(version: Version, rocm_version: str) -> str:
    if not _ROCM_VERSION_RE.fullmatch(rocm_version):
        raise ValueError(f"'{rocm_version}' isn't a ROCm version such as 10.3.0")
    return f"## hipFile {format_version(version)} for ROCm {rocm_version}"


def mark_ready(root: Path, rocm_version: str) -> Release:
    """Mark the release in development as ready for ROCm ``rocm_version``."""
    version = assemble.header_version(root)
    heading = _ready_heading(version, rocm_version)
    before = (root / CHANGELOG).read_text(encoding="utf-8")
    assemble.check_changelog(before, version)
    fragments = assemble.read_fragments(root)
    changelog = _rename_newest(_fold_fragments(root, before, fragments), heading)

    release = Release(folded=fragments)
    if changelog == before:
        release.summary = (
            f"hipFile {format_version(version)} is already ready for release as "
            f"`{heading}`, and there are no changelog fragments to fold."
        )
        return release
    release.files[CHANGELOG] = changelog
    release.summary = (
        f"Marks hipFile {format_version(version)} ready for release: the newest release "
        f"in `{CHANGELOG}` is now `{heading}`, and {len(fragments)} changelog "
        "fragment(s) are folded into it."
    )
    return release


def _ref_file(root: Path, ref: str, path: Path) -> str:
    return assemble.git(root, ["show", f"{ref}:./{path.as_posix()}"])


def _ref_fragment_texts(root: Path, ref: str) -> dict[str, str]:
    """Return the text of each fragment in ``ref``, by file name."""
    listing = assemble.git(
        root,
        [
            "-c",
            "core.quotePath=false",
            "ls-tree",
            "--name-only",
            ref,
            "--",
            f"{FRAGMENTS.as_posix()}/",
        ],
    )
    texts = {}
    for line in listing.splitlines():
        name = Path(line).name
        if name != assemble.README:
            texts[name] = _ref_file(root, ref, FRAGMENTS / name).strip()
    return texts


def _check_next(version: Version, next_version: Version, allow_major: bool) -> None:
    if next_version <= version:
        raise ValueError(
            f"The next version, {format_version(next_version)}, has to be later than "
            f"{format_version(version)}."
        )
    if next_version[0] != version[0] and not allow_major:
        raise ValueError(
            f"{format_version(next_version)} changes the major version, which is the "
            "shared library's SOVERSION, so it breaks the ABI. Pass "
            "--allow-major if that's intended."
        )


def _python_version(python_version: str | None, next_version: Version) -> str:
    """Return the Python bindings' version for ``next_version``.

    ``python_version`` must be a normalized PEP 440 version that starts with
    ``next_version``; without it, the bindings' version is ``next_version``
    with .dev0.
    """
    if not python_version:
        return f"{format_version(next_version)}.dev0"
    match = _PYTHON_VERSION_RE.fullmatch(python_version)
    if not match:
        raise ValueError(
            f"'{python_version}' isn't a Python package version in PEP 440's "
            "normalized form, such as 0.8.0.dev0, without an epoch or local version"
        )
    if tuple(int(part) for part in match.groups()) != next_version:
        raise ValueError(
            f"The Python bindings' version, {python_version}, has to start with "
            f"the next version, {format_version(next_version)}."
        )
    return python_version


def set_header_version(header: str, version: Version) -> str:
    """Return ``header`` with its HIPFILE_VERSION_* macros set to ``version``."""
    for part, value in zip(("MAJOR", "MINOR", "PATCH"), version):
        header, count = re.subn(
            rf"^(#define[ \t]+HIPFILE_VERSION_{part}[ \t]+)\d+([ \t]*)$",
            rf"\g<1>{value}\g<2>",
            header,
            flags=re.MULTILINE,
        )
        if count != 1:
            raise ValueError(f"{HEADER}: HIPFILE_VERSION_{part} isn't defined once")
    return header


def set_pyproject_version(pyproject: str, version: str) -> str:
    """Return ``pyproject`` with its project's version set to ``version``."""
    pyproject, count = re.subn(
        r'^version = "[^"\n]*"$',
        f'version = "{version}"',
        pyproject,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError(f'{PYPROJECT}: expected one line of the form version = "..."')
    return pyproject


def add_python_release(changelog: str, version: str) -> str:
    """Return the Python bindings' ``changelog`` with a heading for ``version``."""
    lines = changelog.splitlines()
    at = next((i for i, line in enumerate(lines) if line.startswith("## ")), len(lines))
    lines[at:at] = [f"## [{version}]", ""]
    return _join(lines, changelog)


@dataclass
class _BranchEntry:
    section: str | None
    text: str
    fragment: bool  # Whether the release branch has it as a fragment.


def _branch_entries(
    branch: str, version: Version, branch_fragments: dict[str, str]
) -> list[_BranchEntry]:
    """Return the release branch's entries for ``version``, then its fragments'."""
    lines = branch.splitlines()
    span = assemble.release_span(lines, version)
    entries = [
        _BranchEntry(entry.section, entry.text, False)
        for entry in (_entries(lines, *span) if span else [])
    ]
    for name, text in branch_fragments.items():
        section = assemble.fragment_section(name)
        entries += [
            _BranchEntry(section, entry.text, True)
            for entry in _entries(text.splitlines())
        ]
    return entries


def _similar_pairs(
    entries: list[_Entry], candidates: list[_BranchEntry]
) -> dict[int, int]:
    """Pair entries with similar candidates in the same section, best first.

    Returns the index of each paired candidate, by the index of its entry.
    """
    scored = []
    for i, entry in enumerate(entries):
        for j, candidate in enumerate(candidates):
            if candidate.section != entry.section:
                continue
            ratio = SequenceMatcher(None, entry.text, candidate.text).ratio()
            if ratio >= SIMILAR:
                scored.append((ratio, i, j))
    pairs: dict[int, int] = {}
    for _, i, j in sorted(scored, key=lambda score: -score[0]):
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
    return pairs


def _match_to_branch(
    release: Release,
    lines: list[str],
    version: Version,
    candidates: list[_BranchEntry],
) -> list[_Entry]:
    """Sort the ready release's entries by what the release branch has.

    Records in ``release`` the entries the branch has only as fragments, and
    the ones to check by hand: those that look reworded, and those in sections
    that can't be moved. Returns the entries to move to the next version.
    """
    span = assemble.release_span(lines, version)
    # check_changelog() has checked that the newest release names ``version``.
    assert span is not None
    remaining = list(candidates)
    unmatched = []
    for entry in _entries(lines, span[0] + 1, span[1]):
        same = next((c for c in remaining if c.text == entry.text), None)
        if same is None:
            unmatched.append(entry)
            continue
        remaining.remove(same)
        if same.fragment:
            release.unfolded.append(entry.text)

    pairs = _similar_pairs(unmatched, remaining)
    move = []
    for i, entry in enumerate(unmatched):
        if i in pairs:
            release.check.append((entry.text, remaining[pairs[i]].text))
        elif entry.section in assemble.SECTIONS.values():
            move.append(entry)
        else:
            release.check.append((entry.text, None))
    return move


def _read_branch(
    root: Path, ref: str, version: Version, heading: str
) -> tuple[str, dict[str, str], list[str]]:
    """Return the release branch's changelog, fragments, and any warnings."""
    branch_version = assemble.parse_header_version(_ref_file(root, ref, HEADER))
    if branch_version != version:
        raise ValueError(
            f"{ref} is for hipFile {format_version(branch_version)}, not "
            f"{format_version(version)}. Give the release branch made at the snap."
        )
    branch = _ref_file(root, ref, CHANGELOG)
    branch_lines = branch.splitlines()
    branch_heading = branch_lines[_newest(branch_lines)].strip()
    warnings = []
    if branch_heading != heading:
        warnings.append(
            f"The newest release on `{ref}` is `{branch_heading}`, not "
            f"`{heading}`. `{ref}` keeps that heading."
        )
    return branch, _ref_fragment_texts(root, ref), warnings


def _start_files(
    root: Path, changelog: str, version: Version, python_version: str
) -> dict[Path, str]:
    """Return the files that start ``version``, given its ``changelog``."""

    def read(path: Path) -> str:
        return (root / path).read_text(encoding="utf-8")

    return {
        CHANGELOG: changelog,
        HEADER: set_header_version(read(HEADER), version),
        PYPROJECT: set_pyproject_version(read(PYPROJECT), python_version),
        PYTHON_CHANGELOG: add_python_release(read(PYTHON_CHANGELOG), python_version),
    }


@dataclass(frozen=True)
class NextVersion:
    """The version to start, and the Python bindings' version to go with it."""

    version: str
    python_version: str | None = None  # Default: the version with .dev0.
    allow_major: bool = False


def _ready_changelog(
    root: Path, version: Version, rocm_version: str | None
) -> tuple[str, str]:
    """Return develop's changelog and the heading of its ready release.

    ``rocm_version`` marks the release ready first, for when the snap came
    before it was marked ready.
    """
    changelog = (root / CHANGELOG).read_text(encoding="utf-8")
    assemble.check_changelog(changelog, version)
    if rocm_version is not None:
        changelog = _rename_newest(changelog, _ready_heading(version, rocm_version))
    lines = changelog.splitlines()
    heading = lines[_newest(lines)].strip()
    if "(Unreleased)" in heading:
        raise ValueError(
            f"hipFile {format_version(version)} isn't marked ready for release "
            f"('{heading}'). Pass --rocm-version to mark it ready now."
        )
    return changelog, heading


def start_next(
    root: Path,
    release_ref: str,
    upcoming: NextVersion,
    rocm_version: str | None = None,
) -> Release:
    """Start ``upcoming`` after the snap that made ``release_ref``.

    ``rocm_version`` marks the release ready at the same time, for when the
    snap came before it was marked ready.
    """
    version = assemble.header_version(root)
    next_version = parse_version(upcoming.version)
    _check_next(version, next_version, upcoming.allow_major)
    python_version = _python_version(upcoming.python_version, next_version)

    changelog, heading = _ready_changelog(root, version, rocm_version)
    release = Release()
    branch, branch_fragments, release.warnings = _read_branch(
        root, release_ref, version, heading
    )

    # Fragments still on develop that the release branch has as fragments.
    # They're folded before the entries are sorted, so that each of their
    # entries is sorted by itself: one added to the fragment after the snap
    # moves to the next version like any other.
    release.folded = [
        fragment
        for fragment in assemble.read_fragments(root)
        if fragment.path.name in branch_fragments
    ]
    before = _fold_fragments(root, changelog, release.folded)
    lines = before.splitlines()

    move = _match_to_branch(
        release, lines, version, _branch_entries(branch, version, branch_fragments)
    )
    release.moved = [entry.text for entry in move]
    changelog = _join(_remove(lines, move), before)

    # The next version, with the entries that missed the snap.
    changelog = assemble.merge(
        _add_heading(
            changelog, f"## (Unreleased) hipFile {format_version(next_version)}"
        ),
        [assemble.Fragment(Path(), entry.section, entry.text) for entry in move],
    )

    release.files = _start_files(root, changelog, next_version, python_version)
    release.summary = (
        f"Starts hipFile {format_version(next_version)} on develop, after the snap that "
        f"made `{release_ref}` for hipFile {format_version(version)}: an "
        f"`## (Unreleased) hipFile {format_version(next_version)}` heading in "
        f"`{CHANGELOG}`, "
        f"the `HIPFILE_VERSION_*` macros in `{HEADER}`, and version "
        f"`{python_version}` of the Python bindings in `{PYPROJECT}` and "
        f"`{PYTHON_CHANGELOG}`."
    )
    if rocm_version is not None:
        release.summary += (
            f" It also marks hipFile {format_version(version)} ready for release, as "
            f"`{heading}`."
        )
    return release


def report(release: Release, release_ref: str | None = None) -> str:
    """Return a Markdown description of ``release`` for its PR."""
    parts = [release.summary]

    def listing(title: str, text: str, entries: list[str]) -> None:
        if entries:
            parts.append(f"### {title}\n\n{text}\n\n" + "\n".join(entries))

    listing(
        "Entries moved to the next version",
        f"`{release_ref}` doesn't have these entries, so their changes were "
        "merged after the snap.",
        release.moved,
    )
    listing(
        f"Entries that `{release_ref}` has only as fragments",
        f"The snap came before these were folded, so `{release_ref}` has them "
        f"as files in `{FRAGMENTS.as_posix()}`, not as entries in its "
        f"`{CHANGELOG}`. This PR keeps them in the release, so that develop's "
        "changelog is complete.",
        release.unfolded,
    )
    check = [
        (
            f"{text}\n\n  On `{release_ref}`:\n\n"
            + "\n".join(f"  > {line}" for line in branch_text.splitlines())
            + "\n"
            if branch_text
            else text
        )
        for text, branch_text in release.check
    ]
    listing(
        "Entries to check by hand",
        f"`{release_ref}` doesn't have these entries as they are, but they stay "
        "in the release. Each one is either like the entry in the same section "
        f"on `{release_ref}` that's quoted under it, so it's probably that "
        "entry reworded after the snap, or isn't in a standard section. Move "
        "any that are changes merged after the snap to the next version by "
        "hand.",
        check,
    )
    if release.warnings:
        parts.append("### Warnings\n\n" + "\n".join(f"* {w}" for w in release.warnings))
    return "\n\n".join(parts) + "\n"


def _write(root: Path, release: Release) -> None:
    for path, text in release.files.items():
        (root / path).write_text(text, encoding="utf-8")
    for fragment in release.folded:
        fragment.path.unlink()


def _run_step(args: argparse.Namespace) -> int:
    if args.step == "ready":
        release = mark_ready(args.root, args.rocm_version)
        ref = None
    else:
        release = start_next(
            args.root,
            args.release_ref,
            NextVersion(args.next_version, args.python_version, args.allow_major),
            args.rocm_version,
        )
        ref = args.release_ref
    _write(args.root, release)
    text = report(release, ref)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


def main(argv: list[str]) -> int:
    """Run a release step, and return the exit status."""
    parser = argparse.ArgumentParser(
        description="Take hipFile from one release to the next."
    )
    assemble.add_root_argument(parser)
    parser.add_argument(
        "--report", type=Path, help="write a Markdown summary for the PR to this file"
    )
    steps = parser.add_subparsers(dest="step", required=True)
    ready_step = steps.add_parser(
        "ready", help="mark the release in development as ready, before the snap"
    )
    ready_step.add_argument("--rocm-version", required=True)
    start_step = steps.add_parser(
        "start", help="start the next version, after the snap"
    )
    start_step.add_argument(
        "--release-ref", required=True, help="the release branch made at the snap"
    )
    start_step.add_argument("--next-version", required=True)
    start_step.add_argument(
        "--python-version",
        help="the Python bindings' next version: the next version, with any "
        "suffix that PEP 440's normalized form allows other than a local "
        "version, such as 0.8.0.dev1 (default: the next version + .dev0)",
    )
    start_step.add_argument("--allow-major", action="store_true")
    start_step.add_argument(
        "--rocm-version",
        help="mark the release ready too, if the snap came before it was",
    )
    args = parser.parse_args(argv)
    return assemble.run(lambda: _run_step(args))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
