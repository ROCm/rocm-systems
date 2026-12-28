#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
#
# SPDX-License-Identifier: MIT

# The file name uses hyphens, as STYLEGUIDE.md asks, so it isn't a valid
# Python module name. The tests load it with importlib.
# pylint: disable=invalid-name

"""Fold hipFile's changelog fragments into CHANGELOG.md.

A fragment is a file named ``<name>.<section>.md`` in ``changelog.d``, where
``<section>`` is one of ``added``, ``changed``, ``fixed``, ``removed``, or
``known``. The script appends each fragment to that section of the newest
release in ``CHANGELOG.md`` and then deletes the fragment files. The newest
release accepts entries if its heading names the version that the
``HIPFILE_VERSION_*`` macros in ``include/hipfile.h`` set. Its heading is
marked ``(Unreleased)`` while the release is in development, and names the ROCm
release it's for once it's ready for release, until ``hipfile.h`` moves to the
next version. Fragments are applied in merge order: the order of the
first-parent commits that added them. A shallow clone loses that order, so the
script needs a clone with full history.

With ``--check``, the script only checks that ``CHANGELOG.md`` has a newest
release that fragments can go in, even if there are none, and that the
fragments can be folded into it. It changes nothing, and doesn't need the
history.

With ``--verify COMMIT``, where ``COMMIT`` merged a fold, the script checks
that every entry the commit adds to ``CHANGELOG.md`` comes from a fragment the
commit deletes. An entry that doesn't was folded from a fragment that develop
deleted, such as by a revert, after the fold ran. It changes nothing, and
needs ``COMMIT`` and its parent.

With ``--check-entries BASE``, the script checks that the working tree's
``CHANGELOG.md`` has no more entries in its newest release than ``BASE``'s has
in that release, so that new entries come as fragments rather than as edits to
``CHANGELOG.md``. Changing, moving, or removing entries is fine. It changes
nothing, and needs ``BASE``.
"""

import argparse
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Paths are relative to hipFile's directory, projects/hipfile in the monorepo.
CHANGELOG = Path("CHANGELOG.md")
FRAGMENTS = Path("changelog.d")
HEADER = Path("include/hipfile.h")
README = "README.md"
SECTIONS = {
    "added": "Added",
    "changed": "Changed",
    "fixed": "Fixed",
    "removed": "Removed",
    "known": "Known issues",
}
FRAGMENT_NAME_RULE = (
    f"name a fragment <name>.<section>.md, directly in {FRAGMENTS.as_posix()}/, "
    f"with <section> one of {', '.join(SECTIONS)}"
)

_ORDER = list(SECTIONS.values())
SECTION_RE = re.compile(r"^### (.+?)\s*$")
_FRAGMENT_RE = re.compile(rf"^[^/]+\.({'|'.join(SECTIONS)})\.md$")
_RELEASE_VERSION_RE = re.compile(r"\bhipFile (\d+)\.(\d+)\.(\d+)\b")
# An entry is a bullet that isn't indented. Indented lines continue an entry.
ENTRY_RE = re.compile(r"[*+-] ")
# Markdown, as CommonMark defines it. A heading is up to 3 spaces, 1 to 6 #s,
# and then a space or the end of the line; a line of =s or -s under a
# paragraph also makes it a heading. A fence opens a code block, after any
# list marker, and has no backticks after a backtick fence. A fence of the
# same character, at least as long, and nothing after it closes the block.
_HEADING_RE = re.compile(r" {0,3}#{1,6}(\s|$)")
_SETEXT_UNDERLINE_RE = re.compile(r" {0,3}(=+|-+)\s*$")
_FENCE_OPEN_RE = re.compile(r" *(?:[*+-] +)?(`{3,}(?=[^`]*$)|~{3,})")
_FENCE_CLOSE_RE = re.compile(r" *(`{3,}|~{3,})\s*$")


@dataclass(frozen=True)
class Fragment:
    """One changelog fragment: its file, its CHANGELOG.md section, and its text."""

    path: Path
    section: str
    text: str


def fragment_section(name: str) -> str | None:
    """Return the CHANGELOG.md section that a fragment's file name selects.

    Returns None if the name isn't a valid fragment name.
    """
    match = _FRAGMENT_RE.match(name)
    return SECTIONS[match.group(1)] if match else None


def _read_fragment(path: Path) -> Fragment:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path.name}: a fragment must be a regular file")
    section = fragment_section(path.name)
    if section is None:
        raise ValueError(f"{path.name}: {FRAGMENT_NAME_RULE}")
    try:
        text = path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: a fragment must be UTF-8 text") from error
    if not text.startswith("* "):
        raise ValueError(f"{path.name}: a fragment must start with a bullet, '* '")
    _check_markdown(path.name, text)
    return Fragment(path, section, text)


def _check_markdown(name: str, text: str) -> None:
    """Raise ValueError if a fragment's Markdown would change CHANGELOG.md's structure.

    A heading would split a section, and a code block that isn't closed would
    swallow everything after it. Lines in a code block aren't headings, but a
    code block has to be indented under its bullet: a line at column 0 ends
    the bullet, and the scripts read one that starts with # as a heading.
    """
    indent_rule = f"{name}: a code block has to be indented under its bullet"
    fence = ""  # The fence that opened the code block the line is in, if any.
    for line in text.splitlines():
        if fence:
            if line.strip() and not line[0].isspace():
                raise ValueError(indent_rule)
            match = _FENCE_CLOSE_RE.match(line)
            if (
                match
                and match.group(1)[0] == fence[0]
                and len(match.group(1)) >= len(fence)
            ):
                fence = ""
            continue
        match = _FENCE_OPEN_RE.match(line)
        if match:
            if match.start(1) == 0:
                raise ValueError(indent_rule)
            fence = match.group(1)
        elif _HEADING_RE.match(line) or _SETEXT_UNDERLINE_RE.match(line):
            raise ValueError(f"{name}: a fragment can't contain a heading")
    if fence:
        raise ValueError(f"{name}: a code block opened with {fence} isn't closed")


def read_fragments(root: Path) -> list[Fragment]:
    """Read and check every fragment in ``root``'s fragment directory.

    Returns the fragments in file-name order. Raises ValueError for anything in
    the directory, other than its README, that isn't a valid fragment.
    """
    directory = root / FRAGMENTS
    if not directory.is_dir():
        return []
    return [
        _read_fragment(path)
        for path in sorted(directory.iterdir())
        if path.name != README
    ]


def git(root: Path, args: list[str]) -> str:
    """Run git in ``root`` with ``args``, and return its output."""
    # surrogateescape decodes a non-UTF-8 file name the way Path does, so the
    # names still match.
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="surrogateescape",
    ).stdout


def _merge_order(root: Path) -> dict[str, int]:
    """Return the position of each fragment path in the order commits added it.

    The oldest is first. A file that was added more than once, such as a name
    reused after an earlier fragment was folded, gets its newest position.
    """
    if git(root, ["rev-parse", "--is-shallow-repository"]).strip() == "true":
        raise ValueError(
            f"{root} is in a shallow clone, which loses the merge order of the "
            "fragments. Fetch the full history."
        )
    log = git(
        root,
        [
            "-c",
            "core.quotePath=false",
            "log",
            "--first-parent",
            "--relative",
            "--no-renames",
            "--diff-filter=A",
            "--reverse",
            "--name-only",
            "--format=",
            "--",
            FRAGMENTS.as_posix(),
        ],
    )
    paths = (line for line in log.splitlines() if line)
    return {path: index for index, path in enumerate(paths)}


def in_merge_order(root: Path, fragments: list[Fragment]) -> list[Fragment]:
    """Return the fragments in the order that commits added them.

    Fragments that no commit added come last, in file-name order.
    """
    order = _merge_order(root)
    # A reused name keeps only its newest position, so len(order) can be at
    # or below a committed fragment's position.
    last = max(order.values(), default=-1) + 1

    def key(fragment: Fragment) -> tuple[int, str]:
        path = (FRAGMENTS / fragment.path.name).as_posix()
        return (order.get(path, last), fragment.path.name)

    return sorted(fragments, key=key)


def stray_entries(root: Path, commit: str) -> list[str]:
    """Return the lines ``commit`` adds to CHANGELOG.md that it doesn't fold.

    ``commit`` is the merge of a fold. Every entry line it adds to
    CHANGELOG.md should come from a fragment that it deletes. A line that
    doesn't, such as one from a fragment that a revert deleted after the fold,
    is stray. Blank lines and section headings aren't entries.
    """
    parent = f"{commit}^"
    deleted = git(
        root,
        [
            "-c",
            "core.quotePath=false",
            "diff",
            "--relative",
            "--no-renames",
            "--diff-filter=D",
            "--name-only",
            parent,
            commit,
            "--",
            FRAGMENTS.as_posix(),
        ],
    )
    folded: Counter[str] = Counter()
    for path in deleted.splitlines():
        if Path(path).name != README:
            folded.update(
                git(root, ["show", f"{parent}:./{path}"]).strip().splitlines()
            )

    diff = git(
        root, ["diff", "-U0", "--relative", parent, commit, "--", CHANGELOG.as_posix()]
    )
    stray = []
    in_hunk = False
    for line in diff.splitlines():
        if line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            added = line[1:]
            if not added.strip() or SECTION_RE.match(added):
                continue
            if folded[added] > 0:
                folded[added] -= 1
            else:
                stray.append(added)
    return stray


Version = tuple[int, int, int]


def format_version(version: Version) -> str:
    """Return ``version`` as text, as in 0.8.0."""
    return ".".join(str(part) for part in version)


def header_version(root: Path) -> Version:
    """Return the version that the HIPFILE_VERSION_* macros in hipfile.h set."""
    return parse_header_version((root / HEADER).read_text(encoding="utf-8"))


def parse_header_version(header: str) -> Version:
    """Return the version that the HIPFILE_VERSION_* macros in ``header`` set."""
    major, minor, patch = (
        _header_part(header, part) for part in ("MAJOR", "MINOR", "PATCH")
    )
    return (major, minor, patch)


def _header_part(header: str, part: str) -> int:
    pattern = rf"^#define[ \t]+HIPFILE_VERSION_{part}[ \t]+(\d+)[ \t]*$"
    match = re.search(pattern, header, re.MULTILINE)
    if match is None:
        raise ValueError(f"{HEADER}: HIPFILE_VERSION_{part} isn't defined as a number")
    return int(match.group(1))


def release_version(heading: str) -> Version | None:
    """Return the hipFile version that a release heading names, if any."""
    match = _RELEASE_VERSION_RE.search(heading)
    if not match:
        return None
    major, minor, patch = (int(part) for part in match.groups())
    return (major, minor, patch)


def newest_release(lines: list[str]) -> tuple[int, int] | None:
    """Return the first and end line indexes of the newest release, if any."""
    start = next((i for i, line in enumerate(lines) if line.startswith("## ")), None)
    if start is None:
        return None
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return start, end


def check_changelog(changelog: str, version: Version) -> None:
    """Raise ValueError unless entries can go in the newest release.

    The newest release's heading has to name ``version``, hipfile.h's
    version, so that the changelog and the code agree on the version. The
    heading is marked (Unreleased) while the release is in development, and
    names the ROCm release once the release is ready; either accepts entries.
    """
    lines = changelog.splitlines()
    span = newest_release(lines)
    current = format_version(version)
    wanted = f"## (Unreleased) hipFile {current}"
    if span is None:
        raise ValueError(f"{CHANGELOG} has no release. Add a '{wanted}' heading.")
    heading = lines[span[0]].strip()
    named = release_version(heading)
    if named is None:
        raise ValueError(
            f"{CHANGELOG}: the newest release, '{heading}', has to name its "
            f"version, as in '{wanted}'."
        )
    if named == version:
        return
    problem = (
        f"{CHANGELOG}: the newest release, '{heading}', is for hipFile "
        f"{format_version(named)}, but {HEADER} sets version {current}."
    )
    if named > version:
        fix = (
            f"The newest release has to be for the version in {HEADER}, so "
            "change its heading, or start the next version with the release "
            "workflow, which changes both."
        )
    elif "(Unreleased)" in heading:
        fix = f"Change its heading to '{wanted}'."
    else:
        fix = (
            f"There's no release to add entries to. Add '{wanted}' above it, "
            "which the release workflow that starts the next version does."
        )
    raise ValueError(f"{problem} {fix}")


def release_span(lines: list[str], version: Version) -> tuple[int, int] | None:
    """Return the first and end line indexes of the newest release with ``version``."""
    starts = [i for i, line in enumerate(lines) if line.startswith("## ")]
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        if release_version(lines[start]) == version:
            return start, end
    return None


def release_entries(changelog: str, version: Version) -> list[str]:
    """Return the entries of the newest release in ``changelog`` with ``version``."""
    lines = changelog.splitlines()
    span = release_span(lines, version)
    if span is None:
        return []
    start, end = span
    return [line for line in lines[start + 1 : end] if ENTRY_RE.match(line)]


def new_entries(base: str, head: str) -> list[str]:
    """Return the entries ``head`` adds to its newest release, if it adds any.

    ``base`` and ``head`` are CHANGELOG.md before and after a change. The
    change adds entries if ``head``'s newest release has more entries than the
    release with the same version in ``base``, or any entries if ``base`` has
    no such release. A change that only edits, moves, or removes entries adds
    none, and neither does one to an older release. The entries returned are
    the ones ``base`` doesn't have, so they include edited ones when a change
    both edits entries and adds some.
    """
    lines = head.splitlines()
    span = newest_release(lines)
    if span is None:
        return []
    version = release_version(lines[span[0]])
    if version is None:
        return []
    after = release_entries(head, version)
    before = release_entries(base, version)
    if len(after) <= len(before):
        return []
    remaining = Counter(before)
    added = []
    for line in after:
        if remaining[line] > 0:
            remaining[line] -= 1
        else:
            added.append(line)
    return added


def _rank(title: str) -> int:
    return _ORDER.index(title) if title in _ORDER else len(_ORDER)


def _insertion(lines: list[str], start: int, end: int, title: str) -> tuple[int, bool]:
    """Find where entries for section ``title`` go in the release lines[start:end].

    Returns the line index to insert at, and whether the section is new and
    its heading has to be inserted there too.
    """
    headings = [
        (i, match.group(1))
        for i in range(start + 1, end)
        if (match := SECTION_RE.match(lines[i]))
    ]
    found = next((i for i, name in headings if name == title), None)
    if found is None:
        later = (i for i, name in headings if _rank(name) > _rank(title))
        return next(later, end), True
    # Insert after the section's last line that isn't blank.
    at = next((i for i, _ in headings if i > found), end)
    while at > found + 1 and not lines[at - 1].strip():
        at -= 1
    return at, False


def merge(changelog: str, fragments: list[Fragment]) -> str:
    """Return ``changelog`` with the fragments added to its newest release.

    Each fragment goes at the end of its section, in the order given. A missing
    section is created in the standard order. Only the lines that hold the
    fragments, new section headings, and the blank lines around them are
    added; every other line stays as it was. check_changelog() says whether
    the newest release should accept entries.
    """
    lines = changelog.splitlines()
    span = newest_release(lines)
    if span is None:
        raise ValueError(f"{CHANGELOG} has no release to add entries to.")
    start, end = span

    for title in _ORDER:
        entries = [
            line
            for fragment in fragments
            if fragment.section == title
            for line in fragment.text.splitlines()
        ]
        if not entries:
            continue
        at, new = _insertion(lines, start, end, title)
        # A blank line separates a section's title from its entries, and the
        # entries from whatever heading follows them.
        block = [f"### {title}", "", *entries] if new else entries
        if new and lines[at - 1].strip():
            block.insert(0, "")
        if not new and SECTION_RE.match(lines[at - 1]):
            block.insert(0, "")
        if at < len(lines) and (new or lines[at].strip()):
            block.append("")
        lines[at:at] = block
        end += len(block)

    return "\n".join(lines) + ("\n" if changelog.endswith("\n") else "")


def _fold(root: Path, check: bool) -> int:
    changelog = root / CHANGELOG
    fragments = read_fragments(root)
    # A check looks at CHANGELOG.md even without fragments, so that a PR that
    # leaves it with no release to add entries to fails, not the next PR to
    # add a fragment.
    if check:
        text = changelog.read_text(encoding="utf-8")
        check_changelog(text, header_version(root))
        merge(text, fragments)
        print(f"{len(fragments)} changelog fragment(s) can be folded.")
        return 0
    if not fragments:
        print("No changelog fragments to fold.")
        return 0
    text = changelog.read_text(encoding="utf-8")
    check_changelog(text, header_version(root))
    fragments = in_merge_order(root, fragments)
    merged = merge(text, fragments)
    changelog.write_text(merged, encoding="utf-8")
    for fragment in fragments:
        fragment.path.unlink()
    print(f"Folded {len(fragments)} changelog fragment(s) into {CHANGELOG}.")
    return 0


def _verify(root: Path, commit: str) -> int:
    stray = stray_entries(root, commit)
    if not stray:
        print(f"{commit} added only the entries of the fragments it folded.")
        return 0
    print(
        f"error: {commit} added these lines to {CHANGELOG}, but deleted no "
        "fragment that holds them. Their fragments were probably deleted, such "
        "as by a revert, after the fold ran. Remove them from "
        f"{CHANGELOG} if their changes aren't on develop:",
        file=sys.stderr,
    )
    for line in stray:
        print(line, file=sys.stderr)
    return 1


def _check_entries(root: Path, base: str) -> int:
    path = CHANGELOG.as_posix()
    exists = git(root, ["ls-tree", "--name-only", base, "--", path]).strip()
    before = git(root, ["show", f"{base}:./{path}"]) if exists else ""
    after = (root / CHANGELOG).read_text(encoding="utf-8")
    added = new_entries(before, after)
    if not added:
        print(f"{CHANGELOG} has no new entries.")
        return 0
    print(
        f"error: this change adds entries to the newest release in {CHANGELOG}. "
        f"Put each in a fragment in {FRAGMENTS.as_posix()}/ instead (see "
        f"{FRAGMENTS.as_posix()}/{README}), and leave {CHANGELOG} as it was. "
        "These are the entries:",
        file=sys.stderr,
    )
    for line in added:
        print(line, file=sys.stderr)
    return 1


def add_root_argument(parser: argparse.ArgumentParser) -> None:
    """Add the --root option, for hipFile's directory, to ``parser``."""
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="hipFile's directory (default: the parent of this script's directory)",
    )


def run(step: Callable[[], int]) -> int:
    """Run ``step`` and return its exit status.

    Errors that a run can expect, such as a bad fragment or a git command that
    fails, are printed as one message instead of a traceback, and return 1.
    """
    try:
        return step()
    except subprocess.CalledProcessError as error:
        print(f"error: {error}", file=sys.stderr)
        if error.stderr:
            print(error.stderr.rstrip(), file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


def main(argv: list[str]) -> int:
    """Fold or check the fragments, and return the exit status."""
    parser = argparse.ArgumentParser(
        description="Fold hipFile's changelog fragments into CHANGELOG.md."
    )
    add_root_argument(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="check that CHANGELOG.md has a release to add entries to, and that "
        "the fragments can be folded into it, and change nothing",
    )
    mode.add_argument(
        "--verify",
        metavar="COMMIT",
        help="check that COMMIT, which merged a fold, added only the entries "
        "of the fragments it deleted, and change nothing",
    )
    mode.add_argument(
        "--check-entries",
        metavar="BASE",
        help="check that CHANGELOG.md's newest release has no more entries than "
        "it has in BASE, and change nothing",
    )
    args = parser.parse_args(argv)

    if args.verify:
        return run(lambda: _verify(args.root, args.verify))
    if args.check_entries:
        return run(lambda: _check_entries(args.root, args.check_entries))
    return run(lambda: _fold(args.root, args.check))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
