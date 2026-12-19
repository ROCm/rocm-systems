#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Enforce amd_smi_test C++ test conventions.

Fails (exit 1) when a test source breaks the layout, file-naming, GTest
suite-naming, or network-tag rules in docs/conceptual/test-design.md. Wired in
as a pre-commit hook so a mis-placed or mis-named test — which CI's ``--gtest_filter`` would
otherwise silently skip — is caught before it lands.

To evolve the conventions, edit the CONFIGURATION block below; the checks read
from it. Run manually:

    python3 projects/amdsmi/tests/amd_smi_test/check_test_conventions.py
"""

import re
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

# --------------------------------------------------------------------------- #
# Configuration — edit these to evolve the conventions.
# --------------------------------------------------------------------------- #

TEST_ROOT = Path(__file__).resolve().parent  # projects/amdsmi/tests/amd_smi_test/
REPO_ROOT = TEST_ROOT.parents[3]
DOC = "projects/amdsmi/docs/conceptual/test-design.md"

TIERS = ("unit", "functional")  # top-level test-type directories
COMPONENTS = ("gpu", "cpu", "nic", "ifoe", "system", "wsl")  # allowed component dirs
# Functional tests group into per-feature leaf dirs (<component>/<feature>/),
# except these flat components which have no sub-features (component == feature).
FLAT_COMPONENTS = ("system",)
TEST_SUFFIX = "_test.cc"

# A GTest suite name is <Component><Type>[<Operation>]:
#   unit       -> <Component>Unit                        (no operation)
#   functional -> <Component>Functional{ReadOnly,ReadWrite}
SUITE_RE = re.compile(
    r"^(Gpu|Cpu|Nic|Ifoe|System|Wsl)(Unit|FunctionalReadOnly|FunctionalReadWrite)$"
)

# Captures the suite from TEST(Suite, Name) and TEST_F(Suite, Name).
_TEST_MACRO_RE = re.compile(r"\bTEST(?:_F)?\(\s*([A-Za-z_]\w*)\s*,")

# A test that can download has NETWORK_TAG in its name (see _check_network_tags):
#   DOWNLOAD_FUNCTIONS -- calls that download;
#   DOWNLOAD_FAKES     -- names in a test body that mean its downloads are faked.
NETWORK_TAG = "__NETWORK__"
DOWNLOAD_FUNCTIONS = ("FetchUpstream",)
DOWNLOAD_FAKES = ("ScopedFakeCurl", "SetDownloadsFaked", "ScopedEnvVar")

# Declares a functional fixture, e.g. `class TestFanRead : public TestBase`.
_FIXTURE_DECL_RE = re.compile(r"^class\s+([A-Za-z_]\w*)\s*:\s*public\b", re.M)


def _pascal(component: str) -> str:
    """Component dir name -> suite prefix ('gpu' -> 'Gpu', 'ifoe' -> 'Ifoe')."""
    return "Ifoe" if component == "ifoe" else component.capitalize()


def expected_suites(tier: str, component: str) -> List[str]:
    """Suite name(s) a test under ``<tier>/<component>/`` is allowed to use."""
    prefix = _pascal(component)
    if tier == "unit":
        return [f"{prefix}Unit"]
    return [f"{prefix}FunctionalReadOnly", f"{prefix}FunctionalReadWrite"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _rel(path: Path) -> str:
    """Repo-relative path for readable messages."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


# Comments and literals, which _strip_comments_and_literals() removes.
_COMMENT_OR_LITERAL_RE = re.compile(
    r"""
      //[^\n]*               # // comment
    | /\*.*?\*/              # /* comment */
    | R"(\w*)\(.*?\)\1"      # raw string: R"delim(...)delim"
    | "(?:\\.|[^"\\\n])*"    # string
    | '(?:\\.|[^'\\\n])'     # character
    """,
    re.S | re.X,
)


def _strip_comments_and_literals(text: str) -> str:
    """Drop comments and literals, so commented-out examples (e.g. the TEST ENTRY TEMPLATE in
    main.cc) are not parsed as real tests, and a brace or "//" inside a string is not code."""
    return _COMMENT_OR_LITERAL_RE.sub("", text)


def _suites_in(path: Path) -> List[str]:
    """GTest suite names registered via TEST()/TEST_F() in a source file."""
    return _TEST_MACRO_RE.findall(_strip_comments_and_literals(path.read_text(errors="replace")))


def _bad_pattern(path: Path, suite: str) -> str:
    return (
        f"{_rel(path)}: suite '{suite}' breaks <Component><Type>[<Operation>] "
        f"— CI --gtest_filter would skip it"
    )


# --------------------------------------------------------------------------- #
# Checks — each yields human-readable violation messages.
# --------------------------------------------------------------------------- #


def _iter_tier_sources() -> Iterator[Tuple[str, Optional[str], Path]]:
    """Yield (tier, component, path) for every .cc under unit/ and functional/.

    ``component`` is None when the file sits loose directly under the tier dir.
    """
    for tier in TIERS:
        tier_dir = TEST_ROOT / tier
        if not tier_dir.is_dir():
            continue
        for path in sorted(tier_dir.rglob("*.cc")):
            parts = path.relative_to(tier_dir).parts
            component = parts[0] if len(parts) > 1 else None
            yield tier, component, path


def _check_layout_and_naming(tier: str, component: Optional[str], path: Path) -> Iterator[str]:
    """Placement (component subdir) and file-name (_test.cc) rules."""
    if component is None:
        yield (
            f"{_rel(path)}: test source must live under {tier}/<component>/..., "
            f"not directly in {tier}/"
        )
    elif component not in COMPONENTS:
        yield (f"{_rel(path)}: unknown component '{component}'; expected one of {list(COMPONENTS)}")
    elif tier == "functional" and component not in FLAT_COMPONENTS:
        # Functional tests group into per-feature leaf dirs, e.g.
        # functional/gpu/clock/frequencies_read_test.cc — parts are
        # (component, feature, file), so a missing feature leaf means len < 3.
        depth = len(path.relative_to(TEST_ROOT / tier).parts)
        if depth < 3:
            yield (
                f"{_rel(path)}: functional test must live under "
                f"{tier}/{component}/<feature>/..., not directly in {tier}/{component}/"
            )
    if not path.name.endswith(TEST_SUFFIX):
        yield (
            f"{_rel(path)}: must be named '<feature>_<operation>{TEST_SUFFIX}' "
            f"(missing '{TEST_SUFFIX}' suffix)"
        )


def _check_suites(tier: str, component: Optional[str], path: Path) -> Iterator[str]:
    """GTest suite-name rules for a test source file."""
    suites = _suites_in(path)

    # Pattern check is location-independent: a malformed suite is always wrong,
    # so report it even for a mis-placed file.
    for suite in suites:
        if not SUITE_RE.match(suite):
            yield _bad_pattern(path, suite)

    # Component/tier match only means something once the location is known.
    if component in COMPONENTS:
        allowed = expected_suites(tier, component)
        for suite in suites:
            if SUITE_RE.match(suite) and suite not in allowed:
                yield (
                    f"{_rel(path)}: suite '{suite}' should be {' or '.join(allowed)} "
                    f"to match its {tier}/{component}/ location"
                )


def _main_cc_tests() -> Iterator[Tuple[str, str]]:
    """Yield ``(suite, body)`` for each TEST()/TEST_F() block in main.cc.

    Comments are stripped first (so disabled/example tests are ignored), and
    ``body`` spans from the macro to the start of the next TEST.
    """
    main_cc = TEST_ROOT / "main.cc"
    if not main_cc.is_file():
        return
    text = _strip_comments_and_literals(main_cc.read_text(errors="replace"))
    tests = list(_TEST_MACRO_RE.finditer(text))
    for current, following in zip(tests, tests[1:] + [None]):
        body_end = following.start() if following else len(text)
        yield current.group(1), text[current.end() : body_end]


def _check_main_cc() -> Iterator[str]:
    """Functional tests register in main.cc; validate their suite names there."""
    for suite, _body in _main_cc_tests():
        if not SUITE_RE.match(suite):
            yield _bad_pattern(TEST_ROOT / "main.cc", suite)


def _functional_fixture_components() -> Dict[str, str]:
    """Map each functional fixture class to its component directory.

    Reads every header under ``functional/<component>/…``; each declares one
    ``class <Fixture> : public TestBase``.
    """
    components: Dict[str, str] = {}
    functional = TEST_ROOT / "functional"
    if not functional.is_dir():
        return components
    for header in functional.rglob("*.h"):
        parts = header.relative_to(functional).parts
        if len(parts) < 2:
            continue  # loose header directly under functional/, no component
        component = parts[0]
        for match in _FIXTURE_DECL_RE.finditer(header.read_text(errors="replace")):
            components[match.group(1)] = component
    return components


def _fixture_instantiated(body: str, fixtures: Dict[str, str]) -> Optional[str]:
    """Return the fixture class a TEST body instantiates (``TestFoo tst;``)."""
    for fixture in fixtures:
        if re.search(rf"\b{re.escape(fixture)}\s+\w+\s*;", body):
            return fixture
    return None


def _check_main_cc_component_match() -> Iterator[str]:
    """Flag a main.cc TEST whose suite component disagrees with the component
    directory of the fixture it runs.

    Functional tests register in main.cc, decoupled from their source directory,
    so this catches the one mismatch the per-file checks cannot see — e.g. a
    ``functional/system/`` test left under ``GpuFunctionalReadOnly``.
    """
    fixtures = _functional_fixture_components()
    main_cc = TEST_ROOT / "main.cc"
    for suite, body in _main_cc_tests():
        matched = SUITE_RE.match(suite)
        fixture = _fixture_instantiated(body, fixtures)
        if not matched or fixture is None:
            continue  # malformed suites are reported by _check_main_cc
        actual = matched.group(1)  # suite prefix: Gpu | Cpu | Nic | Ifoe | System
        expected = _pascal(fixtures[fixture])
        if actual != expected:
            yield (
                f"{_rel(main_cc)}: TEST({suite}, …) runs fixture '{fixture}' from "
                f"functional/{fixtures[fixture]}/ — suite component should be "
                f"'{expected}', not '{actual}'"
            )


def _check_stray_test_files() -> Iterator[str]:
    """A *_test.cc dropped outside unit/ and functional/ (e.g. the suite root)
    would still be compiled by aux_source_directory, so flag it."""
    for path in sorted(TEST_ROOT.rglob(f"*{TEST_SUFFIX}")):
        parts = path.relative_to(TEST_ROOT).parts
        top = parts[0] if len(parts) > 1 else None
        if top not in TIERS:
            yield (
                f"{_rel(path)}: test file must live under unit/<component>/ or "
                f"functional/<component>/ — found outside both"
            )


# --------------------------------------------------------------------------- #
# Network tags — see NETWORK_TAG in the configuration above.
# --------------------------------------------------------------------------- #


# The start of a definition: "Name(...) {", which includes "TEST(Suite, Name) {".
_DEFINITION_RE = re.compile(r"\b(\w+)\s*\(([^;{}]*)\)\s*(?:const\s*)?\{")
_NOT_DEFINITIONS = {"if", "for", "while", "switch", "catch"}


def _functions_and_tests(path: Path) -> Tuple[Dict[str, str], Dict[str, str]]:
    """The bodies of the functions ({name: body}) and tests ({"Suite.Name": body}) defined in a
    source file. Functions with the same name, such as overloads, share one entry."""
    code = _strip_comments_and_literals(path.read_text(errors="replace"))
    functions: Dict[str, str] = {}
    tests: Dict[str, str] = {}
    for match in _DEFINITION_RE.finditer(code):
        name, args = match.groups()
        body = _block(code, match.end() - 1)
        if name in ("TEST", "TEST_F"):
            suite, _, test = (part.strip() for part in args.partition(","))
            tests[f"{suite}.{test}"] = body
        elif name not in _NOT_DEFINITIONS:
            functions[name] = functions.get(name, "") + body
    return functions, tests


def _block(code: str, open_brace: int) -> str:
    """The text from the "{" at open_brace through its matching "}"."""
    depth = 0
    for i in range(open_brace, len(code)):
        depth += {"{": 1, "}": -1}.get(code[i], 0)
        if depth == 0:
            return code[open_brace : i + 1]
    return code[open_brace:]


def _first_call(body: str, functions: Iterable[str]) -> Optional[str]:
    """The first of `functions` that `body` calls, or None."""
    return next((f for f in sorted(functions) if re.search(rf"\b{f}\s*\(", body)), None)


def _downloaders(functions: Dict[str, str]) -> Set[str]:
    """DOWNLOAD_FUNCTIONS plus every function in `functions` that calls one, directly or through
    another function in `functions`."""
    found = set(DOWNLOAD_FUNCTIONS)
    while True:
        new = {
            name
            for name, body in functions.items()
            if name not in found and _first_call(body, found)
        }
        if not new:
            return found
        found |= new


def _check_network_tags(path: Path) -> Iterator[str]:
    """A test that can download has NETWORK_TAG in its name, and only such a test does.

    A test can download when it calls a DOWNLOAD_FUNCTIONS function, directly or through a function
    defined in the same file, and its body names none of DOWNLOAD_FAKES (a fake curl, faked
    downloads, or a local copy set with ScopedEnvVar). A helper in another file is not followed;
    the runtime check in test_upstream_drift_utils.cc catches that case.
    """
    functions, tests = _functions_and_tests(path)
    downloaders = _downloaders(functions)
    for test, body in tests.items():
        calls = _first_call(body, downloaders)
        faked = any(re.search(rf"\b{fake}\b", body) for fake in DOWNLOAD_FAKES)
        tagged = NETWORK_TAG in test
        if calls and not faked and not tagged:
            yield (
                f"{_rel(path)}: {test} can download (it calls {calls}()); add {NETWORK_TAG} "
                f"to its name, e.g. FEATURE{NETWORK_TAG}Name"
            )
        elif tagged and not calls:
            yield f"{_rel(path)}: {test} has {NETWORK_TAG} but never downloads; remove it"


def collect_violations() -> List[str]:
    """Run every check and return all violation messages."""
    violations: List[str] = []
    for tier, component, path in _iter_tier_sources():
        violations += _check_layout_and_naming(tier, component, path)
        violations += _check_suites(tier, component, path)
        violations += _check_network_tags(path)
    violations += _check_main_cc()
    violations += _check_main_cc_component_match()
    violations += _check_stray_test_files()
    return violations


def main() -> int:
    violations = collect_violations()
    if not violations:
        print("amd_smi_test conventions: OK")
        return 0
    print("amd_smi_test convention check FAILED:\n", file=sys.stderr)
    for message in violations:
        print(f"  - {message}", file=sys.stderr)
    print(f"\n{len(violations)} violation(s). See {DOC}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
