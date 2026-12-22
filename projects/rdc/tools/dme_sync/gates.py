# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gates a change must pass before it may become a PR (G1-G11, see README.md).

Static gates read the base and the edited tree as data. Gates that compile or
run code (G4 head TU, G7, G10, formatting) go through a Runner, which in the
workflow runs each step as the unprivileged rdcgate user in a fresh directory.
"""

from __future__ import annotations

import ast
import collections
import copy
import difflib
import io
import json
import re
import tokenize as pytokenize
from dataclasses import dataclass, field
from pathlib import Path

from . import common as c
from . import cxx

# ---------------------------------------------------------------------------
# Rules (kept as data so tests and the README can name them)
# ---------------------------------------------------------------------------
TRIPWIRE = frozenset(
    """asm __asm __asm__ __attribute __attribute__ _Pragma __pragma pragma redefine_extname
    reinterpret_cast const_cast uintptr_t intptr_t system popen execl execle execlp execv execve execvp execvpe
    fexecve fork vfork dlopen dlsym socket connect getenv setenv putenv unsetenv environ __environ
    fopen freopen fdopen fclose open openat creat write dup2 access unlink remove rename mkdir rmdir
    kill waitpid _exit mmap mprotect syscall ifstream ofstream fstream basic_ofstream basic_ifstream
    basic_fstream basic_filebuf filebuf wfilebuf wifstream wofstream wfstream tmpfile tmpnam mkstemp
    mkdtemp filesystem FilePath StreamingListener SocketWriter
    log_call write_log_locked hold_delivered_events
    load_config_locked parse_rules parse_shifted env_u32 env_int g_log system_clock gettimeofday
    clock_gettime bit_cast add_pointer add_pointer_t __restrict __restrict__ typedef decltype union
    typeof template new delete bitand and
    localtime gmtime getpid getppid getuid geteuid gethostname uname""".split()
)
CXX_KEYWORDS = frozenset(
    """alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t
    char32_t class compl concept const consteval constexpr constinit const_cast continue co_await
    co_return co_yield decltype default delete do double dynamic_cast else enum explicit export extern
    false float for friend goto if inline int long mutable namespace new noexcept not not_eq nullptr
    operator or or_eq private protected public register reinterpret_cast requires return short signed
    sizeof static static_assert static_cast struct switch template this thread_local throw true try
    typedef typeid typename union unsigned using virtual void volatile wchar_t while xor xor_eq
    __func__""".split()
)
LINE_BREAKS = "\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
ARITHMETIC_TYPES = frozenset(
    """bool char short int long float double signed unsigned const volatile std size_t ssize_t
    ptrdiff_t int8_t int16_t int32_t int64_t uint8_t uint16_t uint32_t uint64_t""".split()
)
# Keywords a '(' follows as part of the statement, or of a type (void(X&) in std::function,
# a declarator, a functional cast to an arithmetic type): not as a cast.
PAREN_KEYWORDS = frozenset(
    "if while for switch catch sizeof alignof alignas typeid noexcept decltype static_assert "
    "operator requires void bool char char8_t char16_t char32_t wchar_t short int long signed "
    "unsigned float double auto".split()
)
CONDITION_KEYWORDS = frozenset("if while for switch".split())
POINTER_TYPEDEFS = frozenset(
    """amdsmi_processor_handle amdsmi_socket_handle amdsmi_node_handle amdsmi_cpusocket_handle
    rdc_handle_t rdc_callback_t rdc_policy_register_callback timer_t caddr_t sighandler_t locale_t
    pointer const_pointer void_pointer const_void_pointer""".split()
)
# Member typedefs that name a pointer type (std::string::pointer, std::decay<char*>::type).
MEMBER_POINTER_TYPEDEFS = frozenset(
    "type pointer const_pointer void_pointer const_void_pointer iterator const_iterator".split()
)
SAFE_FAKE_CALLS = frozenset(
    "enter enter_global done V lookup_proc lookup_socket poison sentinel fill_sentinel counter_ms now_ms".split()
)
SAFE_FAKE_NAMES = SAFE_FAKE_CALLS | frozenset(
    "FakeProc FakeSocket FakeValueId kGiB kMaxGpus kMaxParts g_state g_mutex g_cfg".split()
)
G_CFG_READS = frozenset({"gpus", "parts", "gfxclks"})
SAFE_TEST_CALLS = frozenset("with_fake dirty_value handle_of partition".split())
SAFE_TEST_NAMES = SAFE_TEST_CALLS | frozenset(
    "Knobs Gpu0 kHzPerMHz RdcMetricFetcherImpl amd rdc Unfilled".split()
)
ASSIGN_OPS = frozenset("= += -= *= /= %= &= |= ^= <<= >>= ++ -- and_eq or_eq xor_eq".split())
FILE_KNOBS = ("RDC_FAKE_LOG", "RDC_FAKE_ARM", "RDC_FAKE_EVENT_HOLD")

ENUM_ROW = re.compile(r"^\s*RDC_(FI|HEALTH)_[A-Z0-9_]+(\s*=\s*\d+)?,(\s*//[^\n]*)?$")
FIELD_ROW = re.compile(
    r'^FLD_DESC_ENT\(RDC_(FI|HEALTH)_[A-Z0-9_]+,\s*"([^"\\]*)",\s*"[A-Za-z0-9_]+",\s*(true|false)\)\s*$'
)
SMILIB_ROW = re.compile(r"^\s*(RDC_(FI|HEALTH)_[A-Z0-9_]+,\s*)+$")
ROCP_ROW = re.compile(r'^\s*\{RDC_FI_PROF_[A-Z0-9_]+,\s*"[A-Za-z0-9_]+"\},(\s*//[^\n]*)?$')
ROCP_HEAD = re.compile(r"^\s*\{RDC_FI_PROF_[A-Z0-9_]+,$")
ROCP_TAIL = re.compile(r'^\s*"[A-Za-z0-9_]+"\},(\s*//[^\n]*)?$')
FAKE_ROW = re.compile(r"^FAKE_VALUE\([A-Z][A-Z0-9_]*, -?\d+, -?\d+, \d+\)$")
COMMENT_OR_BLANK = re.compile(r"^\s*(//[^\n]*)?$")
PRINTABLE = re.compile(r"^[\t\x20-\x7e]*$")
TRAILING_BACKSLASH = re.compile(r"\\\s*$")
ENUM_NAME = re.compile(r"^\s*(RDC_[A-Z0-9_]+)\s*(?:=\s*([0-9]+|0x[0-9A-Fa-f]+))?\s*,", re.MULTILINE)
REASON_MIN = 20
PLACEHOLDER = re.compile(r"needs investigation", re.IGNORECASE)

DANGEROUS = (
    re.compile(
        r"^(fopen\w*|freopen\w*|fdopen|open\w*|openat\w*|creat\w*|tmpfile\w*|tmpnam\w*|mkstemp\w*|mkdtemp|"
        r"fprintf|vfprintf|fputs|fputc|fwrite|write|pwrite\w*|access|getenv|secure_getenv|setenv|unsetenv|"
        r"putenv|fork|vfork|wait\w*|_exit|system|popen|execl|execle|execlp|execv|execve|execvp|execvpe|"
        r"fexecve|posix_spawn\w*|dlopen|dlsym|socket|connect|bind|kill|unlink\w*|remove|rename\w*|mkdir\w*|"
        r"rmdir|chmod|chown|symlink\w*|link\w*|mmap\w*|mprotect|ptrace|syscall|environ|__environ)(@.*)?$"
    ),
    re.compile(r"std::basic_filebuf<.*>::open"),
    re.compile(r"std::__basic_file<"),
)
ALLOWED_NEW_UNDEFINED = (
    re.compile(
        r"^(__cxa_\w+|_Unwind_\w+|__stack_chk_fail|memcpy|memmove|memset|memcmp|strlen|strcmp)$"
    ),
    re.compile(
        r"^(pow|round|lround|llround|floor|ceil|trunc|fmod|fmin|fmax|fabs|sqrt|log|log10|log2|exp|exp2"
        r"|ldexp|frexp|modf|cbrt|hypot|rint|nearbyint)f?$"
    ),
    re.compile(r"^(snprintf|vsnprintf)$"),
    # std::stoul and friends (glibc 2.38+ names them __isoc23_*).
    re.compile(r"^((__isoc23_)?strto(l|ll|ul|ull|f|d|ld)|__errno_location)$"),
    re.compile(r"^amdsmi_get_\w+$"),
)
ALLOWED_NEW_UNDEFINED_DEMANGLED = (
    re.compile(r"^std::__throw_\w+\("),
    re.compile(r"^operator (new|delete)(\[\])?\("),
    re.compile(r"^std::__cxx11::basic_string<"),
    re.compile(r"^std::basic_ostream<"),
    re.compile(r"^std::ostream::"),
    re.compile(r"^std::operator<<"),
    re.compile(r"^std::__ostream_insert<"),
)
ALLOWED_NEW_UNDEFINED_TEST = (
    re.compile(r"^testing::internal::CmpHelper\w*\("),
    re.compile(r"^testing::internal::DoubleNearPredFormat\("),
    re.compile(r"^testing::internal::CmpHelperFloatingPointEQ"),
    re.compile(r"^testing::internal::EqFailure\("),
    re.compile(r"^testing::internal::AssertHelper::"),
    re.compile(r"^testing::Message::"),
    re.compile(r"^testing::AssertionResult::"),
    re.compile(r"^testing::Assertion(Success|Failure)\("),
)
# The functions of the BASE objects that reference a DANGEROUS symbol (README; a
# pytest checks these against the real tree).
DANGEROUS_BASE_FUNCTIONS = {
    "fake": {
        "parse_int",
        "parse_rules",
        "parse_events",
        "parse_gfxclks",
        "env_u32",
        "env_int",
        "load_config_locked",
        "parse_shifted",
        "write_log_locked",
        "hold_delivered_events",
        "armed",
    },
    "test": {
        "run_fake",
        "with_armed_fake",
        # These tests remove their RDC_FAKE_LOG files themselves.
        "Counters_ACounterThatFailsToStartIsReleased_Test::TestBody",
        "Counters_ACounterThatStartsWithoutTheCapabilityDropIsReleased_Test::TestBody",
        "Counters_ACounterThatFailsToStopIsReleased_Test::TestBody",
        "Counters_AnUnwatchReportsTheStopBeforeTheDestroy_Test::TestBody",
        "FieldStatus_TheBulkFetchReadsAGpusPcieCountsFromOneMetricsRead_Test::TestBody",
        "FieldStatus_AGpuAloneOnItsSocketAsksWhetherItIsSplitOncePerGpuTable_Test::TestBody",
        "FieldStatus_AFailedReadOfWhetherAGpuIsSplitIsMadeAgain_Test::TestBody",
        # These make the PID-namespace links of their fetchers, and remove them.
        "pid_namespace_link",
        "FieldStatus_AProcessUsesTheGpusThatAmdSmiPlacesItOn_Test::TestBody",
        "FieldStatus_NoProcessIsPlacedFromAnotherPidNamespace_Test::TestBody",
        "FieldStatus_AThreadRunsInItsProcess_Test::TestBody",
        "FieldStatus_AReadOfTheWatchedFieldsReadsTheViolationStatusOfAGpuOnce_Test::TestBody",
        "FieldStatus_AFailedViolationStatusIsReadOncePerPass_Test::TestBody",
        "FieldStatus_APassIsNotSharedWithOtherThreads_Test::TestBody",
        "FieldStatus_APassBelongsToTheFetcherThatBeganIt_Test::TestBody",
        "FieldStatus_APassReplacesAnotherFetchersPass_Test::TestBody",
        # This test checks a debug line in a new process (EXPECT_EXIT); its helper sets RDC_LOG and
        # ends that process with _exit().
        "FieldStatus_APassThatReplacesAnotherFetchersPassIsLogged_Test::TestBody",
        "check_line_of_a_pass_that_replaces_another_fetchers",
    },
    "fetcher": set(),
}

F10 = [
    "-std=c++17",
    "-D__HIP_PLATFORM_AMD__",
    "-I.",
    "-Iinclude",
    "-Itests",
    "-Itests/fake_amdsmi",
    "-I../amdsmi/include",
    "-I/opt/rocm/include",
]
G7_TUS = {
    "fetcher": c.FETCHER,
    "smilib": c.SMILIB,
    "rocp": c.ROCP,
    "fake": c.FAKE,
    "test": c.UNIT_TEST,
    "fields": f"{c.RDC}/common/rdc_fields_supported.cc",
}
G7_ROW_FILES = {"rocp": (c.ROCP,), "fields": (c.FIELD_DATA,), "smilib": (c.SMILIB,)}


# ---------------------------------------------------------------------------
# Context
# ---------------------------------------------------------------------------
@dataclass
class Result:
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class Ctx:
    base: Path  # base tree (repo layout)
    head: Path  # edited tree
    handled: list[str]  # DME metric names this run handles
    summary: dict | None  # the agent's final JSON
    dme: Path | None = None  # DME checkout (G3, G2 removals)
    runner: object | None = None  # compiles / runs code (G4 head TU, G7, G10)
    results: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict)

    def text(self, side: str, rel: str) -> str | None:
        key = (side, rel)
        if key not in self._cache:
            p = (self.base if side == "base" else self.head) / rel
            self._cache[key] = c.read_text(p) if p.exists() else None
        return self._cache[key]

    def changed(self) -> list[str]:
        return [rel for rel in c.ALLOWED if self.text("base", rel) != self.text("head", rel)]

    def decisions(self) -> list[dict]:
        return list((self.summary or {}).get("metrics") or [])


def _balanced(lines: list[str]) -> bool:
    depth = 0
    for t in cxx.tokenize("\n".join(lines)):
        if t.kind == "punct" and t.text in ("{", "<%"):
            depth += 1
        elif t.kind == "punct" and t.text in ("}", "%>"):
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _slide(b: list[str], j1: int, j2: int, lo: int, hi: int) -> tuple[int, int]:
    """An inserted block b[j1:j2] can often slide over equal lines around it (difflib may
    end a new function with the previous function's closing brace). Keep difflib's choice
    if its braces balance, else take the nearest position that balances; lo..hi bound it."""
    if _balanced(b[j1:j2]):
        return j1, j2
    options = []
    s = 1
    while j1 - s >= lo and b[j1 - s] == b[j2 - s]:
        options.append((s, j1 - s, j2 - s))
        s += 1
    s = 1
    while j2 + s <= hi and b[j1 + s - 1] == b[j2 + s - 1]:
        options.append((s, j1 + s, j2 + s))
        s += 1
    for _, x1, x2 in sorted(options):
        if _balanced(b[x1:x2]):
            return x1, x2
    return j1, j2


def diff_lines(base: str, head: str) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """(added head lines, removed base lines) as (1-based line number, text)."""
    a, b = base.split("\n"), head.split("\n")
    added: list[tuple[int, str]] = []
    removed: list[tuple[int, str]] = []
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    for n, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag in ("replace", "delete"):
            removed += [(i + 1, a[i]) for i in range(i1, i2)]
        if tag == "insert":
            lo = ops[n - 1][3] if n and ops[n - 1][0] == "equal" else j1
            hi = ops[n + 1][4] if n + 1 < len(ops) and ops[n + 1][0] == "equal" else j2
            j1, j2 = _slide(b, j1, j2, lo, hi)
        if tag in ("replace", "insert"):
            added += [(j + 1, b[j]) for j in range(j1, j2)]
    return added, removed


def collapse(line: str) -> str:
    return re.sub(r"\s+", "", line)


def reflow_lines(base: str, head: str) -> set[int]:
    """Head lines that only re-indent a removed line of the same changed block, matched in order.
    A line with a brace or a semicolon never counts: the format step reformats only the agent's
    lines, so re-indented code is the agent's to justify."""
    a, b = base.split("\n"), head.split("\n")
    out: set[int] = set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "replace":
            continue
        old = [collapse(x) for x in a[i1:i2]]
        new = [collapse(x) for x in b[j1:j2]]
        inner = difflib.SequenceMatcher(None, old, new, autojunk=False)
        for blk in inner.get_matching_blocks():
            for n in range(blk.size):
                if not re.search(r"[{};]", new[blk.b + n]):
                    out.add(j1 + blk.b + n + 1)
    return out


def enum_entries(header: str) -> list[tuple[str, int | None]]:
    """(name, explicit value or None) of rdc_field_t's enumerators, in order."""
    lo, hi = enum_range(header)
    body = "\n".join(header.split("\n")[lo : hi - 1])
    body = cxx.strip_comments(body).replace(" , ", ",\n").replace(",", ",\n")
    out = []
    for m in ENUM_NAME.finditer(body):
        out.append((m.group(1), int(m.group(2), 0) if m.group(2) else None))
    return out


def enum_range(header: str) -> tuple[int, int]:
    """1-based line numbers of rdc_field_t's `typedef enum {` and `} rdc_field_t;`."""
    lines = header.split("\n")
    end = next(i for i, ln in enumerate(lines, 1) if re.match(r"^\}\s*rdc_field_t\s*;", ln))
    start = max(i for i, ln in enumerate(lines[: end - 1], 1) if re.match(r"^typedef\s+enum\b", ln))
    return start, end


def binding_fields(text: str) -> dict[str, int]:
    tree = ast.parse(text.encode())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "rdc_field_t":
            out = {}
            for st in node.body:
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and isinstance(st.value, ast.Constant)
                    and isinstance(st.value.value, int)
                ):
                    out[st.targets[0].id] = st.value.value
            return out
    return {}


def fake_rows(text: str) -> dict[str, tuple[int, int, int]]:
    out = {}
    for m in re.finditer(
        r"^FAKE_VALUE\((\w+),\s*(-?\d+),\s*(-?\d+),\s*(\d+)\)", text, re.MULTILINE
    ):
        out[m.group(1)] = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return out


def field_rows(text: str) -> dict[str, tuple[str, str]]:
    out = {}
    for m in re.finditer(r'^FLD_DESC_ENT\((RDC_\w+),\s*"([^"]*)",\s*"([^"]*)"', text, re.MULTILINE):
        out[m.group(1)] = (m.group(2), m.group(3))
    return out


def test_names(text: str) -> list[tuple[str, str]]:
    return re.findall(r"^\s*TEST(?:_F|_P)?\(\s*(\w+)\s*,\s*(\w+)\s*\)", text, re.MULTILINE)


def new_fields(ctx: Ctx) -> list[str]:
    base, head = ctx.text("base", c.HEADER) or "", ctx.text("head", c.HEADER) or ""
    known = {n for n, _ in enum_entries(base)}
    return [n for n, _ in enum_entries(head) if n not in known]


def words_in(name: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", text) is not None


def python_code_only(text: str) -> str:
    out = []
    try:
        for tok in pytokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type not in (pytokenize.COMMENT, pytokenize.STRING):
                out.append(tok.string)
    except (pytokenize.TokenError, IndentationError):
        return text
    return " ".join(out)


def code_text(ctx: Ctx, rel: str) -> str:
    text = ctx.text("head", rel) or ""
    return python_code_only(text) if rel.endswith(".py") else cxx.strip_comments(text)


# ---------------------------------------------------------------------------
# G1 paths
# ---------------------------------------------------------------------------
def tree_files(root: Path) -> dict[str, Path]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or p.is_file():
            out[p.relative_to(root).as_posix()] = p
    return out


def g1_paths(ctx: Ctx) -> Result:
    r = Result()
    base, head = tree_files(ctx.base), tree_files(ctx.head)
    changed_lines = 0
    for rel in sorted(set(base) | set(head)):
        b, h = base.get(rel), head.get(rel)
        if b is None or h is None:
            r.errors.append(
                f"{rel}: {'added' if b is None else 'deleted'}; only edits of the allowlisted files are allowed"
            )
            continue
        if b.is_symlink() or h.is_symlink():
            if b.is_symlink() != h.is_symlink() or (
                h.is_symlink() and b.readlink() != h.readlink()
            ):
                r.errors.append(f"{rel}: a symlink changed")
            continue
        if b.read_bytes() == h.read_bytes():
            if (b.lstat().st_mode & 0o7777) != (h.lstat().st_mode & 0o7777):
                r.errors.append(f"{rel}: mode changed")
            continue
        if rel not in c.ALLOWED:
            r.errors.append(f"{rel}: not one of the files the agent may edit")
            continue
        if (b.lstat().st_mode & 0o7777) != (h.lstat().st_mode & 0o7777):
            r.errors.append(f"{rel}: mode changed")
        data = h.read_bytes()
        if b"\0" in data or len(data) > c.MAX_FILE_BYTES:
            r.errors.append(f"{rel}: binary or too large")
            continue
        try:
            raw = data.decode("utf-8")
        except UnicodeDecodeError:
            r.errors.append(f"{rel}: not UTF-8")
            continue
        btext, htext = ctx.text("base", rel) or "", ctx.text("head", rel) or ""
        # unified_patch splits lines on these too (str.splitlines): they would not reach the PR
        # as they were gated.
        braw = b.read_bytes().decode("utf-8", "replace")
        breaks = sorted({ch for ch in LINE_BREAKS if raw.count(ch) > braw.count(ch)})
        if breaks:
            shown = ", ".join(f"U+{ord(ch):04X}" for ch in breaks)
            r.errors.append(f"{rel}: line breaks other than \\n ({shown})")
            continue
        if abs(htext.count("\n") - btext.count("\n")) > c.MAX_CHANGED_LINES:
            r.errors.append(f"{rel}: more than {c.MAX_CHANGED_LINES} lines added or removed")
            continue
        added, removed = diff_lines(btext, htext)
        changed_lines += len(added) + len(removed)
    if changed_lines > c.MAX_CHANGED_LINES:
        r.errors.append(f"{changed_lines} changed lines; at most {c.MAX_CHANGED_LINES}")
    if not r.errors:
        count = len(new_fields(ctx))
        if count > c.MAX_NEW_FIELDS:
            r.errors.append(f"{count} new fields; at most {c.MAX_NEW_FIELDS} per PR")
    return r


# ---------------------------------------------------------------------------
# G1b content
# ---------------------------------------------------------------------------
def g1b_content(ctx: Ctx) -> Result:
    r = Result()
    for rel in ctx.changed():
        if rel in (c.MAPPING, c.CHANGELOG):
            continue
        base, head = ctx.text("base", rel) or "", ctx.text("head", rel) or ""
        added, _ = diff_lines(base, head)
        reflow = reflow_lines(base, head)
        missing = first_dropped(base, head, python=rel == c.BINDING)
        if missing:
            r.errors.append(
                f"{rel}: edits may only add; base line {missing[0]} lost {missing[1]!r}"
            )
        head_lines = head.split("\n")
        for ln, t in added:
            if not PRINTABLE.match(t):
                r.errors.append(f"{rel}:{ln}: only printable ASCII and tabs are allowed")
            if TRAILING_BACKSLASH.search(t):
                r.errors.append(f"{rel}:{ln}: a line may not end in a backslash")
            if ln >= 2 and TRAILING_BACKSLASH.search(head_lines[ln - 2]):
                r.errors.append(f"{rel}:{ln}: placed after a line that ends in a backslash")
        new_lines = {ln for ln, _ in added if ln not in reflow}
        if rel == c.BINDING:
            r.errors += [f"{rel}: {e}" for e in binding_rule(base, head, added)]
            continue
        # Before the early exit: a change that only removes lines counts too.
        if rel in (c.FETCHER, c.FAKE) and guarded_tokens(base) != guarded_tokens(head):
            r.errors.append(
                f"{rel}: bulk_fetch_smi_fields, rdc_bulk_fields and the code under "
                "#ifdef ENABLE_ESMI_LIB must keep their code"
            )
        if not new_lines:
            continue
        tokens = cxx.tokenize(head)
        r.errors += [f"{rel}: {e}" for e in lexical_rules(tokens, new_lines)]
        if rel == c.HEADER:
            r.errors += [f"{rel}: {e}" for e in header_rule(head, added, reflow)]
        elif rel == c.FIELD_DATA:
            r.errors += [
                f"{rel}: {e}"
                for e in row_rule(added, reflow, FIELD_ROW, "FLD_DESC_ENT rows", desc=True)
            ]
        elif rel == c.FAKE_VALUES:
            r.errors += [
                f"{rel}: {e}"
                for e in row_rule(
                    added, reflow, FAKE_ROW, "FAKE_VALUE(NAME, base, step, modulo) rows"
                )
            ]
        elif rel == c.SMILIB:
            r.errors += [f"{rel}: {e}" for e in smilib_rule(head, tokens, added, reflow)]
        elif rel == c.ROCP:
            r.errors += [f"{rel}: {e}" for e in rocp_rule(head, tokens, added, reflow)]
        if rel in (c.FETCHER, c.FAKE):
            r.errors += [
                f"{rel}: {ln}: code under #ifdef ENABLE_ESMI_LIB is not built by the gates "
                "(CPU fields are out of scope)"
                for ln in sorted(new_lines & esmi_lines(tokens))
            ]
        if rel == c.FAKE:
            r.errors += [f"{rel}: {e}" for e in fake_rule(ctx, base, tokens, new_lines)]
        if rel == c.UNIT_TEST:
            r.errors += [f"{rel}: {e}" for e in test_rule(base, tokens, new_lines)]
        elif rel == c.FETCHER:
            header = ctx.text("base", c.FETCHER_HEADER)
            if header is None:
                r.errors.append(f"{rel}: cannot read {c.FETCHER_HEADER} for the member rule")
            members = frozenset(fetcher_members(header or ""))
            r.errors += [f"{rel}: {e}" for e in fetcher_rule(base, tokens, new_lines, members)]
    return r


# Members of rdc_field_value, which every case block sets.
RDC_VALUE_MEMBERS = frozenset({"status", "type", "value", "l_int", "dbl", "str", "ts", "field_id"})


FIELD_NAME = re.compile(r"RDC_(?:FI|HEALTH|EVNT)_\w+")


def _field_code(texts: list[str], field: str) -> list[list[str]]:
    """The fetcher code that serves only `field` (and the labels that share its code): each table
    row `{ field , ... }`, and each `case field :` branch, from after its label group to the next
    label at its own depth or the end of its switch, unless the branch names another field."""
    parts: list[list[str]] = []
    for i in range(len(texts) - 2):
        if texts[i + 1] != field:
            continue
        if texts[i] == "{" and texts[i + 2] == ",":
            stop = ("}",)
            j = i + 3
        elif texts[i] == "case" and texts[i + 2] == ":":
            stop = ("}", "case", "default")
            j = i + 3
            while j + 2 < len(texts) and texts[j] == "case" and texts[j + 2] == ":":
                j += 3
        else:
            continue
        part: list[str] = []
        depth = 0
        for t in texts[j:]:
            if depth == 0 and t in stop:
                break
            depth += {"{": 1, "}": -1}.get(t, 0)
            part.append(t)
        # A branch that tells fields apart (if (field_id == X), an inner switch) reads for them.
        if stop == ("}",) or not any(FIELD_NAME.fullmatch(t) and t != field for t in part):
            parts.append(part)
    return parts


def field_reads(fetcher: str, field: str) -> tuple[set[str], set[str]]:
    """The amd-smi calls and the struct members in the fetcher code that serves only `field`."""
    texts = [t.text for t in cxx.tokenize(fetcher) if t.kind != "comment"]
    apis: set[str] = set()
    members: set[str] = set()
    for part in _field_code(texts, field):
        for k in range(len(part) - 1):
            if part[k].startswith("amdsmi_") and part[k + 1] == "(":
                apis.add(part[k])
            if part[k] in (".", "->") and re.fullmatch(r"[A-Za-z_]\w*", part[k + 1]):
                members.add(part[k + 1])
    return apis, members - RDC_VALUE_MEMBERS


def fake_v_members(member: str) -> set[str]:
    """The struct members a fake member sets from fake_values.inc (x . m [ i ] = V ( ... ) ;)."""
    code = cxx.strip_comments(member)
    sets = re.findall(r"(?:\.|->) (\w+) (?:\[ [^\]]* \] )*= ([^;]*);", code)
    return {m for m, rhs in sets if re.search(r"\bV \( k\w", rhs)}


def fake_v_readings(member: str) -> dict[str, set[str]]:
    """The fake readings (NAME of V(kNAME, ...)) a fake member reports: per struct member it sets
    from them, and under "" all of them."""
    code = cxx.strip_comments(member)
    out: dict[str, set[str]] = {"": set(re.findall(r"\bV \( k(\w+)", code))}
    for m, rhs in re.findall(r"(?:\.|->) (\w+) (?:\[ [^\]]* \] )*= ([^;]*);", code):
        names = set(re.findall(r"\bV \( k(\w+)", rhs))
        if names:
            out.setdefault(m, set()).update(names)
    return out


def field_readings(fetcher: str, fakes: list[dict[str, str]], decision: dict) -> set[str]:
    """The fake readings the field's fetcher code can report: those of the struct members it
    reads or, when that finds none, all those its amd-smi calls report. Empty when the fake
    reports the value some other way."""
    apis, read = field_reads(fetcher, str(decision.get("rdc_field")))
    # The declared API too: gpu_metrics fields are read through a helper.
    apis.add(str((decision.get("source") or {}).get("api_or_counter") or ""))
    by_member: set[str] = set()
    by_api: set[str] = set()
    for api in apis:
        for members in fakes:
            reports = fake_v_readings(members.get(api, ""))
            by_api |= reports[""]
            for m in read & (set(reports) - {""}):
                by_member |= reports[m]
    return by_member or by_api


def named_readings(src: str) -> set[str]:
    """The fake readings src names as Gpu0::NAME in code (not in comments or strings)."""
    code = " ".join(
        t.text for t in cxx.tokenize(src) if t.kind not in ("comment", "pp", "str", "chr")
    )
    return set(re.findall(r"\bGpu0\s*::\s*(\w+)", code))


def esmi_lines(tokens: list[cxx.Token]) -> set[int]:
    """Lines only an ENABLE_ESMI_LIB build compiles (the gates build without it): the branch of an
    #if, #ifdef or #ifndef that needs it, or both branches when the condition mixes it with more."""
    out: set[int] = set()
    stack: list[list] = []  # [this branch needs ESMI, the #else branch needs ESMI, its first line]
    for t in tokens:
        if t.kind != "pp":
            continue
        m = re.match(r"#\s*(\w+)(.*)", t.text, re.S)
        if not m:
            continue
        word, rest = m.group(1), cxx.strip_comments(m.group(2)).strip()
        if word in ("if", "ifdef", "ifndef"):
            on, off = False, False
            if "ENABLE_ESMI_LIB" in rest:
                plain = re.fullmatch(r"(!\s*)?(defined\s*\(?\s*)?ENABLE_ESMI_LIB\s*\)?", rest)
                negated = word == "ifndef" or bool(plain and plain.group(1))
                if word != "if" or plain:
                    on, off = not negated, negated
                else:
                    on, off = True, True
            stack.append([on, off, t.line])
        elif word in ("else", "elif") and stack:
            if stack[-1][0]:
                out.update(range(stack[-1][2], t.line + 1))
            stack[-1] = [stack[-1][1], stack[-1][1], t.line]
        elif word == "endif" and stack:
            on, _, start = stack.pop()
            if on:
                out.update(range(start, t.line + 1))
    return out


def _code_tokens(text: str, python: bool) -> list[tuple[int, str]]:
    """(line, text) of the tokens that are code: no comments, whitespace-collapsed directives."""
    if python:
        out = []
        for tok in pytokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type in (pytokenize.NAME, pytokenize.OP, pytokenize.NUMBER, pytokenize.STRING):
                out.append((tok.start[0], tok.string))
        return out
    return [
        (t.line, collapse(t.text) if t.kind == "pp" else t.text)
        for t in cxx.tokenize(text)
        if t.kind != "comment"
    ]


def first_dropped(base: str, head: str, python: bool = False) -> tuple[int, str] | None:
    """The first base code token that the head lost or moved (base must be a subsequence of head)."""
    try:
        b, h = _code_tokens(base, python), _code_tokens(head, python)
    except (pytokenize.TokenError, IndentationError, SyntaxError):
        return (0, "the file does not tokenize")
    j = 0
    for line, text in b:
        while j < len(h) and h[j][1] != text:
            j += 1
        if j == len(h):
            return (line, c.sanitize(text, 40))
        j += 1
    return None


def added_tokens(tokens: list[cxx.Token], lines: set[int]) -> list[int]:
    return [
        k for k, t in enumerate(tokens) if any(ln in lines for ln in range(t.line, t.end_line + 1))
    ]


def _sig_neighbors(tokens: list[cxx.Token], k: int) -> tuple[cxx.Token | None, cxx.Token | None]:
    prev = next(
        (tokens[j] for j in range(k - 1, -1, -1) if tokens[j].kind not in ("comment", "pp")), None
    )
    nxt = next(
        (tokens[j] for j in range(k + 1, len(tokens)) if tokens[j].kind not in ("comment", "pp")),
        None,
    )
    return prev, nxt


def _sig_from(tokens: list[cxx.Token], k: int):
    for j in range(k, len(tokens)):
        if tokens[j].kind not in ("comment", "pp"):
            yield j, tokens[j]


def _pointer_type(inner: list[str]) -> bool:
    """inner names a pointer or reference type: it ends in *, & or && (then const or volatile),
    or it is one of the void* handle typedefs."""
    names = [t for t in inner if t not in ("const", "volatile", "::")]
    if len(names) == 1 and names[0] in POINTER_TYPEDEFS:
        return True
    core = list(inner)
    while core and core[-1] in ("const", "volatile"):
        core.pop()
    return len(core) > 1 and core[-1] in ("*", "&", "&&") and core[0] not in ("*", "&", "&&")


def _sig_before(tokens: list[cxx.Token], k: int) -> int:
    """The index of the significant token before tokens[k], or -1."""
    return next((j for j in range(k - 1, -1, -1) if tokens[j].kind not in ("comment", "pp")), -1)


def _closes_condition(tokens: list[cxx.Token], j: int) -> bool:
    """tokens[j] is the ')' that closes the condition of an if, while, for or switch."""
    depth = 0
    for i in range(j, -1, -1):
        if tokens[i].kind != "punct":
            continue
        if tokens[i].text == ")":
            depth += 1
        elif tokens[i].text == "(":
            depth -= 1
            if depth == 0:
                b = _sig_before(tokens, i)
                if b >= 0 and tokens[b].text == "constexpr":
                    b = _sig_before(tokens, b)
                return b >= 0 and tokens[b].text in CONDITION_KEYWORDS
    return False


def _c_style_cast(tokens: list[cxx.Token], k: int) -> list[str] | None:
    """The tokens of the C-style cast whose '(' is tokens[k], or None if it is not one.

    A '(' after a name, ')' or ']' opens a call or a declarator, except after a keyword that
    does not take parentheses (return, else, delete, ...) or after the ')' that closes an if,
    while, for or switch condition. A group that names a pointer or reference type is a cast
    whatever follows it; any other group is one when it is a type name (identifiers, '::',
    template brackets) followed by an operand and not after '>'."""
    j = _sig_before(tokens, k)
    prev = tokens[j] if j >= 0 else None
    if prev is not None and prev.kind == "id":
        if prev.text not in CXX_KEYWORDS or prev.text in PAREN_KEYWORDS:
            return None
    elif prev is not None and prev.text in (")", "]"):
        if prev.text == "]" or not _closes_condition(tokens, j):
            return None
    end = cxx.matching(tokens, k)
    if end >= len(tokens):
        return None
    inner = [t.text for t in tokens[k + 1 : end] if t.kind not in ("comment", "pp")]
    if not inner:
        return None
    if _pointer_type(inner):
        return inner
    if prev is not None and prev.text in (">", ">>"):
        return None
    templated = "<" in inner and bool(POINTER_SPELLING & set(inner[inner.index("<") :]))
    if not templated and not all(
        t.isidentifier() or t in ("::", "<", ">", ">>", ",") for t in inner
    ):
        return None
    nxt = next((t for _, t in _sig_from(tokens, end + 1)), None)
    if nxt is None:
        return None
    if nxt.kind in ("id", "num", "str", "chr") or nxt.text in ("(", "~", "!", "::"):
        return inner
    # (std::conditional_t<true, char*, long>)-n: a comparison in parentheses is not followed by
    # a unary operator.
    if templated and nxt.text in ("+", "-", "*", "&"):
        return inner
    return None


POINTER_SPELLING = frozenset({"*", "&", "&&", "[", "("})  # std::decay_t<char[1]> is a char* too


def _template_args(tokens: list[cxx.Token], k: int) -> tuple[list[str], int] | None:
    """The tokens between the '<' at tokens[k] and the '>' that closes it, and the index of
    that '>'; None when no '>' closes it in the statement (a comparison). A comparison such
    as a < b * c && d > (e) reads as template arguments too: the rule that uses this errs on
    the safe side."""
    out: list[str] = []
    depth, paren = 1, 0
    for j, t in _sig_from(tokens, k + 1):
        if t.text in (";", "{", "}"):
            return None
        if t.text in ("(", "["):
            paren += 1
        elif t.text in (")", "]"):
            paren -= 1
            if paren < 0:
                return None
        elif paren == 0 and t.text == "<":
            depth += 1
        elif paren == 0 and t.text in (">", ">>"):
            depth -= len(t.text)
            if depth <= 0:
                return out, j
        out.append(t.text)
    return None


def _cast_target(tokens: list[cxx.Token], k: int) -> list[str]:
    """The tokens between the '<' and '>' after the static_cast or dynamic_cast at k."""
    out: list[str] = []
    depth = 0
    for _, t in _sig_from(tokens, k + 1):
        if t.text == "<":
            depth += 1
            if depth == 1:
                continue
        elif t.text in (">", ">>"):
            depth -= len(t.text)
            if depth <= 0:
                break
        elif depth == 0:
            break
        out.append(t.text)
    return out


def _bad_escape(literal: str) -> bool:
    """A backslash escape other than \\n, \\t, \\\\, \\" or \\' (octal, hex and universal
    character names can spell any text)."""
    i = 0
    while i < len(literal):
        if literal[i] == "\\":
            if literal[i + 1 : i + 2] not in ("n", "t", "\\", '"', "'"):
                return True
            i += 2
            continue
        i += 1
    return False


def _after(tokens: list[cxx.Token], k: int, steps: int) -> cxx.Token | None:
    """The steps-th significant token after tokens[k]."""
    for j in range(k + 1, len(tokens)):
        if tokens[j].kind not in ("comment", "pp"):
            steps -= 1
            if steps == 0:
                return tokens[j]
    return None


def lexical_rules(tokens: list[cxx.Token], lines: set[int]) -> list[str]:
    errs: list[str] = []
    ks = added_tokens(tokens, lines)
    for k in ks:
        t = tokens[k]
        where = f"{t.line}"
        if t.kind == "pp":
            errs.append(f"{where}: no preprocessor lines (#include, #define, ...)")
        elif t.kind == "str":
            if re.match(r'^(u8|u|U|L)?R"', t.text):
                errs.append(f"{where}: no raw string literals")
            if _bad_escape(t.text):
                errs.append(
                    f"{where}: string escapes other than \\n \\t \\\\ \\\" \\' are not allowed"
                )
            if "::" in t.text:
                errs.append(f"{where}: a string literal may not contain '::'")
            if any(knob in t.text for knob in FILE_KNOBS):
                errs.append(f"{where}: the file knobs ({', '.join(FILE_KNOBS)}) may not appear")
            if "??" in t.text:
                errs.append(f"{where}: no '??' sequences")
        elif t.kind == "chr":
            if not cxx.is_simple_char(t.text):
                errs.append(f"{where}: only simple char literals")
        elif t.kind == "comment":
            if "??" in t.text:
                errs.append(f"{where}: no '??' sequences")
        elif t.kind == "num":
            if "'" in t.text:
                errs.append(f"{where}: no digit separators")
        elif t.kind == "punct":
            if t.text in ("\\", "@", "`", "$") or not t.text.isascii():
                errs.append(f"{where}: unexpected character {t.text!r}")
            if t.text in ("#", "##", "%:", "%:%:", "<%", "%>", "<:", ":>"):
                errs.append(f"{where}: no preprocessor tokens or digraphs ({t.text})")
            if t.text == "[":
                _, nxt = _sig_neighbors(tokens, k)
                if nxt is not None and nxt.text == "[":
                    errs.append(f"{where}: no attributes ([[...]])")
            if t.text == "<":
                prev, _ = _sig_neighbors(tokens, k)
                if (
                    prev is not None
                    and prev.kind == "id"
                    and prev.text not in ("operator", "static_cast", "dynamic_cast")
                ):
                    found = _template_args(tokens, k)
                    after = _after(tokens, found[1], 1) if found else None
                    # A functional cast such as std::decay_t<char*>(n); a declaration is fine.
                    if found and POINTER_SPELLING & set(found[0]) and after and after.text == "(":
                        errs.append(
                            f"{where}: no functional casts to a template type with pointer, "
                            "reference, array or function arguments"
                        )
            if t.text == "(":
                rest = [x for x in tokens[k + 1 : k + 6] if x.kind not in ("comment",)]
                texts = [x.text for x in rest]
                # (*), (**), (*&), (* const): the declarator of a pointer to a function or array.
                pointers, closing = 0, None
                for _, x in _sig_from(tokens, k + 1):
                    if x.text in ("*", "&", "&&"):
                        pointers += 1
                    elif x.text not in ("const", "volatile"):
                        closing = x
                        break
                abstract = pointers > 0 and closing is not None and closing.text == ")"
                if abstract or (
                    len(texts) >= 4
                    and texts[0] == "*"
                    and rest[1].kind == "id"
                    and texts[2] == ")"
                    and texts[3] == "("
                ):
                    errs.append(f"{where}: no function pointers")
                cast = _c_style_cast(tokens, k)
                if cast is not None and _pointer_type(cast):
                    errs.append(f"{where}: no casts to pointer or reference types")
                elif (
                    cast is not None
                    and cast != ["void"]
                    and not set(cast) - {"::"} <= ARITHMETIC_TYPES
                ):
                    errs.append(
                        f"{where}: C-style casts only to void or arithmetic types (use static_cast)"
                    )
        elif t.kind == "id":
            prev, nxt = _sig_neighbors(tokens, k)
            member = prev is not None and prev.text in (".", "->")
            # x.write is a field; x.write(...) and (x.write)(...) are calls.
            after = _after(tokens, k, 2)
            called = nxt is not None and (
                nxt.text == "(" or (nxt.text == ")" and after is not None and after.text == "(")
            )
            field_access = member and not called
            if t.text in TRIPWIRE and not field_access:
                errs.append(f"{where}: '{t.text}' is not allowed")
            if t.text == "using":
                # An alias could name a pointer type the cast rules do not know.
                after = []
                for _, x in _sig_from(tokens, k + 1):
                    after.append(x)
                    if len(after) == 2:
                        break
                if len(after) == 2 and after[0].kind == "id" and after[1].text == "=":
                    errs.append(f"{where}: no type aliases (using {after[0].text} = ...)")
            if t.text in ("static_cast", "dynamic_cast"):
                target = _cast_target(tokens, k)
                if "*" in target and target not in (["void", "*"], ["const", "void", "*"]):
                    errs.append(f"{where}: no casts to pointer types other than void*")
            if t.text in POINTER_TYPEDEFS and nxt is not None and nxt.text in ("(", "{"):
                errs.append(f"{where}: no functional casts to {t.text}")
            if t.text in MEMBER_POINTER_TYPEDEFS and prev is not None and prev.text == "::":
                errs.append(
                    f"{where}: no member typedefs that can name a pointer type (::{t.text})"
                )
            if t.text.startswith("__builtin_"):
                errs.append(f"{where}: no compiler builtins")
            elif t.text.startswith("__") and t.text != "__func__":
                errs.append(f"{where}: no reserved names ({t.text})")
            if t.text == "time" and nxt is not None and nxt.text == "(" and not member:
                errs.append(f"{where}: no time()")
            if "??" in t.text:
                errs.append(f"{where}: no '??' sequences")
        if t.kind == "punct" and t.text == "?":
            _, nxt = _sig_neighbors(tokens, k)
            if nxt is not None and nxt.text == "?":
                errs.append(f"{where}: no '??' sequences")
    return sorted(set(errs), key=lambda e: int(e.split(":")[0]))


def row_rule(added, reflow, pattern, what, desc: bool = False) -> list[str]:
    errs = []
    for ln, t in added:
        if ln in reflow or COMMENT_OR_BLANK.match(t):
            continue
        m = pattern.match(t)
        if not m:
            errs.append(f"{ln}: only {what} or comments may be added")
        elif desc and not c.REASON_CHARS.match(m.group(2)):
            errs.append(
                f"{ln}: the description may use only letters, digits, spaces and _.,:;()/%+'*=-"
            )
    return errs


def header_rule(head: str, added, reflow) -> list[str]:
    lo, hi = enum_range(head)
    errs = []
    for ln, t in added:
        if ln in reflow:
            continue
        if not (lo < ln < hi):
            errs.append(f"{ln}: rdc.h may only gain enumerators inside rdc_field_t")
        elif not (ENUM_ROW.match(t) or COMMENT_OR_BLANK.match(t)):
            errs.append(f"{ln}: only `RDC_FI_NAME,  //!< comment` enumerator lines may be added")
    return errs


def _region_lines(tokens: list[cxx.Token], body: tuple[int, int]) -> tuple[int, int]:
    return tokens[body[0]].line, tokens[body[1]].line


def _all_items(tokens: list[cxx.Token]) -> list[cxx.Item]:
    """Items of every namespace / extern region, flattened (namespaces recursed)."""
    out = []
    stack = [cxx.items(tokens, 0, len(tokens))]
    while stack:
        level = stack.pop()
        for it in level:
            out.append(it)
            if it.kind in ("namespace", "extern") and it.body:
                stack.append(cxx.items(tokens, it.body[0] + 1, it.body[1]))
    return out


def smilib_rule(head: str, tokens, added, reflow) -> list[str]:
    fn = next(
        (
            it
            for it in _all_items(tokens)
            if it.kind == "function" and it.name == "rdc_telemetry_fields_query"
        ),
        None,
    )
    region = None
    if fn and fn.body:
        for k in range(fn.body[0], fn.body[1]):
            if tokens[k].kind == "id" and tokens[k].text == "fields" and tokens[k + 1].text == "{":
                region = _region_lines(tokens, (k + 1, cxx.matching(tokens, k + 1)))
                break
    if region is None:
        return ["cannot find rdc_telemetry_fields_query's field list"]
    errs = []
    for ln, t in added:
        if ln in reflow:
            continue
        if not (region[0] < ln < region[1]) or not (
            SMILIB_ROW.match(t) or COMMENT_OR_BLANK.match(t)
        ):
            errs.append(f"{ln}: only field names in rdc_telemetry_fields_query's list may be added")
    return errs


def rocp_rule(head: str, tokens, added, reflow) -> list[str]:
    it = next((x for x in _all_items(tokens) if x.name == "temp_field_map_k" and x.body), None)
    if it is None:
        return ["cannot find temp_field_map_k"]
    lo, hi = _region_lines(tokens, it.body)
    lines = head.split("\n")
    added_set = {ln for ln, _ in added if ln not in reflow}
    errs = []
    for ln in sorted(added_set):
        t = lines[ln - 1]
        if not (lo < ln < hi):
            errs.append(f"{ln}: only entries of temp_field_map_k may be added")
            continue
        if ROCP_ROW.match(t) or COMMENT_OR_BLANK.match(t):
            continue
        if ROCP_HEAD.match(t) and ln + 1 in added_set and ROCP_TAIL.match(lines[ln]):
            continue
        if ROCP_TAIL.match(t) and ln - 1 in added_set and ROCP_HEAD.match(lines[ln - 2]):
            continue
        errs.append(f'{ln}: only `{{RDC_FI_PROF_NAME, "COUNTER"}},` entries may be added')
    return errs


def _deny_names(tokens: list[cxx.Token], region: list[cxx.Item]) -> set[str]:
    return {n for n in cxx.namespace_names(tokens, region) if n not in CXX_KEYWORDS}


def _call_ok(tokens: list[cxx.Token], k: int) -> bool:
    prev, nxt = _sig_neighbors(tokens, k)
    return (
        nxt is not None and nxt.text == "(" and not (prev is not None and prev.text in ("&", "::"))
    )


def _check_names(tokens, ks, deny, safe_calls, errs, extra=None) -> None:
    for k in ks:
        t = tokens[k]
        if t.kind != "id":
            continue
        prev, nxt = _sig_neighbors(tokens, k)
        if prev is not None and prev.text in (".", "->"):
            continue
        if t.text in safe_calls:
            if not _call_ok(tokens, k):
                errs.append(f"{t.line}: '{t.text}' may only be called directly")
            continue
        if extra and extra(k):
            continue
        if t.text in deny:
            errs.append(f"{t.line}: '{t.text}' is a helper new code may not use")


def fake_rule(ctx: Ctx, base: str, tokens, lines: set[int]) -> list[str]:
    errs: list[str] = []
    top = cxx.items(tokens, 0, len(tokens))
    ns = cxx.find_item(top, "namespace", "")
    ext = cxx.find_item(top, "extern")
    if ns is None or ext is None or not ns.body or not ext.body:
        return ['cannot find the fake\'s helper namespace and extern "C" block']
    btoks = cxx.tokenize(base)
    btop = cxx.items(btoks, 0, len(btoks))
    bns, bext = cxx.find_item(btop, "namespace", ""), cxx.find_item(btop, "extern")
    deny = _deny_names(btoks, cxx.items(btoks, bns.body[0] + 1, bns.body[1])) - SAFE_FAKE_NAMES
    base_members = {
        it.name for it in cxx.items(btoks, bext.body[0] + 1, bext.body[1]) if it.kind == "function"
    }
    members = cxx.items(tokens, ext.body[0] + 1, ext.body[1])
    ks = [k for k in added_tokens(tokens, lines) if tokens[k].kind not in ("comment",)]
    for k in ks:
        it = cxx.item_at(members, k) if ext.body[0] < k < ext.body[1] else None
        t = tokens[k]
        if it is None or it.kind != "function" or not it.name.startswith("amdsmi_"):
            errs.append(f'{t.line}: fake changes only inside amdsmi_* members after extern "C"')
            continue
        if it.name not in base_members:
            if not it.name.startswith("amdsmi_get_"):
                errs.append(f"{t.line}: a new member must be an amdsmi_get_* API")
        elif not (it.body and it.body[0] < k < it.body[1]):
            errs.append(f"{t.line}: an existing member's signature may not change")

    def g_cfg_read(k: int) -> bool:
        if tokens[k].text != "g_cfg":
            return False
        seq = [x for x in tokens[k + 1 : k + 8] if x.kind != "comment"]
        prev, _ = _sig_neighbors(tokens, k)
        if prev is not None and prev.text in ("&", "++", "--"):
            return False
        if prev is not None and prev.text in ("=", ":", "{", "("):
            # auto& g = g_cfg...; for (auto& g : g_cfg...): a reference or pointer to change it.
            # A const reference only reads.
            back = [x for x in tokens[max(0, k - 12) : k] if x.kind != "comment"][-4:-1]
            if any(x.text in ("&", "&&", "*") for x in back):
                decl, j = [], k - 1
                while j >= 0 and tokens[j].text not in (";", "{", "}", "(") and len(decl) < 16:
                    decl.append(tokens[j].text)
                    j -= 1
                if "const" not in decl or "*" in decl or "&&" in decl:
                    return False
        if len(seq) < 3 or seq[0].text != "." or seq[1].text not in G_CFG_READS:
            return False
        after = seq[2]
        if after.text in ASSIGN_OPS:
            return False
        if prev is not None and prev.text in ("(", ",") and after.text not in (".", "["):
            return False  # passed whole to a function, which could change it
        if after.text == ".":
            return len(seq) >= 5 and seq[3].text in ("size", "empty") and seq[4].text == "("
        if after.text == "[":
            # Follow the whole access (g_cfg.gpus[0].id, ...[i]->x[j]); then no assignment.
            j = cxx.matching(tokens, tokens.index(after, k)) + 1
            last = ""
            while j < len(tokens):
                if tokens[j].kind == "comment":
                    j += 1
                elif tokens[j].text == "[":
                    j = cxx.matching(tokens, j) + 1
                elif (
                    tokens[j].text in (".", "->")
                    and j + 1 < len(tokens)
                    and tokens[j + 1].kind == "id"
                ):
                    last = tokens[j + 1].text
                    j += 2
                else:
                    break
            if j < len(tokens) and tokens[j].text == "(":
                return last in ("size", "empty", "c_str")  # no member call that could change it
            return j >= len(tokens) or tokens[j].text not in ASSIGN_OPS
        return True

    def gcfg(k: int) -> bool:
        if tokens[k].text == "g_cfg":
            if not g_cfg_read(k):
                errs.append(
                    f"{tokens[k].line}: g_cfg may only be read as g_cfg.gpus / .parts / .gfxclks"
                )
            return True
        return False

    for k in ks:
        if tokens[k].kind == "id" and tokens[k].text in ("swap", "exchange"):
            errs.append(f"{tokens[k].line}: no swap/exchange in the fake")
    errs += state_errors(tokens, ks)
    _check_names(tokens, ks, deny, SAFE_FAKE_CALLS, errs, extra=gcfg)
    return sorted(set(errs), key=lambda e: int(e.split(":")[0]))


def test_rule(base: str, tokens, lines: set[int]) -> list[str]:
    errs: list[str] = []
    top = cxx.items(tokens, 0, len(tokens))
    ns = cxx.find_item(top, "namespace", "")
    region = cxx.items(tokens, ns.body[0] + 1, ns.body[1]) if ns and ns.body else top
    base_tests = set(test_names(base))
    btoks = cxx.tokenize(base)
    btop = cxx.items(btoks, 0, len(btoks))
    bns = cxx.find_item(btop, "namespace", "")
    bregion = cxx.items(btoks, bns.body[0] + 1, bns.body[1]) if bns and bns.body else btop
    # Every name the base declares outside its tests, also helpers defined between tests.
    helpers = [it for it in bregion if not (it.kind == "function" and it.name.startswith("TEST"))]
    deny = (
        _deny_names(btoks, helpers) | {it.name for it in btop if it.kind == "decl"}
    ) - SAFE_TEST_NAMES
    ks = [k for k in added_tokens(tokens, lines) if tokens[k].kind != "comment"]
    for k in ks:
        it = cxx.item_at(region, k)
        t = tokens[k]
        ok = False
        if it is not None and it.kind == "function" and it.name.startswith("TEST"):
            shape = [x.text for x in it.head if x.kind != "comment"]
            well_formed = (
                len(shape) == 6
                and shape[:2] == ["TEST", "("]
                and shape[3] == ","
                and shape[5] == ")"
                and re.fullmatch(r"[A-Za-z]\w*", shape[2]) is not None
                and re.fullmatch(r"[A-Za-z]\w*", shape[4]) is not None
            )
            if not well_formed:
                errs.append(f"{t.line}: a new test is written TEST(Suite, Name)")
                continue
            if "DISABLED_" in shape[2] + shape[4]:
                errs.append(f"{t.line}: a new test may not be disabled")
                continue
            ok = (shape[2], shape[4]) not in base_tests
        elif it is not None and it.kind == "decl" and it.name == "INSTANTIATE_TEST_SUITE_P":
            first_paren = next((j for j in range(it.start, it.end) if tokens[j].text == "("), None)
            ok = (
                first_paren is not None
                and first_paren < k < it.end
                and t.text not in ("[", "return")
            )
        if not ok:
            errs.append(
                f"{t.line}: test changes only in new TEST(...) blocks or new entries of an existing suite"
            )
    for k in ks:
        if tokens[k].kind == "id" and (
            tokens[k].text.startswith("GTEST_SKIP") or tokens[k].text.startswith("DISABLED_")
        ):
            errs.append(f"{tokens[k].line}: new tests may not skip or disable themselves")
    _check_names(tokens, ks, deny, SAFE_TEST_CALLS, errs)
    errs += knob_rule(tokens, ks)
    return sorted(set(errs), key=lambda e: int(e.split(":")[0]))


def knob_rule(tokens: list[cxx.Token], ks: list[int]) -> list[str]:
    errs = []
    sig = [k for k in ks if tokens[k].kind not in ("comment", "pp")]
    for k in sig:
        t = tokens[k]
        if t.kind == "str" and t.text.startswith('"RDC_FAKE_'):
            prev, nxt = _sig_neighbors(tokens, k)
            key = t.text.strip('"')
            if not (
                prev is not None and prev.text in ("{", "(") and nxt is not None and nxt.text == ","
            ):
                errs.append(
                    f'{t.line}: a knob name must be the first string of a {{"KEY", "value"}} entry'
                )
            if not re.fullmatch(r"RDC_FAKE_[A-Z0-9_]+", key) or key in FILE_KNOBS:
                errs.append(f"{t.line}: not a knob new tests may set: {key[:40]}")
        if t.kind == "id" and t.text == "with_fake":
            open_k = next(
                (j for j in range(k + 1, len(tokens)) if tokens[j].kind != "comment"), None
            )
            if open_k is None or tokens[open_k].text != "(":
                continue
            arg = next(
                (j for j in range(open_k + 1, len(tokens)) if tokens[j].kind != "comment"), None
            )
            if arg is None or tokens[arg].text != "{":
                errs.append(f"{t.line}: with_fake's knobs must be a {{...}} list of string pairs")
                continue
            close = cxx.matching(tokens, arg)
            inner = [x for x in tokens[arg + 1 : close] if x.kind != "comment"]
            if not _knob_list_ok(inner):
                errs.append(
                    f'{t.line}: with_fake\'s knobs must be {{"KEY", "value"}} pairs of single string literals'
                )
                continue
            for key in inner[1::6]:
                name = key.text[1:-1]
                if not re.fullmatch(r"RDC_FAKE_[A-Z0-9_]+", name) or name in FILE_KNOBS:
                    errs.append(f"{t.line}: not a knob new tests may set: {c.sanitize(name, 40)}")
        if t.kind == "id" and t.text in ("emplace_back", "push_back", "append"):
            prev, _ = _sig_neighbors(tokens, k)
            if prev is not None and prev.text in (".", "->"):
                args = [x for x in tokens[k + 1 : k + 7] if x.kind != "comment"]
                if (
                    len(args) > 1
                    and args[1].kind == "str"
                    and args[1].text.startswith('"RDC_FAKE_')
                ):
                    if not (
                        len(args) >= 5
                        and args[0].text == "("
                        and args[2].text == ","
                        and args[3].kind == "str"
                        and args[4].text == ")"
                    ):
                        errs.append(f'{t.line}: a knob entry must be ("KEY", "value")')
    return errs


def _knob_list_ok(inner: list[cxx.Token]) -> bool:
    i = 0
    while i < len(inner):
        seq = [x.text for x in inner[i : i + 5]]
        kinds = [x.kind for x in inner[i : i + 5]]
        if (
            len(seq) < 5
            or seq[0] != "{"
            or kinds[1] != "str"
            or seq[2] != ","
            or kinds[3] != "str"
            or seq[4] != "}"
        ):
            return False
        i += 5
        if i < len(inner):
            if inner[i].text != ",":
                return False
            i += 1
    return True


def fetcher_members(header: str) -> set[str]:
    """The data members of RdcMetricFetcherImpl in its header (methods are not members here)."""
    toks = [t for t in cxx.tokenize(header) if t.kind not in ("comment", "pp")]
    out: set[str] = set()
    for i in range(len(toks) - 1):
        if toks[i].text == "class" and toks[i + 1].text == "RdcMetricFetcherImpl":
            j = next((j for j in range(i, len(toks)) if toks[j].text in ("{", ";")), len(toks))
            if j == len(toks) or toks[j].text == ";":
                continue
            depth, stmt = 0, []
            for t in toks[j:]:
                depth += {"{": 1, "}": -1}.get(t.text, 0)
                if depth == 0:
                    break
                if depth == 1 and t.text == ";":
                    words = [x.text for x in stmt]
                    while (
                        len(words) >= 2
                        and words[1] == ":"
                        and words[0] in ("public", "private", "protected")
                    ):
                        words = words[2:]
                    ids = [w for w in words if re.fullmatch(r"[A-Za-z_]\w*", w)]
                    if ids and "(" not in words and words[0] not in ("using", "friend"):
                        at = next((n for n, w in enumerate(words) if w in ("=", "{")), len(words))
                        name = next((w for w in reversed(words[:at]) if w in ids), None)
                        if name:
                            out.add(name)
                    stmt = []
                elif depth >= 1 and not (depth == 1 and t.text == "{"):
                    stmt.append(t)
    return out


def guarded_tokens(src: str) -> list[str]:
    """The tokens of the code the gates keep as it is: the ENABLE_ESMI_LIB regions, the body of
    bulk_fetch_smi_fields and rdc_bulk_fields (comments do not count)."""
    toks = cxx.tokenize(src)
    lines = esmi_lines(toks) | _braced_lines(toks, "rdc_bulk_fields")
    for it in _all_items(toks):
        if it.kind == "function" and it.name.endswith("bulk_fetch_smi_fields") and it.body:
            lines |= set(range(toks[it.body[0]].line, toks[it.body[1]].line + 1))
    return [t.text for t in toks if t.kind != "comment" and t.line in lines]


def fetcher_rule(base: str, tokens, lines: set[int], members: frozenset = frozenset()) -> list[str]:
    errs: list[str] = []
    btoks = cxx.tokenize(base)
    base_items = {(it.kind, it.name) for it in _all_items(btoks)}
    # Any name the base defines or calls: a new function by that name could take over a call.
    called = {
        t.text
        for i, t in enumerate(btoks)
        if t.kind == "id"
        and (_sig_neighbors(btoks, i)[1] or t).text == "("
        and (_sig_neighbors(btoks, i)[0] or t).text not in (".", "->", "::")
    }
    base_names = {name for _, name in base_items} | called

    def walk(level: list[cxx.Item], anonymous: bool, k: int) -> str | None:
        it = cxx.item_at(level, k)
        if it is None:
            return "outside any function"
        if it.kind == "namespace" and it.body:
            if it.body[0] < k < it.body[1]:
                return walk(cxx.items(tokens, it.body[0] + 1, it.body[1]), it.name == "", k)
            return "namespace line"
        if it.kind == "function":
            if it.body and it.body[0] < k < it.body[1]:
                return None
            if (it.kind, it.name) in base_items:
                return "an existing function's signature"
            if it.name.startswith(("amdsmi_", "rdc_")) or it.name in base_names:
                return "a new function may not take an amd-smi, rdc_ or existing name"
            words = set()
            for x in it.head:
                if x.text == "(":
                    break
                words.add(x.text)
            if anonymous or "static" in words or "inline" in words:
                return None
            return "a new function must be static, inline or in an anonymous namespace"
        if it.kind in ("init", "type", "decl"):
            # a new namespace-scope variable, constant, type or declaration
            return "namespace-scope declarations or constants (use function-local ones)"
        return "unexpected code"

    top = cxx.items(tokens, 0, len(tokens))
    ks = [k for k in added_tokens(tokens, lines) if tokens[k].kind != "comment"]
    for k in ks:
        why = walk(top, False, k)
        if why:
            errs.append(f"{tokens[k].line}: {why}")
    errs += state_errors(tokens, ks)
    errs += [
        f"{tokens[k].line}: new code may not use the fetcher's member {tokens[k].text} "
        "(it keeps state between calls)"
        for k in ks
        if tokens[k].kind == "id" and tokens[k].text in members
    ]
    bulk = _braced_lines(tokens, "rdc_bulk_fields")
    for it in _all_items(tokens):
        if it.kind == "function" and it.name.endswith("bulk_fetch_smi_fields") and it.body:
            bulk |= set(range(tokens[it.body[0]].line, tokens[it.body[1]].line + 1))
    errs += [
        f"{ln}: bulk_fetch_smi_fields and rdc_bulk_fields stay as they are; the per-field fetch "
        "serves a new field"
        for ln in sorted(lines & bulk)
    ]
    return sorted(set(errs), key=lambda e: int(e.split(":")[0]))


def _braced_lines(tokens: list[cxx.Token], name: str) -> set[int]:
    """Lines of the brace initializer of the variable `name` (`name = { ... }`)."""
    sig = [t for t in tokens if t.kind not in ("comment", "pp")]
    for i in range(len(sig) - 2):
        if sig[i].text == name and sig[i + 1].text == "=" and sig[i + 2].text == "{":
            depth = 0
            for t in sig[i + 2 :]:
                depth += {"{": 1, "}": -1}.get(t.text, 0)
                if depth == 0:
                    return set(range(sig[i + 2].line, t.line + 1))
    return set()


def state_errors(tokens: list[cxx.Token], ks: list[int]) -> list[str]:
    """New code may not keep state between calls (a local static counter can change a field
    after many reads, beyond what any test or probe sees)."""
    bodies = [it.body for it in _all_items(tokens) if it.kind == "function" and it.body]
    errs = []
    for k in ks:
        t = tokens[k]
        if t.kind != "id":
            continue
        if t.text in ("thread_local", "mutable", "volatile") or t.text.startswith("atomic"):
            errs.append(f"{t.line}: no '{t.text}': new code may not keep state between calls")
        elif t.text == "static" and any(b0 < k < b1 for b0, b1 in bodies):
            why = _static_local_error(tokens, k)
            if why:
                errs.append(f"{t.line}: {why}")
    return errs


def _static_local_error(tokens: list[cxx.Token], k: int) -> str:
    """'' for a static local the compiler proves constant: static constexpr."""
    prev, nxt = _sig_neighbors(tokens, k)
    if "constexpr" in {x.text for x in (prev, nxt) if x is not None}:
        return ""
    return (
        "no static locals except static constexpr (the compiler then refuses a value known "
        "only at run time)"
    )


def binding_rule(base: str, head: str, added) -> list[str]:
    errs = []
    for ln, t in added:
        if re.search(r"coding[:=]", t):
            errs.append(f"{ln}: no encoding declarations")
    try:
        btree, htree = ast.parse(base.encode()), ast.parse(head.encode())
    except SyntaxError as e:
        return [f"does not parse: {e.msg}"]
    bclass = next(
        (n for n in btree.body if isinstance(n, ast.ClassDef) and n.name == "rdc_field_t"), None
    )
    hclass = next(
        (n for n in htree.body if isinstance(n, ast.ClassDef) and n.name == "rdc_field_t"), None
    )
    if bclass is None or hclass is None:
        return ["cannot find class rdc_field_t"]

    def shell(n: ast.ClassDef) -> str:
        m = copy.copy(n)
        m.body = []
        return ast.dump(m)

    if shell(bclass) != shell(hclass):
        errs.append(
            "the class statement of rdc_field_t (bases, keywords, decorators) may not change"
        )
    blooks = [s for s in bclass.body if _is_lookup(s)]
    hlooks = [s for s in hclass.body if _is_lookup(s)]
    if len(blooks) > 1 or len(hlooks) != len(blooks):
        errs.append("rdc_field_t keeps exactly one _rdc_metric_type_lookup; extend that one")
    # Everything outside rdc_field_t must be unchanged.
    bout = [ast.dump(n) for n in btree.body if n is not bclass]
    hout = [ast.dump(n) for n in htree.body if n is not hclass]
    if bout != hout:
        errs.append("only class rdc_field_t may change")
    bnames = set(binding_fields(base))
    bstmts = [ast.dump(s) for s in bclass.body]
    hstmts = list(hclass.body)
    new_names = []
    matcher = difflib.SequenceMatcher(None, bstmts, [ast.dump(s) for s in hstmts], autojunk=False)
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("delete", "replace") and not all(_is_lookup(hstmts[j]) for j in range(j1, j2)):
            if tag == "delete":
                errs.append("statements of rdc_field_t may not be removed")
                continue
        for j in range(j1, j2):
            st = hstmts[j]
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Constant)
                and type(st.value.value) is int
            ):
                if st.targets[0].id in bnames:
                    errs.append(f"{st.targets[0].id} already exists")
                new_names.append(st.targets[0].id)
            elif _is_lookup(st):
                continue
            else:
                errs.append(f"line {st.lineno}: only `NAME = <int>` may be added to rdc_field_t")
    blook = next((s for s in bclass.body if _is_lookup(s)), None)
    hlook = next((s for s in hclass.body if _is_lookup(s)), None)
    if hlook is not None:
        # Class bodies run in order: a lookup key assigned after the lookup is a NameError.
        at = hclass.body.index(hlook)
        later = {
            st.targets[0].id
            for st in hclass.body[at + 1 :]
            if isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
        }
        for key in hlook.value.keys:
            if isinstance(key, ast.Name) and key.id in later:
                errs.append(f"{key.id}: assign it before _rdc_metric_type_lookup")
    if (blook is None) != (hlook is None):
        errs.append("_rdc_metric_type_lookup may not be added or removed")
    elif blook is not None:
        bitems = [
            (ast.dump(k), ast.dump(v))
            for k, v in zip(blook.value.keys, blook.value.values, strict=True)
        ]
        hitems = [
            (ast.dump(k), ast.dump(v))
            for k, v in zip(hlook.value.keys, hlook.value.values, strict=True)
        ]
        bset = collections.Counter(bitems)
        for (kd, vd), key, value in zip(hitems, hlook.value.keys, hlook.value.values, strict=True):
            if bset[(kd, vd)] > 0:
                bset[(kd, vd)] -= 1
                continue
            ok = (
                isinstance(key, ast.Name)
                and key.id in new_names
                and isinstance(value, ast.Attribute)
                and isinstance(value.value, ast.Name)
                and value.value.id == "rdc_metric_type_t"
                and value.attr in ("COUNTER", "GAUGE", "LABEL")
            )
            if not ok:
                errs.append(
                    "a lookup entry must be NEW_FIELD: rdc_metric_type_t.COUNTER|GAUGE|LABEL"
                )
        if any(n > 0 for n in bset.values()):
            errs.append("lookup entries may not be removed or changed")
    return errs


def _is_lookup(st: ast.stmt) -> bool:
    return (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
        and st.targets[0].id == "_rdc_metric_type_lookup"
        and isinstance(st.value, ast.Dict)
    )


# ---------------------------------------------------------------------------
# G2 mapping
# ---------------------------------------------------------------------------
def mapping_rows(text: str) -> dict[str, dict]:
    data = json.loads(text)
    rows = {}
    for row in data.get("mappings", []):
        if row.get("dme") in rows:
            raise c.StepError(f"duplicate mapping row {row.get('dme')}")
        rows[row.get("dme")] = row
    return rows


def g2_mapping(ctx: Ctx, dme_metrics: set[str] | None) -> Result:
    r = Result()
    base, head = ctx.text("base", c.MAPPING) or "", ctx.text("head", c.MAPPING) or ""
    try:
        data = json.loads(head)
    except json.JSONDecodeError as e:
        r.errors.append(f"mapping is not JSON: {e.msg} at line {e.lineno}")
        return r
    if c.dump_mapping(data) != head:
        r.errors.append(
            "mapping must keep the file's style: one row per line, `, ` and `: ` separators"
        )
    try:
        bdata = json.loads(base)
    except json.JSONDecodeError:
        bdata = {}
    rest = lambda d: {k: v for k, v in d.items() if k != "mappings"} if isinstance(d, dict) else d  # noqa: E731
    if rest(data) != rest(bdata):
        r.errors.append("only the rows under `mappings` may change")
    try:
        brows, hrows = mapping_rows(base), mapping_rows(head)
    except c.StepError as e:
        r.errors.append(str(e))
        return r
    handled = set(ctx.handled)
    decisions = {d.get("dme"): d.get("decision") for d in ctx.decisions()}
    changed = [m for m in sorted(set(brows) | set(hrows)) if brows.get(m) != hrows.get(m)]
    if not changed and not ctx.changed():
        r.errors.append("the change is empty")
    for m in changed:
        if m not in handled:
            r.errors.append(f"{m}: not a metric this run handles; leave its row alone")
            continue
        row = hrows.get(m)
        if row is None:
            if decisions.get(m) != "remove":
                r.errors.append(f"{m}: its row was removed without a remove decision")
            elif dme_metrics is not None and m in dme_metrics:
                r.errors.append(f"{m}: DME still has this metric, so its row stays")
            continue
        r.errors += [f"{m}: {e}" for e in row_rule_errors(row)]
    for m in handled:
        if decisions.get(m) == "remove":
            if m in hrows:
                r.errors.append(f"{m}: decided remove but its row is still there")
        elif m not in hrows:
            r.errors.append(f"{m}: needs exactly one mapping row")
    if len(changed) > c.MAX_METRICS:
        r.errors.append(f"{len(changed)} rows changed; at most {c.MAX_METRICS}")
    return r


def row_rule_errors(row: dict) -> list[str]:
    errs = []
    keys = set(row)
    if not keys <= {"dme", "rdc", "status", "reason", "note"}:
        errs.append("unexpected keys")
    status = row.get("status")
    if status == "mapped":
        if not isinstance(row.get("rdc"), str) or not c.FIELD_RE.fullmatch(row["rdc"]):
            errs.append("a mapped row needs an RDC_FI_* or RDC_HEALTH_* field")
        if "reason" in row:
            errs.append("a mapped row has no reason (use note)")
    elif status in ("missing", "skipped"):
        if row.get("rdc") is not None:
            errs.append(f"a {status} row has rdc null")
        reason = row.get("reason")
        if not isinstance(reason, str) or len(reason) < REASON_MIN:
            errs.append(
                f"a {status} row needs a specific reason of at least {REASON_MIN} characters"
            )
        elif PLACEHOLDER.search(reason):
            errs.append("the reason must say what was checked, not 'needs investigation'")
    else:
        errs.append("status must be mapped, missing or skipped")
    for key in ("reason", "note"):
        value = row.get(key)
        if value is not None and (
            not isinstance(value, str) or len(value) > 200 or not c.REASON_CHARS.match(value)
        ):
            errs.append(
                f"{key} may use only letters, digits, spaces and _.,:;()/%+'*=- (200 characters)"
            )
    return errs


# ---------------------------------------------------------------------------
# G3 sync check
# ---------------------------------------------------------------------------
def g3_sync(ctx: Ctx, report: dict) -> Result:
    r = Result()
    unresolved = set(report.get("unmapped_dme_metrics") or [])
    unresolved |= {s.get("dme") for s in report.get("stale_mappings") or []}
    unresolved |= set(report.get("removed_dme_metrics") or [])
    rows = mapping_rows(ctx.text("head", c.MAPPING) or "{}")
    decisions = {d.get("dme"): d.get("decision") for d in ctx.decisions()}
    for m in ctx.handled:
        if m in unresolved:
            r.errors.append(f"{m}: the sync check still reports it")
        elif m not in rows and decisions.get(m) != "remove":
            r.errors.append(f"{m}: no decision recorded in the mapping")
    other = sorted(unresolved - set(ctx.handled))
    if other:
        r.notes.append(f"other drift not handled by this change: {len(other)} metric(s)")
    return r


# ---------------------------------------------------------------------------
# G4 enum values
# ---------------------------------------------------------------------------
def g4_enum(ctx: Ctx, base_values: dict[str, int]) -> Result:
    """base_values: name -> value from the trusted probe built from the BASE header."""
    r = Result()
    head = ctx.text("head", c.HEADER) or ""
    entries = [n for n, _ in enum_entries(head)]
    fresh = new_fields(ctx)
    binding = binding_fields(ctx.text("head", c.BINDING) or "")
    base_binding = binding_fields(ctx.text("base", c.BINDING) or "")
    used = set(base_values.values())
    seen: set[int] = set()
    for name in fresh:
        if name not in binding:
            r.errors.append(f"{name}: add `{name} = <value>` to rdc_bootstrap.py")
            continue
        value = binding[name]
        if value in used or value in seen:
            r.errors.append(f"{name}: value {value} is already used")
        seen.add(value)
        if not any(lo <= value <= hi for lo, hi in c.PERMITTED_BLOCKS):
            r.errors.append(f"{name}: value {value} is outside the blocks new fields may extend")
    for name in set(binding) - set(base_binding):
        if name not in fresh:
            r.errors.append(f"{name}: in rdc_bootstrap.py but not a new rdc.h enumerator")
    if r.errors or ctx.runner is None:
        return r
    lines = [
        "#include <rdc/rdc.h>",
        "#ifdef static_assert",
        "#error static_assert is a macro",
        "#endif",
    ]
    lines += [
        f'static_assert({n} == {v}, "{n} moved");'
        for n, v in sorted(base_values.items())
        if n in entries
    ]
    for name in fresh:
        idx = entries.index(name)
        prev = entries[idx - 1] if idx else None
        lines.append(f'static_assert({name} == {binding[name]}, "{name} != rdc_bootstrap.py");')
        if prev:
            lines.append(
                f'static_assert({name} == {prev} + 1, "{name} is not appended after {prev}");'
            )
    missing = sorted(set(base_values) - set(entries))
    if missing:
        r.errors.append(f"enumerators removed: {', '.join(missing[:5])}")
        return r
    ok, out = ctx.runner.syntax_check("\n".join(lines) + "\n")
    if not ok:
        r.errors.append("enumerator values changed: " + first_errors(out))
    return r


def first_errors(out: str, limit: int = 600) -> str:
    keep = [
        ln
        for ln in out.splitlines()
        if "error" in ln or "undefined reference" in ln or "multiple definition" in ln
    ]
    return c.sanitize(" | ".join(keep[:4]) or out[-limit:], limit)


# ---------------------------------------------------------------------------
# G5 fields
# ---------------------------------------------------------------------------
def files_with(ctx: Ctx, name: str) -> set[str]:
    return {rel for rel in c.CODE_FILES if words_in(name, code_text(ctx, rel))}


def g5_fields(ctx: Ctx) -> Result:
    r = Result()
    head_rows = field_rows(ctx.text("head", c.FIELD_DATA) or "")
    labels = collections.Counter(label for _, label in head_rows.values())
    head_enums = {n for n, _ in enum_entries(ctx.text("head", c.HEADER) or "")}
    base_enums = {n for n, _ in enum_entries(ctx.text("base", c.HEADER) or "")}
    # Identifiers only: a field named in a string or a comment is not read or served.
    smilib = code_ids(ctx.text("head", c.SMILIB) or "")
    fetcher = code_ids(ctx.text("head", c.FETCHER) or "")
    rocp_head = code_text(ctx, c.ROCP)
    fresh = set(new_fields(ctx))
    r.errors += key_errors(
        "rdc_field.data",
        field_data_keys(ctx.text("base", c.FIELD_DATA) or ""),
        field_data_keys(ctx.text("head", c.FIELD_DATA) or ""),
        fresh,
    )
    for what, keys in (("temp_field_map_k", rocp_keys), ("rdc_telemetry_fields_query", smilib_ids)):
        rel = c.ROCP if keys is rocp_keys else c.SMILIB
        bkeys, hkeys = keys(ctx.text("base", rel) or ""), keys(ctx.text("head", rel) or "")
        if bkeys is not None and hkeys is not None:
            r.errors += key_errors(what, bkeys, hkeys, fresh)
    rocp_base = cxx.strip_comments(ctx.text("base", c.ROCP) or "")
    by_field = {d.get("rdc_field"): d for d in ctx.decisions() if d.get("decision") == "implement"}
    for name in new_fields(ctx):
        d = by_field.get(name)
        if d is None:
            r.errors.append(f"{name}: no implement decision names it")
            continue
        if name not in head_rows:
            r.errors.append(f"{name}: add its FLD_DESC_ENT row")
        elif labels[head_rows[name][1]] > 1:
            r.errors.append(f"{name}: its label {head_rows[name][1]} is not unique")
        kind = (d.get("source") or {}).get("kind")
        in_rocp = re.search(rf"\{{\s*{name}\s*,\s*\"(\w+)\"", rocp_head)
        if kind == "profiler":
            if not in_rocp:
                r.errors.append(f"{name}: a profiler field needs a temp_field_map_k entry")
            elif not re.search(rf"\"{re.escape(in_rocp.group(1))}\"", rocp_base):
                r.errors.append(
                    f"{name}: counter {in_rocp.group(1)} is not in the base map; such fields stay missing"
                )
            else:
                counter = in_rocp.group(1)
                others = re.findall(rf"\{{\s*(RDC_FI_PROF_\w+)\s*,\s*\"{counter}\"", rocp_base)
                if others:
                    ctx.results.setdefault("shared_counters", {})[name] = [counter, others]
        else:
            if name not in smilib:
                r.errors.append(
                    f"{name}: add it to rdc_telemetry_fields_query's list, or it is never served"
                )
            if name not in fetcher:
                r.errors.append(f"{name}: RdcMetricFetcherImpl.cc never reads it")
            if in_rocp:
                r.errors.append(f"{name}: an amd-smi field must not be in the profiler map")
        ref = d.get("reference_field")
        if not isinstance(ref, str) or ref not in base_enums:
            r.errors.append(f"{name}: reference_field must be an existing field")
            continue
        need = files_with(ctx, ref) & set(c.CODE_FILES)
        have = files_with(ctx, name)
        lacking = sorted(need - have)
        if lacking:
            r.errors.append(
                f"{name}: {ref} also appears in {', '.join(Path(x).name for x in lacking)}"
            )
    for d in ctx.decisions():
        if d.get("decision") in ("map", "implement"):
            target = d.get("rdc_field")
            if target not in head_enums or target not in head_rows:
                r.errors.append(f"{d.get('dme')}: {target} is not a field with an FLD_DESC_ENT row")
            elif d.get("decision") == "map" and target not in base_enums:
                r.errors.append(f"{d.get('dme')}: map must name an existing field")
            elif not (
                target in smilib or target in (rocp_keys(ctx.text("head", c.ROCP) or "") or [])
            ):
                r.errors.append(f"{d.get('dme')}: {target} is not served by any module")
    return r


def code_ids(text: str) -> set[str]:
    return {t.text for t in cxx.tokenize(text) if t.kind == "id"}


def field_data_keys(text: str) -> list[str]:
    toks = [t for t in cxx.tokenize(text) if t.kind not in ("comment", "pp")]
    return [
        toks[i + 2].text
        for i in range(len(toks) - 2)
        if toks[i].text == "FLD_DESC_ENT" and toks[i + 1].text == "(" and toks[i + 2].kind == "id"
    ]


def rocp_keys(text: str) -> list[str] | None:
    tokens = cxx.tokenize(text)
    it = next((x for x in _all_items(tokens) if x.name == "temp_field_map_k" and x.body), None)
    if it is None:
        return None
    region = [t for t in tokens[it.body[0] : it.body[1] + 1] if t.kind != "comment"]
    return [
        region[i + 1].text
        for i in range(len(region) - 1)
        if region[i].text == "{" and region[i + 1].kind == "id"
    ]


def smilib_ids(text: str) -> list[str] | None:
    tokens = cxx.tokenize(text)
    fn = next(
        (
            it
            for it in _all_items(tokens)
            if it.kind == "function" and it.name == "rdc_telemetry_fields_query"
        ),
        None,
    )
    if fn is None or not fn.body:
        return None
    for k in range(fn.body[0], fn.body[1]):
        if tokens[k].kind == "id" and tokens[k].text == "fields" and tokens[k + 1].text == "{":
            return [t.text for t in tokens[k + 2 : cxx.matching(tokens, k + 1)] if t.kind == "id"]
    return None


def key_errors(
    what: str, base_keys: list[str], head_keys: list[str], fresh: set[str] | None
) -> list[str]:
    """No key more often than in the base, and (when fresh is given) extra keys are new fields."""
    errs = []
    bcount, hcount = collections.Counter(base_keys), collections.Counter(head_keys)
    for key, n in sorted(hcount.items()):
        if n > 1 and n > bcount[key]:
            errs.append(f"{what}: {key} appears {n} times")
    if fresh is not None:
        for key in sorted(hcount - bcount):
            if key not in fresh:
                errs.append(f"{what}: {key} is an existing field; only new fields get entries")
    return errs


# ---------------------------------------------------------------------------
# G6 fake amd-smi
# ---------------------------------------------------------------------------
def fake_members(text: str) -> dict[str, str]:
    parts = re.split(r"^(?=amdsmi_status_t amdsmi_)", text, flags=re.MULTILINE)
    out = {}
    for p in parts:
        m = re.match(r"amdsmi_status_t (amdsmi_\w+)\(", p)
        if m:
            out[m.group(1)] = p
    return out


def g6_fake(ctx: Ctx) -> Result:
    r = Result()
    amdsmi_h = ctx.text("head", c.AMDSMI_HEADER) or ""
    base_fetch = cxx.strip_comments(ctx.text("base", c.FETCHER) or "")
    head_fetch = cxx.strip_comments(ctx.text("head", c.FETCHER) or "")
    calls = lambda s: set(re.findall(r"\b(amdsmi_\w+)\s*\(", s))  # noqa: E731
    head_fake = ctx.text("head", c.FAKE) or ""
    members = fake_members(head_fake)
    for api in sorted(calls(head_fetch) - calls(base_fetch)):
        if not api.startswith("amdsmi_get_"):
            r.errors.append(f"{api}: only amdsmi_get_* APIs may be newly called")
            continue
        if not re.search(rf"\b{api}\s*\(", amdsmi_h):
            r.errors.append(f"{api}: not declared in amdsmi.h")
        body = members.get(api)
        if body is None:
            r.errors.append(f"{api}: add it to the fake (tests/fake_amdsmi/fake_amdsmi.cc)")
        elif not (re.search(r"\benter(_global)?\(", body) and re.search(r"\bdone\(", body)):
            r.errors.append(f"{api}: the fake member must use enter(__func__, ...) and done(...)")
    base, head = ctx.text("base", c.FAKE) or "", head_fake
    added, _ = diff_lines(base, head)
    added_lines = {ln for ln, _ in added}
    tokens = cxx.tokenize(head)
    for k in added_tokens(tokens, added_lines):
        t = tokens[k]
        if t.kind == "id" and t.text in ("enter", "enter_global"):
            arg = next((x for x in tokens[k + 2 : k + 4] if x.kind != "comment"), None)
            owner = _owner(head, t.line)
            ok = arg is not None and (arg.text == "__func__" or arg.text == f'"{owner}"')
            if not ok:
                r.errors.append(f"line {t.line}: {t.text}'s first argument must be __func__")
    base_rows = fake_rows(ctx.text("base", c.FAKE_VALUES) or "")
    head_rows = fake_rows(ctx.text("head", c.FAKE_VALUES) or "")
    names = lambda t: re.findall(r"^\s*FAKE_VALUE\(\s*(\w+)\s*,", t, re.MULTILINE)  # noqa: E731
    r.errors += key_errors(
        "fake_values.inc",
        names(ctx.text("base", c.FAKE_VALUES) or ""),
        names(ctx.text("head", c.FAKE_VALUES) or ""),
        None,
    )
    test_added, _ = diff_lines(
        ctx.text("base", c.UNIT_TEST) or "", ctx.text("head", c.UNIT_TEST) or ""
    )
    named = named_readings("\n".join(t for _, t in test_added))
    for name in sorted(set(head_rows) - set(base_rows)):
        uses = len(re.findall(rf"\bk{name}\b", cxx.strip_comments(head)))
        if uses != 1:
            r.errors.append(
                f"k{name}: a new reading is used by exactly one fake member ({uses} uses)"
            )
        if name not in named:
            r.errors.append(
                f"{name}: a new reading must be checked by a new test (Gpu0::{name} in its "
                "code; G10 then changes the reading and the test must fail)"
            )
    shared = {
        n for n in head_rows if sum(1 for b in members.values() if re.search(rf"\bk{n}\b", b)) >= 2
    }
    tests = new_test_bodies(ctx)
    for d in ctx.decisions():
        if d.get("decision") != "implement" or (d.get("source") or {}).get("kind") == "profiler":
            continue
        tname = d.get("test")
        by_name = {key.split(".", 1)[-1]: b for key, b in tests.items()}
        body = (tests.get(tname) or by_name.get(tname)) if isinstance(tname, str) else None
        if body is None:
            r.errors.append(
                f"{d.get('rdc_field')}: its test {c.sanitize(tname, 60)} is not a new TEST"
            )
            continue
        field_name = d.get("rdc_field")
        if isinstance(field_name, str) and f" {field_name} " not in f" {body} ":
            r.errors.append(
                f"{tname}: the test must read {field_name} (in code, not only in a string)"
            )
        api = (d.get("source") or {}).get("api_or_counter") or ""
        for n in sorted(named_readings(body) & shared):
            if not ('"RDC_FAKE_FAIL"' in body and re.search(rf'"{re.escape(api)}\b', body)):
                r.errors.append(
                    f"{tname}: Gpu0::{n} is shared by several fake members; also fail {api} "
                    f"with RDC_FAKE_FAIL and expect the read to fail"
                )
    return r


def _owner(text: str, line: int) -> str:
    owner = ""
    for ln in text.split("\n")[:line]:
        m = re.match(r"amdsmi_status_t (amdsmi_\w+)\(", ln)
        if m:
            owner = m.group(1)
    return owner


def new_test_bodies(ctx: Ctx) -> dict[str, str]:
    base, head = ctx.text("base", c.UNIT_TEST) or "", ctx.text("head", c.UNIT_TEST) or ""
    known = set(test_names(base))
    tokens = cxx.tokenize(head)
    out = {}
    for it in _all_items(tokens):
        if it.kind == "function" and it.name.startswith("TEST") and it.body:
            ids = [x.text for x in it.head if x.kind == "id"]
            if len(ids) >= 3 and (ids[1], ids[2]) not in known:
                body = " ".join(
                    x.text for x in tokens[it.body[0] : it.body[1] + 1] if x.kind != "comment"
                )
                out[f"{ids[1]}.{ids[2]}"] = body
    return out


# ---------------------------------------------------------------------------
# G7 symbols
# ---------------------------------------------------------------------------
def g7_symbols(ctx: Ctx) -> Result:
    r = Result()
    if ctx.runner is None:
        r.notes.append("G7 skipped (no runner)")
        return r
    changed = set(ctx.changed())
    # Only a TU whose source changed can gain a call: rdc.h, rdc_field.data and fake_values.inc
    # may only gain rows (G1b), which are data.
    feeds = {"fake": (c.FAKE_VALUES,), "test": (c.FAKE_VALUES,), "fields": (c.FIELD_DATA,)}
    tus = {
        tu: rel
        for tu, rel in G7_TUS.items()
        if rel in changed or any(f in changed for f in feeds.get(tu, ()))
    }
    if not tus:
        return r
    objs = ctx.runner.compile_objects(
        tus
    )  # {tu: {"base": info|None, "head": info|None, "log": str}}
    for tu, info in objs.items():
        base, head = info.get("base"), info.get("head")
        if head is None and base is not None:
            r.errors.append(
                f"{Path(G7_TUS[tu]).name} does not compile: {first_errors(info.get('log', ''))}"
            )
            continue
        if base is None:
            row_only = all(
                f not in changed or f in G7_ROW_FILES.get(tu, ())
                for f in c.CXX_FILES + (c.FIELD_DATA,)
            )
            if row_only:
                r.notes.append(f"{Path(G7_TUS[tu]).name}: base does not compile here; skipped")
                continue
            r.errors.append(
                f"{Path(G7_TUS[tu]).name}: base does not compile here, so the symbol check cannot run"
            )
            continue
        fresh = sorted(set(head["undefined"]) - set(base["undefined"]))
        for sym in fresh:
            demangled = head["demangled"].get(sym, sym)
            if any(p.match(sym) for p in ALLOWED_NEW_UNDEFINED):
                continue
            if any(p.match(demangled) for p in ALLOWED_NEW_UNDEFINED_DEMANGLED):
                continue
            if tu == "test" and any(p.match(demangled) for p in ALLOWED_NEW_UNDEFINED_TEST):
                continue
            r.errors.append(
                f"{Path(G7_TUS[tu]).name}: new code may not call {c.sanitize(demangled, 80)}"
            )
        for sym, keys in head["dangerous"].items():
            extra = sorted(set(keys) - set(base["dangerous"].get(sym, ())))
            if extra:
                r.errors.append(
                    f"{Path(G7_TUS[tu]).name}: {c.sanitize(extra[0], 80)} references {sym}"
                )
    return r


def is_dangerous(symbol: str, demangled: str) -> bool:
    return any(p.search(symbol) for p in DANGEROUS[:1]) or any(
        p.search(demangled) for p in DANGEROUS[1:]
    )


def parse_relocations(readelf_out: str, demangle) -> dict[str, set[str]]:
    """{dangerous symbol: {referencing function or section}} from `readelf -rW` output."""
    out: dict[str, set[str]] = collections.defaultdict(set)
    section = ""
    for line in readelf_out.splitlines():
        m = re.match(r"^Relocation section '([^']+)'", line)
        if m:
            section = m.group(1)
            continue
        parts = line.split()
        if len(parts) < 5 or not re.match(r"^[0-9a-f]+$", parts[0]):
            continue
        sym = parts[4]
        sym = sym.split("@")[0]
        if sym.startswith("."):
            continue
        if not is_dangerous(sym, demangle(sym)):
            continue
        fm = re.match(r"^\.rela\.text(?:\.startup|\.unlikely|\.hot)?\.(.+)$", section)
        key = demangle(fm.group(1)) if fm else section
        out[sym].add(key)
    return out


# ---------------------------------------------------------------------------
# G8 CHANGELOG
# ---------------------------------------------------------------------------
def g8_changelog(ctx: Ctx) -> Result:
    r = Result()
    fresh = new_fields(ctx)
    base, head = ctx.text("base", c.CHANGELOG) or "", ctx.text("head", c.CHANGELOG) or ""
    if not fresh:
        if base != head:
            r.errors.append("CHANGELOG changes only when a field is implemented")
        return r
    added, removed = diff_lines(base, head)
    if removed:
        r.errors.append("CHANGELOG: only add lines")
    lines = head.split("\n")
    sections = [i for i, ln in enumerate(lines, 1) if re.match(r"^## RDC .* for ROCm ", ln)]
    if not sections:
        r.errors.append("CHANGELOG: no release section")
        return r
    first, nxt = sections[0], (sections[1] if len(sections) > 1 else len(lines) + 1)
    added_heading = [ln for ln, t in added if t.strip() == "### Added"]
    added_at = next((i for i in range(first, nxt) if lines[i - 1].strip() == "### Added"), None)
    if added_at is None:
        r.errors.append("CHANGELOG: add the entry under `### Added` in the first release section")
        return r
    end = next((i for i in range(added_at + 1, nxt) if lines[i - 1].startswith("### ")), nxt)
    body = [
        (ln, t)
        for ln, t in added
        if t.strip() and not (t.strip() == "### Added" and ln in added_heading)
    ]
    for ln, _t in body:
        if not (added_at < ln < end):
            r.errors.append(f"CHANGELOG:{ln}: outside the first section's `### Added`")
    entry = [t for _, t in body]
    bullets = [t for t in entry if t.startswith("- ")]
    subs = [t for t in entry if t.startswith("  - ")]
    if len(bullets) != 1 or len(subs) > 1 or len(bullets) + len(subs) != len(entry):
        r.errors.append("CHANGELOG: one entry: a `- ` summary line and at most one `  - ` bullet")
    text = " ".join(entry)
    for t in entry:
        bad = sorted(set(ch for ch in t if not c.CHANGELOG_CHARS.match(ch)))
        if bad:
            r.errors.append(
                f"CHANGELOG: character(s) {' '.join(repr(b) for b in bad[:5])} are not allowed; "
                "use letters, digits, spaces and _.,:;()/%+'*`-"
            )
    for name in fresh:
        if not words_in(name, text):
            r.errors.append(f"CHANGELOG: name {name}")
    if re.search(r"amdsmi_|\.(cc|h|py|json|inc|data)\b", text):
        r.errors.append("CHANGELOG: say what users get; no amd-smi or file names")
    if (
        added_heading
        and not any(lines[i - 1].strip() == "### Changed" for i in range(added_at + 1, nxt))
        and any(lines[i - 1].strip() == "### Changed" for i in range(first, added_at))
    ):
        r.errors.append("CHANGELOG: put `### Added` above `### Changed`")
    return r


# ---------------------------------------------------------------------------
# G9 summary
# ---------------------------------------------------------------------------
def g9_summary(ctx: Ctx) -> Result:
    r = Result()
    s = ctx.summary
    if not isinstance(s, dict) or not isinstance(s.get("metrics"), list):
        r.errors.append("the final message must be the JSON object {metrics: [...], notes}")
        return r
    seen = set()
    rows = mapping_rows(ctx.text("head", c.MAPPING) or "{}")
    implemented = set()
    for d in s["metrics"]:
        if not isinstance(d, dict):  # extra keys are ignored: only the documented ones are used
            r.errors.append("each metrics entry is an object")
            continue
        m = d.get("dme")
        if not isinstance(m, str) or m not in ctx.handled:
            r.errors.append(f"{c.sanitize(m, 60)}: not a metric this run handles")
            continue
        if m in seen:
            r.errors.append(f"{m}: listed twice")
        seen.add(m)
        decision = d.get("decision")
        if decision not in c.DECISIONS:
            r.errors.append(f"{m}: decision must be one of {', '.join(c.DECISIONS)}")
            continue
        # Free text is shortened for display, so only its type matters here.
        for key, limit in (
            ("evidence", None),
            ("xcc_scope", None),
            ("test", 200),
            ("reference_field", 200),
        ):
            value = d.get(key)
            if value is not None and (not isinstance(value, str) or (limit and len(value) > limit)):
                r.errors.append(
                    f"{m}: {key} must be a string"
                    + (f" of at most {limit} characters" if limit else "")
                )
        src = d.get("source")
        if decision == "implement":
            if (
                not isinstance(src, dict)
                or src.get("kind") not in c.KINDS
                or not isinstance(src.get("api_or_counter"), str)
            ):
                r.errors.append(
                    f"{m}: implement needs source.kind ({', '.join(c.KINDS)}) and source.api_or_counter"
                )
            implemented.add(d.get("rdc_field"))
        row = rows.get(m)
        expect = {
            "map": "mapped",
            "implement": "mapped",
            "missing": "missing",
            "skip": "skipped",
        }.get(decision)
        if decision == "remove":
            if row is not None:
                r.errors.append(f"{m}: decided remove but the row is still there")
        elif row is None or row.get("status") != expect:
            r.errors.append(f"{m}: decision {decision} needs a {expect} mapping row")
        elif expect == "mapped" and row.get("rdc") != d.get("rdc_field"):
            r.errors.append(f"{m}: rdc_field differs from the mapping row")
    for m in set(ctx.handled) - seen:
        r.errors.append(f"{m}: no decision in the final JSON")
    fresh = set(new_fields(ctx))
    if implemented != fresh:
        r.errors.append("implement decisions must name exactly the new enumerators")
    return r


# ---------------------------------------------------------------------------
# G10 tests
# ---------------------------------------------------------------------------
def g10_tests(ctx: Ctx) -> Result:
    r = Result()
    if ctx.runner is None:
        r.notes.append("G10 skipped (no runner)")
        return r
    bodies = new_test_bodies(ctx)
    tests = sorted(bodies)
    amd = [
        d
        for d in ctx.decisions()
        if d.get("decision") == "implement" and (d.get("source") or {}).get("kind") != "profiler"
    ]
    rows = set(fake_rows(ctx.text("head", c.FAKE_VALUES) or ""))
    readings = {t: sorted(named_readings(bodies[t]) & rows) for t in tests}
    # The target's fake must know the knob; the agent cannot add it (fake_rule, TRIPWIRE).
    can_shift = "DMESYNC_FAKE_SHIFT" in (ctx.text("base", c.FAKE) or "")
    fakes = [fake_members(ctx.text(s, c.FAKE) or "") for s in ("base", "head")]
    fetcher = ctx.text("head", c.FETCHER) or ""
    # The fields each test names in code (not in strings or comments).
    names = {t: {x.text for x in cxx.tokenize(bodies[t]) if x.kind == "id"} for t in tests}
    own = {str(d.get("rdc_field")): field_readings(fetcher, fakes, d) for d in amd}
    # A test checks a field it names when it names one of the field's own readings. A field
    # whose readings the gates cannot find is listed for a person.
    counts = {
        t: [f for f, rs in own.items() if f in names[t] and set(readings[t]) & rs] for t in tests
    }
    # Each test that names readings runs with them changed: per field it checks, only that
    # field's readings (a run per field, for a test that checks several), so a test that fails
    # through another reading does not count. A test that names none is not shifted.
    shifts: list[dict[str, list[str]]] = []
    for i in range(max([len(f) for f in counts.values()] + [1]) if (amd and can_shift) else 0):
        step = {}
        for t in tests:
            if i < len(counts[t]):
                step[t] = sorted(set(readings[t]) & own[counts[t][i]])
            elif i == 0 and readings[t]:
                step[t] = readings[t]
        if step:
            shifts.append(step)
    run = ctx.runner.unit_tests(
        mutant=False,
        also_filter=tests or None,
        shift=shifts[0] if shifts else None,
        more_shifts=shifts[1:] or None,
    )
    if not run["built"]:
        r.errors.append("the field-value tests do not build: " + first_errors(run["log"]))
        return r
    if re.search(r"^\s*(::|##\[)", run["log"], re.MULTILINE):
        r.errors.append(
            "test output may not contain workflow commands (lines starting with :: or ##[)"
        )
    if run.get("timed_out"):
        r.errors.append("the field-value tests timed out")
        return r
    if not run["passed"]:
        failed = re.findall(r"^\[  FAILED  \] (\S+)", run["log"], re.MULTILINE)
        r.errors.append(
            "tests fail: " + ", ".join(sorted(set(failed))[:6]) + " " + tail_failures(run["log"])
        )
        return r
    distinct = ctx.runner.distinct_readings()
    if not distinct["ok"]:
        r.errors.append("fake readings collide: " + c.sanitize(distinct["log"], 300))
        return r
    if not amd:
        if not tests:
            r.notes.append("no new test: no amd-smi field was implemented")
        return r
    if not tests:
        r.errors.append("an implemented amd-smi field needs a new TEST in test_field_values.cc")
        return r
    ran_ok = set(re.findall(r"^\[       OK \] (\w+\.\w+) \(", run["log"], re.MULTILINE))
    alone = set(
        re.findall(
            r"^\[       OK \] (\w+\.\w+) \(", (run.get("alone") or {}).get("log", ""), re.MULTILINE
        )
    )
    for t in tests:
        if t not in ran_ok:
            r.errors.append(f"{t} did not run and pass (a new test may not be skipped or disabled)")
        elif t not in alone:
            r.errors.append(f"{t} passes only after the other tests ran; it must pass on its own")
    if r.errors:
        return r
    mutant = ctx.runner.unit_tests(mutant=True, filter_tests=tests)
    if not mutant["built"] or mutant.get("timed_out"):
        why = "did not build" if not mutant["built"] else "timed out"
        r.notes.append(
            f"the test run against the unchanged fetcher {why}: listed under Needs validation"
        )
        ctx.results.setdefault("needs_validation", []).extend(d.get("rdc_field") for d in amd)
        return r
    log = mutant["log"]
    passed = set(re.findall(r"^\[       OK \] (\w+\.\w+) \(", log, re.MULTILINE))
    failed = set(re.findall(r"^\[  FAILED  \] (\w+\.\w+) \(", log, re.MULTILINE))
    for t in tests:
        if t in passed:
            r.errors.append(
                f"{t} passes without the change to RdcMetricFetcherImpl.cc, so it does not test it"
            )
        elif t not in failed:
            r.errors.append(f"{t} did not run against the unchanged fetcher")
    if r.errors:
        return r
    # The fields no test checks get the no-reading rule.
    checked = {f for t in tests for f in counts[t]}
    unchecked = [d for d in amd if str(d.get("rdc_field")) not in checked]
    # A field a test naming no reading reads keeps that test unshifted: list it for a person.
    unshifted = [
        d
        for d in amd
        if str(d.get("rdc_field")) in checked
        and any(not readings[t] and str(d.get("rdc_field")) in names[t] for t in tests)
    ]
    if unshifted:
        r.notes.append(
            "a new test of these fields compares no fake reading (Gpu0::NAME), so G10 cannot "
            "check that it tests the value: listed under Needs validation"
        )
        ctx.results.setdefault("needs_validation", []).extend(d.get("rdc_field") for d in unshifted)
    if unchecked:
        # A reading that grows with time (the energy counter) has no Gpu0 constant to compare;
        # one the fake reports from fake_values.inc (V()) does.
        served: set[str] = set()
        for d in unchecked:
            apis, read = field_reads(fetcher, str(d.get("rdc_field")))
            # The declared API too: gpu_metrics fields are read through a helper.
            apis.add(str((d.get("source") or {}).get("api_or_counter") or ""))
            for api in apis:
                for members in fakes:
                    served |= read & fake_v_members(members.get(api, ""))
        if served:
            r.errors.append(
                "a new test must compare the field's value with the fake's reading (Gpu0::NAME): "
                f"the fake sets {', '.join(sorted(served))} from fake_values.inc, and G10 then "
                "changes it"
            )
            return r
        r.notes.append(
            "no new test compares a fake reading (Gpu0::NAME) that G10 can tie to these fields, "
            "so it cannot check that the tests check their values: listed under Needs validation"
        )
        ctx.results.setdefault("needs_validation", []).extend(d.get("rdc_field") for d in unchecked)
    if not checked:
        return r
    if not can_shift:
        r.notes.append(
            "the target's fake cannot change its readings (no DMESYNC_FAKE_SHIFT): whether the "
            "new tests check the value is listed under Needs validation"
        )
        ctx.results.setdefault("needs_validation", []).extend(
            d.get("rdc_field") for d in amd if str(d.get("rdc_field")) in checked
        )
        return r
    results = [run.get("shifted")] + list(run.get("more_shifted") or [])
    for i, step in enumerate(shifts):
        shifted = (results[i] if i < len(results) else None) or {}
        if shifted.get("timed_out") or "log" not in shifted:
            # The same tests just finished with the readings unchanged.
            r.errors.append("the new tests did not finish when the fake's readings changed")
            return r
        passed = set(re.findall(r"^\[       OK \] (\w+\.\w+) \(", shifted["log"], re.MULTILINE))
        failed = set(re.findall(r"^\[  FAILED  \] (\w+\.\w+) \(", shifted["log"], re.MULTILINE))
        for t in step:
            if t in passed and not counts[t]:
                r.errors.append(
                    f"{t} still passes when the fake's {', '.join(step[t])} readings change: a "
                    "test that names a reading must compare a value with it"
                )
            elif t in passed:
                r.errors.append(
                    f"{t} still passes when the fake's {', '.join(step[t])} readings change, so "
                    "it does not check the value (compare the value with what the reading "
                    "predicts; the fake member must report it through V(k<NAME>, ...))"
                )
            elif t not in failed:
                r.errors.append(f"{t} did not run with the changed readings")
    return r


# ---------------------------------------------------------------------------
# G11 existing fields
# ---------------------------------------------------------------------------
PROBE_TEST = r"""
// Added by the DME sync gates (G11), never by the agent: reads every existing field.
void dmesync_print(const char* how, uint32_t entity, const char* name, int st, const rdc_field_value& v) {
  char val[160];
  if (v.type == INTEGER) {
    snprintf(val, sizeof(val), "%lld", static_cast<long long>(v.value.l_int));
  } else if (v.type == DOUBLE) {
    snprintf(val, sizeof(val), "%.17g", v.value.dbl);
  } else {
    const size_t len = strnlen(v.value.str, RDC_MAX_STR_LENGTH);
    int at = snprintf(val, sizeof(val), "x%zu:", len);
    for (size_t j = 0; j < len && j < 64; ++j) {
      at += snprintf(val + at, sizeof(val) - at, "%02x", static_cast<unsigned>(static_cast<unsigned char>(v.value.str[j])));
    }
  }
  printf("DMESYNC %s %u %s %d %d %d %s\n", how, entity, name, st, v.status, static_cast<int>(v.type), val);
}

TEST(DmeSyncProbe, ExistingFields) {
  static const rdc_field_t kFields[] = {@FIELDS@};
  static const char* const kNames[] = {@NAMES@};
  const size_t n = sizeof(kFields) / sizeof(kFields[0]);
  const char* delay = getenv("DMESYNC_DELAY_MS");
  if (delay != nullptr) usleep(static_cast<useconds_t>(atoi(delay)) * 1000);
  // Fakes: 4 GPUs, 8 GPUs, 2 GPUs of 4 partitions, 1 GPU of 8 partitions; 2 GPUs whose every
  // call returns "not available" values, succeeds without writing its outputs, fails, or is not
  // supported; 4 GPUs
  // whose GPU metrics fail. Each is also read one entity past its last one. The new fields come
  // first in kFields, so what reading them leaves behind shows in the existing fields' reads.
  struct Config {
    const char* tag;
    Knobs knobs;
    std::vector<uint32_t> entities;
  };
  std::vector<Config> configs = {
      {"G4", {{"RDC_FAKE_GPUS", "4"}}, {0, 1, 2, 3, 4}},
      {"G8", {{"RDC_FAKE_GPUS", "8"}}, {0, 1, 2, 3, 4, 5, 6, 7, 8}},
      {"P4", {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_PARTITIONS", "4"}}, {0, 1, 2}},
      {"P8", {{"RDC_FAKE_GPUS", "1"}, {"RDC_FAKE_PARTITIONS", "8"}}, {0, 1}},
      {"SE", {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_SENTINEL", "@APIS@"}}, {0, 1, 2}},
      {"UF", {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_UNFILLED", "@APIS@"}}, {0, 1, 2}},
      // Last: a failed GPU metrics read turns the bulk fetch off for the rest of the process.
      {"MF", {{"RDC_FAKE_GPUS", "4"}, {"RDC_FAKE_FAIL", "amdsmi_get_gpu_metrics_info"}}, {0, 1, 2, 3, 4}},
      {"FA", {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_FAIL", "@APIS@"}}, {0, 1, 2}},
      {"NS", {{"RDC_FAKE_GPUS", "2"}, {"RDC_FAKE_FAIL", "@APIS_NS@"}}, {0, 1, 2}},
  };
  for (uint32_t gpu = 0; gpu < 2; ++gpu) {
    for (uint32_t inst = 0; inst < 5; ++inst) configs[2].entities.push_back(partition(gpu, inst));
  }
  for (uint32_t inst = 0; inst < 9; ++inst) configs[3].entities.push_back(partition(0, inst));
  for (const Config& config : configs) {
    with_fake(config.knobs, [&](RdcMetricFetcherImpl& fetcher) {
      std::vector<rdc_gpu_field_t> bulk;
      // Pass 0 reads into dirty values and starts the asynchronous reads (PCIe throughput, ...);
      // pass 1 reads into zeroed values once those are done. Both are compared.
      for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) usleep(300 * 1000);
        const std::string how = std::string(pass == 0 ? "P0" : "P1") + config.tag + "ONE";
        for (uint32_t entity : config.entities) {
          for (size_t i = 0; i < n; ++i) {
            rdc_field_value v = dirty_value();
            if (pass == 1) memset(&v, 0, sizeof(v));
            const rdc_status_t st = fetcher.fetch_smi_field(entity, kFields[i], &v);
            dmesync_print(how.c_str(), entity, kNames[i], st, v);
            if (pass == 1) bulk.push_back({entity, kFields[i]});
          }
        }
      }
      std::vector<rdc_gpu_field_value_t> out;
      const rdc_status_t st = fetcher.bulk_fetch_smi_fields(bulk.data(), static_cast<uint32_t>(bulk.size()), out);
      printf("DMESYNC %sBULKSTATUS 0 - %d 0 -1 %zu\n", config.tag, static_cast<int>(st), out.size());
      for (size_t j = 0; j < out.size(); ++j) {
        const char* name = "?";
        for (size_t i = 0; i < n; ++i) {
          if (kFields[i] == out[j].field_value.field_id) name = kNames[i];
        }
        const std::string how = std::string(config.tag) + "BULK" + std::to_string(j);
        dmesync_print(how.c_str(), out[j].gpu_index, name, RDC_ST_OK, out[j].field_value);
      }
    });
  }
}
"""
PROBE_ROW = re.compile(r"^DMESYNC (\S+) (\d+) (\S+) (-?\d+) (-?\d+) (-?\d+) (\S+)$", re.MULTILINE)


def probe_test(names: list[str], new: list[tuple[str, int]] = (), apis: list[str] = ()) -> str:
    """The probe for the existing fields `names`, reading the `new` (name, value) fields first;
    a new field's rows are named "+NAME" and never compared. `apis` are the getters the
    sentinel, unfilled and failing fakes apply to."""
    fields = [f"static_cast<rdc_field_t>({v})" for _, v in new] + list(names)
    labels = [f'"+{n}"' for n, _ in new] + [f'"{n}"' for n in names]
    return (
        PROBE_TEST.replace("@FIELDS@", ", ".join(fields))
        .replace("@NAMES@", ", ".join(labels))
        .replace("@APIS@", ",".join(apis) or "none")
        .replace("@APIS_NS@", ",".join(f"{a}=AMDSMI_STATUS_NOT_SUPPORTED" for a in apis) or "none")
    )


def probe_apis(ctx: Ctx) -> list[str]:
    """The amd-smi calls either fetcher makes outside the ESMI code, without those SmiUtils.cc makes
    to find the GPUs (failing them leaves no GPU, so every read would fail the same way)."""
    calls = set()
    for side in ("base", "head"):
        toks = cxx.tokenize(ctx.text(side, c.FETCHER) or "")
        esmi = esmi_lines(toks)
        calls |= {
            t.text
            for i, t in enumerate(toks)
            if t.kind == "id"
            and t.text.startswith("amdsmi_")
            and t.line not in esmi
            and (_sig_neighbors(toks, i)[1] or t).text == "("
        }
    finders = ctx.text("base", f"{c.RDC}/rdc_libs/rdc/src/SmiUtils.cc") or ""
    return sorted(calls - set(re.findall(r"\bamdsmi_\w+", finders)))


def probe_rows(log: str) -> dict[tuple[str, str, str], tuple[str, str, str, str]]:
    return {(m[1], m[3], m[2]): (m[4], m[5], m[6], m[7]) for m in PROBE_ROW.finditer(log)}


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def read_changed(before: tuple, before2: tuple | None, after: tuple | None) -> bool:
    """Whether a read differs from the base. base1 starts at 0 ms, head at 700 ms and base2 at
    1500 ms: a read equal in both base runs must be equal in head; one that differs (it depends
    on time) must show the statuses and type of one base run and, when both base runs show the
    same ones and a number, lie within their range give or take 2 plus a tenth of it."""
    if after is None or before2 is None:
        return True
    if before == before2:
        return after != before
    if after[:3] not in (before[:3], before2[:3]):
        return True
    lo, hi, mid = _number(before[3]), _number(before2[3]), _number(after[3])
    if before[:3] == before2[:3] and None not in (lo, hi, mid) and before[2] in ("0", "1"):
        lo, hi = min(lo, hi), max(lo, hi)
        slack = 0.1 * (hi - lo) + 2
        return not (lo - slack <= mid <= hi + slack)
    return False


# The status a queued asynchronous read leaves: read_smi_field_ starts the value as
# AMDSMI_STATUS_NOT_SUPPORTED, and fetch_smi_field converts it on return (Smi2RdcError).
QUEUED_STATUS = "1"  # RDC_ST_NOT_SUPPORTED


def async_fields(fetcher: str) -> frozenset[str]:
    """The fields the fetcher reads asynchronously: the labels of the cases that set
    async_fetching (PCIe throughput)."""
    code = cxx.strip_comments(fetcher)
    return frozenset(
        name
        for labels in re.findall(r"((?:\bcase \w+ : )+)async_fetching =", code)
        for name in re.findall(r"case (\w+) :", labels)
    )


def _probe_diffs(res: dict, asynchronous: frozenset[str] = frozenset()) -> tuple[list[tuple], str]:
    """(changed keys, problem) for one probe run; a problem means nothing could be compared."""
    if not res.get("built"):
        side = res.get("side", "?")
        return [], f"the probe does not build on the {side}: " + first_errors(res.get("log", ""))
    rows = {k: probe_rows(res[k]["log"]) for k in ("base1", "base2", "head")}
    for k in ("base1", "base2"):
        if res[k]["rc"] != 0 or res[k]["timed_out"] or not rows[k]:
            return [], f"the probe did not run on the base ({k})"
    if set(rows["base1"]) != set(rows["base2"]):
        return [], "the two base runs of the probe read different fields"
    if res["head"]["timed_out"] or res["head"]["rc"] != 0 or not rows["head"]:
        return [], "the probe fails with the change: " + tail_failures(res["head"]["log"])

    def warms_up(key: tuple) -> bool:
        # The first read of an asynchronous field starts its read: a new field that starts the same
        # read earlier changes pass 0 only. That first read is the same in both base runs; a read
        # that grows with time is not, and is compared as one.
        how, name, entity = key
        if not how.startswith("P0"):
            return False
        later_key = ("P1" + how[2:], name, entity)
        later, first = rows["base1"].get(later_key), rows["base1"][key]
        if later is None or later == first or rows["base2"].get(key) != first:
            return False
        # The change's first read is the base's first read or, warmed up earlier, its own later one.
        head_first = rows["head"].get(key)
        return head_first is not None and head_first in (first, rows["head"].get(later_key))

    def in_progress_or_done(key: tuple) -> bool:
        # An asynchronous field's first read queues the read: whether it has finished by the
        # next read depends on scheduling, in any run. So in every run, pass 0 either shows
        # another status than pass 1 (still running) or equals it (done); pass 1 is compared.
        how, name, entity = key
        if name not in asynchronous or not how.startswith("P0"):
            return False
        later = ("P1" + how[2:], name, entity)
        for side in ("base1", "base2", "head"):
            first, last = rows[side].get(key), rows[side].get(later)
            if first is None or last is None:
                return False
            # Still running: the read was queued, so the value leaves with the status of a read
            # that filled nothing (QUEUED_STATUS), and nothing else is accepted.
            if first != last and (first[:3] == last[:3] or first[1] != QUEUED_STATUS):
                return False
        return True

    changed = [
        key
        for key, before in sorted(rows["base1"].items())
        if not key[1].startswith("+")
        and not warms_up(key)
        and not in_progress_or_done(key)
        and read_changed(before, rows["base2"].get(key), rows["head"].get(key))
    ]
    return changed, ""


def g11_existing(ctx: Ctx) -> Result:
    """Every existing field reads the same on the fake GPUs with the change as without it."""
    r = Result()
    if ctx.runner is None:
        r.notes.append("G11 skipped (no runner)")
        return r
    if not {c.FETCHER, c.FAKE, c.FAKE_VALUES} & set(ctx.changed()):
        return r
    names = [n for n, _ in enum_entries(ctx.text("base", c.HEADER) or "")]
    known = set(names)
    values = binding_fields(ctx.text("head", c.BINDING) or "") or {}  # G4 checked them
    new = [
        (n, values[n])
        for n, _ in enum_entries(ctx.text("head", c.HEADER) or "")
        if n not in known and n in values
    ]
    probe = probe_test(names, new, probe_apis(ctx))
    asynchronous = async_fields(ctx.text("base", c.FETCHER) or "")
    changed, problem = _probe_diffs(ctx.runner.field_probe(probe), asynchronous)
    if changed or problem:
        # Once more: only what both runs show counts (async reads can be late on a busy runner).
        again, problem2 = _probe_diffs(ctx.runner.field_probe(probe), asynchronous)
        changed = (
            sorted(set(changed) & set(again)) if not (problem or problem2) else changed or again
        )
        problem = problem and problem2
    if problem:
        r.errors.append("G11 could not compare the existing fields: " + c.sanitize(problem, 400))
        return r
    if changed:
        fields = sorted({name for _, name, _ in changed})
        how, name, entity = changed[0]
        r.errors.append(
            f"{len(changed)} reads of existing fields changed, in "
            + ", ".join(fields[:8])
            + (" and others" if len(fields) > 8 else "")
            + f" (first: {name}, read {how}, entity {entity})"
            + ": change nothing an existing field reads"
        )
    return r


def tail_failures(log: str, limit: int = 400) -> str:
    keep = [
        ln
        for ln in log.splitlines()
        if "Failure" in ln or "Expected" in ln or "Which is" in ln or "actual" in ln
    ]
    return c.sanitize(" | ".join(keep[:6]), limit)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
# Gates that read files only; publish re-runs them on the patch. The others compile or run it.
STATIC = ("G1", "G1b", "G2", "G5", "G6", "G8", "G9")
EXECUTING = ("G4", "G7", "G10", "G11")
ALL = ("G1", "G1b", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10", "G11")


def g3_or_missing(ctx: Ctx, report: dict | None) -> Result:
    if report is not None:
        return g3_sync(ctx, report)
    if ctx.dme is not None:  # the agent job always has a report; without one, fail closed
        return Result(errors=["the sync check could not run on the edited tree"])
    return Result(notes=["no sync report (local run)"])


def validate(
    ctx: Ctx,
    report: dict | None = None,
    base_values: dict | None = None,
    dme_metrics: set[str] | None = None,
    only: tuple[str, ...] | None = None,
) -> dict:
    gates = [
        # The static gates first: the others compile and run the change only when these pass.
        ("G1", lambda: g1_paths(ctx)),
        ("G1b", lambda: g1b_content(ctx)),
        ("G2", lambda: g2_mapping(ctx, dme_metrics)),
        ("G5", lambda: g5_fields(ctx)),
        ("G6", lambda: g6_fake(ctx)),
        ("G8", lambda: g8_changelog(ctx)),
        ("G9", lambda: g9_summary(ctx)),
        ("G3", lambda: g3_or_missing(ctx, report)),
        ("G4", lambda: g4_enum(ctx, base_values or {})),
        ("G7", lambda: g7_symbols(ctx)),
        ("G10", lambda: g10_tests(ctx)),
        ("G11", lambda: g11_existing(ctx)),
    ]
    out = {}
    for name, fn in gates:
        if only and name not in only:
            continue
        if name in EXECUTING and any(not out[s]["ok"] for s in STATIC if s in out):
            out[name] = {"ok": True, "errors": [], "notes": ["not run: the static checks failed"]}
            continue
        if name in ("G10", "G11") and any(not out[s]["ok"] for s in ("G4", "G7") if s in out):
            # G7 found a call the content rules missed: do not run that code.
            out[name] = {"ok": True, "errors": [], "notes": ["not run: G4 or G7 failed"]}
            continue
        try:
            res = fn()
        except c.SandboxError:
            raise
        except c.StepError as e:
            res = Result(errors=[str(e)])
        except Exception as e:  # noqa: BLE001 - a malformed file: the gate fails, the run goes on
            res = Result(
                errors=[f"cannot check: {c.sanitize(type(e).__name__ + ' ' + str(e), 200)}"]
            )
        out[name] = {"ok": res.ok, "errors": res.errors[:20], "notes": res.notes[:10]}
        if name in ("G1",) and not res.ok:
            break  # nothing else is meaningful on a tree with foreign changes
    return out


def feedback(results: dict) -> str:
    """The next round's prompt: what failed, briefly."""
    lines = ["The gates rejected the change. Fix these and finish with the final JSON again:"]
    for name, res in results.items():
        for e in res["errors"]:
            lines.append(f"- {name}: {e}")
    return "\n".join(lines[:60])
