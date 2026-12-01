# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""The gates a change must pass before it may become a PR (G1-G10, see README.md).

Static gates read the base and the edited tree as data. Gates that compile or
run code (G4 head TU, G7, G10, formatting) go through a Runner, which in the
workflow runs each step as the unprivileged rdcgate user in a fresh directory.
"""

from __future__ import annotations

import ast
import collections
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
    reinterpret_cast uintptr_t intptr_t system popen execl execle execlp execv execve execvp execvpe
    fexecve fork vfork dlopen dlsym socket connect getenv setenv putenv unsetenv environ __environ
    fopen freopen fdopen fclose open openat creat write dup2 access unlink remove rename mkdir rmdir
    kill waitpid _exit mmap mprotect syscall ifstream ofstream fstream basic_ofstream basic_ifstream
    basic_fstream basic_filebuf filebuf wfilebuf wifstream wofstream wfstream tmpfile tmpnam mkstemp
    mkdtemp filesystem FilePath StreamingListener SocketWriter log_call write_log_locked
    load_config_locked parse_rules env_u32 env_int g_log system_clock gettimeofday clock_gettime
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
SAFE_FAKE_CALLS = frozenset(
    "enter enter_global done V lookup_proc lookup_socket poison sentinel fill_sentinel counter_ms now_ms".split()
)
SAFE_FAKE_NAMES = SAFE_FAKE_CALLS | frozenset(
    "FakeProc FakeSocket FakeValueId kGiB kMaxGpus kMaxParts g_state g_mutex g_cfg".split()
)
G_CFG_READS = frozenset({"gpus", "parts", "gfxclks"})
SAFE_TEST_CALLS = frozenset("with_fake dirty_value handle_of partition".split())
SAFE_TEST_NAMES = SAFE_TEST_CALLS | frozenset(
    "Knobs Gpu0 kHzPerMHz RdcMetricFetcherImpl amd rdc".split()
)
ASSIGN_OPS = frozenset("= += -= *= /= %= &= |= ^= <<= >>= ++ --".split())
FILE_KNOBS = ("RDC_FAKE_LOG", "RDC_FAKE_ARM")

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
    re.compile(r"^(pow|round|lround|llround|floor|ceil|trunc|fmod|fmin|fmax|fabs|sqrt|log|exp)f?$"),
    re.compile(r"^(snprintf|vsnprintf)$"),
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
        "write_log_locked",
        "armed",
    },
    "test": {"with_fake"},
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
    explicit: bool  # the run handles explicit `metrics`
    summary: dict | None  # the agent's final JSON
    dme: Path | None = None  # DME checkout (G3, G2 removals)
    sync_check: Path | None = None  # trusted sync-check script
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
    for ch in "".join(lines):
        if ch == "{":
            depth += 1
        elif ch == "}":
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


def enum_values(header: str) -> dict[str, int]:
    values: dict[str, int] = {}
    nxt = 0
    for name, value in enum_entries(header):
        if value is not None:
            nxt = value
        values[name] = nxt
        nxt += 1
    return values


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
            data.decode("utf-8")
        except UnicodeDecodeError:
            r.errors.append(f"{rel}: not UTF-8")
            continue
        added, removed = diff_lines(ctx.text("base", rel) or "", ctx.text("head", rel) or "")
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
        added, removed = diff_lines(base, head)
        pool = collections.Counter(collapse(t) for _, t in removed)
        reflow: set[int] = set()
        for ln, t in added:
            if pool[collapse(t)] > 0:
                pool[collapse(t)] -= 1
                reflow.add(ln)
        ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
        gone = collections.Counter(w for _, t in removed for w in ident.findall(t))
        came = collections.Counter(w for _, t in added for w in ident.findall(t))
        lost = sorted(w for w, n in gone.items() if came[w] < n)
        if lost:
            r.errors.append(f"{rel}: edits may only add; removed: {', '.join(lost[:8])}")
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
        elif rel == c.FAKE:
            r.errors += [f"{rel}: {e}" for e in fake_rule(ctx, base, tokens, new_lines)]
        elif rel == c.UNIT_TEST:
            r.errors += [f"{rel}: {e}" for e in test_rule(base, tokens, new_lines)]
        elif rel == c.FETCHER:
            r.errors += [f"{rel}: {e}" for e in fetcher_rule(base, tokens, new_lines)]
    return r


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
            if "::" in t.text:
                errs.append(f"{where}: a string literal may not contain '::'")
            if any(knob in t.text for knob in FILE_KNOBS):
                errs.append(f"{where}: RDC_FAKE_LOG and RDC_FAKE_ARM may not appear")
            if "??" in t.text:
                errs.append(f"{where}: no '??' sequences")
        elif t.kind == "chr":
            if not cxx.is_simple_char(t.text):
                errs.append(f"{where}: only simple char literals")
        elif t.kind == "num":
            if "'" in t.text:
                errs.append(f"{where}: no digit separators")
        elif t.kind == "punct":
            if t.text in ("\\", "@", "`", "$") or not t.text.isascii():
                errs.append(f"{where}: unexpected character {t.text!r}")
            if t.text == "[":
                _, nxt = _sig_neighbors(tokens, k)
                if nxt is not None and nxt.text == "[":
                    errs.append(f"{where}: no attributes ([[...]])")
            if t.text == "(":
                rest = [x for x in tokens[k + 1 : k + 6] if x.kind not in ("comment",)]
                texts = [x.text for x in rest]
                if texts[:2] == ["*", ")"] or (
                    len(texts) >= 4
                    and texts[0] == "*"
                    and rest[1].kind == "id"
                    and texts[2] == ")"
                    and texts[3] == "("
                ):
                    errs.append(f"{where}: no function pointers")
        elif t.kind == "id":
            prev, nxt = _sig_neighbors(tokens, k)
            member = prev is not None and prev.text in (".", "->")
            field_access = member and not (nxt is not None and nxt.text in ("(", ")"))
            if t.text in TRIPWIRE and not field_access:
                errs.append(f"{where}: '{t.text}' is not allowed")
            if t.text.startswith("__builtin_"):
                errs.append(f"{where}: no compiler builtins")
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
                f"{ln}: the description may use only letters, digits, spaces and _.,:;()/%+-"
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
        if len(seq) < 3 or seq[0].text != "." or seq[1].text not in G_CFG_READS:
            return False
        after = seq[2]
        if after.text in ASSIGN_OPS:
            return False
        if after.text == ".":
            return len(seq) >= 5 and seq[3].text in ("size", "empty") and seq[4].text == "("
        if after.text == "[":
            close = cxx.matching(tokens, tokens.index(after, k))
            nxt = next((x for x in tokens[close + 1 : close + 3] if x.kind != "comment"), None)
            return nxt is None or nxt.text not in ASSIGN_OPS
        return True

    def gcfg(k: int) -> bool:
        if tokens[k].text == "g_cfg":
            if not g_cfg_read(k):
                errs.append(
                    f"{tokens[k].line}: g_cfg may only be read as g_cfg.gpus / .parts / .gfxclks"
                )
            return True
        return False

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
    first_test = next(
        (i for i, it in enumerate(bregion) if it.kind == "function" and it.name.startswith("TEST")),
        len(bregion),
    )
    deny = (
        _deny_names(btoks, bregion[:first_test]) | {it.name for it in btop if it.kind == "decl"}
    ) - SAFE_TEST_NAMES
    ks = [k for k in added_tokens(tokens, lines) if tokens[k].kind != "comment"]
    for k in ks:
        it = cxx.item_at(region, k)
        t = tokens[k]
        ok = False
        if it is not None and it.kind == "function" and it.name.startswith("TEST"):
            heads = [x.text for x in it.head if x.kind == "id"]
            name = tuple(heads[1:3]) if len(heads) >= 3 else ()
            ok = name not in base_tests
        elif it is not None and it.kind == "decl" and it.name == "INSTANTIATE_TEST_SUITE_P":
            first_paren = next((j for j in range(it.start, it.end) if tokens[j].text == "("), None)
            ok = first_paren is not None and first_paren < k < it.end
        if not ok:
            errs.append(
                f"{t.line}: test changes only in new TEST(...) blocks or new entries of an existing suite"
            )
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


def fetcher_rule(base: str, tokens, lines: set[int]) -> list[str]:
    errs: list[str] = []
    btoks = cxx.tokenize(base)
    base_items = {(it.kind, it.name) for it in _all_items(btoks)}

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
            words = {x.text for x in it.head}
            if anonymous or "static" in words or "inline" in words:
                return None
            return "a new function must be static, inline or in an anonymous namespace"
        if it.kind in ("init", "type", "decl"):
            # a new namespace-scope variable, constant, type or declaration
            return "namespace-scope declarations or constants (use function-local ones)"
        return "unexpected code"

    top = cxx.items(tokens, 0, len(tokens))
    for k in added_tokens(tokens, lines):
        if tokens[k].kind == "comment":
            continue
        why = walk(top, False, k)
        if why:
            errs.append(f"{tokens[k].line}: {why}")
    return sorted(set(errs), key=lambda e: int(e.split(":")[0]))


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
        if not isinstance(row.get("rdc"), str) or not c.FIELD_RE.match(row["rdc"]):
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
                f"{key} may use only letters, digits, spaces and _.,:;()/%+- (200 characters)"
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
    keep = [ln for ln in out.splitlines() if "error" in ln]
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
    smilib = code_text(ctx, c.SMILIB)
    fetcher = code_text(ctx, c.FETCHER)
    rocp_head = code_text(ctx, c.ROCP)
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
            if not words_in(name, smilib):
                r.errors.append(
                    f"{name}: add it to rdc_telemetry_fields_query's list, or it is never served"
                )
            if not words_in(name, fetcher):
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
            elif not (words_in(target, smilib) or re.search(rf"\{{\s*{target}\s*,", rocp_head)):
                r.errors.append(f"{d.get('dme')}: {target} is not served by any module")
    return r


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
    test_added, _ = diff_lines(
        ctx.text("base", c.UNIT_TEST) or "", ctx.text("head", c.UNIT_TEST) or ""
    )
    test_new = "\n".join(t for _, t in test_added)
    for name in sorted(set(head_rows) - set(base_rows)):
        uses = len(re.findall(rf"\bk{name}\b", cxx.strip_comments(head)))
        if uses != 1:
            r.errors.append(
                f"k{name}: a new reading is used by exactly one fake member ({uses} uses)"
            )
        if not re.search(rf"\bGpu0::{name}\b", test_new):
            r.errors.append(f"{name}: a new reading must be asserted by a new test (Gpu0::{name})")
    shared = {
        n for n in head_rows if sum(1 for b in members.values() if re.search(rf"\bk{n}\b", b)) >= 2
    }
    tests = new_test_bodies(ctx)
    for d in ctx.decisions():
        if d.get("decision") != "implement" or (d.get("source") or {}).get("kind") == "profiler":
            continue
        tname = d.get("test")
        body = tests.get(tname) if isinstance(tname, str) else None
        if body is None:
            r.errors.append(
                f"{d.get('rdc_field')}: its test {c.sanitize(tname, 60)} is not a new TEST"
            )
            continue
        api = (d.get("source") or {}).get("api_or_counter") or ""
        for n in sorted(set(re.findall(r"\bGpu0::(\w+)", body)) & shared):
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
                out[ids[2]] = " ".join(x.text for x in tokens[it.body[0] : it.body[1] + 1])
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
    objs = ctx.runner.compile_objects(
        G7_TUS
    )  # {tu: {"base": info|None, "head": info|None, "log": str}}
    for tu, info in objs.items():
        base, head = info.get("base"), info.get("head")
        if head is None:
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
SUMMARY_KEYS = {
    "dme",
    "decision",
    "rdc_field",
    "reference_field",
    "source",
    "xcc_scope",
    "units",
    "evidence",
    "test",
}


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
        if not isinstance(d, dict) or not set(d) <= SUMMARY_KEYS:
            r.errors.append("each metrics entry has only the documented keys")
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
        for key in ("evidence", "xcc_scope", "test", "reference_field"):
            if d.get(key) is not None and (not isinstance(d[key], str) or len(d[key]) > 600):
                r.errors.append(f"{m}: {key} must be a string of at most 600 characters")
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
    notes = s.get("notes")
    if notes is not None and (not isinstance(notes, str) or len(notes) > 2000):
        r.errors.append("notes must be a string of at most 2000 characters")
    return r


# ---------------------------------------------------------------------------
# G10 tests
# ---------------------------------------------------------------------------
def g10_tests(ctx: Ctx) -> Result:
    r = Result()
    if ctx.runner is None:
        r.notes.append("G10 skipped (no runner)")
        return r
    run = ctx.runner.unit_tests(mutant=False)
    if not run["built"]:
        r.errors.append("the field-value tests do not build: " + first_errors(run["log"]))
        return r
    if re.search(r"^\s*(::|##\[)", run["log"], re.MULTILINE):
        r.errors.append(
            "test output may not contain workflow commands (lines starting with :: or ##[)"
        )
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
    tests = sorted(new_test_bodies(ctx))
    amd = [
        d
        for d in ctx.decisions()
        if d.get("decision") == "implement" and (d.get("source") or {}).get("kind") != "profiler"
    ]
    if not amd:
        return r
    if not tests:
        r.errors.append("an implemented amd-smi field needs a new TEST in test_field_values.cc")
        return r
    mutant = ctx.runner.unit_tests(mutant=True, filter_tests=[f"*.{t}" for t in tests])
    if not mutant["built"]:
        r.notes.append("mutant build failed: listed under Needs validation")
        ctx.results.setdefault("needs_validation", []).extend(d.get("rdc_field") for d in amd)
        return r
    if mutant.get("timed_out"):
        return r
    passed = set(re.findall(r"^\[       OK \] \S+\.(\w+)", mutant["log"], re.MULTILINE))
    for t in tests:
        if t in passed:
            r.errors.append(
                f"{t} passes without the change to RdcMetricFetcherImpl.cc, so it does not test it"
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
STATIC = ("G1", "G1b", "G2", "G9")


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
        ("G1", lambda: g1_paths(ctx)),
        ("G1b", lambda: g1b_content(ctx)),
        ("G2", lambda: g2_mapping(ctx, dme_metrics)),
        ("G3", lambda: g3_or_missing(ctx, report)),
        ("G4", lambda: g4_enum(ctx, base_values or {})),
        ("G5", lambda: g5_fields(ctx)),
        ("G6", lambda: g6_fake(ctx)),
        ("G7", lambda: g7_symbols(ctx)),
        ("G8", lambda: g8_changelog(ctx)),
        ("G9", lambda: g9_summary(ctx)),
        ("G10", lambda: g10_tests(ctx)),
    ]
    out = {}
    for name, fn in gates:
        if only and name not in only:
            continue
        try:
            res = fn()
        except c.StepError as e:
            res = Result(errors=[str(e)])
        except (ValueError, KeyError, StopIteration, SyntaxError) as e:  # a malformed file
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
