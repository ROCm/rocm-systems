# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT
"""A small C++ lexer and the file structure the content gates need.

It is not a compiler: it splits source into tokens (identifiers, numbers,
string and char literals, punctuators, comments, preprocessor lines) and finds
the top-level items (functions, declarations, types) of a brace region, which
is enough to tell where an added line sits. Anything it does not understand is
a token the gates then reject or ignore, never silently accept.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PUNCT = sorted(
    """... ->* <<= >>= <=> %:%: :: -> ++ -- << >> <= >= == != && || += -= *= /= %= &= |= ^= ## .*
    <% %> <: :> %: { } [ ] ( ) ; : , . ? ~ ! + - * / % ^ & | = < > #""".split(),
    key=len,
    reverse=True,
)
LITERAL_PREFIXES = ("u8", "u", "U", "L")
IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$]*")
SIMPLE_CHAR_RE = re.compile(r"^(u8|u|U|L)?'(\\.[0-9A-Fa-f]*|[^'\\])'$")


@dataclass
class Token:
    kind: str  # id, num, str, chr, punct, pp, comment
    text: str
    line: int  # 1-based line of the first character
    end_line: int  # 1-based line of the last character


@dataclass
class Item:
    """A top-level construct of a brace region."""

    kind: str  # function, decl, type, init, namespace, extern
    name: str
    start: int  # index of its first token
    end: int  # index of its last token
    head: list[Token] = field(default_factory=list)
    body: tuple[int, int] | None = None  # indices of its { and }


def _skip_spliced_line(src: str, i: int) -> int:
    """Index just past the end of the logical line at i (backslash-newline continues it)."""
    n = len(src)
    while i < n:
        j = src.find("\n", i)
        if j < 0:
            return n
        k = j - 1
        while k >= i and src[k] in " \t\r":
            k -= 1
        if k >= i and src[k] == "\\":
            i = j + 1
            continue
        return j
    return n


def tokenize(src: str) -> list[Token]:
    tokens: list[Token] = []
    i, n, line = 0, len(src), 1
    at_line_start = True

    def add(kind: str, start: int, end: int) -> None:
        nonlocal line
        text = src[start:end]
        newlines = text.count("\n")
        tokens.append(Token(kind, text, line, line + newlines))
        line += newlines

    while i < n:
        c = src[i]
        if c == "\n":
            line += 1
            i += 1
            at_line_start = True
            continue
        if c in " \t\r\f\v":
            i += 1
            continue
        if at_line_start and (c == "#" or src.startswith("%:", i)):
            end = _skip_spliced_line(src, i)
            add("pp", i, end)
            i = end
            continue
        if src.startswith("//", i):
            end = _skip_spliced_line(src, i)
            add("comment", i, end)
            i = end
            continue
        if src.startswith("/*", i):
            # A comment is one space to the compiler: a # after it still starts a directive.
            end = src.find("*/", i + 2)
            end = n if end < 0 else end + 2
            add("comment", i, end)
            i = end
            continue
        at_line_start = False
        m = IDENT_RE.match(src, i)
        if m:
            word = m.group(0)
            j = m.end()
            if j < n and src[j] == '"' and word in ("R", "u8R", "uR", "UR", "LR"):
                end = _raw_string_end(src, j)
                add("str", i, end)
                i = end
                continue
            if j < n and src[j] in "\"'" and word in LITERAL_PREFIXES:
                end = _quoted_end(src, j)
                add("str" if src[j] == '"' else "chr", i, end)
                i = end
                continue
            add("id", i, j)
            i = j
            continue
        if c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i + 1
            while j < n:
                d = src[j]
                if d.isalnum() or d in "_.'":
                    j += 1
                elif d in "+-" and src[j - 1] in "eEpP":
                    j += 1
                else:
                    break
            add("num", i, j)
            i = j
            continue
        if c in "\"'":
            end = _quoted_end(src, i)
            add("str" if c == '"' else "chr", i, end)
            i = end
            continue
        if src.startswith("<::", i) and src[i + 3 : i + 4] not in (":", ">"):
            add("punct", i, i + 1)  # C++11: <:: is < followed by ::, not the digraph <:
            i += 1
            continue
        for p in PUNCT:
            if src.startswith(p, i):
                add("punct", i, i + len(p))
                i += len(p)
                break
        else:
            add("punct", i, i + 1)  # anything else: \, @, `, non-ASCII
            i += 1
    return tokens


def _quoted_end(src: str, i: int) -> int:
    quote, j, n = src[i], i + 1, len(src)
    while j < n:
        if src[j] == "\\":
            j += 2
            continue
        if src[j] == quote:
            return j + 1
        if src[j] == "\n":
            return j  # unterminated: stop at the line end
        j += 1
    return n


def _raw_string_end(src: str, i: int) -> int:
    paren = src.find("(", i)
    if paren < 0:
        return len(src)
    delim = src[i + 1 : paren]
    end = src.find(")" + delim + '"', paren)
    return len(src) if end < 0 else end + len(delim) + 2


def matching(tokens: list[Token], k: int) -> int:
    """Index of the bracket that closes tokens[k] ({, ( or [), or len(tokens) if none."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    open_, close = tokens[k].text, pairs[tokens[k].text]
    depth = 0
    for j in range(k, len(tokens)):
        t = tokens[j]
        if t.kind != "punct":
            continue
        if t.text == open_:
            depth += 1
        elif t.text == close:
            depth -= 1
            if depth == 0:
                return j
    return len(tokens)


def items(tokens: list[Token], lo: int, hi: int) -> list[Item]:
    """The top-level items between token indices lo and hi (exclusive)."""
    out: list[Item] = []
    k = lo
    while k < hi:
        if tokens[k].kind in ("comment", "pp"):
            k += 1
            continue
        start = k
        paren = 0
        while k < hi:
            t = tokens[k]
            if t.kind == "punct" and t.text in ("(", "["):
                paren += 1
            elif t.kind == "punct" and t.text in (")", "]"):
                paren -= 1
            elif t.kind == "punct" and t.text == ";" and paren <= 0:
                head = [x for x in tokens[start:k] if x.kind not in ("comment", "pp")]
                out.append(Item("decl", _decl_name(head), start, k, head))
                k += 1
                break
            elif t.kind == "punct" and t.text == "{" and paren <= 0:
                head = [x for x in tokens[start:k] if x.kind not in ("comment", "pp")]
                close = matching(tokens, k)
                kind, name = _classify(head)
                end = close
                if kind in ("type", "init"):
                    j = close + 1
                    while j < hi and tokens[j].kind == "comment":
                        j += 1
                    # `} name;` or `};`
                    while j < hi and not (
                        tokens[j].kind == "punct" and tokens[j].text in (";", "{", "}")
                    ):
                        j += 1
                    if j < hi and tokens[j].text == ";":
                        end = j
                out.append(Item(kind, name, start, end, head, (k, close)))
                k = end + 1
                break
            elif t.kind == "punct" and t.text == "}" and paren <= 0:
                k = hi  # unbalanced: stop
                break
            k += 1
        else:
            if start < hi:
                head = [x for x in tokens[start:hi] if x.kind not in ("comment", "pp")]
                if head:
                    out.append(Item("decl", _decl_name(head), start, hi - 1, head))
    return out


def _classify(head: list[Token]) -> tuple[str, str]:
    words = [t.text for t in head]
    if words[:1] == ["namespace"]:
        return "namespace", words[1] if len(words) > 1 else ""
    if words[:2] == ["extern", '"C"']:
        return "extern", "C"
    top_paren = None
    depth = 0
    for idx, t in enumerate(head):
        if t.kind == "punct" and t.text == "=" and depth == 0:
            return "init", _decl_name(head[:idx])
        if t.kind == "punct" and t.text == "(":
            if depth == 0 and top_paren is None:
                top_paren = idx
            depth += 1
        elif t.kind == "punct" and t.text == ")":
            depth -= 1
        elif t.kind == "punct" and t.text == "<" and depth == 0 and words[:1] == ["template"]:
            pass
    for kw in ("struct", "class", "union", "enum"):
        if kw in words and (top_paren is None or words.index(kw) < top_paren):
            after = words[words.index(kw) + 1 :]
            name = next((w for w in after if IDENT_RE.fullmatch(w) and w != "class"), "")
            return "type", name
    if top_paren is not None:
        name = ""
        for t in reversed(head[:top_paren]):
            if t.kind == "id":
                name = t.text
                break
        return "function", name
    return "init", _decl_name(head)


def _decl_name(head: list[Token]) -> str:
    """The declared name of a declaration head (best effort)."""
    depth = 0
    last = ""
    for t in head:
        if t.kind == "punct" and t.text in ("(", "[", "{"):
            if depth == 0 and t.text == "(" and last:
                return last
            depth += 1
        elif t.kind == "punct" and t.text in (")", "]", "}"):
            depth -= 1
        elif t.kind == "punct" and t.text in ("=", ":") and depth == 0:
            return last
        elif t.kind == "id" and depth == 0:
            last = t.text
    return last


def find_item(found: list[Item], kind: str, name: str | None = None) -> Item | None:
    for it in found:
        if it.kind == kind and (name is None or it.name == name):
            return it
    return None


def item_at(found: list[Item], k: int) -> Item | None:
    for it in found:
        if it.start <= k <= it.end:
            return it
    return None


def strip_comments(src: str) -> str:
    """The source with comments and preprocessor lines removed (for counting names)."""
    return " ".join(t.text for t in tokenize(src) if t.kind not in ("comment", "pp"))


def is_simple_char(text: str) -> bool:
    return bool(SIMPLE_CHAR_RE.match(text))


def namespace_names(tokens: list[Token], region: list[Item]) -> set[str]:
    """Names DECLARED at the top level of a region (functions, variables, constants, types,
    enumerators of top-level enums), not locals, parameters or members."""
    names: set[str] = set()
    for it in region:
        if it.name and IDENT_RE.fullmatch(it.name):
            names.add(it.name)
        if it.kind == "type" and it.head and it.head[0].text == "enum" and it.body:
            lo, hi = it.body
            expect = True
            depth = 0
            for t in tokens[lo + 1 : hi]:
                if t.kind in ("comment", "pp"):
                    continue
                if t.kind == "punct" and t.text in ("(", "[", "{"):
                    depth += 1
                elif t.kind == "punct" and t.text in (")", "]", "}"):
                    depth -= 1
                elif t.kind == "punct" and t.text == "," and depth == 0:
                    expect = True
                elif t.kind == "id" and expect and depth == 0:
                    names.add(t.text)
                    expect = False
        if it.kind in ("namespace",) and it.body:
            names |= namespace_names(tokens, items(tokens, it.body[0] + 1, it.body[1]))
    return names
