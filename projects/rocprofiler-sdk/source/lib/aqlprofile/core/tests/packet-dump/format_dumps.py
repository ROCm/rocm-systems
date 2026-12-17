#!/usr/bin/env python3
"""Lay out packet-dump JSON the way the golden dumps are committed.

PM4 command buffers get one packet per line, other dword arrays get rows of 16
dwords, and objects or arrays of plain values go on one line, so diffs show
whole packets. The JSON data is unchanged.

Examples:
    python3 format_dumps.py
    python3 format_dumps.py --check build/bin/packet-dumps
"""

import argparse
import json
import os
import stat
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, List, Optional

HARNESS_DIRECTORY = Path(__file__).resolve().parent
INDENT = "  "
DWORDS_PER_ROW = 16
PM4_TYPE_3 = 3
PM4_NOP = 0x10
PM4_NOP_PAD_COUNT = 0x3FFF


class FormatError(Exception):
    """An error that stops a dump from being formatted."""


class RawNumber(str):
    """A JSON number, kept exactly as written."""


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lay out packet dumps the way the golden dumps are committed."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="list the dumps that would change instead of rewriting them",
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=HARNESS_DIRECTORY / "golden",
        help="root of the dump tree (default: %(default)s)",
    )
    return parser.parse_args(argv)


def reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def load_json(source: bytes) -> Any:
    return json.loads(
        source.decode("utf-8"),
        object_pairs_hook=OrderedDict,
        parse_int=RawNumber,
        parse_float=RawNumber,
        parse_constant=reject_constant,
    )


def dword_rows(dwords: List[str]) -> Iterator[List[str]]:
    for offset in range(0, len(dwords), DWORDS_PER_ROW):
        yield dwords[offset : offset + DWORDS_PER_ROW]


def pm4_packet_rows(dwords: List[str]) -> Iterator[List[str]]:
    offset = 0
    while offset < len(dwords):
        try:
            header = int(dwords[offset], 16)
        except ValueError:
            break
        count = (header >> 16) & 0x3FFF
        opcode = (header >> 8) & 0xFF
        if header >> 30 != PM4_TYPE_3:
            break
        size = 1 if opcode == PM4_NOP and count == PM4_NOP_PAD_COUNT else count + 2
        if size > len(dwords) - offset:
            break
        yield dwords[offset : offset + size]
        offset += size
    yield from dword_rows(dwords[offset:])


def encode_scalar(value: Any) -> str:
    if isinstance(value, RawNumber):
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def is_plain(value: Any) -> bool:
    return not isinstance(value, (dict, list))


def one_line(values: List[Any]) -> str:
    return ", ".join(encode_scalar(value) for value in values)


def format_value(
    value: Any, depth: int = 0, key: Optional[str] = None, parent: Optional[str] = None
) -> str:
    inner = INDENT * (depth + 1)
    closing = "\n" + INDENT * depth
    if isinstance(value, dict):
        if all(is_plain(child) for child in value.values()):
            entries = [
                f"{encode_scalar(k)}: {encode_scalar(v)}" for k, v in value.items()
            ]
            return "{" + ", ".join(entries) + "}"
        entries = [
            f"{inner}{encode_scalar(k)}: {format_value(v, depth + 1, k, key)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(entries) + closing + "}"

    if isinstance(value, list):
        if not all(is_plain(child) for child in value):
            entries = [
                inner + format_value(child, depth + 1, None, key) for child in value
            ]
            return "[\n" + ",\n".join(entries) + closing + "]"
        rows = [value]
        if key == "uint32_t":
            rows = list(
                pm4_packet_rows(value) if parent == "pm4_ib" else dword_rows(value)
            )
        if len(rows) <= 1:
            return "[" + one_line(value) + "]"
        entries = [inner + one_line(row) for row in rows]
        return "[\n" + ",\n".join(entries) + closing + "]"

    return encode_scalar(value)


def formatted_contents(source: bytes) -> bytes:
    try:
        document = load_json(source)
    except json.JSONDecodeError as error:
        raise FormatError(
            f"invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
        ) from error
    except (UnicodeError, ValueError) as error:
        raise FormatError(f"invalid JSON: {error}") from error

    formatted = (format_value(document) + "\n").encode("utf-8")
    if load_json(formatted) != document:
        raise FormatError("formatting changed the data")
    return formatted


def replace_file(path: Path, contents: bytes) -> None:
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(contents)
        os.chmod(temporary_name, stat.S_IMODE(path.stat().st_mode))
        os.replace(temporary_name, str(path))
    except BaseException:
        os.unlink(temporary_name)
        raise


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    program = Path(sys.argv[0]).name
    root = args.root.expanduser()
    paths = sorted(path for path in root.rglob("*.json") if path.is_file())
    if not paths:
        print(f"{program}: error: no JSON files found in {root}", file=sys.stderr)
        return 2

    changed = 0
    for path in paths:
        relative_path = path.relative_to(root).as_posix()
        try:
            source = path.read_bytes()
            formatted = formatted_contents(source)
            if formatted == source:
                continue
            changed += 1
            if args.check:
                print(f"{relative_path}: would be reformatted")
            else:
                replace_file(path, formatted)
        except (FormatError, OSError) as error:
            print(f"{program}: error: {relative_path}: {error}", file=sys.stderr)
            return 2

    verb = "would reformat" if args.check else "reformatted"
    print(f"{program}: {verb} {changed} of {len(paths)} dumps")
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
