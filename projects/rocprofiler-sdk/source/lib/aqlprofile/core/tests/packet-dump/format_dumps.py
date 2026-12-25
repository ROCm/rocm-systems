#!/usr/bin/env python3
"""Copy packet dumps into another dump tree, laid out the way golden/ is committed.

PM4 command buffers get one packet per line, other dword arrays rows of 16 dwords,
and objects and arrays of plain values one line each, so diffs show whole packets.
The JSON data is unchanged. Only files whose contents change are written, each one
atomically.

Example:
    python3 format_dumps.py build/bin/packet-dumps golden
"""

import argparse
import json
import os
import sys
from pathlib import Path

DWORDS_PER_ROW = 16


def rows(dwords):
    for offset in range(0, len(dwords), DWORDS_PER_ROW):
        yield dwords[offset : offset + DWORDS_PER_ROW]


def pm4_packets(dwords):
    offset = 0
    while offset < len(dwords):
        header = int(dwords[offset], 16)
        count, opcode = (header >> 16) & 0x3FFF, (header >> 8) & 0xFF
        size = 1 if opcode == 0x10 and count == 0x3FFF else count + 2
        if header >> 30 != 3 or size > len(dwords) - offset:
            break
        yield dwords[offset : offset + size]
        offset += size
    yield from rows(dwords[offset:])


def is_plain(value):
    return not isinstance(value, (dict, list))


def one_line(values):
    return ", ".join(json.dumps(value) for value in values)


def format_value(value, depth=0, key=None, parent=None):
    inner, closing = "  " * (depth + 1), "\n" + "  " * depth
    if isinstance(value, dict):
        if all(map(is_plain, value.values())):
            entries = [f"{json.dumps(k)}: {json.dumps(v)}" for k, v in value.items()]
            return "{" + ", ".join(entries) + "}"
        entries = [
            f"{inner}{json.dumps(k)}: {format_value(v, depth + 1, k, key)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(entries) + closing + "}"
    if not isinstance(value, list):
        return json.dumps(value)
    if not all(map(is_plain, value)):
        entries = [inner + format_value(v, depth + 1, None, key) for v in value]
        return "[\n" + ",\n".join(entries) + closing + "]"
    lines = [value]
    if key == "uint32_t":
        lines = list(pm4_packets(value) if parent == "pm4_ib" else rows(value))
    if len(lines) <= 1:
        return "[" + one_line(value) + "]"
    return "[\n" + ",\n".join(inner + one_line(line) for line in lines) + closing + "]"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="dump tree to read")
    parser.add_argument("destination", type=Path, help="dump tree to write")
    args = parser.parse_args()

    for path in sorted(args.source.rglob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        contents = format_value(document) + "\n"
        if json.loads(contents) != document:
            sys.exit(f"{path}: formatting changed the data")
        target = args.destination / path.relative_to(args.source)
        if target.is_file() and target.read_text(encoding="utf-8") == contents:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(target)


if __name__ == "__main__":
    main()
