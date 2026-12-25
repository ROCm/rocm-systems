#!/usr/bin/env python3
"""Validate packet-dump JSON files against the packet-dump schemas.

Examples:
    python3 validate_dumps.py
    python3 validate_dumps.py build/bin/packet-dumps
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for

HARNESS_DIRECTORY = Path(__file__).resolve().parent
MAX_REPORTED_ERRORS = 3


class SetupError(Exception):
    """An error that stops validation before every dump has been checked."""


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate packet dumps against the packet-dump JSON schemas."
    )
    parser.add_argument(
        "root",
        nargs="?",
        type=Path,
        default=HARNESS_DIRECTORY / "golden",
        help="root of the dump tree (default: %(default)s)",
    )
    return parser.parse_args(argv)


def schema_definition(relative_path: Path) -> Optional[Tuple[str, str]]:
    parts = relative_path.parts
    if len(parts) == 2 and parts[1] == parts[0] + "_ip_discovery.json":
        return "packet_dump.schema.json", "ip_discovery_dump"
    if len(parts) != 3:
        return None
    kind, name = parts[1], parts[2]
    if kind == "pmc":
        return "packet_dump.schema.json", "pmc_dump"
    if kind == "spm" and name == "configurations.json":
        return "spm_packet_dump.schema.json", "spm_configurations_dump"
    if kind == "spm":
        return "spm_packet_dump.schema.json", "spm_dump"
    if kind == "att":
        return "att_packet_dump.schema.json", "att_dump"
    return None


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def meta_schema_id(validator_class: Any) -> str:
    meta_schema = validator_class.META_SCHEMA
    return str(meta_schema.get("$id", meta_schema.get("id", ""))).rstrip("#")


def make_validator(schema_name: str, definition: str) -> Any:
    schema_path = HARNESS_DIRECTORY / schema_name
    try:
        schema = load_json(schema_path)
    except (OSError, ValueError) as error:
        raise SetupError(f"{schema_path}: cannot load schema: {error}") from error

    dialect = str(schema.get("$schema", ""))
    validator_class = validator_for(schema, default=None)
    # jsonschema 3 returns its newest validator for dialects it does not know.
    if validator_class is None or meta_schema_id(validator_class) != dialect.rstrip("#"):
        raise SetupError(f"{schema_path}: this jsonschema cannot validate {dialect!r}")
    try:
        validator_class.check_schema(schema)
    except SchemaError as error:
        raise SetupError(f"{schema_path}: invalid schema: {error.message}") from error
    if definition not in schema.get("$defs", {}):
        raise SetupError(f"{schema_path}: no definition {definition!r}")

    return validator_class(
        {"$schema": dialect, "$defs": schema["$defs"], "$ref": "#/$defs/" + definition}
    )


def json_pointer(path: Iterable[Any]) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in path)


def validate_file(
    path: Path,
    relative_path: Path,
    validators: Dict[Tuple[str, str], Any],
) -> str:
    """Return why the dump is invalid, or an empty string if it is valid."""
    key = schema_definition(relative_path)
    if key is None:
        return "no schema for this location"
    try:
        document = load_json(path)
    except json.JSONDecodeError as error:
        return f"invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}"
    except (OSError, ValueError) as error:
        return f"cannot read file: {error}"

    if key not in validators:
        validators[key] = make_validator(*key)
    errors = list(
        itertools.islice(validators[key].iter_errors(document), MAX_REPORTED_ERRORS + 1)
    )
    if not errors:
        return ""
    locations = [
        f"{json_pointer(error.absolute_path) or '(root)'} ({error.validator})"
        for error in errors[:MAX_REPORTED_ERRORS]
    ]
    more = ", ..." if len(errors) > MAX_REPORTED_ERRORS else ""
    return f"invalid {key[1]} at {', '.join(locations)}{more}"


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    program = Path(sys.argv[0]).name
    root = args.root.expanduser()
    paths = sorted(path for path in root.rglob("*.json") if path.is_file())
    if not paths:
        print(f"{program}: error: no JSON files found in {root}", file=sys.stderr)
        return 2

    validators: Dict[Tuple[str, str], Any] = {}
    failures = 0
    try:
        for path in paths:
            relative_path = path.relative_to(root)
            problem = validate_file(path, relative_path, validators)
            if problem:
                failures += 1
                print(f"{relative_path.as_posix()}: {problem}")
    except SetupError as error:
        print(f"{program}: error: {error}", file=sys.stderr)
        return 2

    print(f"{len(paths) - failures} of {len(paths)} dumps are valid")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
