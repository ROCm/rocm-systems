#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Compare the pinned AMDF C headers with the checked-in Rust ABI bindings."""

from __future__ import annotations

import argparse
import difflib
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RUNTIMES = HERE.parents[3]
# Both frontends use the workspace's native compiler adapter.
sys.path.insert(0, str(RUNTIMES / "cmake"))
from abi_probe import compile_c, run

HEADERS = RUNTIMES / "api-headers/include"
BINDINGS = HERE.parents[1] / "src/generated/amdf.rs"
IDENT = r"[A-Za-z_]\w*"
TYPE = re.compile(rf"type ({IDENT}) \d+ \d+")
FIELD = re.compile(rf"field ({IDENT})\.({IDENT}) \d+ \d+ \d+")
CONSTANT = re.compile(rf"constant ({IDENT}) \d+")
STRING = re.compile(rf"string ({IDENT}) .*")
RUST_KEYWORDS = {
    "type", "self", "Self", "super", "crate", "async", "await", "move", "ref"
}
EXPECTED_RECORDS = 1363  # Pinned C snapshot; update only with the headers.

HRX_NOTICE = b"""// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""
AMD_NOTICE = b"""// Copyright (c) 2026 Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
"""


def check_mirror(source: Path) -> None:
    """Require the complete HRX header set and byte-identical header bodies."""
    mirror = HEADERS / "amdf"
    upstream = {p.relative_to(source) for p in source.rglob("*.h")}
    local = {p.relative_to(mirror) for p in mirror.rglob("*.h")}
    if not upstream or upstream != local:
        raise ValueError(f"AMDF header inventory differs at {source}: {sorted(upstream ^ local)}")
    for name in sorted(upstream):
        original = (source / name).read_bytes()
        if not original.startswith(HRX_NOTICE):
            raise ValueError(f"unrecognized HRX notice in {name}")
        if (mirror / name).read_bytes() != AMD_NOTICE + original[len(HRX_NOTICE):]:
            raise ValueError(f"{name} differs from HRX beyond the notice replacement")
    print(f"{len(upstream)} AMDF header bodies match HRX byte for byte")


def rust_probe(c_lines: list[str]) -> str:
    source = [
        "//! Compare the AMDF C and Rust ABI records.",
        '#[path = "amdf.rs"] mod abi;',
        "use abi::*;",
        "use std::mem::{align_of, size_of, MaybeUninit};",
        "fn field<T>(name: &str, base: *const u8, pointer: *const T) {",
        '    println!("field {name} {} {} {}", ',
        "        (pointer as usize) - (base as usize), "
        "size_of::<T>(), align_of::<T>());",
        "}",
        "fn main() {",
    ]
    for line in c_lines:
        if match := TYPE.fullmatch(line):
            name = match.group(1)
            source.append(
                f'    println!("type {name} {{}} {{}}", '
                f"size_of::<{name}>(), align_of::<{name}>());"
            )
        elif match := FIELD.fullmatch(line):
            name, member = match.groups()
            rust_member = f"r#{member}" if member in RUST_KEYWORDS else member
            source.extend(
                [
                    "    {",
                    f"        let record = MaybeUninit::<{name}>::uninit();",
                    "        let base = record.as_ptr();",
                    f"        let pointer = unsafe {{ "
                    f"std::ptr::addr_of!((*base).{rust_member}) }};",
                    f'        field("{name}.{member}", base.cast(), pointer);',
                    "    }",
                ]
            )
        elif match := CONSTANT.fullmatch(line):
            name = match.group(1)
            source.append(f'    println!("constant {name} {{}}", {name} as u64);')
        elif match := STRING.fullmatch(line):
            name = match.group(1)
            source.append(
                f'    println!("string {name} {{}}", '
                f"std::ffi::CStr::from_bytes_with_nul({name})"
                ".unwrap().to_str().unwrap());"
            )
        else:
            raise ValueError(f"unrecognized C ABI record: {line}")
    source.append("}")
    return "\n".join(source) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hrx-system", type=Path, help="verify against this HRX System checkout")
    parser.add_argument("--c-probe", type=Path, help="use the C layout probe built by CMake")
    parser.add_argument(
        "--work-dir", type=Path, help="existing directory for temporary probe files"
    )
    parser.add_argument("--rustc-cwd", type=Path, help="working directory for the Rust compiler")
    args = parser.parse_args()
    headers = HEADERS
    if args.hrx_system:
        headers = args.hrx_system.resolve() / "libamdf/include"
        check_mirror(headers / "amdf")
    work_dir = args.work_dir.resolve() if args.work_dir else None
    with tempfile.TemporaryDirectory(prefix="rocddi-amdf-layout-", dir=work_dir) as temporary:
        output = Path(temporary)
        c_binary = output / ("c_layout.exe" if os.name == "nt" else "c_layout")
        rust_binary = output / ("rust_layout.exe" if os.name == "nt" else "rust_layout")
        rust_source = output / "rust_layout.rs"
        if args.c_probe:
            c_binary = args.c_probe.resolve()
        else:
            compile_c(HERE / "amdf_layout.c", c_binary, headers)
        c_lines = run([str(c_binary)]).splitlines()
        if len(c_lines) != EXPECTED_RECORDS:
            raise ValueError(
                f"expected {EXPECTED_RECORDS} AMDF ABI records, got {len(c_lines)}"
            )
        shutil.copyfile(BINDINGS, output / "amdf.rs")
        rust_source.write_text(rust_probe(c_lines))
        flags = os.environ.get("CARGO_ENCODED_RUSTFLAGS", "")
        rustc = [os.environ.get("RUSTC", "rustc"), *(flags.split("\x1f") if flags else [])]
        # Keep a predictable executable even when the build requests extra outputs.
        run(
            [
                *rustc,
                "--edition=2024",
                "--crate-type=bin",
                "--emit=link",
                "-Cextra-filename=",
                "-o",
                str(rust_binary),
                str(rust_source),
            ],
            cwd=args.rustc_cwd,
        )
        environment = None
        if sys.platform == "linux":
            # The probe may link Rust's shared libraries with -Cprefer-dynamic.
            # Use the compile working directory for relative sysroots and flags.
            cwd = args.rustc_cwd or Path.cwd()
            libdir = run([*rustc, "--print=target-libdir"], cwd=cwd).rstrip("\n")
            library_paths = [str((cwd / libdir).absolute())]
            environment = os.environ.copy()
            if existing := environment.get("LD_LIBRARY_PATH"):
                library_paths.append(existing)
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(library_paths)
        rust_lines = run([str(rust_binary)], environment).splitlines()
    if c_lines != rust_lines:
        differences = difflib.unified_diff(
            c_lines, rust_lines, fromfile="C headers",
            tofile="Rust bindings", lineterm=""
        )
        print("\n".join(list(differences)[:80]), file=sys.stderr)
        return 1
    print(f"{len(c_lines)} AMDF C/Rust ABI layout and constant records match")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
