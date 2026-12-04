# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information

"""Resolution, ABI validation and slimming of ``librccl_device.bc``.

Three jobs, in order:

1. **Find** the bitcode. ``$RCCL_DEVICE_BC`` wins; then ``$RCCL_HOME/lib``,
   then ``$ROCM_PATH/lib``. There is no wheel fallback -- unlike NVIDIA's
   ``nvidia-nccl-cu12``, no ROCm wheel ships ``librccl_device.bc``, because
   ``EMIT_LLVM_IR`` is OFF by default and the artifact must be built from
   source.

2. **Check the code object version** of both sides before anything links.  A
   cov mismatch does not fail at link time -- it fails later, at HIP module
   load, with an error that points nowhere near the cause.  RCCL emits cov=6
   (``amdhsa_code_object_version 600``) and FlyDSL lowers with
   ``rocdl-attach-target abi=600``; this module asserts they agree and raises
   at import rather than letting a doomed kernel compile.

3. **Slim** it.  This is not an optimization -- it is load-bearing, and
   without it nothing in this package works.  See ``slim_bitcode`` below.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

__all__ = [
    "RcclBitcodeError",
    "find_bitcode",
    "bitcode_code_object_version",
    "flydsl_code_object_version",
    "check_abi",
    "slim_bitcode",
    "resolve",
]

#: Code object version RCCL's bitcode is built with, and which FlyDSL must
#: match.  Measured on gfx950 / ROCm 10.2; asserted rather than assumed,
#: because a different SDK could in principle differ.
EXPECTED_COV = 600


class RcclBitcodeError(RuntimeError):
    """Raised for any unusable-bitcode condition, always with a fix."""


# --------------------------------------------------------------------------
# 1. Resolution
# --------------------------------------------------------------------------

_BC_NAME = "librccl_device.bc"


def _candidates() -> Iterable[tuple[str, Path]]:
    explicit = os.environ.get("RCCL_DEVICE_BC")
    if explicit:
        yield "$RCCL_DEVICE_BC", Path(explicit)
    for var in ("RCCL_HOME", "ROCM_PATH"):
        root = os.environ.get(var)
        if root:
            yield f"${var}/lib/{_BC_NAME}", Path(root) / "lib" / _BC_NAME


def find_bitcode() -> Path:
    """Locate ``librccl_device.bc``.

    Raises with the actual build command when it cannot be found -- the
    default-OFF switch means "missing" is the expected state, not an
    exceptional one, so the error has to teach.
    """
    tried: list[str] = []
    for label, path in _candidates():
        tried.append(f"  {label} -> {path}")
        if path.is_file():
            return path

    searched = "\n".join(tried) if tried else "  (no relevant env vars set)"
    raise RcclBitcodeError(
        f"could not locate {_BC_NAME}.\n"
        f"Searched:\n{searched}\n\n"
        "RCCL does not build this by default and no ROCm wheel ships it. "
        "Build it from source:\n\n"
        "    cmake -B build/release -DEMIT_LLVM_IR=ON "
        "-DBITCODE_LIB_ARCH=<arch> -DGPU_TARGETS=<arch> .\n"
        "    cmake --build build/release --target llvm_ir -j $(nproc)\n\n"
        "then point RCCL_DEVICE_BC at build/release/lib/" + _BC_NAME + ".\n"
        "Note: the build needs llvm-dis and llvm-as, which stock ROCm 7.0.2 "
        "does not ship -- use a newer SDK."
    )


# --------------------------------------------------------------------------
# 2. ABI guard
# --------------------------------------------------------------------------

def _llvm_tool(name: str) -> str:
    """Find an LLVM tool, preferring the ROCm SDK's own copy.

    TheRock SDK layouts put these under ``lib/llvm/bin``, not ``llvm/bin``;
    looking only in the conventional place reports them missing when they are
    present.
    """
    rocm = os.environ.get("ROCM_PATH")
    if rocm:
        for sub in ("lib/llvm/bin", "llvm/bin", "bin"):
            cand = Path(rocm) / sub / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise RcclBitcodeError(
        f"{name} not found. Set ROCM_PATH to an SDK that ships it "
        f"(looked under $ROCM_PATH/{{lib/llvm/bin,llvm/bin,bin}} and $PATH). "
        "Stock ROCm 7.0.2 ships neither llvm-dis nor llvm-as."
    )


_COV_RE = re.compile(r'"amdhsa_code_object_version",\s*i32\s*(\d+)')


def bitcode_code_object_version(bc: Path | str) -> int:
    """Read the cov the bitcode was built with, from its module flags."""
    out = subprocess.run(
        [_llvm_tool("llvm-dis"), str(bc), "-o", "-"],
        capture_output=True, text=True, check=False,
    )
    if out.returncode != 0:
        raise RcclBitcodeError(
            f"llvm-dis failed on {bc}:\n{out.stderr.strip()}"
        )
    m = _COV_RE.search(out.stdout)
    if not m:
        raise RcclBitcodeError(
            f"{bc} carries no amdhsa_code_object_version module flag; "
            "it may not be an AMDGPU bitcode module."
        )
    return int(m.group(1))


_ABI_RE = re.compile(r"\babi=(\d+)")


def flydsl_code_object_version() -> int:
    """Read the cov FlyDSL will lower to, from its own pipeline.

    FlyDSL auto-detects ``chip=`` from the node it runs on, so this must be
    called where the kernel will actually be compiled -- on a login node
    without a GPU it may report a different target than the compute node.
    """
    try:
        from flydsl.compiler.backends import get_backend
    except ImportError as e:  # pragma: no cover - environment-dependent
        raise RcclBitcodeError(
            "flydsl is not importable; cannot determine its target ABI. "
            "Note the flydsl wheel declares no dependencies but imports "
            "numpy and torch -- install both."
        ) from e

    frags = get_backend().pipeline_fragments(compile_hints={})
    for frag in frags:
        if "rocdl-attach-target" in frag:
            m = _ABI_RE.search(frag)
            if m:
                return int(m.group(1))
    raise RcclBitcodeError(
        "no rocdl-attach-target fragment with an abi= setting in FlyDSL's "
        "pipeline; cannot verify ABI compatibility."
    )


def check_abi(bc: Path | str, *, strict: bool = True) -> tuple[int, int]:
    """Assert RCCL's and FlyDSL's code object versions agree.

    Returns ``(bitcode_cov, flydsl_cov)``.  With ``strict=False`` a mismatch
    is returned rather than raised, for diagnostics.
    """
    bc_cov = bitcode_code_object_version(bc)
    fly_cov = flydsl_code_object_version()
    if strict and bc_cov != fly_cov:
        raise RcclBitcodeError(
            f"code object version mismatch: {bc} is cov={bc_cov}, FlyDSL "
            f"lowers to cov={fly_cov}.\n"
            "These link cleanly and then fail at HIP module load. Rebuild "
            "the bitcode with an SDK matching FlyDSL's target, or use a "
            "FlyDSL build targeting cov="
            f"{bc_cov}."
        )
    return bc_cov, fly_cov


# --------------------------------------------------------------------------
# 3. Slimming -- required, not optional
# --------------------------------------------------------------------------

_SLIM_CACHE: dict[tuple[str, tuple[str, ...]], Path] = {}


def slim_bitcode(
    bc: Path | str,
    symbols: Sequence[str],
    *,
    out: Path | str | None = None,
    cache: bool = True,
) -> Path:
    """Reduce ``bc`` to just ``symbols`` and whatever they actually reach.

    **Calling the full bitcode does not work.**  72 of its 99 exported
    functions take ``ncclCoopAny::Storage`` -- a ``{ [16 x i8] }`` struct --
    *by value*, and ``EVT::getEVT()`` has no ``EVT`` for a struct parameter,
    so the AMDGPU backend dies with::

        Unknown type!
        UNREACHABLE executed at llvm/lib/CodeGen/ValueTypes.cpp:254!

    Those functions reach the backend even when nothing calls them, because
    ``NCCL_IR_EXPORT`` carries ``__attribute__((used, retain))``, which emits
    ``@llvm.used`` pinning all 82 exports against dead-stripping.  So one
    call to a perfectly well-formed function such as ``ncclCoopThreadRank``
    drags 72 unlowerable ones into codegen with it.

    Hence: strip the pins first, *then* internalize and dead-strip.  Running
    ``internalize`` alone does nothing while ``@llvm.used`` stands -- the
    textual edit is the load-bearing step.  We go through ``.ll`` because the
    SDK ships no ``llvm-extract`` (only ``llvm-extract-bundle-entry``).

    Measured on the gfx950 build: 2,147,128 -> 16,720 bytes, 99 -> 21
    defines, zero struct-by-value parameters remaining.  The templated vtable
    targets survive on their own merits, because they are genuinely
    reachable, so indirect dispatch still works.

    This does **not** make the 72 by-value symbols callable.  It stops them
    poisoning calls to the other 27.  Binding ReduceCopy / LsaCopy /
    Multimem needs monomorphized C shims on the RCCL side.

    **Dead-stripping is not enough on its own.**  Every GIN data-path entry
    (put, put_value, signal, flush, GIN and hybrid barrier sync) is reachable,
    and reaches ``postGfd`` (``gin_proxy.h:139`` at 1a455a9), which emits
    ``llvm.amdgcn.global.store.b128(..., metadata !{!""})`` -- the empty
    system syncscope.  FlyDSL's LLVM has no EVT for that metadata operand and
    aborts with the same ``Unknown type!`` (D8).  ``_lower_b128`` rewrites
    those calls to plain nontemporal 16-byte accesses, which is exactly the
    code RCCL itself compiles when the builtins are unavailable
    (``gin_proxy.h:141-145``, ``__builtin_nontemporal_store``).
    """
    bc = Path(bc)
    syms = tuple(sorted(set(symbols)))
    if not syms:
        raise RcclBitcodeError("slim_bitcode requires at least one symbol")

    key = (str(bc.resolve()), syms)
    if cache and key in _SLIM_CACHE:
        cached = _SLIM_CACHE[key]
        if cached.is_file():
            return cached

    if out is None:
        digest = abs(hash(key)) % (2**32)
        out = Path(tempfile.gettempdir()) / f"rccl_device_slim_{digest:08x}.bc"
    out = Path(out)

    llvm_dis = _llvm_tool("llvm-dis")
    llvm_as = _llvm_tool("llvm-as")
    opt = _llvm_tool("opt")

    with tempfile.TemporaryDirectory() as td:
        full_ll = Path(td) / "full.ll"
        noused_bc = Path(td) / "noused.bc"

        _run([llvm_dis, str(bc), "-o", str(full_ll)], "llvm-dis")

        # Drop the retain pins. Without this, internalize is a no-op.
        text = full_ll.read_text()
        text = "\n".join(
            line for line in text.splitlines()
            if not line.startswith("@llvm.used = ")
            and not line.startswith("@llvm.compiler.used = ")
        )
        text = text.replace(' "retain"', "")
        text = _lower_b128(text)
        full_ll.write_text(text)

        _run([llvm_as, str(full_ll), "-o", str(noused_bc)], "llvm-as")
        _run(
            [
                opt,
                "-passes=internalize,globaldce",
                f"-internalize-public-api-list={','.join(syms)}",
                str(noused_bc),
                "-o",
                str(out),
            ],
            "opt",
        )

    _verify_slim(out, syms)
    if cache:
        _SLIM_CACHE[key] = out
    return out


_B128_STORE_RE = re.compile(
    r"(?:tail |musttail |notail )?call void @llvm\.amdgcn\.global\.store\.b128\("
    r"ptr addrspace\(1\) (?:noundef )?(%[\w.]+), <4 x i32> (?:noundef )?(%[\w.]+), "
    r"metadata ![\w.]+\)"
)
_B128_LOAD_RE = re.compile(
    r"(%[\w.]+) = (?:tail |musttail |notail )?call <4 x i32> "
    r"@llvm\.amdgcn\.global\.load\.b128\("
    r"ptr addrspace\(1\) (?:noundef )?(%[\w.]+), metadata ![\w.]+\)"
)
_B128_DECL_RE = re.compile(
    r"^declare [^\n]*@llvm\.amdgcn\.global\.(?:load|store)\.b128\([^\n]*\n?",
    re.MULTILINE,
)


def _lower_b128(text: str) -> str:
    """Rewrite syncscope-carrying b128 intrinsics into plain nontemporal ops.

    Their ``metadata`` operand (an empty syncscope string) has no EVT in the
    LLVM FlyDSL lowers with, so any reachable call aborts codegen with
    ``Unknown type!``.  RCCL's own fallback for targets without these builtins
    is a nontemporal store (``gin_proxy.h:141-145``); this emits the same.
    Leftover call forms the patterns do not recognise are caught by
    ``_verify_slim`` rather than reaching the backend.
    """
    if "@llvm.amdgcn.global." not in text or ".b128(" not in text:
        return text
    ids = [int(m) for m in re.findall(r"^!(\d+) = ", text, re.MULTILINE)]
    nt = f"!{max(ids, default=0) + 1}"
    text, n_st = _B128_STORE_RE.subn(
        rf"store <4 x i32> \2, ptr addrspace(1) \1, align 16, !nontemporal {nt}",
        text,
    )
    text, n_ld = _B128_LOAD_RE.subn(
        rf"\1 = load <4 x i32>, ptr addrspace(1) \2, align 16, !nontemporal {nt}",
        text,
    )
    if n_st or n_ld:
        text = text.rstrip("\n") + f"\n{nt} = !{{i32 1}}\n"
        if not re.search(r"call [^\n]*@llvm\.amdgcn\.global\.(?:load|store)\.b128\(", text):
            text = _B128_DECL_RE.sub("", text)
    return text


def _run(cmd: list[str], what: str) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RcclBitcodeError(
            f"{what} failed while slimming bitcode:\n"
            f"  {' '.join(cmd)}\n{res.stderr.strip()}"
        )


_DEFINE_RE = re.compile(r"^define\s+(.*)$", re.MULTILINE)


def _verify_slim(out: Path, wanted: Sequence[str]) -> None:
    """Prove the slim module is actually usable before handing it back.

    Checks the two properties that matter: every requested symbol survived,
    and no struct-by-value parameter remains anywhere.  A slim module that
    still carries one would crash exactly like the full one, so an unchecked
    "it ran" is not evidence of anything.
    """
    res = subprocess.run(
        [_llvm_tool("llvm-dis"), str(out), "-o", "-"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RcclBitcodeError(f"llvm-dis failed on slimmed {out}")

    defines = _DEFINE_RE.findall(res.stdout)

    missing = [s for s in wanted if f"@{s}(" not in res.stdout]
    if missing:
        raise RcclBitcodeError(
            f"slimming dropped requested symbols: {', '.join(missing)}. "
            "They may not exist in this bitcode -- enumerate what is "
            "actually exported rather than trusting the header, since "
            "symbols declared NCCL_IR_EXTERN_C (not NCCL_IR_EXPORT) are "
            "stripped by globaldce at build time."
        )

    # A parameter whose type is a named struct. Splitting the define line at
    # its first ")" is not enough: 2.32 parameters carry captures(none) and
    # initializes((0, 8)) attributes, so that cut stops before the struct.
    byval = [d for d in defines
             if any(p.startswith("%") for p in _params(d))]
    if byval:
        raise RcclBitcodeError(
            f"{len(byval)} struct-by-value function(s) survived slimming, "
            "which will crash AMDGPU codegen with 'Unknown type!'. "
            "First: " + byval[0][:120]
        )

    b128 = re.findall(r"call [^\n]*@llvm\.amdgcn\.global\.(?:load|store)\.b128\(",
                      res.stdout)
    if b128:
        raise RcclBitcodeError(
            f"{len(b128)} syncscope-carrying b128 intrinsic call(s) survived "
            "slimming; their metadata operand crashes codegen with "
            "'Unknown type!' (D8). _lower_b128 did not recognise this form."
        )


def _params(define: str) -> list[str]:
    """Top-level parameter strings of a ``define`` line (balanced parens)."""
    start = define.find("@")
    start = define.find("(", start)
    depth, cur, out = 0, "", []
    for ch in define[start + 1:]:
        if ch in "([{<":
            depth += 1
        elif ch in ")]}>":
            if depth == 0:
                break
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


# --------------------------------------------------------------------------
# Convenience
# --------------------------------------------------------------------------

def resolve(symbols: Sequence[str], *, check: bool = True) -> Path:
    """Find, validate and slim in one call. The normal entry point."""
    bc = find_bitcode()
    if check:
        check_abi(bc)
    return slim_bitcode(bc, symbols)


def exported_symbols(bc: Path | str | None = None) -> frozenset[str]:
    """Every symbol actually defined in the bitcode.

    Enumerate rather than trusting the header: symbols declared
    ``NCCL_IR_EXTERN_C`` instead of ``NCCL_IR_EXPORT`` are removed by
    ``globaldce`` at build time, so a declaration proves nothing about what
    a consumer can link.
    """
    bc = Path(bc) if bc is not None else find_bitcode()
    res = subprocess.run(
        [_llvm_tool("llvm-dis"), str(bc), "-o", "-"],
        capture_output=True, text=True, check=False,
    )
    if res.returncode != 0:
        raise RcclBitcodeError(f"llvm-dis failed on {bc}")
    return frozenset(
        re.findall(r"^define[^@]*@([A-Za-z0-9_]+)\(", res.stdout, re.MULTILINE)
    )


def has_symbols(symbols: Sequence[str], bc: Path | str | None = None) -> bool:
    """True if every named symbol is present in the bitcode.

    Lets a test skip cleanly against a stock RCCL build instead of failing
    on symbols that only exist with the ``bindings/ir`` fixes applied.
    """
    try:
        available = exported_symbols(bc)
    except RcclBitcodeError:
        return False
    return all(s in available for s in symbols)
